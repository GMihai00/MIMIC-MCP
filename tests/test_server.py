import argparse
import asyncio
import csv
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import duckdb
import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.exceptions import ToolError
import httpx

from mimic_mcp.benchmark.access import JwtAccessPolicy
from mimic_mcp.benchmark.contracts import CaseScope
from mimic_mcp.availability import TOOL_DATASETS
from mimic_mcp.database.local_data import prepare_database
from mimic_mcp.environment import resolve_dataset
from mimic_mcp.server import create_server, main


def scope():
    return CaseScope(
        subject_id=1, hadm_id=10, admittime=datetime(2150, 1, 1),
        cutoff_hours=6, cutoff_time=datetime(2150, 1, 1, 6),
        allowed_resources=("transfers",),
    )


def fixed_scope(case):
    """Serve one fixed case scope instead of building it from the authorized admission."""
    return lambda admission: case


def write_table(root, module, table, rows):
    directory = root / module
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{table}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)



def start_oidc_issuer(test, kid, private_key):
    """Serve OIDC discovery metadata and a JWKS for one synthetic issuer on loopback."""
    jwk = {**json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(private_key.public_key())),
           "kid": kid, "use": "sig", "alg": "RS256"}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            documents = {
                "/.well-known/openid-configuration": {"issuer": issuer, "jwks_uri": issuer + "/jwks"},
                "/jwks": {"keys": [jwk]},
            }
            if self.path not in documents:
                self.send_error(404)
                return
            body = json.dumps(documents[self.path]).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    issuer = f"http://127.0.0.1:{server.server_address[1]}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    test.addCleanup(server.server_close)
    test.addCleanup(server.shutdown)
    return issuer

class ServerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data = self.root / "data"
        write_table(self.data, "hosp", "transfers", [
            {
                "subject_id": subject, "hadm_id": admission, "eventtype": "transfer",
                "careunit": "Synthetic unit", "intime": "2150-01-01 01:00:00",
                "outtime": "2150-01-02 00:00:00",
            }
            for subject, admission in ((1, 10), (1, 11), (2, 10))
        ])

    async def test_unconfigured_and_missing_datasets_warn_without_failing_startup(self):
        for paths in ({}, {
            "local_data_path": self.root / "missing-core",
            "local_note_path": self.root / "missing-note",
            "local_ed_path": self.root / "missing-ed",
        }):
            with self.subTest(paths=paths), self.assertLogs("mimic_mcp.availability", level="WARNING"):
                instance = create_server(scope_resolver=fixed_scope(scope()), **paths)
            async with Client(instance) as client:
                self.assertEqual(await client.list_tools(), [])

    async def test_partial_core_data_keeps_usable_tools_and_query_behavior(self):
        with self.assertLogs("mimic_mcp.availability", level="WARNING"):
            instance = create_server(scope_resolver=fixed_scope(scope()), local_data_path=self.data)
        async with Client(instance) as client:
            self.assertEqual(
                [tool.name for tool in await client.list_tools()],
                ["get_patient_transfer_history"],
            )
            result = await client.call_tool(
                "get_patient_transfer_history", {"subject_id": 1, "hadm_id": 10},
            )
            self.assertEqual(result.data["row_count"], 1)
            self.assertEqual(result.data["rows"][0]["careunit"], "Synthetic unit")

    def test_jwt_authorizes_only_ids_and_ignores_clinical_times(self):
        access_path = self.root / "access.json"
        grant = {"subject_id": 1, "hadm_id": 10, "trusted_issuers": ["https://issuer.example"]}
        access_path.write_text(json.dumps({"audience": "mimic-mcp", "grants": [grant]}))
        policy = JwtAccessPolicy(access_path)
        claims = {
            "sub": "runner", "iss": "https://issuer.example", "subject_id": 1, "hadm_id": 10,
        }
        for extra in ({}, {"admittime": "invalid", "evidence_start_time": None, "cutoff_hours": -1}):
            with patch.object(policy, "_verified_claims", return_value={**claims, **extra}):
                authorized = policy.authorize("Bearer signed-token", 1, 10)
            self.assertEqual(authorized.model_dump(), {"subject_id": 1, "hadm_id": 10})
        for field in ({"cutoff_hours": 6}, {"history_lookback_days": 30}):
            access_path.write_text(json.dumps({"audience": "mimic-mcp", "grants": [{**grant, **field}]}))
            with self.assertRaises(ValueError):
                JwtAccessPolicy(access_path)

    async def test_server_cutoff_bounds_clinical_queries_without_auth(self):
        write_table(self.data, "hosp", "admissions", [
            {"subject_id": 1, "hadm_id": 10, "admittime": "2150-01-01 00:00:00",
             "edregtime": "2149-12-31 22:00:00"},
        ])
        instance = create_server(local_data_path=self.data, cutoff_hours=0.5)
        async with Client(instance) as client:
            result = await client.call_tool("get_patient_transfer_history", {"subject_id": 1, "hadm_id": 10})
            self.assertEqual(result.data["row_count"], 0)
        for invalid in (-1, float("nan")):
            with self.assertRaises(ValueError):
                create_server(cutoff_hours=invalid, validate_data=False)

    async def test_denied_request_never_resolves_clinical_bounds(self):
        access_path = self.root / "access.json"
        access_path.write_text(json.dumps({
            "audience": "mimic-mcp",
            "grants": [{"subject_id": 1, "hadm_id": 10, "trusted_issuers": ["https://issuer.example"]}],
        }))
        instance = create_server(JwtAccessPolicy(access_path), cutoff_hours=6, local_data_path=self.data)
        with patch("mimic_mcp.database.local_data.LocalQueryClient.query") as query:
            async with Client(instance) as client:
                with self.assertRaisesRegex(ToolError, "Bearer token is required"):
                    await client.call_tool("get_patient_transfer_history", {"subject_id": 1, "hadm_id": 10})
            query.assert_not_called()

    async def test_concurrent_servers_use_their_own_data_sources(self):
        other = self.root / "other"
        write_table(other, "hosp", "transfers", [{
            "subject_id": 1, "hadm_id": 10, "eventtype": "transfer", "careunit": "Other unit",
            "intime": "2150-01-01 01:00:00", "outtime": "2150-01-02 00:00:00",
        }])
        first = create_server(local_data_path=self.data, validate_data=False)
        second = create_server(local_data_path=other, validate_data=False)
        async with Client(first) as a, Client(second) as b:
            results = await asyncio.gather(*(
                client.call_tool("get_patient_transfer_history", {"subject_id": 1, "hadm_id": 10})
                for client in (a, b)
            ))
        self.assertEqual([result.data["rows"][0]["careunit"] for result in results],
                         ["Synthetic unit", "Other unit"])

    async def test_benchmark_scope_remains_enforced_with_optional_datasets_absent(self):
        with self.assertLogs("mimic_mcp.availability", level="WARNING"):
            instance = create_server(scope_resolver=fixed_scope(scope()), local_data_path=self.data)
        async with Client(instance) as client:
            result = await client.call_tool(
                "get_patient_transfer_history", {"subject_id": 1, "hadm_id": 10},
            )
            self.assertEqual(result.data["row_count"], 1)
            with self.assertRaisesRegex(ToolError, "outside the benchmark scope"):
                await client.call_tool(
                    "get_patient_transfer_history", {"subject_id": 2, "hadm_id": 10},
                )

    async def test_missing_prepared_note_and_ed_databases_omit_their_tools(self):
        note = self.root / "notes" / "note"
        note.mkdir(parents=True)
        ed = self.root / "ed-export"
        (ed / "ed").mkdir(parents=True)
        with self.assertLogs("mimic_mcp.availability", level="WARNING") as logs:
            instance = create_server(
                scope_resolver=fixed_scope(scope().model_copy(update={
                    "allowed_resources": ("radiology", "ed_triage", "ed_vitals"),
                })),
                local_note_path=note, local_ed_path=ed,
            )
        async with Client(instance) as client:
            self.assertEqual(await client.list_tools(), [])
        self.assertTrue(any("radiology.duckdb" in line for line in logs.output))
        self.assertTrue(any("ed.duckdb" in line for line in logs.output))

    async def test_missing_prepared_table_disables_only_its_dependent_tools(self):
        write_table(self.data, "icu", "icustays", [{
            "subject_id": 1, "hadm_id": 10, "stay_id": 100,
            "intime": "2150-01-01 01:00:00", "outtime": "2150-01-02 00:00:00", "los": 1,
        }])
        database = prepare_database(self.data)
        with duckdb.connect(str(database)) as connection:
            connection.execute("DROP TABLE hosp_transfers")
        with self.assertLogs("mimic_mcp.availability", level="WARNING"):
            instance = create_server(scope_resolver=fixed_scope(scope()), local_data_path=self.data)
        async with Client(instance) as client:
            self.assertEqual(
                [tool.name for tool in await client.list_tools()],
                ["get_patient_icu_stay_summary"],
            )
            result = await client.call_tool(
                "get_patient_icu_stay_summary", {"subject_id": 1, "hadm_id": 10},
            )
            self.assertEqual(result.data["row_count"], 1)

    def test_existing_but_stale_database_is_not_silently_treated_as_missing(self):
        prepare_database(self.data)
        with (self.data / "hosp" / "transfers.csv").open("a") as handle:
            handle.write("\n")
        with self.assertRaisesRegex(ValueError, "stale"):
            create_server(scope_resolver=fixed_scope(scope()), local_data_path=self.data)

    async def test_without_access_policy_any_client_can_query_any_admission(self):
        with self.assertLogs("mimic_mcp.availability", level="WARNING"):
            instance = create_server(local_data_path=self.data)
        async with Client(instance) as client:
            for subject, admission in ((1, 10), (2, 10)):
                result = await client.call_tool(
                    "get_patient_transfer_history", {"subject_id": subject, "hadm_id": admission},
                )
                self.assertEqual(result.data["row_count"], 1)

    async def test_all_tools_can_be_advertised_in_benchmark_mode(self):
        async with Client(create_server(validate_data=False)) as client:
            self.assertCountEqual([tool.name for tool in await client.list_tools()], TOOL_DATASETS)

    async def test_stay_and_treatment_tools_withhold_late_or_other_admission_data(self):
        early, late = "2150-01-01 01:00:00", "2150-01-01 06:00:01"
        write_table(self.data, "hosp", "admissions", [{"subject_id": 1, "hadm_id": 10}])
        write_table(self.data, "icu", "icustays", [{
            "subject_id": 1, "hadm_id": 10, "stay_id": 100, "intime": early, "outtime": late,
        }])
        write_table(self.data, "icu", "d_items", [{"itemid": 1, "label": "Synthetic procedure"}])
        write_table(self.data, "icu", "procedureevents", [
            {"subject_id": subject, "hadm_id": admission, "stay_id": 100, "itemid": 1,
             "starttime": early, "storetime": recorded, "endtime": completed}
            for subject, admission, recorded, completed in (
                (1, 10, early, early), (1, 10, late, early), (1, 10, early, late), (1, 11, early, early),
            )
        ])
        write_table(self.data, "hosp", "poe", [
            {"subject_id": subject, "hadm_id": admission, "poe_id": order, "ordertime": recorded}
            for order, subject, admission, recorded in (
                ("early", 1, 10, early), ("late", 1, 10, late), ("other", 2, 10, early),
            )
        ])
        write_table(self.data, "hosp", "prescriptions", [
            {"subject_id": 1, "hadm_id": 10, "poe_id": order, "starttime": early,
             "drug": order, "drug_type": "MAIN", "route": "PO", "stoptime": late}
            for order in ("early", "late", "other")
        ])
        write_table(self.data, "hosp", "emar", [
            {"subject_id": subject, "hadm_id": 10, "emar_id": med, "medication": med,
             "charttime": early, "storetime": recorded, "event_txt": "Administered"}
            for med, subject, recorded in (("early", 1, early), ("late", 1, late), ("other", 2, early))
        ])
        case = scope().model_copy(update={
            "allowed_resources": ("admission", "transfers", "procedures", "medications"),
        })
        with self.assertLogs("mimic_mcp.availability", level="WARNING"):
            server = create_server(scope_resolver=fixed_scope(case), local_data_path=self.data)
        async with Client(server) as client:
            args = {"subject_id": 1, "hadm_id": 10}
            stay = (await client.call_tool("retrieve_entire_hospital_stay", args)).data
            self.assertEqual(stay["admission_summary"]["status"], "withheld")
            self.assertNotIn("outtime", stay["icu_stay_summary"]["columns"])
            for section, tool, field, value in (
                ("procedures", "get_patient_procedures_history", "label", "Synthetic procedure"),
                ("prescribed_medications", "get_patient_prescribed_medication_history", "drug", "early"),
                ("medication_administration", "get_patient_medication_administration_history", "medication", "early"),
            ):
                result = (await client.call_tool(tool, args)).data
                self.assertEqual(result, stay[section])
                self.assertEqual([row[field] for row in result["rows"]], [value])
            diagnosis = await client.call_tool("retrieve_patient_admission_preliminary_diagnosis", args)
            self.assertEqual(diagnosis.data, stay["admission_summary"])
            with self.assertRaisesRegex(ToolError, "interval is outside the benchmark scope"):
                await client.call_tool("retrieve_entire_hospital_stay", {**args, "end_time": late})

    async def test_http_jwt_enforces_signature_and_issuer_pair_with_server_cutoff(self):
        write_table(self.data, "hosp", "admissions", [
            {"subject_id": 1, "hadm_id": 10, "admittime": "2150-01-01 00:00:00", "edregtime": ""},
            {"subject_id": 2, "hadm_id": 10, "admittime": "2150-01-01 00:00:00", "edregtime": ""},
            {"subject_id": 1, "hadm_id": 11, "admittime": "2150-01-01 02:00:00", "edregtime": ""},
        ])
        write_table(self.data, "hosp", "microbiologyevents", [
            {
                "subject_id": 1, "hadm_id": hadm_id, "microevent_id": hadm_id, "micro_specimen_id": hadm_id,
                "charttime": "2150-01-01 03:00:00", "storetime": "2150-01-03 00:00:00",
                "spec_type_desc": "TEST", "test_name": "TEST", "org_name": "", "ab_name": "",
                "interpretation": "", "comments": "",
            }
            for hadm_id in (10, 11)
        ])
        keys = {name: rsa.generate_private_key(65537, 2048) for name in ("runner", "other")}
        issuers = {name: start_oidc_issuer(self, name, key) for name, key in keys.items()}
        access_path = self.root / "access.json"
        access_path.write_text(json.dumps({
            "audience": "mimic-mcp",
            "grants": [
                {"subject_id": 1, "hadm_id": 10, "trusted_issuers": [issuers["runner"]]},
                {"subject_id": 2, "hadm_id": 10, "trusted_issuers": [issuers["other"]]},
                {"subject_id": "*", "hadm_id": 11, "trusted_issuers": [issuers["other"]]},
            ],
        }))

        def bearer(key_name="runner", algorithm="RS256", kid=None, **updates):
            claims = {
                "iss": issuers["runner"], "sub": "synthetic-agent", "aud": "mimic-mcp",
                "exp": datetime.now(timezone.utc) + timedelta(minutes=5),
                "subject_id": 1, "hadm_id": 10, **updates,
            }
            key = None if algorithm == "none" else keys[key_name]
            header = {"kid": kid or key_name}
            return {"Authorization": "Bearer " + jwt.encode(claims, key, algorithm=algorithm, headers=header)}

        with socket.socket() as available:
            available.bind(("127.0.0.1", 0))
            port = available.getsockname()[1]
        environment = {**os.environ, "MIMIC_LOCAL_NOTE_PATH": "", "MIMIC_LOCAL_ED_PATH": ""}
        with tempfile.TemporaryFile(mode="w+") as output:
            process = subprocess.Popen([
                sys.executable, "-m", "mimic_mcp", "--access-policy", str(access_path),
                "--local-data-path", str(self.data), "--cutoff-hours", "2.5",
                "--port", str(port),
            ], cwd=self.root, env=environment, stdout=output, stderr=output)
            try:
                base = f"http://127.0.0.1:{port}"
                async with httpx.AsyncClient(timeout=2) as http:
                    for _ in range(100):
                        if process.poll() is not None:
                            output.seek(0)
                            self.fail(f"Server exited: {output.read()}")
                        try:
                            reply = await http.get(base + "/mcp")
                        except httpx.ConnectError:
                            await asyncio.sleep(0.05)
                            continue
                        break
                    else:
                        self.fail("HTTP server did not become ready")
                    self.assertNotEqual(reply.status_code, 404)
                    endpoint = base + "/mcp"
                    async with Client(endpoint) as client:
                        self.assertIn("get_patient_transfer_history", [tool.name for tool in await client.list_tools()])
                    args = {"subject_id": 1, "hadm_id": 10}
                    for headers, message in (
                        ({}, "Bearer token is required"),
                        (bearer(algorithm="none"), "Invalid or expired"),
                        (bearer(key_name="other"), "Invalid or expired"),
                        (bearer(key_name="other", kid="runner"), "Invalid or expired"),
                        (bearer(kid="unknown"), "Invalid or expired"),
                        (bearer(iss="https://untrusted.example"), "Invalid or expired"),
                        (bearer(aud="other-service"), "Invalid or expired"),
                        (bearer(exp=datetime.now(timezone.utc) - timedelta(seconds=1)), "Invalid or expired"),
                        (bearer(key_name="other", iss=issuers["other"]), "does not permit"),
                        (bearer(subject_id=True), "Invalid or expired"),
                        (bearer(subject_id="*", hadm_id="*"), "Invalid or expired"),
                    ):
                        async with Client(StreamableHttpTransport(endpoint, headers=headers)) as client:
                            with self.assertRaisesRegex(ToolError, message):
                                await client.call_tool("get_patient_transfer_history", args)
                    # The cutoff comes only from --cutoff-hours; a token claim cannot widen it.
                    headers = bearer(cutoff_hours=100, admittime="invalid", evidence_start_time=None)
                    async with Client(StreamableHttpTransport(endpoint, headers=headers)) as client:
                        tool = "get_patient_transfer_history"
                        result = await client.call_tool(tool, {**args, "end_time": "2150-01-01 02:30:00"})
                        self.assertEqual(result.data["row_count"], 1)
                        for changes in ({"subject_id": 2}, {"hadm_id": 11}):
                            with self.assertRaisesRegex(ToolError, "does not permit"):
                                await client.call_tool(tool, {**args, **changes})
                        with self.assertRaisesRegex(ToolError, "outside the benchmark scope"):
                            await client.call_tool(
                                tool, {**args, "end_time": "2150-01-01 02:30:01"},
                            )
                    headers = bearer(key_name="other", iss=issuers["other"], subject_id=2)
                    async with Client(StreamableHttpTransport(endpoint, headers=headers)) as client:
                        result = await client.call_tool(
                            "get_patient_transfer_history", {"subject_id": 2, "hadm_id": 10},
                        )
                        self.assertEqual(result.data["row_count"], 1)
                    headers = bearer(
                        key_name="other", iss=issuers["other"], hadm_id=11,
                    )
                    async with Client(StreamableHttpTransport(endpoint, headers=headers)) as client:
                        authorized = {**args, "hadm_id": 11}
                        result = await client.call_tool("get_patient_microbiology_results", authorized)
                        self.assertEqual(result.data["row_count"], 0)  # Recorded after the cutoff.
                        self.assertEqual(result.data["availability_cutoff"], "2150-01-01 04:30:00")
                        with self.assertRaisesRegex(ToolError, "does not permit"):
                            await client.call_tool("get_patient_transfer_history", args)
            finally:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
            output.seek(0)
            self.assertNotIn("Error in standalone SSE writer", output.read())

    def test_explicit_dataset_argument_overrides_client_environment(self):
        with patch.dict(os.environ, {"MIMIC_LOCAL_DATA_PATH": str(self.root / "environment")}):
            args = argparse.Namespace(local_data_path=self.data)
            self.assertEqual(resolve_dataset(args, "local_data_path"), self.data)
            args.local_data_path = None
            self.assertEqual(resolve_dataset(args, "local_data_path"), self.root / "environment")

    def test_stdio_configuration_is_rejected(self):
        with self.assertRaises(SystemExit) as failure:
            main(["--transport", "stdio", "--access-policy", "access.json"])
        self.assertEqual(failure.exception.code, 2)
