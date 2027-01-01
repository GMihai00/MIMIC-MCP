import argparse
import asyncio
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import duckdb
from fastmcp import Client
from fastmcp.client.transports import StdioTransport, StreamableHttpTransport
from fastmcp.exceptions import ToolError
import httpx

from mimic_mcp.benchmark.contracts import CASE_HEADER, RUN_HEADER, CaseScope
from mimic_mcp.benchmark.run_store import digest
from mimic_mcp.benchmark.tools import BenchmarkPolicy, CaseRegistry
from mimic_mcp.availability import TOOL_DATASETS
from mimic_mcp.database.local_data import prepare_database
from mimic_mcp.environment import resolve_dataset
from mimic_mcp.server import create_server, load_benchmark_cases, main


ROOT = Path(__file__).resolve().parents[1]


def scope():
    return CaseScope(
        case_id="synthetic:1:10:6", cohort_version="synthetic",
        subject_id=1, hadm_id=10, admittime=datetime(2150, 1, 1),
        cutoff_hours=6, cutoff_time=datetime(2150, 1, 1, 6),
        allowed_resources=("transfers",),
    )


def write_table(root, module, table, rows):
    directory = root / module
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{table}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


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
                instance = create_server(BenchmarkPolicy(scope()), **paths)
            async with Client(instance) as client:
                self.assertEqual(await client.list_tools(), [])

    async def test_partial_core_data_keeps_usable_tools_and_query_behavior(self):
        with self.assertLogs("mimic_mcp.availability", level="WARNING"):
            instance = create_server(BenchmarkPolicy(scope()), local_data_path=self.data)
        async with Client(instance) as client:
            self.assertEqual(
                [tool.name for tool in await client.list_tools()], ["get_patient_transfer_history"],
            )
            result = await client.call_tool(
                "get_patient_transfer_history", {"subject_id": 1, "hadm_id": 10},
            )
            self.assertEqual(result.data["row_count"], 1)
            self.assertEqual(result.data["rows"][0]["careunit"], "Synthetic unit")

    async def test_benchmark_scope_remains_enforced_with_optional_datasets_absent(self):
        policy = BenchmarkPolicy(scope())
        with self.assertLogs("mimic_mcp.availability", level="WARNING"):
            instance = create_server(policy, local_data_path=self.data)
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
                BenchmarkPolicy(scope().model_copy(update={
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
            instance = create_server(BenchmarkPolicy(scope()), local_data_path=self.data)
        async with Client(instance) as client:
            self.assertEqual(
                [tool.name for tool in await client.list_tools()], ["get_patient_icu_stay_summary"],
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
            create_server(BenchmarkPolicy(scope()), local_data_path=self.data)

    def test_unscoped_startup_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Exactly one benchmark case"):
            create_server(local_data_path=self.data)
        with self.assertRaises(SystemExit) as failure:
            main([])
        self.assertEqual(failure.exception.code, 2)

    async def test_all_tools_can_be_advertised_in_benchmark_mode(self):
        for scope_args in (
            {"benchmark_policy": BenchmarkPolicy(scope().model_copy(update={
                "allowed_resources": CaseScope.model_fields["allowed_resources"].default,
            }))},
            {"case_registry": CaseRegistry([scope()])},
        ):
            async with Client(create_server(**scope_args, validate_data=False)) as client:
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
            server = create_server(BenchmarkPolicy(case), local_data_path=self.data)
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

    async def test_stdio_alternative_works_outside_project_directory(self):
        scope_path = self.root / "scope.json"
        scope_path.write_text(scope().model_dump_json())
        transport = StdioTransport(
            command=sys.executable, args=[
                "-m", "mimic_mcp", "--transport", "stdio", "--case-scope", str(scope_path),
            ],
            env={
                "MIMIC_LOCAL_DATA_PATH": str(self.data),
                "MIMIC_LOCAL_NOTE_PATH": "", "MIMIC_LOCAL_ED_PATH": "",
            },
            cwd=str(self.root),
        )
        async with Client(transport) as client:
            self.assertEqual(
                [tool.name for tool in await client.list_tools()], ["get_patient_transfer_history"],
            )
            result = await client.call_tool(
                "get_patient_transfer_history", {"subject_id": 1, "hadm_id": 10},
            )
            self.assertEqual(result.data["row_count"], 1)

    async def test_http_registry_headers_metadata_and_close_route_remain_compatible(self):
        case = scope()
        other_case = case.model_copy(update={"case_id": "another-case", "subject_id": 2})
        cases = self.root / "cases.jsonl"
        cases.write_text(case.model_dump_json() + "\n" + other_case.model_dump_json() + "\n")
        with socket.socket() as available:
            available.bind(("127.0.0.1", 0))
            port = available.getsockname()[1]
        task = json.loads((ROOT / ".vscode" / "tasks.json").read_text())["tasks"][0]
        replacements = {
            "mimicDataPath": str(self.data), "mimicNotePath": "", "mimicEdPath": "",
        }
        environment = {**os.environ, **{
            key: replacements[value.removeprefix("${input:").removesuffix("}")]
            for key, value in task["options"]["env"].items()
        }}
        with tempfile.TemporaryFile(mode="w+") as output:
            process = subprocess.Popen([
                task["command"].replace("${workspaceFolder}", str(ROOT)),
                *(arg.replace("${input:mimicCases}", str(cases)) for arg in task["args"]),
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
                            reply = await http.get(base + "/benchmark/cases")
                        except httpx.ConnectError:
                            await asyncio.sleep(0.05)
                            continue
                        break
                    else:
                        self.fail("HTTP server did not become ready")
                    self.assertEqual(reply.status_code, 200)
                    self.assertEqual(reply.json()["scope_hashes"], {
                        case.case_id: digest(case.model_dump(mode="json")),
                        other_case.case_id: digest(other_case.model_dump(mode="json")),
                    })
                    config = json.loads((ROOT / ".vscode" / "mcp.json").read_text())["servers"]["mimic"]
                    endpoint = config["url"].replace(":8081/", f":{port}/")
                    async with Client(StreamableHttpTransport(endpoint)) as client:
                        with self.assertRaisesRegex(ToolError, "case and run headers are required"):
                            await client.call_tool(
                                "get_patient_transfer_history", {"subject_id": 1, "hadm_id": 10},
                            )
                    async with Client(StreamableHttpTransport(endpoint, headers={
                        CASE_HEADER: case.case_id, RUN_HEADER: "synthetic-run",
                    })) as client:
                        result = await client.call_tool(
                            "get_patient_transfer_history", {"subject_id": 1, "hadm_id": 10},
                        )
                        self.assertEqual(result.data["row_count"], 1)
                        with self.assertRaisesRegex(ToolError, "Admission is outside the benchmark scope"):
                            await client.call_tool(
                                "get_patient_transfer_history", {"subject_id": 2, "hadm_id": 10},
                            )
                    async with Client(StreamableHttpTransport(endpoint, headers={
                        CASE_HEADER: other_case.case_id, RUN_HEADER: "synthetic-run",
                    })) as client:
                        with self.assertRaisesRegex(ToolError, "run is bound to a different case"):
                            await client.call_tool(
                                "get_patient_transfer_history", {"subject_id": 2, "hadm_id": 10},
                            )
                    closed = await http.post(base + "/benchmark/runs/synthetic-run/close")
                    self.assertEqual(closed.status_code, 200)
                    self.assertEqual(closed.json()["traces"][0]["case_id"], case.case_id)
            finally:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)

    def test_explicit_dataset_argument_overrides_client_environment(self):
        with patch.dict(os.environ, {"MIMIC_LOCAL_DATA_PATH": str(self.root / "environment")}):
            args = argparse.Namespace(local_data_path=self.data)
            self.assertEqual(resolve_dataset(args, "local_data_path"), self.data)
            args.local_data_path = None
            self.assertEqual(resolve_dataset(args, "local_data_path"), self.root / "environment")

    def test_case_loader_rejects_duplicate_scopes(self):
        cases = self.root / "cases"
        cases.mkdir()
        for name in ("development", "validation"):
            (cases / f"{name}.jsonl").write_text(scope().model_dump_json() + "\n")
        with self.assertRaisesRegex(ValueError, "Duplicate case_id"):
            load_benchmark_cases(cases)

    def test_invalid_multi_case_stdio_configuration_is_rejected(self):
        with self.assertRaises(SystemExit) as failure:
            main(["--transport", "stdio", "--benchmark", "--cases", "synthetic.jsonl"])
        self.assertEqual(failure.exception.code, 2)
