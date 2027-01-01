import csv
from datetime import datetime, timedelta
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import duckdb
import pandas
from fastmcp import Client
from fastmcp.exceptions import ToolError

from mimic_mcp.benchmark.contracts import CaseScope
from mimic_mcp.benchmark.tools import BenchmarkPolicy, LeakageError
from mimic_mcp.database.ed import EDClient, ED_FIELDS, prepare_ed


from mimic_mcp import server
SCOPE = CaseScope(
    subject_id=1, hadm_id=10,
    admittime=datetime(2150, 1, 1), evidence_start_time=datetime(2149, 12, 31, 22),
    cutoff_hours=6, cutoff_time=datetime(2150, 1, 1, 6),
)


def fixed_scope(case):
    """Serve one fixed case scope instead of building it from the authorized admission."""
    return lambda admission: case


class EDTests(unittest.IsolatedAsyncioTestCase):
    async def test_missing_ed_path_warns_and_omits_ed_tools(self):
        with self.assertRaisesRegex(ValueError, "--local-ed-path"):
            EDClient(None)
        with self.assertLogs("mimic_mcp.availability", level="WARNING") as logs:
            instance = server.create_server(scope_resolver=fixed_scope(SCOPE))
        async with Client(instance) as session:
            self.assertNotIn("get_patient_ed_triage", {tool.name for tool in await session.list_tools()})
        self.assertTrue(any("MIMIC-IV-ED" in line for line in logs.output))

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "2.2"
        (self.root / "ed").mkdir(parents=True)
        self.rows = {
            "edstays": [
                (1, 10, 700, "2149-12-31 22:00:00", "2150-01-01 08:00:00", "M", "Synthetic", "Forbidden outcome"),
                (1, 11, 701, "2149-12-31 22:00:00", "2150-01-01 08:00:00", "M", "Synthetic", "Other admission"),
                (2, 10, 702, "2149-12-31 22:00:00", "2150-01-01 08:00:00", "M", "Synthetic", "Other patient"),
                (1, None, 703, "2149-12-31 22:00:00", "2150-01-01 08:00:00", "M", "Synthetic", "Unlinked"),
            ],
            "triage": [
                (1, 700, 98.6, 70, 18, 99, 120, 80, "Unable", 2, 'Synthetic complaint,\nwith "quoted" text.'),
                (2, 700, None, None, None, None, None, None, None, None, "Other patient"),
                (1, 701, None, None, None, None, None, None, None, None, "Other admission"),
            ],
            "vitalsign": [
                (1, 700, instant, 98.6, rate, 18, 99, 120, 80, None, "Unknown")
                for instant, rate in (
                    ("2149-12-31 22:00:00", 71), ("2150-01-01 00:00:00", 72),
                    ("2150-01-01 06:00:00", 73), ("2150-01-01 06:00:01", 74),
                    ("2149-12-31 21:59:59", 75), (None, 76),
                )
            ] + [
                (subject, stay, "2150-01-01 00:00:00", None, 99, None, None, None, None, None, None)
                for subject, stay in ((2, 700), (1, 701), (1, 703), (1, 100))
            ],
        }
        self.prepare()
        self.client = EDClient(self.root)

    def prepare(self):
        headers = {
            "edstays": "subject_id,hadm_id,stay_id,intime,outtime,gender,race,arrival_transport,disposition",
            "triage": "subject_id,stay_id,temperature,heartrate,resprate,o2sat,sbp,dbp,pain,acuity,chiefcomplaint",
            "vitalsign": "subject_id,stay_id,charttime,temperature,heartrate,resprate,o2sat,sbp,dbp,rhythm,pain",
        }
        for table, rows in self.rows.items():
            with gzip.open(self.root / "ed" / f"{table}.csv.gz", "wt", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(headers[table].split(","))
                for row in rows:
                    writer.writerow((*row[:-1], "Synthetic transport", row[-1]) if table == "edstays" else row)
        self.database = prepare_ed(self.root)

    def query(self, method="get_ed_vitals", **updates):
        return self.client.get_observations(method, 1, 10, **{
            "start_time": SCOPE.evidence_start_time.isoformat(), "end_time": SCOPE.cutoff_time.isoformat(),
            "encounter_start_time": SCOPE.evidence_start_time.isoformat(),
            "admittime": SCOPE.admittime.isoformat(), **updates,
        })

    def test_exact_encounter_cutoff_and_departure_filtering_precede_limits(self):
        self.assertEqual(list(self.query()["heartrate"]), [71, 72, 73])
        self.assertEqual(list(self.query(limit=1, offset=2)["heartrate"]), [73])
        row = self.rows["edstays"][0]
        self.rows["edstays"][0] = (*row[:4], "2150-01-01 02:00:00", *row[5:])
        self.prepare()
        self.assertEqual(list(self.query()["heartrate"]), [71, 72])

    async def test_mcp_preserves_triage_and_proxy_provenance_without_outcomes(self):
        traces = []
        async with Client(server.create_server(scope_resolver=fixed_scope(SCOPE), trace_sink=traces.append, local_ed_path=self.root)) as session:
            response = await session.call_tool("get_patient_ed_triage", {"subject_id": 1, "hadm_id": 10})
            row = response.data["rows"][0]
            self.assertEqual(row["chiefcomplaint"], self.rows["triage"][0][-1])
            self.assertEqual(row["pain"], "Unable")
            self.assertEqual(row["ed_stay_id"], 700)
            self.assertEqual(datetime.fromisoformat(row["ed_intime"]), SCOPE.evidence_start_time)
            self.assertNotIn("charttime", row)
            self.assertNotIn("storetime", row)
            self.assertIn("proxy", response.data["availability_assumption"])
            self.assertEqual(response.data["encounter_linkage"], "matched")
            vital = await session.call_tool("get_patient_ed_vitals", {"subject_id": 1, "hadm_id": 10})
            self.assertEqual(vital.data["row_count"], 3)
            self.assertIsNone(vital.data["rows"][0]["rhythm"])
            for output, method in ((response, "get_ed_triage"), (vital, "get_ed_vitals")):
                self.assertEqual(set(output.data["rows"][0]), set(ED_FIELDS[method]) - {"subject_id", "hadm_id"})
                self.assertNotIn("Forbidden outcome", json.dumps(output.data))
        self.assertEqual([trace.resource for trace in traces], ["ed_triage", "ed_vitals"])

    async def test_no_cutoff_keeps_ed_linkage_and_accepts_later_vitals(self):
        scope = SCOPE.model_copy(update={"cutoff_hours": None, "cutoff_time": None})
        instance = server.create_server(scope_resolver=fixed_scope(scope), local_ed_path=self.root)
        args = {"subject_id": 1, "hadm_id": 10}
        async with Client(instance) as session:
            triage = (await session.call_tool("get_patient_ed_triage", args)).data
            self.assertEqual([row["ed_stay_id"] for row in triage["rows"]], [700])
            self.assertIsNone(triage["availability_cutoff"])
            vitals = (await session.call_tool("get_patient_ed_vitals", args)).data
            self.assertEqual([row["heartrate"] for row in vitals["rows"]], [71, 72, 73, 74])
            narrowed = (await session.call_tool("get_patient_ed_vitals", {
                **args, "end_time": "2150-01-01 06:00:00",
            })).data
            self.assertEqual([row["heartrate"] for row in narrowed["rows"]], [71, 72, 73])
            narrowed_triage = (await session.call_tool("get_patient_ed_triage", {
                **args, "start_time": "2150-01-01 00:00:00",
            })).data
            self.assertEqual(narrowed_triage["row_count"], 0)

    async def test_vital_pages_and_narrow_windows_keep_the_frozen_encounter(self):
        async with Client(server.create_server(scope_resolver=fixed_scope(SCOPE), local_ed_path=self.root)) as session:
            arguments = {"subject_id": 1, "hadm_id": 10, "limit": 1}
            values, pages = [], 0
            while True:
                reply = await session.call_tool("get_patient_ed_vitals", arguments)
                self.assertLessEqual(len(server._json_text(reply.data).encode("utf-8")), 8000)
                page = reply.data
                values.extend(row["heartrate"] for row in page["rows"])
                pages += 1
                self.assertLess(pages, 100)
                if not page["has_more"]:
                    break
                arguments.update(offset=page["next_offset"], text_offset=page["next_text_offset"])
            self.assertEqual(values, [71, 72, 73])
            page = (await session.call_tool("get_patient_ed_vitals", {
                "subject_id": 1, "hadm_id": 10, "window_start_time": "2150-01-01 00:00:00",
                "window_end_time": "2150-01-01 01:00:00",
            })).data
            self.assertEqual([row["heartrate"] for row in page["rows"]], [72])
            self.assertEqual(datetime.fromisoformat(page["rows"][0]["ed_intime"]), SCOPE.evidence_start_time)

    async def test_long_chief_complaint_fragments_are_lossless_and_bounded(self):
        text = 'Synthetic "quoted" complaint \u03b1\n' * 1000
        self.rows["triage"][0] = (*self.rows["triage"][0][:-1], text)
        self.prepare()
        async with Client(server.create_server(scope_resolver=fixed_scope(SCOPE), local_ed_path=self.root)) as session:
            arguments = {"subject_id": 1, "hadm_id": 10}
            fragments, pages = [], 0
            while True:
                reply = await session.call_tool("get_patient_ed_triage", arguments)
                self.assertLessEqual(len(server._json_text(reply.data).encode("utf-8")), 8000)
                page = reply.data
                pages += 1
                self.assertLess(pages, 100)
                fragment = page["row_fragment"]
                self.assertEqual(fragment["text_offset"], sum(map(len, fragments)))
                fragments.append(fragment["text"])
                if not page["has_more"]:
                    break
                arguments.update(offset=page["next_offset"], text_offset=page["next_text_offset"])
            self.assertEqual(json.loads("".join(fragments))["chiefcomplaint"], text)

    def test_missing_and_outside_window_links_are_explicit_and_never_widened(self):
        frame = self.client.get_observations(
            "get_ed_triage", 1, 999, SCOPE.evidence_start_time.isoformat(), SCOPE.cutoff_time.isoformat(),
            encounter_start_time=SCOPE.evidence_start_time.isoformat(), admittime=SCOPE.admittime.isoformat(),
        )
        self.assertTrue(frame.empty)
        self.assertEqual(frame.attrs["ed_linkage"], "no_linked_ed_encounter")
        for changes in (
            {"start_time": SCOPE.admittime.isoformat(), "encounter_start_time": SCOPE.admittime.isoformat()},
            {"admittime": (SCOPE.evidence_start_time - timedelta(hours=1)).isoformat(),
             "encounter_start_time": (SCOPE.evidence_start_time - timedelta(hours=2)).isoformat()},
        ):
            frame = self.query(**changes)
            self.assertTrue(frame.empty)
            self.assertEqual(frame.attrs["ed_linkage"], "ed_arrival_outside_frozen_encounter_window")

    async def test_ambiguous_links_withhold_only_ed_evidence_without_invalidating_admission(self):
        self.rows["triage"].append(self.rows["triage"][0])
        self.prepare()
        async with Client(server.create_server(scope_resolver=fixed_scope(SCOPE), local_ed_path=self.root)) as session:
            triage = (await session.call_tool("get_patient_ed_triage", {"subject_id": 1, "hadm_id": 10})).data
            self.assertEqual(triage["status"], "no_data")
            self.assertEqual(triage["encounter_linkage"], "ambiguous_ed_triage")
            self.assertIn("withheld", triage["unavailable_reason"])
            vitals = (await session.call_tool("get_patient_ed_vitals", {"subject_id": 1, "hadm_id": 10})).data
            self.assertEqual(vitals["row_count"], 3)
        self.rows["edstays"].append((1, 10, 704, *self.rows["edstays"][0][3:]))
        self.prepare()
        traces = []
        async with Client(server.create_server(
            scope_resolver=fixed_scope(SCOPE), trace_sink=traces.append, local_ed_path=self.root,
        )) as session:
            for tool in ("get_patient_ed_triage", "get_patient_ed_vitals"):
                page = (await session.call_tool(tool, {"subject_id": 1, "hadm_id": 10})).data
                self.assertEqual(page["status"], "no_data")
                self.assertEqual(page["encounter_linkage"], "ambiguous_ed_encounter")
                self.assertIn("withheld", page["unavailable_reason"])
        self.assertEqual([trace.status for trace in traces], ["no_data", "no_data"])
        frame = pandas.DataFrame([{
            "subject_id": 1, "hadm_id": 10,
            "eventtype": "transfer", "careunit": "Synthetic unit", "intime": SCOPE.admittime,
        }])

        def other_evidence(subject_id, hadm_id, start_time=None, end_time=None):
            return frame

        policy = BenchmarkPolicy(SCOPE, traces.append)
        result = policy.wrap(
            "get_transfer_summary", other_evidence, "get_patient_transfer_history", "transfers",
        )(1, 10)
        self.assertEqual(len(result), 1)
        self.assertEqual((traces[-1].resource, traces[-1].status), ("transfers", "ok"))
        self.assertFalse(policy.failed)

    async def test_resource_and_bound_rejections_happen_before_query(self):
        restricted = SCOPE.model_copy(update={"allowed_resources": ("labs",)})
        with patch.object(EDClient, "get_observations", autospec=True) as query:
            async with Client(server.create_server(scope_resolver=fixed_scope(restricted), local_ed_path=self.root)) as session:
                with self.assertRaisesRegex(ToolError, "Resource is outside"):
                    await session.call_tool("get_patient_ed_triage", {"subject_id": 1, "hadm_id": 10})
            query.assert_not_called()
        for changes in (
            {"subject_id": 2}, {"hadm_id": 11},
            {"start_time": "2149-12-31 21:59:59"}, {"end_time": "2150-01-01 06:00:01"},
            {"window_end_time": "2150-01-01 06:00:01"},
        ):
            with patch.object(EDClient, "get_observations", autospec=True) as query:
                async with Client(server.create_server(scope_resolver=fixed_scope(SCOPE), local_ed_path=self.root)) as session:
                    with self.assertRaises(ToolError):
                        await session.call_tool("get_patient_ed_vitals", {"subject_id": 1, "hadm_id": 10, **changes})
            query.assert_not_called()

    def test_independent_row_guard_rejects_bad_identity_times_and_extra_fields(self):
        original = self.query()
        for changes in (
            {"subject_id": 2}, {"hadm_id": None}, {"ed_stay_id": 0},
            {"ed_intime": SCOPE.evidence_start_time - timedelta(seconds=1)},
            {"ed_intime": SCOPE.admittime + timedelta(seconds=1)},
            {"charttime": SCOPE.cutoff_time + timedelta(seconds=1)},
            {"charttime": None}, {"disposition": "Forbidden"},
        ):
            frame = original.copy()
            for column, value in changes.items():
                frame[column] = value
            with self.subTest(changes=changes), self.assertRaises(LeakageError):
                BenchmarkPolicy(SCOPE)._validate_rows(
                    "get_ed_vitals", frame, SCOPE.evidence_start_time, SCOPE.cutoff_time,
                )

    def test_preparation_is_reusable_runtime_read_only_and_sources_are_checked(self):
        before = self.database.stat().st_mtime_ns
        self.assertEqual(prepare_ed(self.root.parent), self.database)
        self.assertEqual(self.database.stat().st_mtime_ns, before)
        with duckdb.connect(str(self.database), read_only=True) as connection:
            tables = {row[0] for row in connection.execute("SHOW TABLES").fetchall()}
        self.assertEqual(tables, {"_mimic_imports", "ed_edstays", "ed_triage", "ed_vitalsign"})
        self.assertEqual(self.database.stat().st_mode & 0o777, 0o600)
        with patch("mimic_mcp.database.ed._prepare_database") as prepare, patch("mimic_mcp.database.local_data._decompress") as decompress:
            self.assertEqual(len(self.query("get_ed_triage")), 1)
            prepare.assert_not_called()
            decompress.assert_not_called()
        with (self.root / "ed/triage.csv.gz").open("ab") as handle:
            handle.write(b"changed")
        with self.assertRaisesRegex(ValueError, "stale"):
            self.query("get_ed_triage")
