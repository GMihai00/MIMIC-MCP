import csv
from datetime import datetime
import gzip
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastmcp import Client
from fastmcp.exceptions import ToolError

from mimic_mcp.benchmark.contracts import CaseScope
from mimic_mcp.benchmark.tools import BenchmarkPolicy, CaseRegistry
from mimic_mcp.database.radiology import RadiologyClient, prepare_radiology


from mimic_mcp import server
SCOPE = CaseScope(
    case_id="test:1:10:6", cohort_version="test", subject_id=1, hadm_id=10,
    admittime=datetime(2150, 1, 1), cutoff_hours=6, cutoff_time=datetime(2150, 1, 1, 6),
)


def write_notes(note):
    columns = ("note_id", "subject_id", "hadm_id", "note_type", "note_seq", "charttime", "storetime", "text")
    rows = [
        ("1-RR-1", 1, 10, "RR", 1, "2150-01-01 00:00:00", "2150-01-01 01:00:00", 'Synthetic finding,\nwith "quoted" text.'),
        ("1-RR-2", 1, 10, "RR", 2, "2150-01-01 06:00:00", "2150-01-01 06:00:00", "Boundary report"),
        ("1-AR-1", 1, 10, "AR", 1, "2150-01-01 02:00:00", "2150-01-01 07:00:00", "Late addendum"),
        ("1-RR-3", 1, 10, "RR", 3, "2150-01-01 07:00:00", "2150-01-01 07:00:00", "Future report"),
        ("1-RR-4", 1, 10, "RR", 4, "2149-12-31 23:59:59", "2150-01-01 01:00:00", "Previous encounter"),
        ("1-RR-5", 1, 10, "RR", 5, "2150-01-01 03:00:00", None, "Unsigned report"),
        ("1-RR-6", 1, 11, "RR", 6, "2150-01-01 03:00:00", "2150-01-01 04:00:00", "Other admission"),
        ("2-RR-1", 2, 10, "RR", 1, "2150-01-01 03:00:00", "2150-01-01 04:00:00", "Other patient"),
        ("1-RR-7", 1, None, "RR", 7, "2150-01-01 03:00:00", "2150-01-01 04:00:00", "Unlinked report"),
        ("1-DS-1", 1, 10, "DS", 1, "2150-01-01 03:00:00", "2150-01-01 04:00:00", "Forbidden note type"),
        ("1-RR-8", 1, 10, "RR", 8, None, "2150-01-01 04:00:00", "Undated report"),
        ("1-AR-2", 1, 10, "AR", 2, "2150-01-01 04:00:00", "2150-01-01 05:00:00", "Available addendum"),
    ]
    with gzip.open(note / "radiology.csv.gz", "wt", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


class RadiologyTests(unittest.IsolatedAsyncioTestCase):
    async def test_missing_note_path_warns_and_omits_radiology_tool(self):
        with self.assertRaisesRegex(ValueError, "--local-note-path"):
            RadiologyClient(None)
        with self.assertLogs("mimic_mcp.availability", level="WARNING") as logs:
            instance = server.create_server(BenchmarkPolicy(SCOPE))
        async with Client(instance) as session:
            self.assertNotIn("get_patient_radiology_reports", {tool.name for tool in await session.list_tools()})
        self.assertTrue(any("MIMIC-IV-Note" in line for line in logs.output))

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.note = Path(self.temporary.name) / "note"
        self.note.mkdir()
        write_notes(self.note)
        self.database = prepare_radiology(self.note)

    async def test_query_and_mcp_preserve_text_and_filter_admission_and_availability_before_limit(self):
        client = RadiologyClient(self.note)
        frame = client.get_reports(1, 10, "2150-01-01 00:00:00", "2150-01-01 06:00:00")
        self.assertEqual(list(frame["note_id"]), ["1-RR-1", "1-AR-2", "1-RR-2"])
        self.assertEqual(frame.iloc[0]["text"], 'Synthetic finding,\nwith "quoted" text.')
        narrower = client.get_reports(1, 10, "2150-01-01 02:00:00", "2150-01-01 05:00:00", limit=1)
        self.assertEqual(list(narrower["note_id"]), ["1-AR-2"])
        async with Client(server.create_server(BenchmarkPolicy(SCOPE), local_note_path=self.note)) as session:
            response = await session.call_tool("get_patient_radiology_reports", {"subject_id": 1, "hadm_id": 10})
        self.assertEqual([row["note_id"] for row in response.data["rows"]], list(frame["note_id"]))
        self.assertNotIn("subject_id", response.data["rows"][0])
        self.assertIn("charttime", response.data["rows"][0])
        self.assertIn("storetime", response.data["rows"][0])
        self.assertIn("text", response.data["rows"][0])

    async def test_registry_isolation_and_bad_limits_do_not_poison_valid_retrieval(self):
        registry = CaseRegistry([SCOPE])
        headers = {"x-benchmark-case-id": SCOPE.case_id, "x-benchmark-run-id": "attempt"}
        with patch("fastmcp.server.dependencies.get_http_headers", return_value=headers):
            async with Client(server.create_server(case_registry=registry, local_note_path=self.note)) as session:
                with self.assertRaises(ToolError):
                    await session.call_tool("get_patient_radiology_reports", {"subject_id": 1, "hadm_id": 10, "limit": 101})
                response = await session.call_tool("get_patient_radiology_reports", {"subject_id": 1, "hadm_id": 10})
                self.assertEqual(response.data["row_count"], 3)
                with self.assertRaisesRegex(ToolError, "outside the benchmark scope"):
                    await session.call_tool("get_patient_radiology_reports", {"subject_id": 1, "hadm_id": 11})
        traces = registry.close("attempt")
        self.assertEqual([trace.status for trace in traces], ["ok", "error"])
        self.assertEqual(traces[0].resource, "radiology")

    async def test_missing_resources_and_future_bounds_are_rejected_before_query(self):
        for scope, arguments in (
            (SCOPE.model_copy(update={"allowed_resources": ("labs",)}), {"subject_id": 1, "hadm_id": 10}),
            (SCOPE, {"subject_id": 1, "hadm_id": 10, "end_time": "2150-01-01 07:00:00"}),
        ):
            with patch.object(RadiologyClient, "get_reports", autospec=True) as query:
                async with Client(server.create_server(BenchmarkPolicy(scope), local_note_path=self.note)) as session:
                    with self.assertRaises(ToolError):
                        await session.call_tool("get_patient_radiology_reports", arguments)
            query.assert_not_called()

    def test_preparation_is_reusable_and_runtime_never_decompresses_or_imports(self):
        before = self.database.stat().st_mtime_ns
        self.assertEqual(prepare_radiology(self.note), self.database)
        self.assertEqual(self.database.stat().st_mtime_ns, before)
        with patch("mimic_mcp.database.radiology._decompress") as decompress, patch("mimic_mcp.database.radiology._prepare_database") as prepare:
            client = RadiologyClient(self.note)
            with self.assertRaisesRegex(ValueError, "explicit"):
                client.get_reports(1, 10)
            result = client.get_reports(1, 10, "2150-01-01 00:00:00", "2150-01-01 06:00:00")
            self.assertEqual(len(result), 3)
            decompress.assert_not_called()
            prepare.assert_not_called()
        with (self.note / "radiology.csv").open("a") as handle:
            handle.write("\n")
        with self.assertRaisesRegex(ValueError, "stale"):
            client.get_reports(1, 10, "2150-01-01 00:00:00", "2150-01-01 06:00:00")

