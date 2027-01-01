import ast
from datetime import datetime, timedelta, timezone
import json
from inspect import signature
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from contextlib import chdir

from fastmcp import Client
from fastmcp.exceptions import ToolError
import numpy as np
import pandas

from mimic_mcp.benchmark.contracts import CaseScope, ToolTrace
from mimic_mcp.benchmark.tools import BenchmarkPolicy, FIELDS, JsonlTrace, LeakageError


SCOPE = CaseScope(
    subject_id=1, hadm_id=10,
    admittime=datetime(2150, 1, 1), cutoff_hours=6,
    cutoff_time=datetime(2150, 1, 1, 6),
)
from mimic_mcp import server as mcp


def frame(name="get_vital_signs", **updates):
    row = dict.fromkeys(FIELDS[name])
    row.update({
        key: value for key, value in {
            "subject_id": 1, "hadm_id": 10, "stay_id": 100,
            "charttime": SCOPE.cutoff_time, "intime": SCOPE.cutoff_time,
            "storetime": SCOPE.cutoff_time, "source_hadm_id": 10,
            "itemid": {"get_icu_assessments": 220739, "get_urine_output": 226559}.get(name, 220045),
            "labevent_id": 123,
            "admittime": SCOPE.admittime, "transfertime": SCOPE.cutoff_time,
            "label": "Heart Rate", "value": "80", "eventtype": "transfer",
        }.items() if key in row
    })
    row.update(updates)
    return pandas.DataFrame([row])


def query_stub(result):
    calls = []

    def query(subject_id, hadm_id, start_time=None, end_time=None, limit=500):
        calls.append((subject_id, hadm_id, start_time, end_time, limit))
        return result

    return query, calls


def wrap(policy, name, function):
    tool_name = next(tool for tool, (method, _) in mcp.BENCHMARK_TOOLS.items() if method == name)
    resource = mcp.BENCHMARK_TOOLS[tool_name][1]
    return policy.wrap(name, function, tool_name, resource)


class WrapperTests(unittest.TestCase):
    def test_history_has_separate_immutable_bounds_and_checks_returned_admissions(self):
        scope = SCOPE.model_copy(update={
            "history_lookback_days": 60,
            "evidence_start_time": SCOPE.admittime - timedelta(hours=2),
        })
        oldest = scope.admittime - timedelta(days=60)
        row = frame(
            "get_admission_history", hadm_id=20, admittime=oldest - timedelta(days=1),
            dischtime=oldest, record_type="admission",
        )
        query, calls = query_stub(row)
        result = wrap(BenchmarkPolicy(scope), "get_admission_history", query)(1, 10)
        self.assertEqual(len(result), 1)
        self.assertEqual(calls[0][2:4], (oldest.isoformat(sep=" "), scope.admittime.isoformat(sep=" ")))
        for changes in (
            {"hadm_id": 10}, {"hadm_id": None}, {"subject_id": 2},
            {"dischtime": oldest - timedelta(seconds=1)},
            {"dischtime": scope.evidence_start_time},
            {"admittime": None}, {"dischtime": None},
            {"admittime": scope.admittime},
            {"dischtime": oldest.replace(tzinfo=timezone.utc)},
            {"record_type": "unknown"}, {"icd_code": "hidden"},
        ):
            bad = row.copy()
            for field, value in changes.items():
                bad[field] = value
            query, _ = query_stub(bad)
            policy = BenchmarkPolicy(scope)
            with self.subTest(changes=changes), self.assertRaises(LeakageError):
                wrap(policy, "get_admission_history", query)(1, 10)
            self.assertTrue(policy.failed)
        for args in (
            {"start_time": (oldest - timedelta(seconds=1)).isoformat()},
            {"end_time": scope.cutoff_time.isoformat()},
            {"subject_id": 2},
        ):
            query, calls = query_stub(row)
            with self.subTest(args=args), self.assertRaises(LeakageError):
                wrap(BenchmarkPolicy(scope), "get_admission_history", query)(
                    **{"subject_id": 1, "hadm_id": 10, **args},
                )
            self.assertEqual(calls, [])
        query, calls = query_stub(row)
        wrap(BenchmarkPolicy(SCOPE), "get_admission_history", query)(1, 10)
        self.assertEqual(
            calls[0][2:4], (datetime.min.isoformat(sep=" "), SCOPE.admittime.isoformat(sep=" ")),
        )

    def test_omitted_dates_are_filled_using_existing_parameters(self):
        query, calls = query_stub(frame())
        policy = BenchmarkPolicy(SCOPE)
        wrapped = wrap(policy, "get_vital_signs", query)
        result = wrapped(1, 10)
        self.assertEqual(signature(wrapped), signature(query))
        self.assertEqual(calls, [(1, 10, "2150-01-01 00:00:00", "2150-01-01 06:00:00", 500)])
        self.assertEqual(len(result), 1)

    def test_narrower_interval_and_existing_limit_are_preserved(self):
        query, calls = query_stub(frame(
            charttime=SCOPE.admittime + timedelta(hours=2),
            storetime=SCOPE.admittime + timedelta(hours=2),
        ))
        wrapped = wrap(BenchmarkPolicy(SCOPE), "get_vital_signs", query)
        wrapped(subject_id=1, hadm_id=10, start_time="2150-01-01 01:00:00",
                end_time="2150-01-01 03:00:00", limit=20)
        self.assertEqual(calls[0], (1, 10, "2150-01-01 01:00:00", "2150-01-01 03:00:00", 20))

    def test_wrong_admission_or_time_bounds_fail_before_database_call(self):
        for args in (
            {"subject_id": 2, "hadm_id": 10},
            {"subject_id": 1, "hadm_id": 11},
            {"subject_id": 1, "hadm_id": 10, "end_time": "2150-01-01 07:00:00"},
            {"subject_id": 1, "hadm_id": 10, "start_time": "2149-12-31 23:00:00"},
            {"subject_id": 1, "hadm_id": 10, "start_time": "2150-01-01 05:00:00", "end_time": "2150-01-01 04:00:00"},
            {"subject_id": 1, "hadm_id": 10, "end_time": "2150-01-01T06:00:00+00:00"},
        ):
            query, calls = query_stub(frame())
            policy = BenchmarkPolicy(SCOPE)
            with self.subTest(args=args), self.assertRaises(ValueError):
                wrap(policy, "get_vital_signs", query)(**args)
            self.assertEqual(calls, [])
            self.assertTrue(policy.failed)


    def test_returned_rows_are_checked_not_just_query_arguments(self):
        for updates in (
            {"charttime": SCOPE.cutoff_time + timedelta(seconds=1)},
            {"charttime": SCOPE.admittime - timedelta(seconds=1)},
            {"charttime": None}, {"charttime": pandas.NaT},
            {"charttime": "2150-01-01"}, {"subject_id": 2}, {"hadm_id": 11},
            {"medication": "hidden"}, {"icd_code": "hidden"},
        ):
            query, _ = query_stub(frame(**updates))
            policy = BenchmarkPolicy(SCOPE)
            with self.subTest(updates=updates), self.assertRaises(LeakageError):
                wrap(policy, "get_vital_signs", query)(1, 10)
            self.assertTrue(policy.failed)

    def test_late_missing_or_timezone_aware_availability_fails_closed_for_all_observations(self):
        for name in ("get_vital_signs", "get_patient_events_in_icu_filtered",
                     "get_abnormal_lab_results", "get_lab_results", "get_microbiology_results",
                     "get_radiology_reports"):
            for available in (None, pandas.NaT, SCOPE.cutoff_time + timedelta(seconds=1),
                              SCOPE.cutoff_time.replace(tzinfo=timezone.utc)):
                query, _ = query_stub(frame(name, storetime=available))
                policy = BenchmarkPolicy(SCOPE)
                with self.subTest(method=name, storetime=available), self.assertRaises(LeakageError):
                    wrap(policy, name, query)(1, 10)
                self.assertTrue(policy.failed)

    def test_ed_window_accepts_unlinked_labs_and_preserves_null_provenance(self):
        start = SCOPE.admittime - timedelta(hours=2)
        scope = SCOPE.model_copy(update={"evidence_start_time": start})
        query, calls = query_stub(frame(
            "get_abnormal_lab_results", hadm_id=None, source_hadm_id=None,
            charttime=start, storetime=SCOPE.admittime - timedelta(hours=1),
        ))
        result = wrap(BenchmarkPolicy(scope), "get_abnormal_lab_results", query)(1, 10)
        self.assertEqual(calls[0][2], start.isoformat(sep=" "))
        self.assertIsNone(result.iloc[0]["source_hadm_id"])
        for updates in (
            {"hadm_id": 11, "source_hadm_id": 11},
            {"hadm_id": None, "source_hadm_id": 10},
            {"hadm_id": 10, "source_hadm_id": None},
            {"subject_id": 2},
        ):
            query, _ = query_stub(frame("get_abnormal_lab_results", **updates))
            with self.subTest(updates=updates), self.assertRaises(LeakageError):
                wrap(BenchmarkPolicy(scope), "get_abnormal_lab_results", query)(1, 10)

    def test_cutoff_boundary_is_inclusive_and_failures_latch(self):
        query, calls = query_stub(frame())
        policy = BenchmarkPolicy(SCOPE)
        wrapped = wrap(policy, "get_vital_signs", query)
        self.assertEqual(len(wrapped(1, 10)), 1)
        with self.assertRaises(LeakageError):
            wrapped(2, 10)
        with self.assertRaisesRegex(LeakageError, "previous"):
            wrapped(1, 10)
        self.assertEqual(len(calls), 1)

    def test_summary_future_fields_are_removed_without_changing_original_frame(self):
        for name in ("get_transfer_summary", "get_icu_stay_summary"):
            source = frame(name, outtime=SCOPE.cutoff_time + timedelta(days=3), lenght_of_stay=10.0)
            query, _ = query_stub(source)
            result = wrap(BenchmarkPolicy(SCOPE), name, query)(1, 10)
            self.assertNotIn("outtime", result)
            self.assertNotIn("lenght_of_stay", result)
            self.assertIn("outtime", source)

    def test_treatment_events_and_discharge_transfers_are_not_exposed(self):
        for name, updates in (
            ("get_vital_signs", {"label": "O2 Flow"}),
            ("get_patient_events_in_icu_filtered", {"label": "Ventilator Mode"}),
            ("get_transfer_summary", {"eventtype": "discharge"}),
        ):
            query, _ = query_stub(frame(name, **updates))
            self.assertEqual(len(wrap(BenchmarkPolicy(SCOPE), name, query)(1, 10)), 0)

    def test_prohibited_methods_and_disallowed_resources_are_blocked(self):
        policy = BenchmarkPolicy(SCOPE)
        with self.assertRaises(LeakageError):
            policy.wrap("get_end_to_end_hospital_stay_data", Mock(), "stay", "admission")
        restricted = BenchmarkPolicy(SCOPE.model_copy(update={"allowed_resources": ("vitals",)}))
        query, calls = query_stub(frame("get_abnormal_lab_results"))
        with self.assertRaises(LeakageError):
            wrap(restricted, "get_abnormal_lab_results", query)(1, 10)
        self.assertEqual(calls, [])

    def test_traces_cover_success_failure_and_no_data(self):
        traces = []
        query, _ = query_stub(frame())
        policy = BenchmarkPolicy(SCOPE, traces.append)
        wrap(policy, "get_vital_signs", query)(1, 10)
        self.assertEqual(traces[-1].tool_source, "get_patient_vitals")
        self.assertEqual(traces[-1].status, "ok")
        self.assertEqual(traces[-1].returned_rows, 1)
        empty, _ = query_stub(pandas.DataFrame())
        wrap(policy, "get_vital_signs", empty)(1, 10)
        self.assertEqual(traces[-1].status, "no_data")
        with self.assertRaises(LeakageError):
            wrap(policy, "get_vital_signs", query)(2, 10)
        self.assertEqual(traces[-1].status, "error")
        self.assertEqual(traces[-1].returned_rows, 0)

    def test_trace_persistence_and_write_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            query, _ = query_stub(frame())
            wrap(BenchmarkPolicy(SCOPE, JsonlTrace(path)), "get_vital_signs", query)(1, 10)
            trace = ToolTrace.model_validate_json(path.read_text())
            self.assertEqual(trace.returned_rows, 1)
            self.assertEqual((trace.subject_id, trace.hadm_id, trace.cutoff_hours), (1, 10, 6))
            with self.assertRaises(FileExistsError):
                JsonlTrace(path)
        policy = BenchmarkPolicy(SCOPE, Mock(side_effect=OSError("disk full")))
        with self.assertRaises(OSError):
            wrap(policy, "get_vital_signs", query)(1, 10)
        self.assertTrue(policy.failed)

