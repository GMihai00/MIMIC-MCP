"""Benchmark policy for the existing MIMIC queries and MCP tools."""

from datetime import datetime, timedelta, timezone
from functools import wraps
from inspect import signature
import logging
from pathlib import Path
from threading import Lock
from time import perf_counter

import pandas

from .contracts import CaseScope, ToolTrace
from .data import (
    ASSESSMENT_ITEMIDS, CONTEXT_FIELDS, HISTORY_FIELDS, OBSERVATION_FIELDS, URINE_ITEMIDS, VITAL_LABELS,
)
from ..database.ed import ED_FIELDS
from ..database.radiology import RADIOLOGY_FIELDS


class LeakageError(ValueError):
    """A scope or returned-row assertion invalidated the benchmark case."""


class JsonlTrace:
    def __init__(self, path: Path):
        self.path = path
        with path.open("x", encoding="utf-8"):
            pass
        path.chmod(0o600)

    def __call__(self, trace: ToolTrace) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(trace.model_dump_json() + "\n")


class _MemoryTrace:
    def __init__(self):
        self.traces: list[ToolTrace] = []

    def __call__(self, trace: ToolTrace) -> None:
        self.traces.append(trace)


class CaseRegistry:
    """Per-run scope policies for one long-lived multi-case benchmark server.

    Each runner attempt sends its case ID and a unique run ID with every MCP request.
    A run is bound to one case. It gets its own policy, so a leakage failure invalidates only that
    attempt. Traces are kept in memory until the runner closes the run.
    """

    def __init__(self, scopes):
        self.scopes = {scope.case_id: scope for scope in scopes}
        if len(self.scopes) != len(scopes):
            raise ValueError("Duplicate case_id in benchmark cases")
        self._runs: dict[str, tuple["BenchmarkPolicy", _MemoryTrace]] = {}
        self._closed: set[str] = set()
        self._lock = Lock()

    def policy(self, case_id: str | None, run_id: str | None) -> "BenchmarkPolicy":
        if not case_id or not run_id:
            raise LeakageError("Benchmark case and run headers are required")
        if case_id not in self.scopes:
            raise LeakageError("Case is not in this server's benchmark cohort")
        with self._lock:
            if run_id in self._closed:
                raise LeakageError("Benchmark run is already closed")
            if run_id not in self._runs:
                sink = _MemoryTrace()
                self._runs[run_id] = (BenchmarkPolicy(self.scopes[case_id], sink), sink)
            policy = self._runs[run_id][0]
        if policy.scope.case_id != case_id:
            raise LeakageError("Benchmark run is bound to a different case")
        return policy

    def close(self, run_id: str) -> list[ToolTrace]:
        with self._lock:
            self._closed.add(run_id)
            entry = self._runs.pop(run_id, None)
        return list(entry[1].traces) if entry else []


FIELDS = {
    "get_preliminary_admission_diagnosis": set(),
    **{name: set(fields) for name, fields in OBSERVATION_FIELDS.items()},
    **{name: set(fields) for name, fields in CONTEXT_FIELDS.items()},
    "get_radiology_reports": set(RADIOLOGY_FIELDS),
    "get_admission_history": set(HISTORY_FIELDS),
    **{name: set(fields) for name, fields in ED_FIELDS.items()},
}


class BenchmarkPolicy:
    def __init__(self, scope: CaseScope, trace_sink=None):
        self.scope = scope
        self.trace_sink = trace_sink
        self.failed = False
        self._lock = Lock()

    def wrap(self, name, function, tool_name, resource, *, transform=None):
        """Enforce case bounds around a query while preserving its tool signature."""
        if name not in FIELDS:
            raise LeakageError(f"Database method {name} is not permitted in benchmark mode")

        @wraps(function)
        def scoped(*args, **kwargs):
            return self._call(name, function, tool_name, resource, args, kwargs, transform)

        return scoped

    def _call(self, name, function, tool_name, resource, args, kwargs, transform=None):
        with self._lock:
            started = perf_counter()
            status, error, count = "error", "Query did not complete", 0
            started_at = datetime.now(timezone.utc)
            try:
                if self.failed:
                    raise LeakageError("Benchmark case failed a previous leakage assertion")
                if resource not in self.scope.allowed_resources:
                    raise LeakageError("Resource is outside the benchmark scope")
                bound = signature(function).bind(*args, **kwargs)
                bound.apply_defaults()
                if (
                    bound.arguments["subject_id"], bound.arguments["hadm_id"]
                ) != (self.scope.subject_id, self.scope.hadm_id):
                    raise LeakageError("Admission is outside the benchmark scope")
                history = name == "get_admission_history"
                if history:
                    days = self.scope.history_lookback_days
                    if days is None:
                        raise LeakageError("Prior admission history is not enabled in this case scope")
                    lower = self.scope.admittime - timedelta(days=days)
                    upper = self.scope.admittime
                else:
                    lower, upper = self.scope.evidence_start_time, self.scope.cutoff_time
                start = self._bound_time(bound.arguments["start_time"], lower)
                end = self._bound_time(bound.arguments["end_time"], upper)
                if not lower <= start <= end <= upper:
                    raise LeakageError("Requested interval is outside the benchmark scope")
                outer_start, outer_end = start, end
                if bound.arguments.get("window_start_time") is not None:
                    start = self._bound_time(bound.arguments["window_start_time"], start)
                if bound.arguments.get("window_end_time") is not None:
                    end = self._bound_time(bound.arguments["window_end_time"], end)
                if not outer_start <= start <= end <= outer_end:
                    raise LeakageError("Requested interval is outside the benchmark scope")
                bound.arguments["start_time"] = start.isoformat(sep=" ")
                bound.arguments["end_time"] = end.isoformat(sep=" ")
                frame = function(*bound.args, **bound.kwargs)
                frame = self._validate_rows(
                    name, frame, start, end, available_end=outer_end if transform else end,
                )
                if transform is not None:
                    result = transform(frame, bound.arguments)
                    count = result["row_count"]
                    status = "ok" if count or result.get("row_fragment") else "no_data"
                    error = None
                    return result
                if history:
                    limit = bound.arguments["limit"]
                    frame = frame.copy()
                    frame.attrs["truncated"] = len(frame) > limit
                    frame = frame.iloc[:limit]
                count = len(frame)
                status = "ok" if count else "no_data"
                error = None
                return frame
            except ValueError as exc:
                self.failed = True
                error = str(exc)
                logging.error("Benchmark scope/leakage assertion failed: %s", error)
                raise
            finally:
                if self.trace_sink is not None:
                    try:
                        self.trace_sink(ToolTrace(
                            case_id=self.scope.case_id, tool_source=tool_name,
                            resource=resource, started_at=started_at,
                            elapsed_seconds=perf_counter() - started,
                            returned_rows=count, status=status, error=error,
                        ))
                    except OSError:
                        self.failed = True
                        logging.exception("Unable to persist benchmark trace")
                        raise

    @staticmethod
    def _bound_time(value, default):
        if value is None:
            return default
        timestamp = datetime.fromisoformat(value)
        if timestamp.tzinfo is not None:
            raise LeakageError("Benchmark timestamps must be timezone-naive")
        return timestamp

    def _validate_rows(self, name, frame, start, end, *, available_end=None):
        allowed = FIELDS[name]
        # These existing summary queries return full-stay fields; never expose them.
        if name in ("get_transfer_summary", "get_icu_stay_summary"):
            frame = frame.drop(columns=["outtime", "lenght_of_stay"], errors="ignore")
        if set(frame.columns) - allowed or (len(frame) and set(frame.columns) != allowed):
            raise LeakageError("Unexpected or missing columns in benchmark query results")
        if name == "get_preliminary_admission_diagnosis":
            if len(frame):
                raise LeakageError("Current-admission diagnosis rows must be withheld")
            return frame
        if name == "get_admission_history":
            return self._validate_history(frame, start, end)
        if name in ED_FIELDS:
            return self._validate_ed(name, frame, start, end)
        time_fields = next(
            (field,) for field in ("charttime", "intime", "admittime", "transfertime")
            if field in allowed
        )
        for row in frame.to_dict(orient="records"):
            if "subject_id" in allowed:
                lab = name in ("get_abnormal_lab_results", "get_lab_results")
                unlinked_lab = lab and pandas.isna(row["hadm_id"])
                if row["subject_id"] != self.scope.subject_id or (
                    not unlinked_lab and (
                        pandas.isna(row["hadm_id"]) or row["hadm_id"] != self.scope.hadm_id
                    )
                ):
                    raise LeakageError("Out-of-scope admission in returned row")
                if lab:
                    source_id = row["source_hadm_id"]
                    if (
                        pandas.isna(source_id) != pandas.isna(row["hadm_id"])
                        or (not pandas.isna(source_id) and source_id != self.scope.hadm_id)
                    ):
                        raise LeakageError("Inconsistent lab admission provenance")
            for field in time_fields:
                timestamp = row[field]
                if pandas.isna(timestamp) or not isinstance(timestamp, datetime) or timestamp.tzinfo is not None:
                    raise LeakageError(f"Invalid benchmark timestamp: {field}")
                if not start <= timestamp <= end:
                    raise LeakageError(f"Out-of-scope benchmark timestamp: {field}")
            if name in OBSERVATION_FIELDS or name == "get_radiology_reports":
                available = row["storetime"]
                if (
                    pandas.isna(available) or not isinstance(available, datetime)
                    or available.tzinfo is not None
                ):
                    raise LeakageError("Invalid benchmark timestamp: storetime")
                cutoff = available_end if available_end is not None else end
                if available > cutoff:
                    raise LeakageError("Result was not available by the requested cutoff")
                if name == "get_procedures_with_descriptions":
                    completed = row["endtime"]
                    if (
                        pandas.isna(completed) or not isinstance(completed, datetime)
                        or completed.tzinfo is not None
                        or not row["charttime"] <= completed <= cutoff
                    ):
                        raise LeakageError("Procedure completion is outside the benchmark scope")
        if len(frame) and name == "get_transfer_summary":
            frame = frame[frame["eventtype"].isin(("admit", "transfer", "ed"))]
        if len(frame) and name in ("get_vital_signs", "get_patient_events_in_icu_filtered"):
            frame = frame[frame["label"].isin(VITAL_LABELS)]
        if len(frame) and name in ("get_icu_assessments", "get_urine_output"):
            itemids = ASSESSMENT_ITEMIDS if name == "get_icu_assessments" else URINE_ITEMIDS
            if not frame["itemid"].isin(itemids).all():
                raise LeakageError("Non-allowlisted ICU observation in returned row")
        return frame

    def _validate_ed(self, name, frame, start, end):
        for row in frame.to_dict(orient="records"):
            if (
                pandas.isna(row["subject_id"]) or row["subject_id"] != self.scope.subject_id
                or pandas.isna(row["hadm_id"]) or row["hadm_id"] != self.scope.hadm_id
                or pandas.isna(row["ed_stay_id"]) or row["ed_stay_id"] <= 0
            ):
                raise LeakageError("Out-of-scope ED encounter in returned row")
            arrival = row["ed_intime"]
            timestamp = arrival if name == "get_ed_triage" else row["charttime"]
            if any(
                pandas.isna(value) or not isinstance(value, datetime) or value.tzinfo is not None
                for value in (arrival, timestamp)
            ):
                raise LeakageError("Invalid ED evidence timestamp")
            if not (
                self.scope.evidence_start_time <= arrival <= self.scope.admittime
                and arrival <= timestamp and start <= timestamp <= end
            ):
                raise LeakageError("ED evidence is outside the frozen encounter window")
        return frame

    def _validate_history(self, frame, start, end):
        for row in frame.to_dict(orient="records"):
            if (
                row["subject_id"] != self.scope.subject_id
                or pandas.isna(row["hadm_id"]) or row["hadm_id"] == self.scope.hadm_id
                or row["hadm_id"] <= 0
            ):
                raise LeakageError("Out-of-scope historical admission in returned row")
            for field in ("admittime", "dischtime"):
                value = row[field]
                if pandas.isna(value) or not isinstance(value, datetime) or value.tzinfo is not None:
                    raise LeakageError(f"Invalid historical timestamp: {field}")
            if not (
                row["admittime"] <= row["dischtime"]
                and start <= row["dischtime"] < end
                and row["dischtime"] < self.scope.evidence_start_time
            ):
                raise LeakageError("Historical admission is outside the lookback or overlaps the encounter")
            if row["record_type"] not in ("admission", "diagnosis", "prescription"):
                raise LeakageError("Unexpected historical record type")
            forbidden = {
                "admission": ("seq_num", "icd_code", "icd_version", "diagnosis_description", "drug", "drug_type"),
                "diagnosis": ("drug", "drug_type"),
                "prescription": ("seq_num", "icd_code", "icd_version", "diagnosis_description"),
            }[row["record_type"]]
            if any(not pandas.isna(row[field]) for field in forbidden):
                raise LeakageError("Inconsistent historical record fields")
        return frame
