"""Clinical query bounds for a single admission."""

from datetime import datetime, timedelta

from fastmcp.exceptions import ToolError

from ..database.data import require_client
from ..database.local_data import LocalQueryClient
from .contracts import CaseScope
from .data import HOSP, encounter_start_sql


def admission_scope(
    client: LocalQueryClient | None, subject_id: int, hadm_id: int, cutoff_hours: float | None, resource: str,
) -> CaseScope:
    if cutoff_hours is None and resource not in {"history", "ed_triage", "ed_vitals"}:
        return CaseScope(
            subject_id=subject_id, hadm_id=hadm_id,
            admittime=datetime.max, evidence_start_time=datetime.min,
        )
    frame = require_client(client).query(f"""
SELECT a.admittime, {encounter_start_sql("a")} AS evidence_start_time
FROM `{HOSP}.admissions` a
WHERE a.subject_id = @subject_id AND a.hadm_id = @hadm_id AND a.admittime IS NOT NULL
""", job_config={"subject_id": subject_id, "hadm_id": hadm_id}).to_dataframe()
    if len(frame) != 1:
        raise ToolError("Clinical query requires a unique admission with an admission time")
    admittime = frame["admittime"].iloc[0].to_pydatetime()
    evidence_start_time = frame["evidence_start_time"].iloc[0].to_pydatetime()
    try:
        cutoff_time = None if cutoff_hours is None else admittime + timedelta(hours=cutoff_hours)
    except OverflowError:
        raise ToolError("Cutoff exceeds the supported timestamp range") from None
    return CaseScope(
        subject_id=subject_id, hadm_id=hadm_id,
        admittime=admittime, evidence_start_time=evidence_start_time,
        cutoff_hours=cutoff_hours, cutoff_time=cutoff_time,
    )
