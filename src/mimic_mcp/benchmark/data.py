"""Parameterized cohort extraction; MCP retrieval uses database.gcloud_data."""

from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from ..database.local_data import LocalQueryClient

from .contracts import CaseScope

HOSP = "physionet-data.mimiciv_3_1_hosp"
ICU = "physionet-data.mimiciv_3_1_icu"
# Numeric bedside observations, not treatment/device settings or diagnoses.
VITAL_ITEMIDS = (
    220045, 220179, 220180, 220181, 220052, 220050, 220051,
    220210, 220277, 223761, 223762,
)
VITAL_SQL = ", ".join(str(item) for item in VITAL_ITEMIDS)
VITAL_LABELS = {
    "Heart Rate", "Blood Pressure systolic", "Blood Pressure diastolic",
    "Temperature F", "Respiratory Rate", "Arterial Blood Pressure systolic",
    "Arterial Blood Pressure diastolic", "Arterial Blood Pressure mean",
    "Non Invasive Blood Pressure systolic", "Non Invasive Blood Pressure diastolic",
    "Non Invasive Blood Pressure mean", "Temperature Celsius", "Temperature Fahrenheit",
    "O2 saturation pulseoxymetry",
}
# Bedside assessments/settings only; exclude retrospective severity scores and orders.
ASSESSMENT_ITEMIDS = (
    220048, 220739, 223900, 223901, 223898, 228394, 228395, 228396, 229381,
    223907, 224733, 227121, 227288, 230103, 230105,
    220339, 223834, 223835, 223848, 223849, 224684, 224685, 224686,
    224687, 224688, 224689, 224690, 224700, 226732, 227287, 227582, 229314,
)
# Pure urine outputs, not irrigation mixtures, drains or estimated void counts.
URINE_ITEMIDS = (
    226557, 226558, 226559, 226560, 226561, 226563, 226564, 226565,
    226567, 226584, 226627, 226631,
)

OBSERVATION_FIELDS = {
    "get_vital_signs": (
        "subject_id", "hadm_id", "itemid", "charttime", "storetime", "label", "value", "valueuom",
    ),
    "get_patient_events_in_icu_filtered": (
        "subject_id", "hadm_id", "stay_id", "itemid", "charttime", "storetime", "label", "value", "valueuom",
    ),
    "get_abnormal_lab_results": (
        "subject_id", "hadm_id", "source_hadm_id", "labevent_id", "itemid", "label", "fluid", "category",
        "charttime", "storetime", "value", "valuenum", "valueuom", "flag",
    ),
}
OBSERVATION_FIELDS["get_lab_results"] = OBSERVATION_FIELDS["get_abnormal_lab_results"]
OBSERVATION_FIELDS["get_microbiology_results"] = (
    "subject_id", "hadm_id", "microevent_id", "micro_specimen_id",
    "charttime", "storetime", "spec_type_desc", "test_name", "org_name",
    "ab_name", "interpretation", "comments",
)
for method in ("get_icu_assessments", "get_urine_output"):
    OBSERVATION_FIELDS[method] = (
        "subject_id", "hadm_id", "stay_id", "itemid", "charttime", "storetime",
        "label", "value", "valueuom",
    )
OBSERVATION_FIELDS.update({
    "get_procedures_with_descriptions": (
        "subject_id", "hadm_id", "stay_id", "itemid", "label", "charttime", "endtime", "storetime",
    ),
    "get_prescribed_medication": (
        "subject_id", "hadm_id", "drug", "drug_type", "route", "charttime", "storetime",
    ),
    "get_medication_administration_data": (
        "subject_id", "hadm_id", "emar_id", "medication", "charttime", "storetime",
    ),
})
CONTEXT_FIELDS = {
    "get_transfer_summary": ("subject_id", "hadm_id", "eventtype", "careunit", "intime"),
    "get_icu_stay_summary": ("subject_id", "hadm_id", "stay_id", "intime"),
    "get_admission_context": (
        "subject_id", "hadm_id", "admittime", "gender", "age_at_admission",
        "age_over_89", "admission_type", "admission_location",
    ),
    "get_service_history": (
        "subject_id", "hadm_id", "transfertime", "prev_service", "curr_service",
    ),
}
HISTORY_FIELDS = (
    "subject_id", "hadm_id", "admittime", "dischtime", "record_type",
    "seq_num", "icd_code", "icd_version", "diagnosis_description", "drug", "drug_type",
)


def query_admission_history(
    client: Any, scope: CaseScope, start_time: str, end_time: str, limit: int, offset: int = 0,
) -> Any:
    """Return compact source records, never current-admission diagnoses or prescriptions."""
    sql = f"""
WITH eligible AS (
  SELECT subject_id, hadm_id, admittime, dischtime
  FROM `{HOSP}.admissions`
  WHERE subject_id = @subject_id AND hadm_id != @hadm_id
    AND admittime IS NOT NULL AND admittime <= dischtime
    AND dischtime >= @start_time AND dischtime < @end_time
    AND dischtime < @encounter_start
), records AS (
  SELECT subject_id, hadm_id, admittime, dischtime, 'admission' AS record_type,
         NULL AS seq_num, NULL AS icd_code, NULL AS icd_version,
         NULL AS diagnosis_description, NULL AS drug, NULL AS drug_type
  FROM eligible
  UNION ALL
  SELECT a.subject_id, a.hadm_id, a.admittime, a.dischtime, 'diagnosis',
         d.seq_num, d.icd_code, d.icd_version, dictionary.long_title, NULL, NULL
  FROM eligible a
  JOIN `{HOSP}.diagnoses_icd` d
    ON a.subject_id = d.subject_id AND a.hadm_id = d.hadm_id
  LEFT JOIN `{HOSP}.d_icd_diagnoses` dictionary
    ON d.icd_code = dictionary.icd_code AND d.icd_version = dictionary.icd_version
  UNION ALL
  SELECT DISTINCT a.subject_id, a.hadm_id, a.admittime, a.dischtime, 'prescription',
         NULL, NULL, NULL, NULL, p.drug, p.drug_type
  FROM eligible a
  JOIN `{HOSP}.prescriptions` p
    ON a.subject_id = p.subject_id AND a.hadm_id = p.hadm_id
  WHERE p.starttime BETWEEN a.admittime AND a.dischtime
    AND p.drug IS NOT NULL AND TRIM(p.drug) != ''
)
SELECT * FROM records
ORDER BY dischtime DESC, hadm_id, record_type, seq_num, icd_version, icd_code, drug, drug_type
LIMIT @limit OFFSET @offset
"""
    parameters = {
        "subject_id": scope.subject_id, "hadm_id": scope.hadm_id,
        "start_time": datetime.fromisoformat(start_time),
        "end_time": datetime.fromisoformat(end_time),
        "encounter_start": scope.evidence_start_time, "limit": limit, "offset": offset,
    }
    return client.query(sql, job_config=parameters).to_dataframe()


def encounter_start_sql(alias: str) -> str:
    return f"IF({alias}.edregtime < {alias}.admittime, {alias}.edregtime, {alias}.admittime)"


# Null-ID labs may be associated by time only if no other admission/ED encounter overlaps.
LAB_OTHER_ADMISSION_JOIN_SQL = f"""
LEFT JOIN `{HOSP}.admissions` other
  ON e.hadm_id IS NULL AND other.subject_id = e.subject_id AND other.hadm_id != a.hadm_id
  AND (
    other.admittime IS NULL OR (
      e.charttime >= {encounter_start_sql("other")}
      AND (other.dischtime IS NULL OR e.charttime <= other.dischtime)
    )
  )
"""
LAB_ADMISSION_SQL = """
(
  e.hadm_id = a.hadm_id OR (
    e.hadm_id IS NULL AND other.hadm_id IS NULL
    AND (a.dischtime IS NULL OR e.charttime <= a.dischtime)
  )
)
"""


def query_observations(
    client: Any, method: str, scope: CaseScope, arguments: Mapping[str, Any],
) -> Any:
    """Use the same encounter association and availability policy as cohort extraction."""
    if method not in OBSERVATION_FIELDS and method not in CONTEXT_FIELDS:
        raise ValueError(f"Not a benchmark observation method: {method}")
    parameters = {
        "subject_id": scope.subject_id, "hadm_id": scope.hadm_id,
        "start_time": datetime.fromisoformat(arguments["start_time"]),
        "end_time": datetime.fromisoformat(arguments["end_time"]),
        "limit": arguments["limit"],
        "offset": arguments.get("offset", 0),
    }
    item_filter = ""
    if arguments.get("itemid") is not None:
        parameters["itemid"] = arguments["itemid"]
        item_filter = "AND e.itemid = @itemid"
    availability_parameter = "end_time"
    if arguments.get("available_time") is not None:
        availability_parameter = "available_time"
        parameters["available_time"] = datetime.fromisoformat(arguments["available_time"])
    if method in ("get_abnormal_lab_results", "get_lab_results"):
        abnormal_filter = "AND e.flag IS NOT NULL" if method == "get_abnormal_lab_results" else ""
        encounter_start = f"e.charttime >= {encounter_start_sql('a')}"
        if scope.cutoff_time is None:
            encounter_start = f"(e.hadm_id IS NOT NULL OR {encounter_start})"
        sql = f"""
SELECT e.subject_id, e.hadm_id, e.hadm_id AS source_hadm_id, e.labevent_id, e.itemid,
       d.label, d.fluid, d.category, e.charttime, e.storetime,
       e.value, e.valuenum, e.valueuom, e.flag
FROM `{HOSP}.labevents` e
JOIN `{HOSP}.admissions` a ON e.subject_id = a.subject_id
{LAB_OTHER_ADMISSION_JOIN_SQL}
LEFT JOIN `{HOSP}.d_labitems` d ON e.itemid = d.itemid
WHERE a.subject_id = @subject_id AND a.hadm_id = @hadm_id
  AND {LAB_ADMISSION_SQL}
  AND {encounter_start}
  AND e.charttime BETWEEN @start_time AND @end_time
  AND e.storetime <= @{availability_parameter}
  {abnormal_filter}
  {item_filter}
ORDER BY e.charttime DESC, e.labevent_id DESC
LIMIT @limit OFFSET @offset
"""
    elif method == "get_microbiology_results":
        sql = f"""
SELECT subject_id, hadm_id, microevent_id, micro_specimen_id,
       charttime, storetime, spec_type_desc, test_name, org_name, ab_name, interpretation, comments
FROM `{HOSP}.microbiologyevents`
WHERE subject_id = @subject_id AND hadm_id = @hadm_id
  AND charttime BETWEEN @start_time AND @end_time AND storetime <= @{availability_parameter}
ORDER BY storetime DESC, microevent_id DESC
LIMIT @limit OFFSET @offset
"""
    elif method == "get_procedures_with_descriptions":
        sql = f"""
SELECT e.subject_id, e.hadm_id, e.stay_id, e.itemid, d.label,
       e.starttime AS charttime, e.endtime, e.storetime
FROM `{ICU}.procedureevents` e
LEFT JOIN `{ICU}.d_items` d ON e.itemid = d.itemid
WHERE e.subject_id = @subject_id AND e.hadm_id = @hadm_id
  AND e.starttime BETWEEN @start_time AND @end_time
  AND e.endtime BETWEEN e.starttime AND @{availability_parameter}
  AND e.storetime <= @{availability_parameter}
ORDER BY e.starttime, e.storetime, e.stay_id, e.itemid, e.endtime
LIMIT @limit OFFSET @offset
"""
    elif method == "get_prescribed_medication":
        sql = f"""
SELECT p.subject_id, p.hadm_id, p.drug, p.drug_type, p.route,
       p.starttime AS charttime, CAST(o.ordertime AS DATETIME) AS storetime
FROM `{HOSP}.prescriptions` p
JOIN `{HOSP}.poe` o ON p.poe_id = o.poe_id
  AND p.subject_id = o.subject_id AND p.hadm_id = o.hadm_id
WHERE p.subject_id = @subject_id AND p.hadm_id = @hadm_id
  AND p.starttime BETWEEN @start_time AND @end_time
  AND CAST(o.ordertime AS DATETIME) <= @{availability_parameter}
ORDER BY p.starttime, storetime, p.poe_id, p.drug, p.drug_type, p.route
LIMIT @limit OFFSET @offset
"""
    elif method == "get_medication_administration_data":
        sql = f"""
SELECT subject_id, hadm_id, emar_id, medication, charttime, storetime
FROM `{HOSP}.emar`
WHERE subject_id = @subject_id AND hadm_id = @hadm_id
  AND charttime BETWEEN @start_time AND @end_time
  AND storetime <= @{availability_parameter} AND event_txt = 'Administered'
ORDER BY charttime, storetime, emar_id
LIMIT @limit OFFSET @offset
"""
    elif method in ("get_transfer_summary", "get_icu_stay_summary"):
        if method == "get_transfer_summary":
            table = f"{HOSP}.transfers"
            columns = "eventtype, careunit"
            event_filter = "AND eventtype IN ('admit', 'transfer', 'ed')"
        else:
            table = f"{ICU}.icustays"
            columns = "stay_id"
            event_filter = ""
        sql = f"""
SELECT subject_id, hadm_id, {columns}, intime
FROM `{table}`
WHERE subject_id = @subject_id AND hadm_id = @hadm_id
  AND intime BETWEEN @start_time AND @end_time {event_filter}
ORDER BY intime, {columns}
LIMIT @limit OFFSET @offset
"""
    elif method == "get_admission_context":
        parameters.pop("limit")
        parameters.pop("offset")
        age = (
            "CAST(p.anchor_age AS INT64) + EXTRACT(YEAR FROM a.admittime) "
            "- CAST(p.anchor_year AS INT64)"
        )
        sql = f"""
SELECT a.subject_id, a.hadm_id, a.admittime, p.gender,
       CASE WHEN CAST(p.anchor_age AS INT64) < 90 AND {age} BETWEEN 0 AND 89
            THEN {age} ELSE NULL END AS age_at_admission,
       (CAST(p.anchor_age AS INT64) >= 90 OR {age} >= 90) AS age_over_89,
       a.admission_type, a.admission_location
FROM `{HOSP}.admissions` a
LEFT JOIN `{HOSP}.patients` p ON a.subject_id = p.subject_id
WHERE a.subject_id = @subject_id AND a.hadm_id = @hadm_id
  AND a.admittime BETWEEN @start_time AND @end_time
"""
    elif method == "get_service_history":
        sql = f"""
SELECT subject_id, hadm_id, CAST(transfertime AS DATETIME) AS transfertime, prev_service, curr_service
FROM `{HOSP}.services`
WHERE subject_id = @subject_id AND hadm_id = @hadm_id
  AND CAST(transfertime AS DATETIME) BETWEEN @start_time AND @end_time
ORDER BY transfertime, curr_service
LIMIT @limit OFFSET @offset
"""
    else:
        stay_column, stay_filter = "", ""
        order = "DESC"
        itemids = VITAL_ITEMIDS
        table = "chartevents"
        value_filter = "AND e.valuenum IS NOT NULL"
        label_filter = "AND d.label IN (" + ", ".join(f"'{label}'" for label in sorted(VITAL_LABELS)) + ")"
        if method in ("get_icu_assessments", "get_urine_output"):
            stay_column = "e.stay_id,"
            itemids = ASSESSMENT_ITEMIDS if method == "get_icu_assessments" else URINE_ITEMIDS
            value_filter = "AND e.value IS NOT NULL"
            label_filter = ""
            if method == "get_urine_output":
                table = "outputevents"
        if method == "get_patient_events_in_icu_filtered":
            parameters["stay_id"] = arguments["stay_id"]
            stay_column, stay_filter = "e.stay_id,", "AND e.stay_id = @stay_id"
            order = "ASC"
        sql = f"""
SELECT e.subject_id, e.hadm_id, {stay_column} e.itemid,
       e.charttime, e.storetime, d.label, e.value, e.valueuom
FROM `{ICU}.{table}` e
LEFT JOIN `{ICU}.d_items` d ON e.itemid = d.itemid
WHERE e.subject_id = @subject_id AND e.hadm_id = @hadm_id
  {stay_filter}
  AND e.itemid IN ({", ".join(str(item) for item in itemids)}) {value_filter}
  {label_filter}
  {item_filter}
  AND e.charttime BETWEEN @start_time AND @end_time
  AND e.storetime <= @{availability_parameter}
ORDER BY e.charttime {order}, e.storetime, e.itemid, e.stay_id, e.value, e.valueuom
LIMIT @limit OFFSET @offset
"""
    return client.query(sql, job_config=parameters).to_dataframe()


class LocalSource:
    def __init__(self, client: Any = None, *, path: str | Path | None = None):
        if client is not None:
            self.client = client
        else:
            if path is None:
                raise ValueError("Local MIMIC data requires an explicit --local-data-path")
            self.client = LocalQueryClient(path)

    def query(self, sql: str, parameters: Mapping[str, Any]) -> list[dict[str, Any]]:
        frame = self.client.query(sql, job_config=parameters).to_dataframe()
        return frame.astype(object).where(frame.notna(), None).to_dict(orient="records")

COHORT_SQL = f"""
WITH candidates AS (
  SELECT subject_id, hadm_id, admittime, dischtime,
         {encounter_start_sql("a")} AS evidence_start_time
  FROM `{HOSP}.admissions` a
  WHERE admittime BETWEEN @start_time AND @end_time OR admittime IS NULL
),
primary_labels AS (
  SELECT subject_id, hadm_id, COUNT(*) AS primary_label_count,
         MIN(icd_code) AS icd_code, MIN(icd_version) AS icd_version
  FROM `{HOSP}.diagnoses_icd`
  WHERE seq_num = 1
  GROUP BY subject_id, hadm_id
),
observations AS (
  SELECT a.subject_id, a.hadm_id, GREATEST(e.charttime, e.storetime) AS available_time
  FROM `{HOSP}.labevents` e
  JOIN candidates a ON e.subject_id = a.subject_id
  {LAB_OTHER_ADMISSION_JOIN_SQL}
  WHERE {LAB_ADMISSION_SQL}
    AND e.charttime >= a.evidence_start_time
    AND e.charttime <= DATETIME_ADD(a.admittime, INTERVAL 24 HOUR)
    AND e.storetime <= DATETIME_ADD(a.admittime, INTERVAL 24 HOUR)
    AND e.flag IS NOT NULL
  UNION ALL
  SELECT a.subject_id, a.hadm_id, GREATEST(e.charttime, e.storetime)
  FROM `{ICU}.chartevents` e JOIN candidates a USING (subject_id, hadm_id)
  WHERE e.itemid IN ({VITAL_SQL}) AND e.valuenum IS NOT NULL
    AND e.charttime >= a.evidence_start_time
    AND e.storetime IS NOT NULL
    AND e.charttime <= DATETIME_ADD(a.admittime, INTERVAL 24 HOUR)
    AND e.storetime <= DATETIME_ADD(a.admittime, INTERVAL 24 HOUR)
),
first_observations AS (
  SELECT subject_id, hadm_id, MIN(available_time) AS first_observation_time
  FROM observations GROUP BY subject_id, hadm_id
),
first_icu AS (
  SELECT subject_id, hadm_id, MIN(intime) AS first_icu_time
  FROM `{ICU}.icustays` GROUP BY subject_id, hadm_id
)
SELECT a.subject_id, a.hadm_id, a.admittime, a.evidence_start_time,
       d.primary_label_count, d.icd_code, d.icd_version,
       dictionary.long_title AS diagnosis_description,
       o.first_observation_time, i.first_icu_time
FROM candidates a
LEFT JOIN primary_labels d USING (subject_id, hadm_id)
LEFT JOIN `{HOSP}.d_icd_diagnoses` dictionary
  ON d.icd_code = dictionary.icd_code AND d.icd_version = dictionary.icd_version
LEFT JOIN first_observations o USING (subject_id, hadm_id)
LEFT JOIN first_icu i USING (subject_id, hadm_id)
ORDER BY a.subject_id, a.hadm_id
"""
