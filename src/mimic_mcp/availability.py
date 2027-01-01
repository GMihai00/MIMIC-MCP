"""Register only tools whose local source tables are available."""

from contextlib import nullcontext
import logging
from pathlib import Path

import duckdb

from .database.ed import EDClient
from .database.local_data import LocalQueryClient
from .database.radiology import RadiologyClient


logger = logging.getLogger(__name__)
CORE_TABLES = {
    "retrieve_patient_admission_preliminary_diagnosis": (
        ("hosp", "admissions"),
    ),
    "get_patient_transfer_history": (("hosp", "transfers"),),
    "get_patient_procedures_history": (("icu", "procedureevents"), ("icu", "d_items")),
    "get_patient_prescribed_medication_history": (("hosp", "prescriptions"), ("hosp", "poe")),
    "get_patient_medication_administration_history": (("hosp", "emar"),),
    "get_patient_vitals": (("icu", "chartevents"), ("icu", "d_items")),
    "get_patient_icu_stay_summary": (("icu", "icustays"),),
    "get_patient_icu_events": (("icu", "chartevents"), ("icu", "d_items")),
    "get_patient_abnormal_lab_results": (
        ("hosp", "admissions"), ("hosp", "labevents"), ("hosp", "d_labitems"),
    ),
    "get_patient_admission_context": (("hosp", "admissions"), ("hosp", "patients")),
    "get_patient_admission_history": (
        ("hosp", "admissions"), ("hosp", "diagnoses_icd"),
        ("hosp", "d_icd_diagnoses"), ("hosp", "prescriptions"),
    ),
    "get_patient_service_history": (("hosp", "services"),),
    "get_patient_lab_results": (
        ("hosp", "admissions"), ("hosp", "labevents"), ("hosp", "d_labitems"),
    ),
    "get_patient_microbiology_results": (("hosp", "microbiologyevents"),),
    "get_patient_icu_assessments": (("icu", "chartevents"), ("icu", "d_items")),
    "get_patient_urine_output": (("icu", "outputevents"), ("icu", "d_items")),
}
CORE_TABLES["retrieve_entire_hospital_stay"] = tuple(sorted({
    table
    for name in (
        "retrieve_patient_admission_preliminary_diagnosis", "get_patient_transfer_history",
        "get_patient_procedures_history", "get_patient_prescribed_medication_history",
        "get_patient_medication_administration_history", "get_patient_icu_stay_summary",
    )
    for table in CORE_TABLES[name]
}))
TOOL_DATASETS = {
    **{name: ("MIMIC-IV", tables) for name, tables in CORE_TABLES.items()},
    "get_patient_radiology_reports": ("MIMIC-IV-Note", (("note", "radiology"),)),
    "get_patient_ed_triage": ("MIMIC-IV-ED", (("ed", "edstays"), ("ed", "triage"))),
    "get_patient_ed_vitals": ("MIMIC-IV-ED", (("ed", "edstays"), ("ed", "vitalsign"))),
}


def available_tools(
    local_data_path: str | Path | None, local_note_path: str | Path | None,
    local_ed_path: str | Path | None,
) -> tuple[LocalQueryClient | None, set[str]]:
    clients = {}
    for name, path, factory in (
        ("MIMIC-IV", local_data_path, LocalQueryClient),
        ("MIMIC-IV-Note", local_note_path, RadiologyClient),
        ("MIMIC-IV-ED", local_ed_path, EDClient),
    ):
        if path is None:
            logger.warning("%s path not provided; dependent tools are unavailable", name)
            continue
        try:
            client = factory(path)
        except (ValueError, FileNotFoundError, NotADirectoryError) as exc:
            logger.warning("%s dataset unavailable: %s; dependent tools are unavailable", name, exc)
            continue
        if name != "MIMIC-IV" and not client.database_path.is_file():
            logger.warning(
                "%s database missing: %s; prepare it before enabling dependent tools",
                name, client.database_path,
            )
            continue
        clients[name] = client

    missing = {}
    for name, client in clients.items():
        tables = {
            table for dataset, required in TOOL_DATASETS.values() if dataset == name
            for table in required
        }
        connection = (
            duckdb.connect(str(client.database_path), read_only=True)
            if client.database_path.is_file() else nullcontext(None)
        )
        with connection as persistent:
            for module, table in sorted(tables):
                try:
                    client._source_path(module, table)
                    if persistent is not None:
                        exists = persistent.execute(
                            "SELECT count(*) FROM information_schema.tables WHERE table_name = ?",
                            [f"{module}_{table}"],
                        ).fetchone()[0]
                        if not exists:
                            raise FileNotFoundError(f"Missing prepared table: {module}.{table}")
                        client._validate_table(persistent, module, table)
                except FileNotFoundError as exc:
                    missing[name, module, table] = str(exc)
    enabled = set()
    for tool, (dataset, tables) in TOOL_DATASETS.items():
        if dataset not in clients:
            continue
        reasons = [
            missing[dataset, module, table] for module, table in tables
            if (dataset, module, table) in missing
        ]
        if reasons:
            logger.warning("Tool %s unavailable: %s", tool, "; ".join(reasons))
        else:
            enabled.add(tool)
    return clients.get("MIMIC-IV"), enabled
