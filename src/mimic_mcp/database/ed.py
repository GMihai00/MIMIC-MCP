"""Prepare and query encounter-linked MIMIC-IV-ED evidence without runtime imports."""

import argparse
from datetime import datetime
import json
import logging
from pathlib import Path

import duckdb

from .local_data import LocalQueryClient, _prepare_database
from ..environment import dataset_argument, load_environment, resolve_dataset


ED_TABLES = ("edstays", "triage", "vitalsign")
ED_MEASUREMENTS = ("temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp", "pain")
ED_FIELDS = {
    "get_ed_triage": (
        "subject_id", "hadm_id", "ed_stay_id", "ed_intime", *ED_MEASUREMENTS,
        "acuity", "chiefcomplaint",
    ),
    "get_ed_vitals": (
        "subject_id", "hadm_id", "ed_stay_id", "ed_intime", "charttime", *ED_MEASUREMENTS, "rhythm",
    ),
}
ED_AVAILABILITY = {
    "get_ed_triage": "Triage has no observation/availability timestamp; ED arrival is a proxy for both.",
    "get_ed_vitals": "ED charttime is an availability proxy; no separate storetime is supplied.",
}
ED_UNITS = {
    "temperature": "Nominal Fahrenheit; some source entries are Celsius. Raw values are not corrected.",
    "heartrate": "beats/min", "resprate": "breaths/min", "o2sat": "%",
    "sbp": "mmHg", "dbp": "mmHg", "pain": "Source free text; not necessarily a numeric 0-10 score.",
}
ED_UNAVAILABLE = {
    "no_linked_ed_encounter": "No ED encounter is linked to this patient and admission.",
    "ambiguous_ed_encounter": "Multiple ED encounters match; no encounter was selected and ED evidence is withheld.",
    "ambiguous_ed_triage": "Multiple untimestamped triage records match; triage evidence is withheld.",
    "ed_arrival_outside_frozen_encounter_window": "ED arrival is outside the frozen encounter window; no widening is permitted.",
}


class EDClient(LocalQueryClient):
    def __init__(self, path: str | Path | None):
        if path is None:
            raise ValueError("ED evidence requires --local-ed-path; configure it in the launch profile")
        root = Path(path).expanduser().resolve()
        if root.name == "ed" and root.is_dir():
            root = root.parent
        elif not (root / "ed").is_dir():
            root = root / "2.2"
        if not (root / "ed").is_dir():
            raise ValueError(f"Expected ed/ under {path} or its 2.2/ subdirectory")
        self.root = root

    @property
    def database_path(self) -> Path:
        return self.root / "ed.duckdb"

    def _relation(self, connection, path):
        relation = super()._relation(connection, path)
        numeric = set(ED_MEASUREMENTS) - {"pain"}
        return relation.project(", ".join(
            f'CAST("{column}" AS DOUBLE) AS "{column}"' if column in numeric else
            f'CAST("{column}" AS BIGINT) AS "{column}"' if column == "acuity" else f'"{column}"'
            for column in relation.columns
        ))

    def get_observations(
        self, method, subject_id, hadm_id, start_time, end_time, *,
        encounter_start_time, admittime, limit=26, offset=0,
    ):
        if method not in ED_FIELDS:
            raise ValueError("Unsupported ED evidence method")
        if any(type(value) is not int or value <= 0 for value in (subject_id, hadm_id)):
            raise ValueError("ED evidence requires positive integer patient and admission identifiers")
        start, end, encounter_start, admission = (
            datetime.fromisoformat(value)
            for value in (start_time, end_time, encounter_start_time, admittime)
        )
        if (
            any(value.tzinfo is not None for value in (start, end, encounter_start, admission))
            or not encounter_start <= start <= end or admission < encounter_start
        ):
            raise ValueError("ED time bounds must be timezone-naive and ordered within the encounter")
        if type(limit) is not int or not 1 <= limit <= 501 or type(offset) is not int or offset < 0:
            raise ValueError("Invalid ED page limit or offset")
        if not self.database_path.is_file():
            raise FileNotFoundError(f"Prepare ED data before starting the server; missing {self.database_path}")
        table = "triage" if method == "get_ed_triage" else "vitalsign"
        with duckdb.connect(str(self.database_path), read_only=True, config={
            "threads": 4, "memory_limit": "4GB",
        }) as connection:
            for name in ("edstays", table):
                self._validate_table(connection, "ed", name)
            linked = connection.execute(
                "SELECT stay_id, intime, outtime FROM ed_edstays WHERE subject_id = ? AND hadm_id = ?",
                [subject_id, hadm_id],
            ).fetchall()
            if len(linked) > 1:
                return self._empty(method, "ambiguous_ed_encounter")
            if not linked:
                return self._empty(method, "no_linked_ed_encounter")
            stay, arrival, departure = linked[0]
            if (
                stay is None or stay <= 0 or arrival is None
                or (departure is not None and departure < arrival)
            ):
                raise ValueError("Invalid linked ED encounter identifiers or timestamps")
            if not encounter_start <= arrival <= admission:
                return self._empty(method, "ed_arrival_outside_frozen_encounter_window")
            if method == "get_ed_triage":
                count = connection.execute(
                    "SELECT count(*) FROM ed_triage WHERE subject_id = ? AND stay_id = ?",
                    [subject_id, stay],
                ).fetchone()[0]
                if count > 1:
                    return self._empty(method, "ambiguous_ed_triage")
            expressions = {
                "subject_id": "t.subject_id", "hadm_id": "$hadm_id AS hadm_id",
                "ed_stay_id": "t.stay_id AS ed_stay_id", "ed_intime": "$arrival AS ed_intime",
            }
            fields = ", ".join(expressions.get(field, f't."{field}"') for field in ED_FIELDS[method])
            timestamp = "$arrival" if method == "get_ed_triage" else "t.charttime"
            order = ", ".join(f't."{field}" NULLS FIRST' for field in ED_FIELDS[method] if field not in expressions)
            frame = connection.execute(f"""
SELECT {fields}
FROM ed_{table} t
WHERE t.subject_id = $subject_id AND t.stay_id = $stay_id
  AND {timestamp} BETWEEN $start_time AND $end_time
  AND {timestamp} >= $arrival
  AND ($departure IS NULL OR {timestamp} <= $departure)
ORDER BY {order}
LIMIT $limit OFFSET $offset
""", {
                "subject_id": subject_id, "hadm_id": hadm_id, "stay_id": stay,
                "arrival": arrival, "departure": departure, "start_time": start, "end_time": end,
                "limit": limit, "offset": offset,
            }).fetchdf()
            frame.attrs["ed_linkage"] = "matched"
            return frame

    @staticmethod
    def _empty(method, status):
        import pandas

        frame = pandas.DataFrame(columns=ED_FIELDS[method])
        frame.attrs["ed_linkage"] = status
        frame.attrs["unavailable_reason"] = ED_UNAVAILABLE[status]
        return frame


def prepare_ed(path: str | Path) -> Path:
    return _prepare_database(EDClient(path), [("ed", table) for table in ED_TABLES])


def main(argv=None) -> int:
    load_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    dataset_argument(parser, "local_ed_path")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        args.local_ed_path = resolve_dataset(args, "local_ed_path")
        database = prepare_ed(args.local_ed_path)
    except (OSError, ValueError, duckdb.Error) as exc:
        parser.error(str(exc))
    print(json.dumps({"database": str(database)}))
    return 0


if __name__ == "__main__":
    main()
