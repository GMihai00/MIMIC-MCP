"""Prepare and query local MIMIC-IV-Note radiology without runtime decompression."""

import argparse
from datetime import datetime
import json
import logging
import os
from pathlib import Path

import duckdb

from .local_data import LocalQueryClient, _decompress, _prepare_database
from ..environment import dataset_argument, load_environment, resolve_dataset


RADIOLOGY_FIELDS = (
    "subject_id", "hadm_id", "note_id", "note_type", "charttime", "storetime", "text",
)


class RadiologyClient(LocalQueryClient):
    def __init__(self, path: str | Path | None):
        if path is None:
            raise ValueError("Radiology requires --local-note-path; configure it in the launch profile")
        note = Path(path).expanduser().resolve()
        if not note.is_dir():
            raise ValueError(f"Local MIMIC-IV-Note directory does not exist: {note}")
        if note.name != "note":
            raise ValueError("Supply the MIMIC-IV-Note note/ directory")
        self.root = note.parent

    @property
    def database_path(self) -> Path:
        return self.root / "radiology.duckdb"

    def get_reports(
        self, subject_id, hadm_id, start_time=None, end_time=None, limit=20, *,
        offset=0, lookahead=False, available_time=None,
    ):
        if type(subject_id) is not int or subject_id <= 0 or type(hadm_id) is not int or hadm_id <= 0:
            raise ValueError("Radiology requires positive integer subject_id and hadm_id")
        if start_time is None or end_time is None:
            raise ValueError("Radiology requires explicit start_time and end_time outside benchmark mode")
        start, end = datetime.fromisoformat(start_time), datetime.fromisoformat(end_time)
        if start.tzinfo is not None or end.tzinfo is not None or start > end:
            raise ValueError("Radiology time bounds must be timezone-naive and ordered")
        available = datetime.fromisoformat(available_time) if available_time is not None else end
        if available.tzinfo is not None or available < end:
            raise ValueError("Radiology availability bound must be timezone-naive and not precede the window end")
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Radiology result limit must be an integer between 1 and 100")
        if type(offset) is not int or offset < 0:
            raise ValueError("Radiology offset must be a nonnegative integer")
        if not self.database_path.is_file():
            raise FileNotFoundError(
                f"Prepare radiology once before starting the server; missing {self.database_path}",
            )
        with duckdb.connect(str(self.database_path), read_only=True, config={
            "threads": 4, "memory_limit": "4GB",
        }) as connection:
            self._validate_table(connection, "note", "radiology")
            return connection.execute(f"""
SELECT {", ".join(RADIOLOGY_FIELDS)}
FROM note_radiology
WHERE subject_id = $subject_id AND hadm_id = $hadm_id
  AND charttime BETWEEN $start_time AND $end_time
  AND storetime IS NOT NULL AND storetime <= $available_time
  AND note_type IN ('RR', 'AR') AND text IS NOT NULL AND length(trim(text)) > 0
ORDER BY charttime, storetime, note_id
LIMIT $limit OFFSET $offset
""", {
                "subject_id": subject_id, "hadm_id": hadm_id,
                "start_time": start, "end_time": end, "available_time": available,
                "limit": limit + int(lookahead), "offset": offset,
            }).fetchdf()


def prepare_radiology(path: str | Path) -> Path:
    client = RadiologyClient(path)
    note = client.root / "note"
    csv = note / "radiology.csv"
    lock = note / ".radiology-prepare.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise ValueError(f"Another radiology preparation may be running: {lock}") from exc
    os.close(fd)
    try:
        if not csv.exists():
            building = note / "radiology.csv.building"
            if building.exists():
                raise FileExistsError(f"Partial CSV exists; inspect before retrying: {building}")
            _decompress(note / "radiology.csv.gz", building)
            os.replace(building, csv)
        return _prepare_database(client, [("note", "radiology")])
    finally:
        lock.unlink(missing_ok=True)


def main(argv=None) -> int:
    load_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    dataset_argument(parser, "local_note_path")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        args.local_note_path = resolve_dataset(args, "local_note_path")
        database = prepare_radiology(args.local_note_path)
    except (OSError, ValueError, duckdb.Error) as exc:
        parser.error(str(exc))
    print(json.dumps({"database": str(database), "csv": str(args.local_note_path / "radiology.csv")}))
    return 0


if __name__ == "__main__":
    main()
