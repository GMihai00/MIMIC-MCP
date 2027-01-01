"""Run the existing retrieval SQL against local MIMIC-IV CSV exports."""

import csv
import gzip
import logging
import os
from pathlib import Path
import re
import shutil

import duckdb

from ..environment import dataset_argument, load_environment, resolve_dataset


DATABASE_NAME = "mimiciv.duckdb"
IMPORT_VERSION = 1
MIN_FREE_BYTES = 10 * 1024**3
TABLE_PATTERN = re.compile(r"`physionet-data\.mimiciv_3_1_(hosp|icu)\.([a-z_]+)`")
INTEGER_COLUMNS = {
    "subject_id", "hadm_id", "stay_id", "itemid", "icd_version", "seq_num",
    "poe_seq", "emar_seq", "pharmacy_id", "labevent_id",
}
NUMERIC_COLUMNS = {
    "valuenum", "los", "amount", "rate", "totalamount", "doses_per_24_hrs",
}
DATETIME_COLUMNS = {
    "admittime", "dischtime", "edregtime", "edouttime", "intime", "outtime",
    "charttime", "storetime", "starttime", "endtime", "stoptime", "scheduletime",
}


class LocalQueryResult:
    def __init__(self, dataframe):
        self.dataframe = dataframe

    def to_dataframe(self):
        return self.dataframe


class LocalQueryClient:
    def __init__(self, path: str | Path):
        root = Path(path).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"Local MIMIC-IV directory does not exist: {root}")
        if not any((root / module).is_dir() for module in ("hosp", "icu")):
            root = root / "3.1"
        if not any((root / module).is_dir() for module in ("hosp", "icu")):
            raise ValueError(f"Expected hosp/ or icu/ directories under {path} or its 3.1/ subdirectory")
        self.root = root

    @property
    def database_path(self) -> Path:
        return self.root / DATABASE_NAME

    def _source_path(self, module, table):
        path = self.root / module / f"{table}.csv"
        if not path.is_file():
            path = self.root / module / f"{table}.csv.gz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing local MIMIC-IV table: {path}")
        return path

    def _relation(self, connection, path):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", newline="") as handle:
            columns = next(csv.reader(handle))
        expressions = []
        for column in columns:
            name = '"' + column.replace('"', '""') + '"'
            if column in INTEGER_COLUMNS:
                datatype = "BIGINT"
            elif column in NUMERIC_COLUMNS:
                datatype = "DOUBLE"
            elif column in DATETIME_COLUMNS:
                datatype = "TIMESTAMP"
            elif column in {"chartdate", "dod"}:
                datatype = "DATE"
            else:
                datatype = None
            expressions.append(f"CAST({name} AS {datatype}) AS {name}" if datatype else name)
        # Keep codes and textual values as strings, including leading-zero ICD codes.
        relation = connection.read_csv(str(path), header=True, all_varchar=True)
        return relation.project(", ".join(expressions))

    def _table(self, connection, module, table):
        self._relation(connection, self._source_path(module, table)).create_view(f"{module}_{table}")

    def _validate_table(self, connection, module, table):
        metadata = connection.execute(
            "SELECT source_path, source_size, source_mtime_ns, import_version "
            "FROM _mimic_imports WHERE table_name = ?",
            [f"{module}_{table}"],
        ).fetchone()
        if metadata is None:
            raise ValueError(f"Persistent database is missing {module}.{table}; rebuild {self.database_path}")
        path = self._source_path(module, table)
        stat = path.stat()
        if metadata != (str(path), stat.st_size, stat.st_mtime_ns, IMPORT_VERSION):
            raise ValueError(f"Persistent database is stale for {module}.{table}; rebuild {self.database_path}")

    def query(self, sql, job_config=None):
        tables = set(TABLE_PATTERN.findall(sql))
        translated = TABLE_PATTERN.sub(lambda match: f'"{match[1]}_{match[2]}"', sql)
        translated = re.sub(r"\bDATETIME\s*\(", "CAST_TIMESTAMP(", translated)
        translated = re.sub(r"\bDATE\s*\(", "CAST_DATE(", translated)
        translated = re.sub(
            r"\bDATETIME_ADD\(([^,]+),\s*INTERVAL\s+(\d+)\s+HOUR\)",
            r"(\1 + INTERVAL \2 HOUR)", translated,
        )
        parameters = {}
        if job_config is not None:
            parameters = dict(job_config)
            translated = re.sub(r"@([a-z_]+)", r"$\1", translated)
        persistent = self.database_path.is_file()
        database = str(self.database_path) if persistent else ":memory:"
        with duckdb.connect(database, read_only=persistent, config={
            "threads": 4, "memory_limit": "4GB",
        }) as connection:
            if not persistent:
                connection.execute("CREATE MACRO CAST_TIMESTAMP(value) AS CAST(value AS TIMESTAMP)")
                connection.execute("CREATE MACRO CAST_DATE(value) AS CAST(CAST(value AS TIMESTAMP) AS DATE)")
            for module, table in sorted(tables):
                if persistent:
                    self._validate_table(connection, module, table)
                else:
                    self._table(connection, module, table)
            return LocalQueryResult(connection.execute(translated, parameters).fetchdf())


def _check_disk_space(path: Path) -> None:
    if shutil.disk_usage(path).free < MIN_FREE_BYTES:
        raise OSError(f"Less than 10 GiB free under {path}; stopping database preparation")


def _decompress(source: Path, target: Path) -> None:
    logging.info("Decompressing %s", source.name)
    try:
        with gzip.open(source, "rb") as compressed, target.open("xb") as output:
            target.chmod(0o600)
            while chunk := compressed.read(8 * 1024**2):
                _check_disk_space(target.parent)
                output.write(chunk)
    except BaseException:
        target.unlink(missing_ok=True)
        raise


def prepare_database(path: str | Path) -> Path:
    """Import local exports once, resuming completed tables after interruption."""
    return _prepare_database(LocalQueryClient(path))


def _prepare_database(client: LocalQueryClient, tables=None) -> Path:
    building = client.database_path.with_suffix(".duckdb.building")
    staging = client.root / ".duckdb-import"
    staging.mkdir(mode=0o700, exist_ok=True)
    lock = staging / "prepare.lock"
    try:
        lock_fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise ValueError(f"Another import may be running: {lock}; remove the lock only after checking") from exc
    os.close(lock_fd)
    temporary_csv = staging / "table.csv"
    try:
        _check_disk_space(client.root)
        tables = tables if tables is not None else sorted({
            (module, file.name.removesuffix(".gz").removesuffix(".csv"))
            for module in ("hosp", "icu")
            for file in (client.root / module).glob("*.csv*")
            if file.name.endswith((".csv", ".csv.gz"))
        })
        if not tables:
            raise ValueError(f"No MIMIC-IV CSV tables found under {client.root}")
        expected = {}
        for module, table in tables:
            source = client._source_path(module, table)
            stat = source.stat()
            expected[f"{module}_{table}"] = (
                str(source), stat.st_size, stat.st_mtime_ns, IMPORT_VERSION,
            )
        if client.database_path.is_file():
            with duckdb.connect(str(client.database_path), read_only=True, config={
                "threads": 4, "memory_limit": "4GB",
            }) as connection:
                imported = {
                    row[0]: row[1:] for row in connection.execute(
                        "SELECT table_name, source_path, source_size, source_mtime_ns, import_version "
                        "FROM _mimic_imports"
                    ).fetchall()
                }
            if imported == expected:
                logging.info("Persistent database is already up to date: %s", client.database_path)
                return client.database_path
        with duckdb.connect(str(building), config={
            "threads": 4, "memory_limit": "4GB", "temp_directory": str(staging),
        }) as connection:
            building.chmod(0o600)
            connection.execute(
                "CREATE TABLE IF NOT EXISTS _mimic_imports "
                "(table_name VARCHAR PRIMARY KEY, source_path VARCHAR, source_size BIGINT, "
                "source_mtime_ns BIGINT, import_version INTEGER, row_count BIGINT)"
            )
            connection.execute("CREATE OR REPLACE MACRO CAST_TIMESTAMP(value) AS CAST(value AS TIMESTAMP)")
            connection.execute("CREATE OR REPLACE MACRO CAST_DATE(value) AS CAST(CAST(value AS TIMESTAMP) AS DATE)")
            for index, (module, table) in enumerate(tables, 1):
                source = client._source_path(module, table)
                before = source.stat()
                name = f"{module}_{table}"
                metadata = (str(source), before.st_size, before.st_mtime_ns, IMPORT_VERSION)
                existing = connection.execute(
                    "SELECT source_path, source_size, source_mtime_ns, import_version "
                    "FROM _mimic_imports WHERE table_name = ?", [name],
                ).fetchone()
                if existing == metadata:
                    logging.info("Already imported %s (%d/%d)", name, index, len(tables))
                    continue
                _check_disk_space(client.root)
                temporary_csv.unlink(missing_ok=True)
                csv_path = source
                if source.suffix == ".gz":
                    _decompress(source, temporary_csv)
                    csv_path = temporary_csv
                logging.info("Importing and sorting %s (%d/%d)", name, index, len(tables))
                relation = client._relation(connection, csv_path)
                sort_columns = [
                    column for column in (
                        "subject_id", "hadm_id", "stay_id", "charttime", "starttime",
                        "intime", "chartdate", "itemid", "icd_code", "icd_version",
                    ) if column in relation.columns
                ]
                if sort_columns:
                    relation = relation.order(", ".join(sort_columns))
                connection.execute("BEGIN TRANSACTION")
                try:
                    relation.create_view("_import_source", replace=True)
                    connection.execute(f'CREATE OR REPLACE TABLE "{name}" AS SELECT * FROM _import_source')
                    after = source.stat()
                    if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
                        raise ValueError(f"Source changed during import: {source}")
                    count = connection.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
                    connection.execute(
                        "INSERT OR REPLACE INTO _mimic_imports VALUES (?, ?, ?, ?, ?, ?)",
                        [name, *metadata, count],
                    )
                    connection.execute("DROP VIEW _import_source")
                    connection.execute("COMMIT")
                except BaseException:
                    connection.execute("ROLLBACK")
                    raise
                connection.execute("CHECKPOINT")
                temporary_csv.unlink(missing_ok=True)
                logging.info("Imported %s: %d rows", name, count)
            connection.execute("CHECKPOINT")
        os.replace(building, client.database_path)
        logging.info("Persistent database ready: %s", client.database_path)
        return client.database_path
    finally:
        temporary_csv.unlink(missing_ok=True)
        lock.unlink(missing_ok=True)
        if not any(staging.iterdir()):
            staging.rmdir()


def main(argv=None):
    import argparse

    load_environment()
    parser = argparse.ArgumentParser(description="Prepare a persistent local MIMIC-IV DuckDB database")
    dataset_argument(parser, "local_data_path")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    try:
        args.local_data_path = resolve_dataset(args, "local_data_path")
        prepare_database(args.local_data_path)
    except (OSError, ValueError, duckdb.Error) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    main()
