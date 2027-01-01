"""Explicit client-supplied startup configuration, without repository defaults."""

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv


DATASET_VARIABLES = {
    "local_data_path": "MIMIC_LOCAL_DATA_PATH",
    "local_note_path": "MIMIC_LOCAL_NOTE_PATH",
    "local_ed_path": "MIMIC_LOCAL_ED_PATH",
}


def load_environment(paths: list[Path] | None = None) -> None:
    for path in paths or ():
        if not path.is_file():
            raise FileNotFoundError(f"Environment file does not exist: {path}")
        load_dotenv(path, override=False)


def dataset_argument(parser: argparse.ArgumentParser, name: str, **kwargs) -> None:
    variable = DATASET_VARIABLES[name]
    parser.add_argument(
        "--" + name.replace("_", "-"), type=Path,
        help=f"{kwargs.pop('help', 'Local dataset directory')} (or {variable})", **kwargs,
    )


def resolve_dataset(args: argparse.Namespace, name: str, *, required: bool = True) -> Path | None:
    path = getattr(args, name, None)
    if path is None:
        value = os.environ.get(DATASET_VARIABLES[name], "").strip()
        path = Path(value).expanduser() if value else None
    if path is None and required:
        raise ValueError(f"Supply --{name.replace('_', '-')} or {DATASET_VARIABLES[name]}")
    return path
