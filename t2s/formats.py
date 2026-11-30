"""Shared JSONL formats for the text-to-SQL pipeline.

Two file types flow between tracks:

* Example file (Track A -> C, D, B): one ``ExampleRow`` per line.
* Prediction file (Track D -> B): one ``PredictionRow`` per line.

See ``docs/formats.md`` for the human-readable spec.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

PathLike = Union[str, "os.PathLike[str]"]

DATA_ROOT_ENV = "T2S_DATA_ROOT"
DEFAULT_DATA_ROOT = "./data"

SOURCES: Tuple[str, ...] = ("spider", "bird", "spider_syn", "spider_realistic", "spider_dk")


@dataclass
class ExampleRow:
    """One question/SQL pair with its serialized schema."""

    id: str
    db_id: str
    db_path: str
    question: str
    schema_text: str
    gold_sql: str
    source: str


@dataclass
class PredictionRow:
    """One model output for an example. ``attempt`` 0 = first try, 1 = retry."""

    id: str
    pred_sql: str
    model_name: str
    attempt: int


EXAMPLE_FIELDS: Tuple[str, ...] = (
    "id", "db_id", "db_path", "question", "schema_text", "gold_sql", "source",
)
PREDICTION_FIELDS: Tuple[str, ...] = ("id", "pred_sql", "model_name", "attempt")


def _check_keys(d: Dict[str, Any], fields: Tuple[str, ...], kind: str) -> None:
    """Raise ValueError naming any missing or extra key."""
    if not isinstance(d, dict):
        raise ValueError(f"{kind} must be a JSON object, got {type(d).__name__}")
    missing = [f for f in fields if f not in d]
    if missing:
        raise ValueError(f"{kind} missing field(s): {', '.join(missing)}")
    extra = sorted(k for k in d if k not in fields)
    if extra:
        raise ValueError(f"{kind} has unexpected field(s): {', '.join(extra)}")


def _check_str(d: Dict[str, Any], name: str, kind: str, allow_empty: bool = False) -> None:
    value = d[name]
    if not isinstance(value, str):
        raise ValueError(f"{kind} field '{name}' must be a string, got {type(value).__name__}")
    if not allow_empty and not value.strip():
        raise ValueError(f"{kind} field '{name}' must be non-empty")


def validate_example(d: Dict[str, Any]) -> ExampleRow:
    """Validate a dict and return an ExampleRow. All fields are non-empty strings."""
    _check_keys(d, EXAMPLE_FIELDS, "example")
    for name in EXAMPLE_FIELDS:
        _check_str(d, name, "example")
    return ExampleRow(**{f: d[f] for f in EXAMPLE_FIELDS})


def validate_prediction(d: Dict[str, Any]) -> PredictionRow:
    """Validate a dict and return a PredictionRow. ``pred_sql`` may be empty."""
    _check_keys(d, PREDICTION_FIELDS, "prediction")
    _check_str(d, "id", "prediction")
    _check_str(d, "pred_sql", "prediction", allow_empty=True)
    _check_str(d, "model_name", "prediction")
    attempt = d["attempt"]
    # bool is a subclass of int; reject it explicitly.
    if not isinstance(attempt, int) or isinstance(attempt, bool) or attempt < 0:
        raise ValueError(f"prediction field 'attempt' must be an int >= 0, got {attempt!r}")
    return PredictionRow(**{f: d[f] for f in PREDICTION_FIELDS})


def _read_jsonl(path: PathLike) -> List[Tuple[int, Dict[str, Any]]]:
    rows: List[Tuple[int, Dict[str, Any]]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                rows.append((lineno, json.loads(line)))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
    return rows


def _write_jsonl(records: Iterable[Dict[str, Any]], path: PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_examples(path: PathLike) -> List[ExampleRow]:
    """Read and validate an example JSONL file."""
    out: List[ExampleRow] = []
    for lineno, d in _read_jsonl(path):
        try:
            out.append(validate_example(d))
        except ValueError as exc:
            raise ValueError(f"{path}:{lineno}: {exc}") from exc
    return out


def write_examples(rows: Iterable[ExampleRow], path: PathLike) -> None:
    """Validate and write example rows as JSONL (keys in EXAMPLE_FIELDS order)."""
    records = []
    for row in rows:
        d = asdict(row)
        validate_example(d)
        records.append({f: d[f] for f in EXAMPLE_FIELDS})
    _write_jsonl(records, path)


def read_predictions(path: PathLike) -> List[PredictionRow]:
    """Read and validate a prediction JSONL file."""
    out: List[PredictionRow] = []
    for lineno, d in _read_jsonl(path):
        try:
            out.append(validate_prediction(d))
        except ValueError as exc:
            raise ValueError(f"{path}:{lineno}: {exc}") from exc
    return out


def write_predictions(rows: Iterable[PredictionRow], path: PathLike) -> None:
    """Validate and write prediction rows as JSONL (keys in PREDICTION_FIELDS order)."""
    records = []
    for row in rows:
        d = asdict(row)
        validate_prediction(d)
        records.append({f: d[f] for f in PREDICTION_FIELDS})
    _write_jsonl(records, path)


def resolve_db_path(db_path: str, data_root: Optional[str] = None) -> Path:
    """Turn a file's ``db_path`` into a usable filesystem path.

    Relative paths are joined to ``data_root``, which defaults to the
    ``T2S_DATA_ROOT`` env var, else ``./data``. Absolute paths are returned as-is.
    """
    p = Path(db_path)
    if p.is_absolute():
        return p
    root = data_root if data_root is not None else os.environ.get(DATA_ROOT_ENV, DEFAULT_DATA_ROOT)
    return Path(root) / p
