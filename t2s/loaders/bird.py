"""Loader for the BIRD text-to-SQL benchmark (train and dev).

Expected layout under ``root`` (``data/bird``), normalized by the datasets notebook::

    train/train.json
    train/train_databases/<db_id>/<db_id>.sqlite
    dev/dev.json
    dev/dev_databases/<db_id>/<db_id>.sqlite

Each JSON entry has ``db_id``, ``question``, ``evidence`` and ``SQL``; dev entries
also have ``question_id`` and ``difficulty`` (simple / moderate / challenging).
``evidence`` may be ``null`` in the 2025-11-06 dev release.

Sources (verified 2026-11-29):
- https://bird-bench.github.io/ (train.zip / dev.zip links, dev cleaning notes)
- https://github.com/AlibabaResearch/DAMO-ConvAI/tree/main/bird (dev.json, dev_databases/, field docs)
- https://huggingface.co/datasets/birdsql/bird_sql_dev_20251106 (question_id, db_id, question,
  evidence (string or null), SQL, difficulty)
- https://raw.githubusercontent.com/AlibabaResearch/DAMO-ConvAI/main/bird/llm/src/evaluation.py
  (official eval reads ``difficulty`` from dev.json)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from t2s.formats import ExampleRow
from t2s.loaders.spider import _relative_posix
from t2s.schema import serialize_schema

PathLike = Union[str, Path]

SPLITS = ("dev", "train")
HINT_PREFIX = "\nHint: "


def bird_question(question: str, evidence: Optional[str]) -> str:
    """Question text with the evidence appended as a ``Hint:`` line when non-empty."""
    q = (question or "").strip()
    ev = (evidence or "").strip()
    return q + HINT_PREFIX + ev if ev else q


def _read_entries(root: Path, split: str) -> List[Dict[str, Any]]:
    if split not in SPLITS:
        raise ValueError(f"unknown BIRD split {split!r}; expected one of {list(SPLITS)}")
    path = root / split / f"{split}.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing BIRD file: {path}")
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def load_bird(
    root: PathLike,
    split: str = "dev",
    limit: Optional[int] = None,
    sample_values: bool = False,
    data_root: Optional[PathLike] = None,
    meta: Optional[List[Dict[str, Any]]] = None,
) -> List[ExampleRow]:
    """Load BIRD examples as ``ExampleRow``s.

    ``root`` is the BIRD folder (``data/bird``). ``id`` is ``bird_{split}_{i:04d}`` with
    ``i`` the index in ``<split>.json``. The question gets ``"\\nHint: " + evidence``
    when evidence is non-empty. ``db_path`` is relative to ``data_root`` (default:
    ``root.parent``, i.e. ``data/``). If ``meta`` is a list, one dict per row is
    appended: ``id``, ``difficulty`` (when present), ``evidence``, ``original_question``.
    """
    root = Path(root)
    base = Path(data_root) if data_root is not None else root.parent
    entries = _read_entries(root, split)
    if limit is not None:
        entries = entries[:limit]

    db_dir = root / split / f"{split}_databases"
    schema_cache: Dict[str, str] = {}
    rows: List[ExampleRow] = []
    for i, entry in enumerate(entries):
        db_id = entry["db_id"]
        db_file = db_dir / db_id / f"{db_id}.sqlite"
        if db_id not in schema_cache:
            if not db_file.is_file():
                raise FileNotFoundError(f"missing BIRD database for {db_id!r}: {db_file}")
            schema_cache[db_id] = serialize_schema(db_file, sample_values=sample_values)
        row_id = f"bird_{split}_{i:04d}"
        evidence = (entry.get("evidence") or "").strip()
        rows.append(
            ExampleRow(
                id=row_id,
                db_id=db_id,
                db_path=_relative_posix(db_file, base),
                question=bird_question(entry["question"], evidence),
                schema_text=schema_cache[db_id],
                gold_sql=(entry.get("SQL") or "").strip(),
                source="bird",
            )
        )
        if meta is not None:
            m: Dict[str, Any] = {"id": row_id}
            if entry.get("difficulty"):
                m["difficulty"] = entry["difficulty"]
            m["evidence"] = evidence
            m["original_question"] = entry["question"].strip()
            meta.append(m)
    return rows


__all__ = ["load_bird", "bird_question"]
