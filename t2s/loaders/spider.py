"""Loader for the Spider 1.0 release layout.

Expected layout under ``spider_root``::

    dev.json
    train_spider.json
    train_others.json
    database/<db_id>/<db_id>.sqlite
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from t2s.formats import ExampleRow
from t2s.schema import serialize_schema

PathLike = Union[str, Path]

SPLIT_FILES: Dict[str, List[str]] = {
    "dev": ["dev.json"],
    "train": ["train_spider.json", "train_others.json"],
}


def _read_entries(spider_root: Path, split: str) -> list:
    """Read the raw JSON entries for a split, concatenated in file order."""
    if split not in SPLIT_FILES:
        raise ValueError(f"unknown Spider split {split!r}; expected one of {sorted(SPLIT_FILES)}")
    entries: list = []
    for name in SPLIT_FILES[split]:
        path = spider_root / name
        if not path.is_file():
            raise FileNotFoundError(f"missing Spider file: {path}")
        with path.open(encoding="utf-8") as f:
            entries.extend(json.load(f))
    return entries


def _relative_posix(path: Path, data_root: Path) -> str:
    """Return ``path`` relative to ``data_root`` as a POSIX string.

    Uses ``os.path.abspath`` (not ``resolve``) so symlinks are NOT followed: a
    symlinked ``data/spider -> ~/Downloads/spider_data`` still yields
    ``spider/database/...``. Raises ``ValueError`` if ``path`` is not under ``data_root``.
    """
    abs_path, abs_root = os.path.abspath(path), os.path.abspath(data_root)
    try:
        rel = os.path.relpath(abs_path, abs_root)
    except ValueError:  # e.g. different drives on Windows
        rel = os.pardir
    rel_posix = Path(rel).as_posix()
    if rel_posix == ".." or rel_posix.startswith("../") or os.path.isabs(rel):
        raise ValueError(
            f"database file {abs_path} is not under the data root {abs_root}; "
            "pass --data-root / data_root that contains the Spider folder"
        )
    return rel_posix


def load_spider(
    spider_root: PathLike,
    split: str = "dev",
    limit: Optional[int] = None,
    sample_values: bool = False,
    data_root: Optional[PathLike] = None,
    meta: Optional[List[Dict[str, Any]]] = None,
) -> List[ExampleRow]:
    """Load Spider examples as ``ExampleRow``s.

    ``id`` is ``spider_{split}_{i:04d}`` where ``i`` is the index in the original
    file order (for train, over train_spider.json + train_others.json).
    ``db_path`` is relative to ``data_root`` (default: ``spider_root.parent``).
    Schema text is serialized once per ``db_id``.
    If ``meta`` is a list, one ``{"id": ...}`` dict is appended per returned row
    (the sidecar ``.meta.jsonl`` record; Spider has no extra metadata).
    """
    spider_root = Path(spider_root)
    root = Path(data_root) if data_root is not None else spider_root.parent
    entries = _read_entries(spider_root, split)
    if limit is not None:
        entries = entries[:limit]

    schema_cache: Dict[str, str] = {}
    rows: List[ExampleRow] = []
    for i, entry in enumerate(entries):
        db_id = entry["db_id"]
        db_file = spider_root / "database" / db_id / f"{db_id}.sqlite"
        if db_id not in schema_cache:
            if not db_file.is_file():
                raise FileNotFoundError(f"missing Spider database for {db_id!r}: {db_file}")
            schema_cache[db_id] = serialize_schema(db_file, sample_values=sample_values)
        rows.append(
            ExampleRow(
                id=f"spider_{split}_{i:04d}",
                db_id=db_id,
                db_path=_relative_posix(db_file, root),
                question=entry["question"].strip(),
                schema_text=schema_cache[db_id],
                gold_sql=entry["query"].strip(),
                source="spider",
            )
        )
        if meta is not None:
            meta.append({"id": rows[-1].id})
    return rows
