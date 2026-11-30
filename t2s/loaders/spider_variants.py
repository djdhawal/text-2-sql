"""Loaders for the Spider robustness variants: Spider-Syn, Spider-Realistic, Spider-DK.

All three are evaluation sets built from the Spider dev split. Expected layout
(normalized by the notebook)::

    data/spider_syn/dev.json                   # Spider-Syn release
    data/spider_realistic/spider-realistic.json
    data/spider_dk/Spider-DK.json              # + database/<db>/<db>.sqlite (3 modified DBs)
    data/spider/database/<db>/<db>.sqlite      # Spider's databases, shared by all three

Verified release facts (checked Nov 2026):

* Spider-Syn, https://github.com/ygan/Spider-Syn (``Spider-Syn/dev.json``): 1034 rows,
  keys ``db_id``, ``SpiderQuestion`` (original), ``SpiderSynQuestion`` (synonym-substituted),
  ``query``. Rows are in Spider dev order (row i is Spider dev row i); a few queries were fixed.
  ``Spider-Syn/train_spider.json`` is the matching train file.
* Spider-Realistic, https://zenodo.org/records/5205322 (``spider-realistic.json``): 508 rows,
  same keys as Spider (``db_id``, ``question``, ``query``, ...). A subset of Spider dev in dev
  order with column mentions removed from the question; SQL and databases unchanged. The
  original question is not included.
* Spider-DK, https://github.com/ygan/Spider-DK (``Spider-DK.json``): 535 rows, keys ``db_id``,
  ``question``, ``query``, ``type`` (0 = no domain knowledge, 1-5 = T1-T5, 23/34 = combined).
  It ships ``database/new_concert_singer``, ``new_orchestra``, ``new_pets_1`` (modified copies);
  all other db_ids are Spider dev databases. Paper: https://arxiv.org/abs/2109.05157.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from t2s.formats import ExampleRow
from t2s.loaders.spider import _relative_posix
from t2s.schema import serialize_schema

PathLike = Union[str, Path]
Entry = Dict[str, Any]

SYN_FILES: Dict[str, str] = {"dev": "dev.json", "train": "train_spider.json"}
REALISTIC_FILES: Dict[str, str] = {"dev": "spider-realistic.json"}
DK_FILES: Dict[str, str] = {"dev": "Spider-DK.json"}


def _norm(text: str) -> str:
    """Lowercase, drop punctuation, collapse whitespace (for matching only)."""
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def _read_json(root: Path, files: Dict[str, str], split: str, dataset: str,
               subdirs: Sequence[str] = ()) -> List[Entry]:
    """Read ``root/<file>`` (or ``root/<subdir>/<file>``) for ``split``."""
    if split not in files:
        raise ValueError(f"unknown {dataset} split {split!r}; expected one of {sorted(files)}")
    candidates = [root / files[split]] + [root / d / files[split] for d in subdirs]
    for path in candidates:
        if path.is_file():
            with path.open(encoding="utf-8") as f:
                return json.load(f)
    raise FileNotFoundError(f"missing {dataset} file: {candidates[0]}")


def _spider_dev(spider_root: Path) -> Optional[List[Entry]]:
    """Spider dev entries, or None if dev.json is absent (spider_id is then omitted)."""
    path = spider_root / "dev.json"
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _syn_spider_ids(entries: List[Entry], dev: List[Entry]) -> List[Optional[str]]:
    """Spider-Syn row i is Spider dev row i; accept it when db_id matches and the
    normalized query or the original question matches too."""
    out: List[Optional[str]] = []
    for i, e in enumerate(entries):
        d = dev[i] if i < len(dev) else None
        ok = d is not None and d["db_id"] == e["db_id"] and (
            _norm(d["query"]) == _norm(e["query"])
            or _norm(d["question"]) == _norm(e["SpiderQuestion"])
        )
        out.append(f"spider_dev_{i:04d}" if ok else None)
    return out


def _realistic_spider_ids(entries: List[Entry], dev: List[Entry]) -> List[Optional[str]]:
    """Match Spider-Realistic rows to Spider dev by (db_id, normalized query).

    Spider dev usually has two paraphrases per query. Realistic keeps dev order, so a
    run of k consecutive rows with the same key is assigned to the k dev candidates in
    order only when k equals the number of candidates; otherwise the id is omitted.
    """
    index: Dict[tuple, List[int]] = defaultdict(list)
    for i, d in enumerate(dev):
        index[(d["db_id"], _norm(d["query"]))].append(i)
    keys = [(e["db_id"], _norm(e["query"])) for e in entries]
    out: List[Optional[str]] = [None] * len(entries)
    start = 0
    while start < len(entries):
        end = start
        while end < len(entries) and keys[end] == keys[start]:
            end += 1
        cands = index.get(keys[start], [])
        if cands and len(cands) == end - start:
            for offset, dev_i in enumerate(cands):
                out[start + offset] = f"spider_dev_{dev_i:04d}"
        start = end
    return out


def _build(
    entries: List[Entry],
    *,
    source: str,
    split: str,
    question_key: str,
    db_file_for: Callable[[str], Path],
    data_root: Path,
    limit: Optional[int],
    sample_values: bool,
    meta: Optional[List[Dict[str, Any]]],
    extra_meta: Callable[[int, Entry], Dict[str, Any]],
) -> List[ExampleRow]:
    """Turn raw entries into ExampleRows (+ optional meta dicts); schema cached per DB file."""
    if limit is not None:
        entries = entries[:limit]
    schema_cache: Dict[Path, str] = {}
    rows: List[ExampleRow] = []
    for i, entry in enumerate(entries):
        db_id = entry["db_id"]
        db_file = db_file_for(db_id)
        if db_file not in schema_cache:
            schema_cache[db_file] = serialize_schema(db_file, sample_values=sample_values)
        row = ExampleRow(
            id=f"{source}_{split}_{i:04d}",
            db_id=db_id,
            db_path=_relative_posix(db_file, data_root),
            question=entry[question_key].strip(),
            schema_text=schema_cache[db_file],
            gold_sql=entry["query"].strip(),
            source=source,
        )
        rows.append(row)
        if meta is not None:
            meta.append({"id": row.id, **extra_meta(i, entry)})
    return rows


def _spider_db(spider_root: Path, dataset: str) -> Callable[[str], Path]:
    def find(db_id: str) -> Path:
        path = spider_root / "database" / db_id / f"{db_id}.sqlite"
        if not path.is_file():
            raise FileNotFoundError(f"missing Spider database for {dataset} db {db_id!r}: {path}")
        return path
    return find


def _roots(root: PathLike, spider_root: Optional[PathLike], data_root: Optional[PathLike]):
    root = Path(root)
    spider = Path(spider_root) if spider_root is not None else root.parent / "spider"
    data = Path(data_root) if data_root is not None else root.parent
    return root, spider, data


def load_spider_syn(
    root: PathLike,
    split: str = "dev",
    limit: Optional[int] = None,
    sample_values: bool = False,
    data_root: Optional[PathLike] = None,
    meta: Optional[List[Dict[str, Any]]] = None,
    spider_root: Optional[PathLike] = None,
) -> List[ExampleRow]:
    """Load Spider-Syn (question = ``SpiderSynQuestion``) on Spider's databases.

    Meta: ``original_question`` (``SpiderQuestion``) and, for dev, ``spider_id`` when
    the positional match is confirmed. Also accepts the repo layout ``root/Spider-Syn/``.
    """
    root, spider, data = _roots(root, spider_root, data_root)
    entries = _read_json(root, SYN_FILES, split, "Spider-Syn", subdirs=("Spider-Syn",))
    ids: List[Optional[str]] = [None] * len(entries)
    if meta is not None and split == "dev":
        dev = _spider_dev(spider)
        if dev is not None:
            ids = _syn_spider_ids(entries, dev)

    def extra(i: int, e: Entry) -> Dict[str, Any]:
        out: Dict[str, Any] = {"original_question": e["SpiderQuestion"].strip()}
        if ids[i]:
            out["spider_id"] = ids[i]
        return out

    return _build(entries, source="spider_syn", split=split, question_key="SpiderSynQuestion",
                  db_file_for=_spider_db(spider, "Spider-Syn"), data_root=data, limit=limit,
                  sample_values=sample_values, meta=meta, extra_meta=extra)


def load_spider_realistic(
    root: PathLike,
    split: str = "dev",
    limit: Optional[int] = None,
    sample_values: bool = False,
    data_root: Optional[PathLike] = None,
    meta: Optional[List[Dict[str, Any]]] = None,
    spider_root: Optional[PathLike] = None,
) -> List[ExampleRow]:
    """Load Spider-Realistic on Spider's dev databases. Meta: ``spider_id`` when unambiguous."""
    root, spider, data = _roots(root, spider_root, data_root)
    entries = _read_json(root, REALISTIC_FILES, split, "Spider-Realistic")
    ids: List[Optional[str]] = [None] * len(entries)
    if meta is not None:
        dev = _spider_dev(spider)
        if dev is not None:
            ids = _realistic_spider_ids(entries, dev)

    def extra(i: int, e: Entry) -> Dict[str, Any]:
        return {"spider_id": ids[i]} if ids[i] else {}

    return _build(entries, source="spider_realistic", split=split, question_key="question",
                  db_file_for=_spider_db(spider, "Spider-Realistic"), data_root=data,
                  limit=limit, sample_values=sample_values, meta=meta, extra_meta=extra)


def load_spider_dk(
    root: PathLike,
    split: str = "dev",
    limit: Optional[int] = None,
    sample_values: bool = False,
    data_root: Optional[PathLike] = None,
    meta: Optional[List[Dict[str, Any]]] = None,
    spider_root: Optional[PathLike] = None,
) -> List[ExampleRow]:
    """Load Spider-DK. Uses ``root/database/<db>`` when present (the release's modified
    ``new_*`` DBs), else Spider's. Meta: ``dk_type`` (the release's ``type`` field).
    No ``spider_id``: the release has no original question to match on reliably."""
    root, spider, data = _roots(root, spider_root, data_root)
    entries = _read_json(root, DK_FILES, split, "Spider-DK")

    def find_db(db_id: str) -> Path:
        own = root / "database" / db_id / f"{db_id}.sqlite"
        if own.is_file():
            return own
        shared = spider / "database" / db_id / f"{db_id}.sqlite"
        if shared.is_file():
            return shared
        raise FileNotFoundError(f"missing Spider-DK database {db_id!r}: tried {own} and {shared}")

    def extra(i: int, e: Entry) -> Dict[str, Any]:
        return {"dk_type": e["type"]} if "type" in e else {}

    return _build(entries, source="spider_dk", split=split, question_key="question",
                  db_file_for=find_db, data_root=data, limit=limit,
                  sample_values=sample_values, meta=meta, extra_meta=extra)


__all__ = ["load_spider_syn", "load_spider_realistic", "load_spider_dk"]
