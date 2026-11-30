"""Build an example JSONL file plus its sidecar .meta.jsonl (see docs/formats.md).

Usage:
    python scripts/build_examples.py --dataset spider --split dev --limit 100 \
        --spider-root data/spider --out data/spider_dev_100.jsonl --check-gold

    python scripts/build_examples.py --dataset bird --root data/bird --split train \
        --out data/examples/bird_train.jsonl --drop-bad-gold

Datasets: spider, bird, spider_syn, spider_realistic, spider_dk.
--root is the dataset folder (default: <data-root>/<dataset>). For spider, --spider-root
is an alias of --root; for the Spider variants it locates Spider's databases.
--data-root defaults to the parent of --root, else $T2S_DATA_ROOT or ./data.
--out defaults to data/examples/<dataset>_<split>[_sv].jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from t2s.formats import (  # noqa: E402
    DATA_ROOT_ENV,
    DEFAULT_DATA_ROOT,
    ExampleRow,
    resolve_db_path,
    write_examples,
)
from t2s.loaders import LOADERS, get_loader  # noqa: E402

GOLD_TIMEOUT_S = 10.0  # Spider and its variants
BIRD_GOLD_TIMEOUT_S = 30.0  # BIRD databases are much larger

DATASETS: Tuple[str, ...] = tuple(LOADERS)
VARIANTS: Tuple[str, ...] = ("spider_syn", "spider_realistic", "spider_dk")
SPLITS: Dict[str, Tuple[str, ...]] = {
    "spider": ("dev", "train"),
    "bird": ("dev", "train"),
    **{v: ("dev",) for v in VARIANTS},
}

Meta = List[Dict[str, Any]]


def default_gold_timeout(dataset: str) -> float:
    """Seconds allowed per gold query: 30 for BIRD, 10 for the Spider family."""
    return BIRD_GOLD_TIMEOUT_S if dataset == "bird" else GOLD_TIMEOUT_S


def default_data_root() -> Path:
    """``$T2S_DATA_ROOT`` if set, else ``./data``."""
    return Path(os.environ.get(DATA_ROOT_ENV, DEFAULT_DATA_ROOT))


def default_out(dataset: str, split: str, sample_values: bool) -> Path:
    """``data/examples/<dataset>_<split>[_sv].jsonl`` relative to the cwd."""
    return Path("data") / "examples" / f"{dataset}_{split}{'_sv' if sample_values else ''}.jsonl"


def meta_path_for(out: Path) -> Path:
    """Sidecar path: ``X.jsonl`` -> ``X.meta.jsonl`` (other names get ``.meta.jsonl`` appended)."""
    out = Path(out)
    if out.suffix == ".jsonl":
        return out.with_suffix(".meta.jsonl")
    return out.with_name(out.name + ".meta.jsonl")


def run_sql(db_file: Path, sql: str, timeout_s: float = GOLD_TIMEOUT_S) -> list:
    """Execute ``sql`` read-only against ``db_file``; abort after ``timeout_s`` seconds."""
    conn = sqlite3.connect(db_file.resolve().as_uri() + "?mode=ro", uri=True)
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    deadline = time.monotonic() + timeout_s
    conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    try:
        return conn.execute(sql).fetchall()
    except sqlite3.OperationalError as e:
        if time.monotonic() > deadline and "interrupt" in str(e):
            raise TimeoutError(f"gold query exceeded {timeout_s:g}s") from None
        raise
    finally:
        conn.close()


def check_gold(
    rows: List[ExampleRow],
    data_root: Optional[str],
    timeout_s: float = GOLD_TIMEOUT_S,
    progress_every: int = 0,
) -> List[Tuple[str, str]]:
    """Execute every gold query; return ``(id, error)`` for each failure (errors and timeouts)."""
    failures: List[Tuple[str, str]] = []
    for i, row in enumerate(rows, start=1):
        try:
            run_sql(resolve_db_path(row.db_path, data_root), row.gold_sql, timeout_s)
        except Exception as e:  # any failure (syntax, timeout, missing db) counts
            failures.append((row.id, f"{type(e).__name__}: {e}"))
        if progress_every and i % progress_every == 0:
            print(f"  gold check {i}/{len(rows)} ({len(failures)} failed so far)", flush=True)
    return failures


def load_rows(
    dataset: str,
    root: Path,
    split: str = "dev",
    limit: Optional[int] = None,
    sample_values: bool = False,
    data_root: Optional[Path] = None,
    spider_root: Optional[Path] = None,
) -> Tuple[List[ExampleRow], Meta]:
    """Run the registered loader; return the rows and their sidecar metadata dicts."""
    meta: Meta = []
    kwargs: Dict[str, Any] = dict(
        split=split, limit=limit, sample_values=sample_values,
        data_root=str(data_root) if data_root is not None else None, meta=meta,
    )
    if dataset in VARIANTS and spider_root is not None:
        kwargs["spider_root"] = str(spider_root)
    rows = get_loader(dataset)(str(root), **kwargs)
    if len(meta) != len(rows) or any(m.get("id") != r.id for m, r in zip(meta, rows)):
        raise RuntimeError(f"{dataset} loader returned meta that does not line up with its rows")
    return rows, meta


def drop_rows(rows: List[ExampleRow], meta: Meta, bad_ids: Iterable[str]) -> Tuple[List[ExampleRow], Meta]:
    """Remove rows (and their meta) whose id is in ``bad_ids``."""
    bad = set(bad_ids)
    keep = [i for i, r in enumerate(rows) if r.id not in bad]
    return [rows[i] for i in keep], [meta[i] for i in keep]


def write_rows(rows: List[ExampleRow], meta: Meta, out: Path) -> Path:
    """Write the example file and its ``.meta.jsonl``; return the meta path."""
    out = Path(out)
    write_examples(rows, out)
    mpath = meta_path_for(out)
    with mpath.open("w", encoding="utf-8", newline="\n") as fh:
        for m in meta:
            fh.write(json.dumps(m, ensure_ascii=False) + "\n")
    return mpath


def report_failures(failures: Sequence[Tuple[str, str]], total: int, show: int = 5, indent: str = "") -> None:
    """Print ``gold SQL ran OK: x/y`` and the first ``show`` failures."""
    print(f"{indent}gold SQL ran OK: {total - len(failures)}/{total}")
    for row_id, err in list(failures)[:show]:
        print(f"{indent}  FAIL {row_id}: {err}")
    if len(failures) > show:
        print(f"{indent}  ... and {len(failures) - show} more")


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=DATASETS, required=True)
    p.add_argument("--root", default=None, help="dataset folder (default: <data-root>/<dataset>)")
    p.add_argument("--spider-root", default=None,
                   help="spider: alias of --root; variants: Spider folder holding database/")
    p.add_argument("--split", default="dev", choices=["dev", "train"])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out", default=None, help="output JSONL (default: data/examples/<dataset>_<split>[_sv].jsonl)")
    p.add_argument("--sample-values", action="store_true", help="append example values to each column")
    p.add_argument("--data-root", default=None,
                   help="db_path is written relative to this (default: parent of --root)")
    p.add_argument("--check-gold", action="store_true", help="execute every gold_sql; exit 1 if any fail")
    p.add_argument("--drop-bad-gold", action="store_true",
                   help="execute every gold_sql and drop rows that error or time out (training files only)")
    p.add_argument("--gold-timeout", type=float, default=None,
                   help="seconds per gold query (default: 30 for bird, 10 otherwise)")
    args = p.parse_args(argv)

    if args.split not in SPLITS[args.dataset]:
        p.error(f"--dataset {args.dataset} has no split {args.split!r} (choices: {', '.join(SPLITS[args.dataset])})")
    spider_root = Path(args.spider_root) if args.spider_root else None
    root_arg = args.root
    if args.dataset == "spider" and spider_root is not None:
        if root_arg is not None and Path(root_arg) != spider_root:
            p.error("--root and --spider-root disagree for --dataset spider")
        root_arg, spider_root = str(spider_root), None
    elif args.dataset == "bird" and spider_root is not None:
        p.error("--spider-root is not used by --dataset bird")

    if args.data_root:
        data_root = Path(args.data_root)
    elif root_arg:
        data_root = Path(root_arg).parent
    else:
        data_root = default_data_root()
    root = Path(root_arg) if root_arg else data_root / args.dataset
    out = Path(args.out) if args.out else default_out(args.dataset, args.split, args.sample_values)
    timeout_s = args.gold_timeout if args.gold_timeout is not None else default_gold_timeout(args.dataset)

    rows, meta = load_rows(
        args.dataset, root, split=args.split, limit=args.limit,
        sample_values=args.sample_values, data_root=data_root, spider_root=spider_root,
    )

    if args.drop_bad_gold:
        failures = check_gold(rows, str(data_root), timeout_s, progress_every=1000)
        report_failures(failures, len(rows))
        rows, meta = drop_rows(rows, meta, (rid for rid, _ in failures))
        first = ", ".join(rid for rid, _ in failures[:5])
        print(f"dropped {len(failures)} rows with bad gold" + (f" (first: {first})" if failures else ""))

    out.parent.mkdir(parents=True, exist_ok=True)
    mpath = write_rows(rows, meta, out)
    n_dbs = len({r.db_id for r in rows})
    avg_chars = sum(len(r.schema_text) for r in rows) / len(rows) if rows else 0.0
    print(f"wrote {len(rows)} rows to {out}")
    print(f"wrote meta to {mpath}")
    print(f"distinct dbs: {n_dbs}")
    print(f"avg schema_text chars: {avg_chars:.1f}")

    if args.check_gold and not args.drop_bad_gold:
        failures = check_gold(rows, str(data_root), timeout_s, progress_every=1000)
        report_failures(failures, len(rows), show=len(failures))
        if failures:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
