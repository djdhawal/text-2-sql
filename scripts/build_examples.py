"""Build an example JSONL file (see docs/formats.md).

Usage:
    python scripts/build_examples.py --dataset spider --spider-root PATH \
        --split dev --limit 100 --out data/spider_dev_100.jsonl \
        [--sample-values] [--data-root PATH] [--check-gold]
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from t2s.formats import ExampleRow, resolve_db_path, write_examples  # noqa: E402
from t2s.loaders.spider import load_spider  # noqa: E402

GOLD_TIMEOUT_S = 10.0


def run_sql(db_file: Path, sql: str, timeout_s: float = GOLD_TIMEOUT_S) -> list:
    """Execute ``sql`` read-only against ``db_file``; abort after ``timeout_s`` seconds."""
    conn = sqlite3.connect(db_file.resolve().as_uri() + "?mode=ro", uri=True)
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    deadline = time.monotonic() + timeout_s
    conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


def check_gold(rows: List[ExampleRow], data_root: Optional[str]) -> List[Tuple[str, str]]:
    """Execute every gold query; return ``(id, error)`` for each failure."""
    failures: List[Tuple[str, str]] = []
    for row in rows:
        try:
            run_sql(resolve_db_path(row.db_path, data_root), row.gold_sql)
        except Exception as e:  # any failure (syntax, timeout, missing db) counts
            failures.append((row.id, f"{type(e).__name__}: {e}"))
    return failures


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["spider"], required=True)
    p.add_argument("--spider-root", required=True, help="folder holding dev.json and database/")
    p.add_argument("--split", default="dev", choices=["dev", "train"])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--sample-values", action="store_true", help="append example values to each column")
    p.add_argument("--data-root", default=None, help="db_path is written relative to this (default: parent of --spider-root)")
    p.add_argument("--check-gold", action="store_true", help="execute every gold_sql; exit 1 if any fail")
    args = p.parse_args(argv)

    data_root = args.data_root or str(Path(args.spider_root).parent)
    rows = load_spider(
        args.spider_root,
        split=args.split,
        limit=args.limit,
        sample_values=args.sample_values,
        data_root=data_root,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_examples(rows, out)

    n_dbs = len({r.db_id for r in rows})
    avg_chars = sum(len(r.schema_text) for r in rows) / len(rows) if rows else 0.0
    print(f"wrote {len(rows)} rows to {out}")
    print(f"distinct dbs: {n_dbs}")
    print(f"avg schema_text chars: {avg_chars:.1f}")

    if args.check_gold:
        failures = check_gold(rows, data_root)
        print(f"gold SQL ran OK: {len(rows) - len(failures)}/{len(rows)}")
        for row_id, err in failures:
            print(f"  FAIL {row_id}: {err}")
        if failures:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
