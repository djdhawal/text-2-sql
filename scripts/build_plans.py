"""Write query-plan files (format plan-v1) for example files, one plan per gold SQL.

For each example file X.jsonl this writes X.plan.jsonl with lines {"id", "plan"}, only
for rows whose gold SQL sqlglot could plan (see t2s/plan.py), and prints the coverage
and the most common failure reasons.

Usage:
    python scripts/build_plans.py --examples data/examples/spider_train.jsonl \
        data/examples/spider_dev.jsonl [--data-root data]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from t2s.formats import read_examples, resolve_db_path  # noqa: E402
from t2s.plan import Schema, schema_from_sqlite, try_sql_to_plan  # noqa: E402

TOP_REASONS = 8


def plan_path(example_file: Union[str, Path], suffix: str = ".plan.jsonl") -> Path:
    """X.jsonl -> X<suffix> (X.plan.jsonl by default)."""
    path = Path(example_file)
    name = path.name[: -len(".jsonl")] if path.name.endswith(".jsonl") else path.name
    return path.with_name(name + suffix)


def failure_reason(error: str, n_words: int = 8) -> str:
    """Group errors: the exception class plus the first words, with quoted names masked."""
    masked = re.sub(r"'[^']*'|\"[^\"]*\"|`[^`]*`", "'_'", error)
    masked = re.sub(r"\S+\.(sqlite|db)\b\S*", "<db file>", masked)
    masked = re.sub(r"\. Line: \d+, Col: \d+.*", "", masked)
    return " ".join(masked.split()[:n_words])


def build_file(
    example_file: Union[str, Path],
    out_file: Union[str, Path],
    data_root: Optional[str],
    schemas: Dict[Path, Union[Schema, str]],
) -> Tuple[int, int, Counter]:
    """Plan every example in one file; returns (planned, total, failure reasons)."""
    examples = read_examples(example_file)
    reasons: Counter = Counter()
    records = []
    for ex in examples:
        db_file = resolve_db_path(ex.db_path, data_root=data_root)
        if db_file not in schemas:
            try:
                schemas[db_file] = schema_from_sqlite(db_file)
            except (OSError, ValueError) as exc:
                schemas[db_file] = f"{type(exc).__name__}: {exc}"
        schema = schemas[db_file]
        if isinstance(schema, str):  # the database could not be read
            reasons[failure_reason(schema)] += 1
            continue
        plan, error = try_sql_to_plan(ex.gold_sql, schema)
        if plan is None:
            reasons[failure_reason(error or "unknown")] += 1
            continue
        records.append({"id": ex.id, "plan": plan})

    out = Path(out_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return len(records), len(examples), reasons


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--examples", nargs="+", required=True, help="example JSONL file(s)")
    ap.add_argument("--data-root", default=None, help="data root for db_path (default: "
                    "$T2S_DATA_ROOT, else ./data)")
    ap.add_argument("--out-suffix", default=".plan.jsonl",
                    help="X.jsonl -> X<suffix> (default .plan.jsonl)")
    args = ap.parse_args(argv)

    schemas: Dict[Path, Union[Schema, str]] = {}
    for example_file in args.examples:
        out = plan_path(example_file, args.out_suffix)
        planned, total, reasons = build_file(example_file, out, args.data_root, schemas)
        pct = 100.0 * planned / total if total else 0.0
        print(f"{example_file}: planned {planned}/{total} ({pct:.1f}%) -> {out}")
        for reason, n in reasons.most_common(TOP_REASONS):
            print(f"  {n:6d}  {reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
