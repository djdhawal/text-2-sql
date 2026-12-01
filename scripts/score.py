"""Quick execution-accuracy scoring of a prediction file against an example file.

Usage:
    python scripts/score.py --examples data/examples/spider_dev.jsonl \
        --preds data/preds/spider_1p5b_plain_spider_dev.jsonl \
        [--data-root data] [--attempt first|best] [--timeout 30] [--gold-timeout 120] \
        [--out per_row.jsonl] [--meta data/examples/spider_dev.meta.jsonl] [--allow-missing-db]

Exits 2 without scoring if any database is missing or unreadable (wrong --data-root or
not downloaded yet), unless --allow-missing-db. Track B's official harness is the
reference; this is for quick checks on the VM.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Hashable, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from t2s.exec_eval import GOLD_TIMEOUT_FACTOR, MissingDatabaseError, ScoreReport, error_kind, score  # noqa: E402
from t2s.formats import read_examples, read_predictions  # noqa: E402

MAX_META_GROUPS = 20  # meta keys with more distinct values (ids, free text) are not broken down
TOP_WORST_DBS = 10


def _pct(correct: int, n: int) -> str:
    return f"{100.0 * correct / n:6.2f}%" if n else "   n/a "


def _print_groups(title: str, groups: Dict[Hashable, Tuple[int, int]], limit: Optional[int] = None) -> None:
    """Print ``group  correct/n  acc``; with ``limit``, only the worst groups."""
    items = list(groups.items())
    if limit is not None:
        items.sort(key=lambda kv: (kv[1][0] / kv[1][1], -kv[1][1], str(kv[0])))
        items = items[:limit]
    else:
        items.sort(key=lambda kv: str(kv[0]))
    print(f"\n{title}")
    width = max((len(str(k)) for k, _ in items), default=0)
    for key, (c, n) in items:
        print(f"  {str(key):<{width}}  {c:>5}/{n:<5} {_pct(c, n)}")


def _read_meta(path: str) -> Dict[str, Dict[str, Any]]:
    """id -> meta dict from a sidecar ``X.meta.jsonl``."""
    out: Dict[str, Dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                d = json.loads(line)
                out[str(d["id"])] = d
    return out


def _meta_breakdowns(report: ScoreReport, meta: Dict[str, Dict[str, Any]]) -> None:
    """Print one breakdown per low-cardinality meta key (e.g. difficulty, dk_type)."""
    keys = sorted({k for d in meta.values() for k in d if k != "id"})
    for key in keys:
        values = {json.dumps(d.get(key)) for d in meta.values()}
        if len(values) > MAX_META_GROUPS:
            continue
        groups = report.by_group(lambda r, key=key: str(meta.get(r["id"], {}).get(key, "(none)")))
        _print_groups(f"by {key}:", groups)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--examples", required=True, help="example JSONL file")
    ap.add_argument("--preds", required=True, help="prediction JSONL file")
    ap.add_argument("--data-root", default=None, help="data root (default: $T2S_DATA_ROOT, else ./data)")
    ap.add_argument("--attempt", choices=("first", "best"), default="first",
                    help="first = attempt 0 only; best = highest attempt per id")
    ap.add_argument("--timeout", type=float, default=30.0, help="seconds per predicted query")
    ap.add_argument("--gold-timeout", type=float, default=None,
                    help=f"seconds per gold query (default {GOLD_TIMEOUT_FACTOR:g}x --timeout)")
    ap.add_argument("--allow-missing-db", action="store_true",
                    help="score the rest when some databases are missing (accuracy is then partial)")
    ap.add_argument("--out", default=None, help="write per-row results as JSONL here")
    ap.add_argument("--meta", default=None, help="sidecar X.meta.jsonl for per-field breakdowns")
    args = ap.parse_args(argv)

    examples = read_examples(args.examples)
    preds = read_predictions(args.preds)
    ids = {ex.id for ex in examples}
    extra = len({p.id for p in preds} - ids)

    def progress(done: int, total: int) -> None:
        if done % 500 == 0:
            print(f"  scored {done}/{total}", file=sys.stderr, flush=True)

    try:
        report = score(examples, preds, args.data_root, args.timeout, args.attempt, progress,
                       gold_timeout_s=args.gold_timeout, allow_missing_db=args.allow_missing_db)
    except MissingDatabaseError as exc:
        print(f"error: {exc}\n(pass --allow-missing-db to score the rest anyway)", file=sys.stderr)
        return 2

    models = sorted({p.model_name for p in preds})
    print(f"examples: {args.examples}")
    print(f"preds:    {args.preds} (model {', '.join(models) or '-'}, attempt={args.attempt})")
    print(f"n={report.n}  gold_error={report.n_gold_error} (timeouts {report.n_gold_timeout})  "
          f"db_missing={report.n_db_missing}  n_scored={report.n_scored}  correct={report.correct}")
    partial = " (PARTIAL: databases missing)" if report.n_db_missing else ""
    print(f"execution accuracy: {_pct(report.correct, report.n_scored).strip()}{partial}")
    if extra:
        print(f"note: {extra} prediction id(s) not in the example file were ignored")
    kinds = Counter(error_kind(r["pred_error"]) for r in report.per_row
                    if r["gold_error"] is None and r["pred_error"] is not None)
    if kinds:
        print("pred errors: " + ", ".join(f"{k}={v}" for k, v in kinds.most_common()))
    gold_kinds = Counter(error_kind(r["gold_error"]) for r in report.per_row if r["gold_error"] is not None)
    if gold_kinds:
        first = next(r for r in report.per_row if r["gold_error"] is not None)
        print("gold errors (excluded): " + ", ".join(f"{k}={v}" for k, v in gold_kinds.most_common())
              + f"; e.g. {first['id']}: {first['gold_error']}")

    db_of = {ex.id: ex.db_id for ex in examples}
    _print_groups(f"worst {TOP_WORST_DBS} db_id:", report.by_group(lambda r: db_of[r["id"]]), TOP_WORST_DBS)
    if args.meta:
        _meta_breakdowns(report, _read_meta(args.meta))

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            for row in report.per_row:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"\nwrote per-row results to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
