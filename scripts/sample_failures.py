"""Error analysis (report section 8): sample failures to label, then count the labels.

Sample (from the repo root):
    python scripts/sample_failures.py sample --rows-dir $SHARED/trained/results_official/rows \
        --preds-dir $SHARED/trained/preds_retry --examples-dir $SHARED/examples \
        --system "spider_bird_1p5b_plain +retry" --out-dir analysis

Takes ``--per-set`` failures (default 20) from each eval set, with a fixed seed, and deals
them out evenly so each track labels the same number from every set. Writes one CSV per
track, ``analysis/errors_<track>.csv``, so nobody edits the same file. A failure is a scored
question (gold SQL ran) the system got wrong.

Count (after labeling):
    python scripts/sample_failures.py tally --out-dir analysis

prints a markdown table of categories x eval sets, and lists unlabeled or unknown labels.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from t2s.formats import read_examples, read_predictions  # noqa: E402

SETS = ["spider_dev", "spider_syn_dev", "spider_realistic_dev", "spider_dk_dev", "bird_dev"]
TRACKS = ["A", "B", "C", "D"]
CATEGORIES = ["wrong table/column", "wrong join", "value mismatch", "aggregation/grouping", "other"]
SEED = 20261204
COLUMNS = ["id", "eval_set", "db_id", "level", "outcome", "question", "evidence", "gold_sql",
           "pred_sql", "pred_error", "category", "notes"]


def rows_file(rows_dir: Path, system: str, eval_set: str) -> Path:
    """evaluate.py writes ``<system>__<set>.rows.jsonl`` with " +retry" spelled "+retry"."""
    return rows_dir / f"{system.replace(' +retry', '+retry').replace('/', '_')}__{eval_set}.rows.jsonl"


def read_jsonl(path: Path) -> List[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def final_sql(preds_dir: Path, model: str, eval_set: str) -> Dict[str, str]:
    """id -> SQL of the highest attempt (what the "+retry" system was scored on)."""
    best: Dict[str, tuple] = {}
    for p in read_predictions(preds_dir / f"{model}_{eval_set}.jsonl"):
        if p.id not in best or p.attempt > best[p.id][0]:
            best[p.id] = (p.attempt, p.pred_sql)
    return {i: sql for i, (_, sql) in best.items()}


def outcome(row: dict) -> str:
    err = row.get("pred_error")
    if err is None:
        return "wrong result"
    for key in ("no such column", "no such table", "ambiguous column", "syntax error", "timeout"):
        if key in err:
            return key
    return "other SQL error"


def sample(args: argparse.Namespace) -> int:
    rows_dir, preds_dir, ex_dir = Path(args.rows_dir), Path(args.preds_dir), Path(args.examples_dir)
    model = args.system.replace(" +retry", "")
    if args.per_set % len(TRACKS):
        print(f"error: --per-set must be a multiple of {len(TRACKS)}", file=sys.stderr)
        return 1
    rng = random.Random(args.seed)
    per_track: Dict[str, List[dict]] = {t: [] for t in TRACKS}
    for s in SETS:
        rows = [r for r in read_jsonl(rows_file(rows_dir, args.system, s))
                if r.get("gold_error") is None and not r["correct"]]
        examples = {ex.id: ex for ex in read_examples(ex_dir / f"{s}.jsonl")}
        meta_path = ex_dir / f"{s}.meta.jsonl"
        meta = {str(d["id"]): d for d in read_jsonl(meta_path)} if meta_path.is_file() else {}
        sql = final_sql(preds_dir, model, s)
        rows.sort(key=lambda r: r["id"])  # independent of file order
        picked = rng.sample(rows, args.per_set)
        print(f"{s}: {len(rows)} failures, sampled {len(picked)}", file=sys.stderr)
        for k, r in enumerate(picked):
            ex = examples[r["id"]]
            per_track[TRACKS[k % len(TRACKS)]].append({
                "id": r["id"], "eval_set": s, "db_id": ex.db_id, "level": r.get("level", ""),
                "outcome": outcome(r), "question": ex.question,
                "evidence": meta.get(r["id"], {}).get("evidence", ""),
                "gold_sql": ex.gold_sql, "pred_sql": sql.get(r["id"], ""),
                "pred_error": r.get("pred_error") or "", "category": "", "notes": "",
            })
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for t, items in per_track.items():
        with open(out / f"errors_{t}.csv", "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(items)
    print(f"wrote {', '.join(f'errors_{t}.csv' for t in TRACKS)} to {out} "
          f"({len(per_track['A'])} each, seed {args.seed})", file=sys.stderr)
    return 0


def tally(args: argparse.Namespace) -> int:
    counts: Counter = Counter()
    problems: List[str] = []
    for t in TRACKS:
        path = Path(args.out_dir) / f"errors_{t}.csv"
        if not path.is_file():
            problems.append(f"{path.name}: missing")
            continue
        with open(path, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                cat = row["category"].strip().lower()
                if cat not in CATEGORIES:
                    problems.append(f"{path.name} {row['id']}: category {row['category']!r}")
                    continue
                counts[(cat, row["eval_set"])] += 1
    header = ["Category"] + SETS + ["all"]
    lines = ["| " + " | ".join(header) + " |", "| --- |" + " ---: |" * (len(header) - 1)]
    for c in CATEGORIES:
        cells = [str(counts[(c, s)]) for s in SETS]
        lines.append(f"| {c} | " + " | ".join(cells) + f" | {sum(counts[(c, s)] for s in SETS)} |")
    print("\n".join(lines))
    if problems:
        print(f"\n{len(problems)} row(s) not counted:", *problems, sep="\n  ", file=sys.stderr)
    return 1 if problems else 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--rows-dir", required=True, help="evaluate.py's rows/ folder")
    s.add_argument("--preds-dir", required=True, help="prediction files the system was scored on")
    s.add_argument("--examples-dir", required=True, help="folder with <set>.jsonl (+ .meta.jsonl)")
    s.add_argument("--system", default="spider_bird_1p5b_plain +retry")
    s.add_argument("--per-set", type=int, default=20)
    s.add_argument("--seed", type=int, default=SEED)
    s.add_argument("--out-dir", default="analysis")
    t = sub.add_parser("tally")
    t.add_argument("--out-dir", default="analysis")
    args = ap.parse_args(argv)
    return sample(args) if args.cmd == "sample" else tally(args)


if __name__ == "__main__":
    sys.exit(main())
