"""Paired comparison of two models' per-question results (exact two-sided McNemar test).

Usage (from the repo root):
    # Track B's harness output (scripts/evaluate.py --out-dir results)
    python scripts/compare_models.py --rows-dir results/rows base_fp16:spider_1p5b_plain
    # Track A's quick scorer (scripts/score.py --out preds/<model>_<set>.rows.jsonl)
    python scripts/compare_models.py base_fp16:spider_1p5b_plain spider_1p5b_plain:spider_1p5b_sv

It reads `<rows-dir>/<model>__<set>.rows.jsonl` (evaluate.py) or `<rows-dir>/<model>_<set>.rows.jsonl`
(score.py). For each eval set it counts questions only model B gets right and only model A gets
right; rows where either model's gold query failed are excluded. The test covers question-sampling
noise only, not run-to-run (seed) variation.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional

SETS = ["spider_dev", "spider_syn_dev", "spider_realistic_dev", "spider_dk_dev", "bird_dev"]


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value from the two discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    p = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * p)


def find_rows(rows_dir: Path, model: str, eval_set: str) -> Optional[Path]:
    """The per-question file for (model, set): evaluate.py naming first, then score.py naming."""
    for name in (f"{model}__{eval_set}.rows.jsonl", f"{model}_{eval_set}.rows.jsonl"):
        if (rows_dir / name).is_file():
            return rows_dir / name
    return None


def load(path: Path) -> Dict[str, dict]:
    with open(path, encoding="utf-8") as fh:
        return {r["id"]: r for r in map(json.loads, fh)}


def compare(a: Dict[str, dict], b: Dict[str, dict]) -> dict:
    ids = [i for i in a if i in b and not a[i].get("gold_error") and not b[i].get("gold_error")]
    only_b = sum(1 for i in ids if b[i]["correct"] and not a[i]["correct"])
    only_a = sum(1 for i in ids if a[i]["correct"] and not b[i]["correct"])
    return {"n": len(ids), "only_b": only_b, "only_a": only_a, "p": mcnemar(only_b, only_a)}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pairs", nargs="+", help="model pairs as A:B (B is the candidate)")
    ap.add_argument("--rows-dir", default="preds", help="folder with the per-question .rows.jsonl files")
    ap.add_argument("--sets", nargs="+", default=SETS, help="eval sets to compare")
    args = ap.parse_args(argv)

    rows_dir = Path(args.rows_dir)
    for pair in args.pairs:
        if pair.count(":") != 1:
            ap.error(f"expected A:B, got {pair!r}")
        a, b = pair.split(":")
        print(f"== {a}  vs  {b}")
        for s in args.sets:
            fa, fb = find_rows(rows_dir, a, s), find_rows(rows_dir, b, s)
            if fa is None or fb is None:
                print(f"  {s:<22} (missing)")
                continue
            r = compare(load(fa), load(fb))
            print(f"  {s:<22} n={r['n']:>4}  B-only right {r['only_b']:>3}  A-only right {r['only_a']:>3}  "
                  f"net {r['only_b'] - r['only_a']:+4d}  p={r['p']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
