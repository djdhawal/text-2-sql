"""Paired comparison of two models' per-question results (exact two-sided McNemar test).

Usage (from the repo root, after scripts/score.py --out preds/<model>_<set>.rows.jsonl):
    python scripts/compare_models.py base_fp16:spider_1p5b_plain spider_1p5b_plain:spider_1p5b_sv

For each eval set it counts questions only model B gets right and only model A gets right;
rows where either model's gold query failed are excluded. The test covers question-sampling
noise only, not run-to-run (seed) variation.
"""
import json, math, sys

def load(path):
    return {r["id"]: r for r in map(json.loads, open(path))}

def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    p = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * p)

SETS = ["spider_dev", "spider_syn_dev", "spider_realistic_dev", "spider_dk_dev"]
pairs = [p.split(":") for p in sys.argv[1:]]
for a, b in pairs:
    print(f"== {a}  vs  {b}")
    for s in SETS:
        try:
            A, B = load(f"preds/{a}_{s}.rows.jsonl"), load(f"preds/{b}_{s}.rows.jsonl")
        except FileNotFoundError:
            print(f"  {s:<22} (missing)")
            continue
        ids = [i for i in A if i in B and not A[i].get("gold_error") and not B[i].get("gold_error")]
        only_b = sum(1 for i in ids if B[i]["correct"] and not A[i]["correct"])
        only_a = sum(1 for i in ids if A[i]["correct"] and not B[i]["correct"])
        print(f"  {s:<22} n={len(ids):>4}  B-only right {only_b:>3}  A-only right {only_a:>3}  "
              f"net {only_b - only_a:+4d}  p={mcnemar(only_b, only_a):.4f}")
