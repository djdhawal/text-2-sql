"""Token lengths of the shared prompt (+ gold SQL) per example file, for choosing max_seq_len.

Usage:
    python scripts/token_lengths.py --tokenizer Qwen/Qwen2.5-Coder-1.5B \
        --files data/examples/*.jsonl [--cutoffs 1024 2048 3072 4096] [--json-out report.json]

For every example file it prints, for prompt+SQL tokens (what training sees):
median, p90, p95, p99, max, and the share of rows longer than each cutoff.
Prompt-only and SQL-only medians are printed too. All Qwen2.5-Coder sizes share
one tokenizer, so the numbers hold for every size of that family.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from t2s.formats import read_examples  # noqa: E402
from t2s.schema import PROMPT_VERSION, build_prompt  # noqa: E402


def percentile(sorted_vals: List[int], q: float) -> int:
    """Nearest-rank percentile of an already sorted list."""
    if not sorted_vals:
        return 0
    k = max(0, min(len(sorted_vals) - 1, int(round(q / 100 * len(sorted_vals) + 0.5)) - 1))
    return sorted_vals[k]


def file_stats(path: Path, tok, cutoffs: List[int]) -> Dict:
    rows = read_examples(path)
    prompts = [build_prompt(r.schema_text, r.question) for r in rows]
    sqls = [r.gold_sql for r in rows]
    p_len = [len(x) for x in tok(prompts, add_special_tokens=False)["input_ids"]]
    s_len = [len(x) + 1 for x in tok(sqls, add_special_tokens=False)["input_ids"]]  # +1 for EOS
    total = sorted(p + s for p, s in zip(p_len, s_len))
    return {
        "file": path.name,
        "rows": len(rows),
        "prompt_median": percentile(sorted(p_len), 50),
        "sql_median": percentile(sorted(s_len), 50),
        "total_median": percentile(total, 50),
        "total_p90": percentile(total, 90),
        "total_p95": percentile(total, 95),
        "total_p99": percentile(total, 99),
        "total_max": total[-1] if total else 0,
        "over": {str(c): sum(1 for t in total if t > c) for c in cutoffs},
    }


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-Coder-1.5B")
    p.add_argument("--files", nargs="+", required=True)
    p.add_argument("--cutoffs", nargs="+", type=int, default=[1024, 2048, 3072, 4096])
    p.add_argument("--json-out", default=None)
    args = p.parse_args(argv)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    files = [Path(f) for f in args.files if not f.endswith(".meta.jsonl")]
    stats = [file_stats(f, tok, args.cutoffs) for f in sorted(files)]

    print(f"tokenizer {args.tokenizer} | prompt {PROMPT_VERSION} | tokens = prompt + gold SQL + EOS")
    head = f"{'file':<30} {'rows':>6} {'prompt':>7} {'sql':>5} {'med':>6} {'p90':>6} {'p95':>6} {'p99':>6} {'max':>7}"
    over = "".join(f" {'>' + str(c):>8}" for c in args.cutoffs)
    print(head + over)
    for s in stats:
        line = (f"{s['file']:<30} {s['rows']:>6} {s['prompt_median']:>7} {s['sql_median']:>5} {s['total_median']:>6} "
                f"{s['total_p90']:>6} {s['total_p95']:>6} {s['total_p99']:>6} {s['total_max']:>7}")
        line += "".join(f" {100 * s['over'][str(c)] / max(1, s['rows']):>7.1f}%" for c in args.cutoffs)
        print(line)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({"tokenizer": args.tokenizer, "prompt_version": PROMPT_VERSION,
                                                   "files": stats}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
