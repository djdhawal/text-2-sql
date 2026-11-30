"""Write a prediction file whose pred_sql is the gold SQL (Track B sanity check).

Usage:
    python scripts/make_gold_as_pred.py --examples data/spider_dev_100.jsonl \
        --out data/preds/gold_as_pred.jsonl
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from t2s.formats import PredictionRow, read_examples, write_predictions  # noqa: E402


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--examples", required=True, help="example JSONL file")
    ap.add_argument("--out", required=True, help="prediction JSONL file to write")
    args = ap.parse_args(argv)

    examples = read_examples(args.examples)
    preds = [
        PredictionRow(id=ex.id, pred_sql=ex.gold_sql, model_name="gold", attempt=0)
        for ex in examples
    ]
    write_predictions(preds, args.out)
    print(f"wrote {len(preds)} predictions to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
