"""Check training example files against evaluation example files for leakage.

Usage:
    python scripts/check_leakage.py --train data/examples/spider_train.jsonl \
        data/examples/bird_train.jsonl --eval data/examples/spider_dev.jsonl \
        data/examples/bird_dev.jsonl [--threshold 0.9] [--data-root data] \
        [--write-clean data/examples/train_clean.jsonl]

Exit 1 if any evaluation database appears in the --train files (same db_id, same
schema or similar schema; see t2s/leakage.py). Near-duplicate questions alone are
reported with exit 0. --write-clean writes the train rows (union of all --train
files, first row per id) minus every row on an overlapping train database and
every near-duplicate train row, plus a filtered X.meta.jsonl when any input
sidecar meta file exists. The exit code still describes the inputs; the clean
file has no overlap by construction. On the full data expect overlaps (e.g.
Spider train formula_1 ~ BIRD dev formula_1), so train on the clean file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from t2s.formats import ExampleRow, read_examples, write_examples  # noqa: E402
from t2s.leakage import check_leakage, format_summary, leaky_train_ids  # noqa: E402


def meta_path(path: Path) -> Path:
    """``X.jsonl`` -> ``X.meta.jsonl`` (sidecar metadata, docs/formats.md)."""
    name = path.name[: -len(".jsonl")] if path.name.endswith(".jsonl") else path.name
    return path.with_name(name + ".meta.jsonl")


def _read_meta(path: Path) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                d = json.loads(line)
                out.setdefault(d["id"], d)
    return out


def write_clean(train_files: List[Path], drop_ids: set, out: Path) -> int:
    """Write the union of train rows minus ``drop_ids``; return the number written."""
    rows: List[ExampleRow] = []
    metas: Dict[str, dict] = {}
    any_meta = False
    seen: set = set()
    for f in train_files:
        mp = meta_path(f)
        if mp.is_file():
            any_meta = True
            for k, v in _read_meta(mp).items():
                metas.setdefault(k, v)
        for r in read_examples(f):
            if r.id not in seen and r.id not in drop_ids:
                seen.add(r.id)
                rows.append(r)
    write_examples(rows, out)
    if any_meta:
        with meta_path(out).open("w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps(metas.get(r.id, {"id": r.id}), ensure_ascii=False) + "\n")
    return len(rows)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", nargs="+", required=True, type=Path, help="training example files")
    p.add_argument("--eval", nargs="+", required=True, type=Path, help="evaluation example files")
    p.add_argument("--threshold", type=float, default=0.9, help="token-set Jaccard for a near-duplicate")
    p.add_argument("--data-root", default=None, help="also flag train/eval rows whose db_path is the same file")
    p.add_argument("--write-clean", type=Path, default=None,
                   help="write train rows minus overlapping-db rows and near-duplicates here")
    args = p.parse_args(argv)

    train = [r for f in args.train for r in read_examples(f)]
    eval_ = [r for f in args.eval for r in read_examples(f)]
    report = check_leakage(train, eval_, data_root=args.data_root, near_dup_threshold=args.threshold)
    print(format_summary(report, train, eval_))

    if args.write_clean is not None:
        drop = leaky_train_ids(report, train)
        n = write_clean(args.train, drop, args.write_clean)
        print(f"wrote {n} clean train rows to {args.write_clean} "
              f"(dropped {len(drop)} rows on an overlapping database or with a near-duplicate question)")

    if report.db_overlap:
        print(f"FAIL: {len(report.db_overlap)} evaluation database(s) appear in training")
        return 1
    print("OK: no evaluation database appears in training")
    return 0


if __name__ == "__main__":
    sys.exit(main())
