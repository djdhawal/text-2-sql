"""Build every example file whose raw dataset is present, then run the leakage check.

Usage:
    python scripts/build_all.py [--data-root data] [--out-dir data/examples]
        [--only spider bird_dev ...] [--skip-sv] [--keep-bad-gold-train]
    python scripts/build_all.py --clean-only --data-root DIR --out-dir DIR/examples

For each (dataset, split) below whose raw files exist under --data-root it writes
<out-dir>/<dataset>_<split>.jsonl and <dataset>_<split>_sv.jsonl, each with a
.meta.jsonl sidecar. Eval sets keep every row (gold failures are only reported);
train sets drop rows whose gold SQL errors or times out (unless --keep-bad-gold-train).
Gold SQL runs once per (dataset, split); the _sv file drops the same ids.
Then the leakage check (t2s/leakage.py) runs on all plain train files vs all plain
eval files. Spider and BIRD share some databases (e.g. Spider train formula_1 is
BIRD dev formula_1), so by default every train file (plain and _sv) is then
rewritten without the rows on an overlapping database and without near-duplicate
questions, and the check is run again on the result (--keep-leaky-train skips this).
--clean-only skips building and only runs the leakage check and cleaning on the example
files already in --out-dir (for re-cleaning after a leakage-check fix; no raw data needed).
Exit code 1 if a build failed or a train file still shares a database with an eval file.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Set, Tuple

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS.parent))
sys.path.insert(0, str(SCRIPTS))

import build_examples as be  # noqa: E402
from t2s.formats import ExampleRow, read_examples  # noqa: E402
from t2s.leakage import LeakageReport, check_leakage, format_summary, leaky_train_ids  # noqa: E402


class Job(NamedTuple):
    dataset: str
    split: str
    kind: str  # "train" or "eval"
    raw_file: str  # relative to the data root; its presence means the dataset is downloaded


JOBS: Tuple[Job, ...] = (
    Job("spider", "dev", "eval", "spider/dev.json"),
    Job("spider", "train", "train", "spider/train_spider.json"),
    Job("bird", "dev", "eval", "bird/dev/dev.json"),
    Job("bird", "train", "train", "bird/train/train.json"),
    Job("spider_syn", "dev", "eval", "spider_syn/dev.json"),
    Job("spider_realistic", "dev", "eval", "spider_realistic/spider-realistic.json"),
    Job("spider_dk", "dev", "eval", "spider_dk/Spider-DK.json"),
)


class Built(NamedTuple):
    file: Path
    rows: int
    dbs: int
    gold: str  # "ok/total"


def _name(job: Job) -> str:
    return f"{job.dataset}_{job.split}"


def _missing(job: Job, data_root: Path) -> Optional[str]:
    """Return why ``job`` cannot run (raw files absent), or None if it can."""
    if not (data_root / job.raw_file).is_file():
        return f"{data_root / job.raw_file} not found"
    if job.dataset in be.VARIANTS and not (data_root / "spider" / "database").is_dir():
        return f"{data_root / 'spider' / 'database'} not found (variants use Spider's databases)"
    return None


def build_job(
    job: Job, data_root: Path, out_dir: Path, skip_sv: bool, drop_bad: bool,
    limit: Optional[int], gold_timeout: Optional[float],
) -> List[Built]:
    """Build the plain (and _sv) file for one job; return one ``Built`` per file written."""
    root = data_root / job.dataset
    timeout_s = gold_timeout if gold_timeout is not None else be.default_gold_timeout(job.dataset)
    rows, meta = be.load_rows(job.dataset, root, job.split, limit=limit, data_root=data_root)
    print(f"  loaded {len(rows)} rows; executing gold SQL (timeout {timeout_s:g}s)", flush=True)
    failures = be.check_gold(rows, str(data_root), timeout_s, progress_every=1000)
    be.report_failures(failures, len(rows), indent="  ")
    total, bad_ids = len(rows), [rid for rid, _ in failures]
    gold = f"{total - len(failures)}/{total}"
    drop = drop_bad and job.kind == "train"
    if drop and bad_ids:
        rows, meta = be.drop_rows(rows, meta, bad_ids)
        print(f"  dropped {len(bad_ids)} train rows with bad gold (first: {', '.join(bad_ids[:5])})")

    built = []
    out = out_dir / f"{_name(job)}.jsonl"
    be.write_rows(rows, meta, out)
    built.append(Built(out, len(rows), len({r.db_id for r in rows}), gold))
    if not skip_sv:
        rows, meta = be.load_rows(job.dataset, root, job.split, limit=limit, sample_values=True, data_root=data_root)
        if drop:
            rows, meta = be.drop_rows(rows, meta, bad_ids)
        out = out_dir / f"{_name(job)}_sv.jsonl"
        be.write_rows(rows, meta, out)
        built.append(Built(out, len(rows), len({r.db_id for r in rows}), gold))
    for b in built:
        print(f"  wrote {b.rows} rows to {b.file} (+ .meta.jsonl)")
    return built


def _read_meta(path: Path) -> be.Meta:
    meta_file = be.meta_path_for(path)
    if not meta_file.is_file():
        return [{"id": r.id} for r in read_examples(path)]
    return [json.loads(line) for line in meta_file.read_text(encoding="utf-8").splitlines() if line.strip()]


def _check(train: List[Path], evals: List[Path], threshold: float, data_root: Path) -> Tuple[LeakageReport, List[ExampleRow]]:
    train_rows = [r for f in train for r in read_examples(f)]
    eval_rows = [r for f in evals for r in read_examples(f)]
    report = check_leakage(train_rows, eval_rows, data_root=str(data_root), near_dup_threshold=threshold)
    print(format_summary(report, train_rows, eval_rows), flush=True)
    return report, train_rows


def run_leakage(out_dir: Path, threshold: float, data_root: Path, clean: bool) -> Tuple[Optional[int], Dict[Path, Built]]:
    """Check plain train files vs plain eval files in ``out_dir``; with ``clean``, drop leaking train rows.

    Returns (exit code or None if skipped, {train file: new Built} for every file rewritten).
    """
    train = [f for j in JOBS if j.kind == "train" for f in [out_dir / f"{_name(j)}.jsonl"] if f.is_file()]
    evals = [f for j in JOBS if j.kind == "eval" for f in [out_dir / f"{_name(j)}.jsonl"] if f.is_file()]
    if not train or not evals:
        print("leakage check skipped: need at least one train and one eval file")
        return None, {}
    report, train_rows = _check(train, evals, threshold, data_root)
    if not clean or not (report.db_overlap or report.near_dups):
        return (1 if report.db_overlap else 0), {}

    drop = leaky_train_ids(report, train_rows)
    bad_dbs = sorted({t for t, _e, _w in report.db_overlap})
    print(f"\nremoving {len(drop)} train rows: databases {', '.join(bad_dbs) or 'none'} "
          f"+ {len(report.near_dup_train_ids)} near-duplicate questions")
    rewritten: Dict[Path, Built] = {}
    for f in train:
        for path in (f, f.with_name(f.stem + "_sv.jsonl")):
            if not path.is_file():
                continue
            rows, meta = be.drop_rows(read_examples(path), _read_meta(path), drop)
            be.write_rows(rows, meta, path)
            rewritten[path] = Built(path, len(rows), len({r.db_id for r in rows}), "")
            print(f"  {path.name}: {len(rows)} rows left")
    print("\n== leakage check after cleaning", flush=True)
    report, _ = _check(train, evals, threshold, data_root)
    return (1 if report.db_overlap else 0), rewritten


def print_table(built: List[Built]) -> None:
    """Print file, rows, distinct dbs, MB and gold OK/total for every file written."""
    header = ("file", "rows", "dbs", "MB", "gold OK/total")
    lines = [(b.file.name, str(b.rows), str(b.dbs), f"{b.file.stat().st_size / 1e6:.1f}", b.gold) for b in built]
    widths = [max(len(r[i]) for r in [header, *lines]) for i in range(len(header))]
    for r in [header, tuple("-" * w for w in widths), *lines]:
        print("  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(r, widths))))


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=None, help="raw data root (default: $T2S_DATA_ROOT or ./data)")
    p.add_argument("--out-dir", default="data/examples", help="where to write example files (default: data/examples)")
    p.add_argument("--only", nargs="+", default=None, metavar="NAME",
                   help="dataset names (bird) or dataset_split names (spider_train) to build")
    p.add_argument("--skip-sv", action="store_true", help="do not build the _sv (sample values) files")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--drop-bad-gold-train", dest="drop_bad", action="store_true", default=True,
                   help="drop train rows whose gold SQL fails (default)")
    g.add_argument("--keep-bad-gold-train", dest="drop_bad", action="store_false",
                   help="keep every train row")
    p.add_argument("--gold-timeout", type=float, default=None, help="seconds per gold query (default: 30 bird, 10 others)")
    p.add_argument("--threshold", type=float, default=0.9, help="near-duplicate Jaccard threshold for the leakage check")
    p.add_argument("--keep-leaky-train", dest="clean_train", action="store_false",
                   help="do not remove train rows on overlapping databases or with near-duplicate questions")
    p.add_argument("--limit", type=int, default=None, help="only the first N rows per split (smoke tests)")
    p.add_argument("--clean-only", action="store_true",
                   help="do not build: only check and clean the example files already in --out-dir")
    args = p.parse_args(argv)

    data_root = Path(args.data_root) if args.data_root else be.default_data_root()
    out_dir = Path(args.out_dir)
    valid: Set[str] = {j.dataset for j in JOBS} | {_name(j) for j in JOBS}
    if args.only:
        unknown = sorted(set(args.only) - valid)
        if unknown:
            p.error(f"unknown --only name(s): {', '.join(unknown)}; choose from {', '.join(sorted(valid))}")
    jobs = [j for j in JOBS if not args.only or j.dataset in args.only or _name(j) in args.only]

    if args.clean_only:
        print(f"== leakage check (train vs eval) on existing files in {out_dir}", flush=True)
        leak_rc, rewritten = run_leakage(out_dir, args.threshold, data_root, args.clean_train)
        if leak_rc is None:
            return 1
        if leak_rc:
            print("LEAKAGE: an evaluation database appears in training (see the leakage report above)")
        elif rewritten:
            print("train files cleaned: no evaluation database or near-duplicate question left in training")
        else:
            print("nothing to clean: no evaluation database or near-duplicate question in training")
        return leak_rc

    built: List[Built] = []
    errors: List[str] = []
    for job in jobs:
        print(f"== {_name(job)} ({job.kind})", flush=True)
        why = _missing(job, data_root)
        if why:
            print(f"  SKIP {_name(job)}: raw dataset missing: {why}")
            continue
        start = time.monotonic()
        try:
            built += build_job(job, data_root, out_dir, args.skip_sv, args.drop_bad, args.limit, args.gold_timeout)
        except Exception as e:  # keep going so one broken dataset does not block the others
            errors.append(_name(job))
            print(f"  ERROR {_name(job)}: {type(e).__name__}: {e}")
        print(f"  ({time.monotonic() - start:.0f}s)", flush=True)

    print("\n== leakage check (train vs eval)", flush=True)
    leak_rc, rewritten = run_leakage(out_dir, args.threshold, data_root, args.clean_train)
    built = [b._replace(rows=rewritten[b.file].rows, dbs=rewritten[b.file].dbs) if b.file in rewritten else b
             for b in built]

    print("\n== summary")
    if built:
        print_table(built)
    else:
        print("no files written")
    if errors:
        print(f"FAILED: {', '.join(errors)}")
    if leak_rc:
        print("LEAKAGE: an evaluation database appears in training (see the leakage report above)")
    elif leak_rc == 0 and rewritten:
        print("train files cleaned: no evaluation database or near-duplicate question left in training")
    return 1 if errors or leak_rc else 0


if __name__ == "__main__":
    sys.exit(main())
