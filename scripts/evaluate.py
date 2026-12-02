"""Official evaluation (Track B): prediction files -> the results table.

Usage (from the repo root):
    python scripts/evaluate.py --preds $SHARED/trained/preds --examples-dir $SHARED/examples \
        --data-root $SHARED --out-dir results

    # one file against one example file
    python scripts/evaluate.py --preds data/preds/gold_as_pred.jsonl \
        --examples data/spider_dev_100.jsonl --out-dir results/sanity

``--preds`` takes files and/or folders (every ``*.jsonl`` in them). A prediction file
named ``<model>_<set>.jsonl`` is scored on eval set ``<set>``, e.g.
``spider_1p5b_plain_bird_dev.jsonl`` is model ``spider_1p5b_plain`` on ``bird_dev``; a
``_sv`` suffix on the set is accepted (``x_spider_dev_sv.jsonl``), since ``_sv`` files
have the same ids and gold SQL. If only one eval set is given, every file is scored on it
and the model is the file's ``model_name``. A file with retries (``attempt`` > 0) gives
two systems: ``<model>`` (attempt 0) and ``<model> +retry`` (highest attempt per id).

Writes to ``--out-dir``:
    results.md                  main table, breakdowns, errors, retry effect, notes
    results.json                every number in results.md
    rows/<system>__<set>.rows.jsonl   per-question results (error analysis, compare_models.py)

The scoring rule is in ``t2s/evaluation.py``. Exit code 2 if a database is missing.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from t2s.evaluation import EvalConfig, MissingDatabaseError, SystemResult, evaluate, select_attempt  # noqa: E402
from t2s.formats import ExampleRow, PredictionRow, read_examples, read_predictions  # noqa: E402
from t2s.hardness import LEVELS, hardness  # noqa: E402

SET_ORDER = ["spider_dev", "spider_syn_dev", "spider_realistic_dev", "spider_dk_dev", "bird_dev"]
SET_LABELS = {
    "spider_dev": "Spider dev", "spider_syn_dev": "Spider-Syn", "spider_realistic_dev": "Spider-Realistic",
    "spider_dk_dev": "Spider-DK", "bird_dev": "BIRD dev",
}
SPIDER_SOURCES = {"spider", "spider_syn", "spider_realistic", "spider_dk"}
BIRD_LEVELS = ("simple", "moderate", "challenging")
RETRY_SUFFIX = " +retry"


# --------------------------------------------------------------------------- inputs

def _set_name(path: Path) -> str:
    """Eval-set name of an example file: stem without a trailing ``_sv``."""
    stem = path.name[: -len(".jsonl")]
    return stem[:-3] if stem.endswith("_sv") else stem


def find_example_files(examples_dir: Optional[str], explicit: List[str]) -> Dict[str, Path]:
    """set name -> example file (plain preferred over ``_sv``)."""
    files: List[Path] = [Path(p) for p in explicit]
    if examples_dir:
        files += sorted(p for p in Path(examples_dir).glob("*.jsonl")
                        if not p.name.endswith(".meta.jsonl") and "_train" not in p.name)
    out: Dict[str, Path] = {}
    for p in files:
        name = _set_name(p) if p.name != "spider_dev_100.jsonl" else "spider_dev_100"
        if name not in out or out[name].name.endswith("_sv.jsonl"):
            out[name] = p
    return out


def find_pred_files(paths: List[str]) -> List[Path]:
    out: List[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(q for q in p.glob("*.jsonl")
                        if not q.name.endswith((".rows.jsonl", ".raw.jsonl", ".meta.jsonl")))
        elif p.is_file():
            out.append(p)
        else:
            raise FileNotFoundError(f"--preds: no such file or folder: {p}")
    return out


def match_pred_file(path: Path, sets: List[str]) -> Optional[Tuple[str, str]]:
    """``(model, set)`` from ``<model>_<set>[_sv].jsonl``, longest set name first."""
    stem = path.name[: -len(".jsonl")]
    for s in sorted(sets, key=len, reverse=True):
        for suffix in (f"_{s}_sv", f"_{s}"):
            if stem.endswith(suffix) and len(stem) > len(suffix):
                return stem[: -len(suffix)], s
    return None


def read_meta(example_file: Path) -> Dict[str, Dict[str, Any]]:
    meta_file = example_file.with_name(example_file.name[: -len(".jsonl")] + ".meta.jsonl")
    if not meta_file.is_file():
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    with open(meta_file, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                d = json.loads(line)
                out[str(d["id"])] = d
    return out


def row_extras(examples: List[ExampleRow], meta: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Per-example breakdown fields: ``level`` (Spider hardness / BIRD difficulty), ``dk_type``."""
    out: Dict[str, Dict[str, Any]] = {}
    for ex in examples:
        m = meta.get(ex.id, {})
        d: Dict[str, Any] = {}
        if ex.source in SPIDER_SOURCES:
            d["level"] = hardness(ex.gold_sql)
        elif "difficulty" in m:
            d["level"] = m["difficulty"]
        if "dk_type" in m:
            d["dk_type"] = m["dk_type"]
        out[ex.id] = d
    return out


# --------------------------------------------------------------------------- error categories

_ERROR_PATTERNS = [
    ("no such column", re.compile(r"no such column", re.I)),
    ("no such table", re.compile(r"no such table", re.I)),
    ("ambiguous column", re.compile(r"ambiguous column", re.I)),
    ("no such function", re.compile(r"no such function", re.I)),
    ("syntax error", re.compile(r"syntax error|incomplete input|unrecognized token", re.I)),
    ("aggregate misuse", re.compile(r"misuse of aggregate|aggregate functions are not allowed", re.I)),
]


def outcome(row: Dict[str, Any]) -> str:
    """One label per scored row: correct, wrong result, or the kind of failure."""
    if row["correct"]:
        return "correct"
    err = row["pred_error"]
    if err is None:
        return "wrong result"
    if err in ("timeout", "missing", "empty", "too_many_rows"):
        return err.replace("_", " ")
    for label, pat in _ERROR_PATTERNS:
        if pat.search(err):
            return label
    return "other SQL error"


# --------------------------------------------------------------------------- report

def pct(c: int, n: int) -> str:
    return f"{100.0 * c / n:.1f}" if n else "-"


def md_table(header: List[str], rows: List[List[str]], right_from: int = 1) -> List[str]:
    align = ["---"] * right_from + ["---:"] * (len(header) - right_from)
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return lines


def ordered_sets(sets) -> List[str]:
    known = [s for s in SET_ORDER if s in sets]
    return known + sorted(s for s in sets if s not in SET_ORDER)


def build_report(results: Dict[str, Dict[str, SystemResult]], cfg: EvalConfig,
                 files: Dict[str, Path], pred_files: Dict[Tuple[str, str], Path]) -> Tuple[str, Dict[str, Any]]:
    """``results[set][system]`` -> (markdown, json)."""
    sets = ordered_sets(results)
    systems: List[str] = []
    for s in sets:
        for name in results[s]:
            if name not in systems:
                systems.append(name)
    label = lambda s: SET_LABELS.get(s, s)  # noqa: E731
    md: List[str] = ["# Results", "",
                     f"Execution accuracy (%), Spider execution-match rule. Generated "
                     f"{time.strftime('%Y-%m-%d %H:%M')} by `scripts/evaluate.py`.", ""]
    js: Dict[str, Any] = {"config": cfg.__dict__, "sets": {}, "systems": systems}

    # main table
    rows = []
    for name in systems:
        cells = [name]
        for s in sets:
            r = results[s].get(name)
            cells.append(pct(r.correct, r.n_scored) if r else "-")
        rows.append(cells)
    n_row = ["*n scored*"] + [str(next(iter(results[s].values())).n_scored) for s in sets]
    md += ["## Main table", ""] + md_table(["System"] + [label(s) for s in sets], rows + [n_row]) + [""]

    if "bird_dev" in results:
        rows = [[n, pct(r.correct, r.n_scored), pct(r.correct_bird, r.n_scored)]
                for n, r in results["bird_dev"].items()]
        md += ["BIRD dev under BIRD's own leaderboard rule (result *sets* equal, column order "
               "matters), for comparison with published BIRD numbers:", ""]
        md += md_table(["System", "Spider rule", "BIRD rule"], rows) + [""]

    # retry effect
    retry_rows = []
    for s in sets:
        for name, r in results[s].items():
            if not name.endswith(RETRY_SUFFIX):
                continue
            base = results[s].get(name[: -len(RETRY_SUFFIX)])
            if base is None:
                continue
            b = {x["id"]: x for x in base.scored}
            a = {x["id"]: x for x in r.scored}
            fixed = sum(1 for i in a if a[i]["correct"] and not b[i]["correct"])
            broken = sum(1 for i in a if b[i]["correct"] and not a[i]["correct"])
            exec_err = lambda x: x["pred_error"] not in (None, "missing", "empty")  # noqa: E731
            retry_rows.append([name[: -len(RETRY_SUFFIX)], label(s),
                               pct(base.correct, base.n_scored), pct(r.correct, r.n_scored),
                               f"{100.0 * (r.correct - base.correct) / max(base.n_scored, 1):+.1f}",
                               str(sum(1 for x in b.values() if exec_err(x))),
                               str(sum(1 for x in a.values() if exec_err(x))), str(fixed), str(broken)])
    if retry_rows:
        md += ["## Execute-and-retry", "",
               "\"With retry\" uses the highest attempt per question. Execution errors are SQL "
               "errors and timeouts.", ""]
        md += md_table(["Model", "Set", "No retry", "With retry", "Gain", "Exec errors before",
                        "Exec errors after", "Fixed", "Broken"], retry_rows, right_from=2) + [""]

    # breakdowns by difficulty
    md += ["## By difficulty", "",
           "Spider sets: official Spider hardness from the gold SQL (`t2s/hardness.py`). "
           "BIRD dev: BIRD's difficulty labels.", ""]
    for s in sets:
        any_r = next(iter(results[s].values()))
        levels_present = {str(x.get("level")) for x in any_r.scored if x.get("level") is not None}
        if not levels_present:
            continue
        order = [lv for lv in (*LEVELS, *BIRD_LEVELS) if lv in levels_present]
        order += sorted(levels_present - set(order))
        counts = Counter(str(x.get("level")) for x in any_r.scored)
        rows = []
        for name, r in results[s].items():
            g = r.by("level")
            rows.append([name] + [pct(*g.get(lv, (0, 0))) for lv in order] + [pct(r.correct, r.n_scored)])
        md += [f"**{label(s)}**", ""]
        md += md_table(["System"] + [f"{lv} (n={counts[lv]})" for lv in order] + ["all"], rows) + [""]
        js["sets"].setdefault(s, {})["levels"] = {lv: counts[lv] for lv in order}

    if "spider_dk_dev" in results:
        any_r = next(iter(results["spider_dk_dev"].values()))
        if any(x.get("dk_type") is not None for x in any_r.scored):
            types = sorted({str(x.get("dk_type")) for x in any_r.scored}, key=lambda t: (len(t), t))
            counts = Counter(str(x.get("dk_type")) for x in any_r.scored)
            rows = [[n] + [pct(*r.by("dk_type").get(t, (0, 0))) for t in types]
                    for n, r in results["spider_dk_dev"].items()]
            md += ["**Spider-DK by domain-knowledge type** (0 = none needed, 1-5 = T1-T5)", ""]
            md += md_table(["System"] + [f"{t} (n={counts[t]})" for t in types], rows) + [""]

    # outcomes
    md += ["## Outcomes", "", "Share of scored questions per outcome. \"wrong result\" = the "
           "SQL ran but returned a different result.", ""]
    labels = ["correct", "wrong result", "no such column", "no such table", "ambiguous column",
              "syntax error", "no such function", "aggregate misuse", "other SQL error", "timeout",
              "too many rows", "empty", "missing"]
    rows = []
    for s in sets:
        for name, r in results[s].items():
            c = Counter(outcome(x) for x in r.scored)
            rows.append([name, label(s)] + [pct(c[lb], r.n_scored) if c[lb] else "" for lb in labels])
            js["sets"].setdefault(s, {}).setdefault("outcomes", {})[name] = dict(c)
    used = [i for i, lb in enumerate(labels) if any(row[2 + i] for row in rows)]
    md += md_table(["System", "Set"] + [labels[i] for i in used],
                   [row[:2] + [row[2 + i] for i in used] for row in rows], right_from=2) + [""]

    # notes
    md += ["## Notes", ""]
    for s in sets:
        any_r = next(iter(results[s].values()))
        bad = [x for x in any_r.rows if x["gold_error"] is not None]
        md.append(f"- **{label(s)}**: `{files[s]}`, {any_r.n} questions, {any_r.n_scored} scored.")
        for x in bad:
            md.append(f"  - excluded, gold SQL failed: `{x['id']}`: {x['gold_error'][:150]}")
        slow = sorted(any_r.scored, key=lambda x: -x["gold_time_s"])[:3]
        if slow and slow[0]["gold_time_s"] > cfg.pred_timeout_s / cfg.pred_timeout_factor:
            md.append("  - slowest gold queries: " + ", ".join(f"`{x['id']}` {x['gold_time_s']:.1f}s" for x in slow))
        js["sets"].setdefault(s, {}).update(
            examples=str(files[s]), n=any_r.n, n_scored=any_r.n_scored,
            gold_errors={x["id"]: x["gold_error"] for x in bad},
            accuracy={n: r.accuracy for n, r in results[s].items()},
            correct={n: r.correct for n, r in results[s].items()},
            accuracy_bird_rule={n: r.accuracy_bird for n, r in results[s].items()},
            pred_files={m: str(p) for (m, ss), p in pred_files.items() if ss == s},
        )
    md += ["",
           f"Rule: a prediction is correct if it returns the same rows as the gold SQL, as a "
           f"multiset (in order when the gold query has a top-level ORDER BY), allowing any "
           f"column order, floats rounded to 6 decimals. SQL errors, empty or missing "
           f"predictions, more than {cfg.max_rows:,} rows, and timeouts count as wrong. "
           f"Prediction timeout: max({cfg.pred_timeout_s:g} s, {cfg.pred_timeout_factor:g} x the "
           f"gold query's time). Gold timeout {cfg.gold_timeout_s:g} s. Questions whose gold SQL "
           f"fails are excluded for every system and listed above.", ""]
    return "\n".join(md), js


# --------------------------------------------------------------------------- main

def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--preds", nargs="+", required=True, help="prediction files and/or folders")
    ap.add_argument("--examples-dir", default=None, help="folder with <set>.jsonl example files (+ .meta.jsonl)")
    ap.add_argument("--examples", nargs="*", default=[], help="extra example files")
    ap.add_argument("--data-root", default=None, help="data root (default: $T2S_DATA_ROOT, else ./data)")
    ap.add_argument("--out-dir", default="results", help="where results.md, results.json and rows/ go")
    ap.add_argument("--sets", nargs="*", default=None, help="only these eval sets")
    ap.add_argument("--models", nargs="*", default=None, help="only these models")
    ap.add_argument("--pred-timeout", type=float, default=EvalConfig.pred_timeout_s)
    ap.add_argument("--pred-timeout-factor", type=float, default=EvalConfig.pred_timeout_factor)
    ap.add_argument("--gold-timeout", type=float, default=EvalConfig.gold_timeout_s)
    ap.add_argument("--max-rows", type=int, default=EvalConfig.max_rows)
    ap.add_argument("--workers", type=int, default=0, help="worker processes (0 = all CPUs)")
    ap.add_argument("--allow-missing-db", action="store_true")
    args = ap.parse_args(argv)

    cfg = EvalConfig(args.pred_timeout, args.pred_timeout_factor, args.gold_timeout, args.max_rows, args.workers)
    example_files = find_example_files(args.examples_dir, args.examples)
    if not example_files:
        ap.error("no example files: pass --examples-dir and/or --examples")
    if args.sets:
        example_files = {s: p for s, p in example_files.items() if s in args.sets}

    # group prediction files by set
    by_set: Dict[str, Dict[str, Path]] = defaultdict(dict)
    for pf in find_pred_files(args.preds):
        m = match_pred_file(pf, list(example_files))
        if m is None and len(example_files) == 1:
            preds = read_predictions(pf)
            names = sorted({p.model_name for p in preds}) or [pf.stem]
            m = ("+".join(names), next(iter(example_files)))
        if m is None:
            print(f"skip {pf}: name does not end in an eval set ({', '.join(example_files)})", file=sys.stderr)
            continue
        model, s = m
        if args.models and model not in args.models:
            continue
        if model in by_set[s]:
            print(f"error: two prediction files for {model} on {s}: {by_set[s][model]} and {pf}", file=sys.stderr)
            return 1
        by_set[s][model] = pf
    if not by_set:
        print("error: no prediction file matched an eval set", file=sys.stderr)
        return 1

    results: Dict[str, Dict[str, SystemResult]] = {}
    pred_files: Dict[Tuple[str, str], Path] = {}
    for s in ordered_sets(by_set):
        examples = read_examples(example_files[s])
        ids = {ex.id for ex in examples}
        systems: Dict[str, Dict[str, PredictionRow]] = {}
        for model, pf in sorted(by_set[s].items()):
            preds = read_predictions(pf)
            pred_files[(model, s)] = pf
            unknown = len({p.id for p in preds} - ids)
            if unknown:
                print(f"note: {pf.name}: {unknown} id(s) not in {example_files[s].name}, ignored", file=sys.stderr)
            systems[model] = select_attempt(preds, "first")
            if any(p.attempt > 0 for p in preds):
                systems[model + RETRY_SUFFIX] = select_attempt(preds, "retry")
        extras = row_extras(examples, read_meta(example_files[s]))
        print(f"{s}: {len(examples)} questions x {len(systems)} system(s)", file=sys.stderr, flush=True)
        t0 = time.monotonic()

        def progress(done: int, total: int) -> None:
            if done % 250 == 0 or done == total:
                print(f"  {done}/{total}  ({time.monotonic() - t0:.0f}s)", file=sys.stderr, flush=True)

        try:
            results[s] = evaluate(examples, systems, cfg, args.data_root, args.allow_missing_db, extras, progress)
        except MissingDatabaseError as exc:
            print(f"error: {exc}\n(pass --allow-missing-db to score the rest anyway)", file=sys.stderr)
            return 2

    out_dir = Path(args.out_dir)
    (out_dir / "rows").mkdir(parents=True, exist_ok=True)
    for s, res in results.items():
        for name, r in res.items():
            fname = name.replace(RETRY_SUFFIX, "+retry").replace("/", "_")
            with open(out_dir / "rows" / f"{fname}__{s}.rows.jsonl", "w", encoding="utf-8", newline="\n") as fh:
                for row in r.rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    md, js = build_report(results, cfg, example_files, pred_files)
    (out_dir / "results.md").write_text(md, encoding="utf-8", newline="\n")
    with open(out_dir / "results.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(js, fh, indent=2, ensure_ascii=False)
    print(md)
    print(f"\nwrote {out_dir / 'results.md'}, {out_dir / 'results.json'}, {out_dir / 'rows'}/", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
