"""Execute-and-retry (Track D): one regeneration for every first-attempt prediction that fails.

Usage (from the repo root, on a GPU for the generation step):
    python scripts/retry.py --adapter $SHARED/trained/runs/spider_bird_1p5b_plain/adapter \
        --examples $SHARED/examples/spider_dev.jsonl \
        --preds $SHARED/trained/preds/spider_bird_1p5b_plain_spider_dev.jsonl \
        --out preds_retry/spider_bird_1p5b_plain_spider_dev.jsonl --data-root $SHARED \
        [--exec-timeout 30] [--exec-workers 8] [--batch 64] [--max-batch-tokens 65536] \
        [--max-new-tokens 256] [--precision fp16|4bit] [--limit N] [--resume] [--dry-run]

Steps:
1. Read the attempt-0 predictions (``--preds``) and run each one on its database. Gold SQL is
   never run or read: a prediction is retried only when it fails on its own (SQL error,
   timeout, or empty ``pred_sql``).
2. For each failure, build the retry prompt (``t2s.retry.build_retry_input``: the v1 prompt
   plus the failed SQL and the SQLite error) and regenerate once, greedily, with the same
   model and adapter as the first attempt.
3. Write ``--out``: every attempt-0 row unchanged, plus an ``attempt: 1`` row per retried id.
   Name it ``<model>_<set>.jsonl`` like the input and keep it in its own folder: the harness
   refuses two files for the same model and set, so score this file *instead of* the
   original. It then reports ``<model>`` and ``<model> +retry``.

Also writes ``<out>.raw.jsonl`` ({id, failure, error, raw_generation}, appended per batch, so
``--resume`` skips ids already regenerated) and ``<out-stem>.retry.json`` (counts: how many
were retried, by error, how many retries now run, how many repeat the failed SQL).

``--dry-run`` stops after step 1: it prints the failure counts and writes the retry prompts to
``<out-stem>.prompts.jsonl``, with no model loaded (runs on a laptop).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from t2s.formats import read_examples, read_predictions, resolve_db_path, write_predictions  # noqa: E402
from t2s.generation import extract_sql, length_sorted_batches  # noqa: E402
from t2s.retry import (  # noqa: E402
    DEFAULT_EXEC_TIMEOUT_S, build_retry_input, check_prediction, find_failures, first_attempts,
    merge_attempts, summarize,
)

# generate(prompts) -> texts, and count_tokens(prompts) -> lengths (for batching)
Generator = Tuple[Callable[[List[str]], List[str]], Callable[[List[str]], List[int]]]


def _sibling(out: str, suffix: str) -> Path:
    """``x/m_set.jsonl`` -> ``x/m_set<suffix>``."""
    p = Path(out)
    stem = p.name[: -len(".jsonl")] if p.name.endswith(".jsonl") else p.name
    return p.with_name(stem + suffix)


def read_raw(path: Path) -> Dict[str, str]:
    """{id: raw_generation} already in the raw file (for --resume)."""
    if not path.is_file():
        return {}
    out: Dict[str, str] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                d = json.loads(line)
                out[d["id"]] = d["raw_generation"]
    return out


def model_generator(args: argparse.Namespace) -> Generator:
    """Load the model once (as scripts/predict.py does) and return the generate/count functions."""
    import predict  # scripts/predict.py: shared model loading and batched greedy decoding
    from transformers import GenerationConfig

    model, tok = predict.load_model(args.model, args.adapter, args.precision)
    stop = None
    if not args.no_stop_strings and hasattr(GenerationConfig(), "stop_strings"):
        stop = predict.SQL_STOP_STRINGS

    def generate(prompts: List[str]) -> List[str]:
        texts, _hit = predict.generate_batch(model, tok, prompts, args.max_new_tokens, stop)
        return texts

    def count_tokens(prompts: List[str]) -> List[int]:
        return [len(ids) for ids in tok(prompts, add_special_tokens=False)["input_ids"]]

    return generate, count_tokens


def resolve_model_settings(args: argparse.Namespace) -> None:
    """--model and --max-new-tokens from the adapter's run config; only the sql format retries."""
    import predict

    args.target_format = None
    predict.resolve_settings(args)
    if args.target_format != "sql":
        raise ValueError(f"retry supports the 'sql' target format only, not {args.target_format!r}")


def main(argv: Optional[Sequence[str]] = None, generator: Optional[Generator] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--examples", required=True, help="example file the predictions answer")
    p.add_argument("--preds", required=True, help="attempt-0 prediction file")
    p.add_argument("--out", required=True, help="output prediction file (attempt 0 + attempt 1 rows)")
    p.add_argument("--model", default=None, help="base HF model id (default: from the adapter's run config)")
    p.add_argument("--adapter", default=None, help="PEFT adapter dir (the one that made --preds)")
    p.add_argument("--model-name", default=None, help="default: the model_name in --preds")
    p.add_argument("--data-root", default=None, help="where db_path resolves (default: $T2S_DATA_ROOT, else ./data)")
    p.add_argument("--exec-timeout", type=float, default=DEFAULT_EXEC_TIMEOUT_S,
                   help="seconds a prediction may run before it counts as a timeout failure")
    p.add_argument("--exec-workers", type=int, default=8, help="threads running predictions on SQLite")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--max-batch-tokens", type=int, default=65536)
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--precision", choices=["fp16", "4bit"], default="fp16")
    p.add_argument("--limit", type=int, default=None, help="only the first N examples")
    p.add_argument("--resume", action="store_true", help="skip ids already in <out>.raw.jsonl")
    p.add_argument("--no-stop-strings", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="find failures and write the prompts; no model")
    args = p.parse_args(argv)

    if Path(args.out).resolve() == Path(args.preds).resolve():
        p.error("--out must differ from --preds (the input file is kept as is)")

    examples = read_examples(args.examples)
    if args.limit:
        examples = examples[: args.limit]
    try:
        first = first_attempts(read_predictions(args.preds))
    except ValueError as exc:
        p.error(str(exc))
    names = sorted({r.model_name for r in first.values()})
    model_name = args.model_name or (names[0] if len(names) == 1 else None)
    if model_name is None:
        p.error(f"--preds has several model names {names}; pass --model-name")
    no_pred = sum(1 for ex in examples if ex.id not in first)

    t0 = time.time()
    failures = find_failures(examples, first, args.data_root, args.exec_timeout, args.exec_workers)
    print(f"{len(examples)} examples | {len(examples) - no_pred} with a prediction | {len(failures)} fail on "
          f"execution -> retried | checked in {time.time() - t0:.0f} s", flush=True)
    by_ex = {ex.id: ex for ex in examples}
    todo = [ex for ex in examples if ex.id in failures]
    prompts = {ex.id: build_retry_input(ex.schema_text, ex.question, first[ex.id].pred_sql,
                                        failures[ex.id].message) for ex in todo}

    if args.dry_run:
        pf = _sibling(args.out, ".prompts.jsonl")
        pf.parent.mkdir(parents=True, exist_ok=True)
        with pf.open("w", encoding="utf-8") as fh:
            for ex in todo:
                f = failures[ex.id]
                fh.write(json.dumps({"id": ex.id, "failure": f.kind, "error": f.raw, "prompt": prompts[ex.id]},
                                    ensure_ascii=False) + "\n")
        summary = summarize(failures, first, {}, {})
        for key in ("retry_same_sql", "retry_runs", "retry_still_fails_by_kind"):  # nothing regenerated yet
            summary.pop(key)
        print(json.dumps(summary, indent=2))
        print(f"dry run: wrote {len(todo)} retry prompts to {pf}")
        return 0

    raw_file = _sibling(args.out, ".raw.jsonl")
    raw = read_raw(raw_file) if args.resume else {}
    pending = [ex for ex in todo if ex.id not in raw]
    if pending:
        if generator is None:
            try:
                resolve_model_settings(args)
            except ValueError as exc:
                p.error(str(exc))
            generator = model_generator(args)
        generate, count_tokens = generator
        texts_in = [prompts[ex.id] for ex in pending]
        batches = length_sorted_batches(count_tokens(texts_in), args.batch, args.max_batch_tokens)
        raw_file.parent.mkdir(parents=True, exist_ok=True)
        t1, done = time.time(), 0
        with raw_file.open("a" if args.resume else "w", encoding="utf-8") as fh:
            for bi, idx in enumerate(batches, start=1):
                texts = generate([texts_in[i] for i in idx])
                for i, text in zip(idx, texts):
                    ex = pending[i]
                    raw[ex.id] = text
                    f = failures[ex.id]
                    fh.write(json.dumps({"id": ex.id, "failure": f.kind, "error": f.raw, "raw_generation": text},
                                        ensure_ascii=False) + "\n")
                fh.flush()
                done += len(idx)
                if bi % 10 == 0 or bi == len(batches):
                    el = time.time() - t1
                    print(f"batch {bi}/{len(batches)} | {done}/{len(pending)} | {done / max(el, 1e-6):.2f} ex/s", flush=True)

    retried_sql = {ex.id: extract_sql(raw.get(ex.id, ""), "sql") for ex in todo}
    rows = merge_attempts(examples, first, retried_sql, model_name)
    write_predictions(rows, args.out)

    after = {i: check_prediction(sql, resolve_db_path(by_ex[i].db_path, args.data_root), args.exec_timeout)
             for i, sql in retried_sql.items()}
    summary = summarize(failures, first, retried_sql, after)
    summary.update({"model_name": model_name, "preds": str(args.preds), "examples": str(args.examples),
                    "exec_timeout_s": args.exec_timeout, "no_prediction": no_pred})
    sf = _sibling(args.out, ".retry.json")
    sf.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"wrote {len(rows)} rows ({len(retried_sql)} retries) to {args.out} | summary {sf} | raw {raw_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
