"""Greedy predictions in the shared prediction format, from a base model with an optional QLoRA adapter.

Usage:
    python scripts/predict.py --adapter runs/spider_1p5b_plain/adapter \
        --examples data/examples/spider_dev.jsonl --out data/preds/spider_1p5b_plain_spider_dev.jsonl \
        --model-name spider_1p5b_plain [--model Qwen/Qwen2.5-Coder-1.5B] [--target-format sql|plan_sql] \
        [--batch 8] [--max-batch-tokens 16384] [--max-new-tokens 256] [--limit N] [--attempt 0] [--resume]

The base model loads in 4-bit NF4 with fp16 compute (as in train_qlora.py). Prompts come from
t2s.generation.build_input, are left-padded and decoded greedily in batches sorted by length;
the output keeps the input order. Writes --out (PredictionRow per example, pred_sql from
extract_sql) and <out>.raw.jsonl ({id, raw_generation}, appended per batch, so --resume can skip
ids already generated after a VM preemption).

Defaults read from the adapter's run_config.json (in the adapter dir or its parent): --model from
args.model and --target-format from args.target_format. --max-new-tokens defaults to 256 for sql
and 512 for plan_sql.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from t2s.formats import ExampleRow, PredictionRow, read_examples, write_predictions  # noqa: E402
from t2s.generation import TARGET_FORMATS, build_input, extract_sql, length_sorted_batches  # noqa: E402

DEFAULT_MAX_NEW_TOKENS = {"sql": 256, "plan_sql": 512}
SQL_STOP_STRINGS = ["\n###"]  # the base model tends to continue with a new "### ..." section


def raw_path(out: str) -> Path:
    """``x/preds.jsonl`` -> ``x/preds.raw.jsonl`` (the suffix is appended if --out is not .jsonl)."""
    p = Path(out)
    return p.with_name(p.name[: -len(".jsonl")] + ".raw.jsonl") if p.name.endswith(".jsonl") else Path(f"{out}.raw.jsonl")


def load_run_config(adapter: Optional[str]) -> Dict:
    """run_config.json from the adapter dir or its parent (train_qlora writes it next to adapter/); {} if none."""
    if not adapter:
        return {}
    for d in (Path(adapter), Path(adapter).parent):
        f = d / "run_config.json"
        if f.is_file():
            return json.loads(f.read_text(encoding="utf-8"))
    return {}


def adapter_base_model(adapter: Optional[str]) -> Optional[str]:
    """base_model_name_or_path from the adapter's adapter_config.json, if any."""
    if not adapter:
        return None
    f = Path(adapter) / "adapter_config.json"
    if not f.is_file():
        return None
    return json.loads(f.read_text(encoding="utf-8")).get("base_model_name_or_path")


def resolve_settings(args: argparse.Namespace) -> argparse.Namespace:
    """Fill --model, --target-format and --max-new-tokens from the adapter's run config / defaults."""
    run_args = load_run_config(args.adapter).get("args", {})
    if args.model is None:
        args.model = run_args.get("model") or adapter_base_model(args.adapter)
    if args.model is None:
        raise ValueError("--model is required when the adapter has no run_config.json / adapter_config.json")
    if args.target_format is None:
        args.target_format = run_args.get("target_format", "sql")
    if args.target_format not in TARGET_FORMATS:
        raise ValueError(f"unknown target format {args.target_format!r}")
    if args.max_new_tokens is None:
        args.max_new_tokens = DEFAULT_MAX_NEW_TOKENS[args.target_format]
    return args


def read_raw(path: Path) -> Dict[str, str]:
    """{id: raw_generation} from an existing raw file (for --resume); {} if missing."""
    if not path.is_file():
        return {}
    out = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                d = json.loads(line)
                out[d["id"]] = d["raw_generation"]
    return out


def build_predictions(examples: Sequence[ExampleRow], raw: Dict[str, str], target_format: str,
                      model_name: str, attempt: int) -> List[PredictionRow]:
    """One PredictionRow per example, in input order; a missing generation gives pred_sql ""."""
    return [PredictionRow(id=ex.id, pred_sql=extract_sql(raw.get(ex.id, ""), target_format),
                          model_name=model_name, attempt=attempt) for ex in examples]


def load_model(model_id: str, adapter: Optional[str], precision: str = "fp16"):
    """Base model + optional PEFT adapter, and a left-padding tokenizer.

    precision "fp16" (default): fp16 base with the LoRA weights merged in, so generation runs plain
    fp16 matmuls (several times faster than dequantizing 4-bit weights on every step; a 1.5B model is
    ~3 GB). precision "4bit": the 4-bit NF4 base used in training, with the adapter kept separate.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok_src = adapter if adapter and (Path(adapter) / "tokenizer_config.json").is_file() else model_id
    tok = AutoTokenizer.from_pretrained(tok_src)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dtype_kw = "dtype" if "dtype" in inspect.signature(AutoModelForCausalLM.from_pretrained).parameters else "torch_dtype"
    extra = {}
    if precision == "4bit":
        extra["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(model_id, device_map={"": 0}, **{dtype_kw: torch.float16}, **extra)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        if precision == "fp16":
            model = model.merge_and_unload()
    model.eval()
    return model, tok


def generate_batch(model, tok, prompts: List[str], max_new_tokens: int, stop_strings: Optional[List[str]]):
    """Greedy-decode one left-padded batch. Returns (texts, n_hit_limit); halves the batch on CUDA OOM."""
    import torch

    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    kwargs = dict(max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=tok.eos_token_id,
                  pad_token_id=tok.pad_token_id)
    if stop_strings:
        kwargs.update(stop_strings=stop_strings, tokenizer=tok)
    try:
        with torch.no_grad():
            gen = model.generate(**enc, **kwargs)
    except torch.cuda.OutOfMemoryError:
        if len(prompts) == 1:
            raise
        torch.cuda.empty_cache()
        half = len(prompts) // 2
        a, ha = generate_batch(model, tok, prompts[:half], max_new_tokens, stop_strings)
        b, hb = generate_batch(model, tok, prompts[half:], max_new_tokens, stop_strings)
        return a + b, ha + hb
    new = gen[:, enc["input_ids"].shape[1]:]
    hit_limit = int(((new != tok.pad_token_id).sum(dim=1) >= max_new_tokens).sum())
    return tok.batch_decode(new, skip_special_tokens=True), hit_limit


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=None, help="base HF model id (default: from the adapter's run config)")
    p.add_argument("--adapter", default=None, help="PEFT adapter dir, e.g. runs/x/adapter (omit for the base model)")
    p.add_argument("--examples", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model-name", required=True)
    p.add_argument("--target-format", choices=TARGET_FORMATS, default=None)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--precision", choices=["fp16", "4bit"], default="fp16",
                   help="fp16: merged fp16 weights (fast, default); 4bit: the NF4 base used in training")
    p.add_argument("--max-batch-tokens", type=int, default=65536,
                   help="cap on padded prompt tokens per batch (long BIRD prompts get smaller batches)")
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--limit", type=int, default=None, help="only the first N examples")
    p.add_argument("--attempt", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="skip ids already in <out>.raw.jsonl")
    p.add_argument("--no-stop-strings", action="store_true",
                   help="sql format: do not stop generation at a new '###' section")
    args = p.parse_args(argv)
    try:
        resolve_settings(args)
    except ValueError as exc:
        p.error(str(exc))

    examples = read_examples(args.examples)
    if args.limit:
        examples = examples[: args.limit]
    raw_file = raw_path(args.out)
    raw = read_raw(raw_file) if args.resume else {}
    todo = [ex for ex in examples if ex.id not in raw]
    print(f"{len(examples)} examples | {len(examples) - len(todo)} already generated | model {args.model} "
          f"| adapter {args.adapter} | {args.precision} | format {args.target_format} | max_new_tokens {args.max_new_tokens}", flush=True)

    hit_limit, t0 = 0, time.time()
    if todo:
        from transformers import GenerationConfig

        model, tok = load_model(args.model, args.adapter, args.precision)
        stop = None
        if args.target_format == "sql" and not args.no_stop_strings and hasattr(GenerationConfig(), "stop_strings"):
            stop = SQL_STOP_STRINGS
        prompts = [build_input(ex.schema_text, ex.question, args.target_format) for ex in todo]
        lengths = [len(ids) for ids in tok(prompts, add_special_tokens=False)["input_ids"]]
        batches = length_sorted_batches(lengths, args.batch, args.max_batch_tokens)
        raw_file.parent.mkdir(parents=True, exist_ok=True)
        t0, done = time.time(), 0
        with raw_file.open("a" if args.resume else "w", encoding="utf-8") as fh:
            for bi, idx in enumerate(batches, start=1):
                texts, hl = generate_batch(model, tok, [prompts[i] for i in idx], args.max_new_tokens, stop)
                hit_limit += hl
                for i, text in zip(idx, texts):
                    raw[todo[i].id] = text
                    fh.write(json.dumps({"id": todo[i].id, "raw_generation": text}, ensure_ascii=False) + "\n")
                fh.flush()
                done += len(idx)
                if bi % 10 == 0 or bi == len(batches):
                    el = time.time() - t0
                    print(f"batch {bi}/{len(batches)} | {done}/{len(todo)} | {done / el:.2f} ex/s "
                          f"| eta {(len(todo) - done) * el / done / 60:.1f} min", flush=True)

    preds = build_predictions(examples, raw, args.target_format, args.model_name, args.attempt)
    write_predictions(preds, args.out)
    elapsed = time.time() - t0
    empty = sum(1 for r in preds if not r.pred_sql)
    rate = f"{len(todo) / elapsed:.2f} ex/s" if todo and elapsed > 0 else "n/a"
    print(f"wrote {len(preds)} predictions to {args.out} (raw: {raw_file}) | generated {len(todo)} in "
          f"{elapsed / 60:.1f} min ({rate}) | empty pred_sql {empty} | hit max_new_tokens {hit_limit}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
