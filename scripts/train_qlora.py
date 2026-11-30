"""QLoRA fine-tuning on Track A example files, using the shared prompt (t2s.schema.build_prompt).

Usage:
    python scripts/train_qlora.py --model Qwen/Qwen2.5-Coder-1.5B \
        --train data/examples/spider_train.jsonl [more files ...] --out runs/spider_only \
        [--max-len 2048] [--epochs 1] [--limit 200] [--sample-file data/examples/spider_dev.jsonl --sample-n 10]
        [--target-format plan_sql --plans data/examples/spider_train.plan.jsonl]

Training text per row: build_input(...) + build_target(...) + EOS (t2s.generation). With the default
--target-format sql that is build_prompt(schema_text, question) + gold_sql + EOS. With plan_sql
(exploratory) the prompt ends in "### Plan" and the target is plan + "### SQL" + gold_sql; rows
without a plan in --plans are dropped and counted. Loss is on the target and EOS tokens only
(prompt tokens are masked). Rows longer than --max-len are dropped,
never truncated, and the count is logged. Written for a single T4 (fp16, no bf16 / FlashAttention):
4-bit NF4 base, LoRA on every linear projection, gradient checkpointing, paged 8-bit AdamW.

Outputs in --out: checkpoints (resumable after a spot-VM preemption with --resume), the final
adapter in adapter/, run_config.json (args, prompt version, row counts, git commit) and, with
--sample-file, sample_predictions.jsonl for eyeballing.
"""

from __future__ import annotations

import argparse
import inspect
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from t2s.formats import ExampleRow, read_examples  # noqa: E402
from t2s.generation import (PLAN_FORMAT_VERSION, TARGET_FORMATS, build_input, build_target,  # noqa: E402
                            extract_sql, filter_planned, read_plans)
from t2s.schema import PROMPT_VERSION  # noqa: E402

IGNORE = -100


def encode(rows: List[ExampleRow], tok, max_len: int, target_format: str = "sql",
           plans: Optional[Dict[str, str]] = None) -> tuple:
    """Tokenize rows into input_ids/labels with the prompt masked. Returns (examples, n_dropped).

    ``tok`` is any callable like a HF tokenizer (list of texts -> {"input_ids": [[...]]}) with
    ``eos_token_id``. For plan_sql every row needs a plan in ``plans`` (see filter_planned).
    """
    plans = plans or {}
    prompts = tok([build_input(r.schema_text, r.question, target_format) for r in rows],
                  add_special_tokens=False)["input_ids"]
    targets = tok([build_target(r.gold_sql, target_format, plans.get(r.id)) for r in rows],
                  add_special_tokens=False)["input_ids"]
    out, dropped = [], 0
    for p, t in zip(prompts, targets):
        t = t + [tok.eos_token_id]
        if len(p) + len(t) > max_len:
            dropped += 1
            continue
        out.append({"input_ids": p + t, "labels": [IGNORE] * len(p) + t})
    return out, dropped


class Collator:
    """Right-pad a batch to its longest row; labels padded with -100."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: List[Dict]) -> Dict:
        import torch

        n = max(len(b["input_ids"]) for b in batch)
        ids = [b["input_ids"] + [self.pad_id] * (n - len(b["input_ids"])) for b in batch]
        labels = [b["labels"] + [IGNORE] * (n - len(b["labels"])) for b in batch]
        mask = [[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels), "attention_mask": torch.tensor(mask)}


def target_only_loss(model, input_ids, attention_mask, labels, num_items=None):
    """Causal-LM cross-entropy computed only at target positions.

    The standard forward computes vocabulary logits for every token (152k x seq_len x batch for
    Qwen), although only the SQL tokens carry loss. Here the decoder returns hidden states and the
    output layer runs on the target positions alone, which cuts the logits memory ~10x and lets the
    micro-batch grow. Summed loss divided by ``num_items`` (target tokens in the whole accumulated
    batch, from the Trainer) equals the standard token-averaged loss.
    """
    import torch.nn.functional as F

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    decoder = base.get_decoder() if hasattr(base, "get_decoder") else base.model
    hidden = decoder(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
    shifted = labels[:, 1:]
    mask = shifted.ne(IGNORE)
    logits = base.lm_head(hidden[:, :-1][mask]).float()
    loss = F.cross_entropy(logits, shifted[mask], reduction="sum")
    denom = num_items if num_items is not None else mask.sum()
    return loss / denom


def make_trainer_class():
    """Trainer subclass using target_only_loss (built lazily so this module imports without torch)."""
    from transformers import Trainer

    class TargetLossTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            loss = target_only_loss(model, inputs["input_ids"], inputs["attention_mask"], inputs["labels"],
                                    num_items_in_batch)
            return (loss, None) if return_outputs else loss

    return TargetLossTrainer


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parent.parent).stdout.strip()
    except OSError:
        return ""


def sample_predictions(model, tok, rows: List[ExampleRow], out: Path, max_new_tokens: int = 256,
                       target_format: str = "sql") -> None:
    """Greedy-decode a few rows and write {id, question, gold_sql, pred_sql} lines for eyeballing.

    For plan_sql, pred_sql is the extracted SQL and the line also holds the raw generation.
    """
    import torch

    model.eval()
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            enc = tok(build_input(r.schema_text, r.question, target_format), return_tensors="pt",
                      add_special_tokens=False).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                     eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
            pred = tok.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            line = {"id": r.id, "question": r.question, "gold_sql": r.gold_sql, "pred_sql": pred}
            if target_format != "sql":
                line.update(pred_sql=extract_sql(pred, target_format), raw_generation=pred)
                pred = line["pred_sql"]
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
            print(f"[{r.id}] gold: {r.gold_sql}\n{' ' * (len(r.id) + 3)}pred: {pred}", flush=True)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B")
    p.add_argument("--train", nargs="+", required=True, help="example files (plain or _sv)")
    p.add_argument("--out", required=True)
    p.add_argument("--max-len", type=int, default=2048)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch", type=int, default=8, help="micro-batch per step")
    p.add_argument("--grad-accum", type=int, default=2, help="effective batch = batch * grad-accum")
    p.add_argument("--base-precision", choices=["4bit", "fp16"], default="4bit",
                   help="4bit: QLoRA (NF4 base, the plan's method); fp16: LoRA on an fp16 base")
    p.add_argument("--no-grad-ckpt", action="store_true", help="disable gradient checkpointing (faster, more memory)")
    p.add_argument("--loss", choices=["target", "full"], default="target",
                   help="target: logits only at SQL positions (default, ~10x less memory); full: standard forward")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--limit", type=int, default=None, help="use only N random training rows (smoke test)")
    p.add_argument("--max-steps", type=int, default=-1, help="stop after N optimizer steps (smoke test)")
    p.add_argument("--save-steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true", help="resume from the latest checkpoint in --out")
    p.add_argument("--sample-file", default=None, help="after training, greedy-decode rows of this file")
    p.add_argument("--sample-n", type=int, default=10)
    p.add_argument("--target-format", choices=TARGET_FORMATS, default="sql",
                   help="sql (default) or plan_sql: write a query plan, then the SQL (exploratory)")
    p.add_argument("--plans", nargs="+", default=None,
                   help="plan files ({id, plan} JSONL from scripts/build_plans.py); required for plan_sql")
    args = p.parse_args(argv)
    if args.target_format == "plan_sql" and not args.plans:
        p.error("--target-format plan_sql needs --plans")
    plans = read_plans(args.plans) if args.target_format == "plan_sql" else None

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer,
                              TrainingArguments)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    rows: List[ExampleRow] = [r for f in args.train for r in read_examples(f)]
    random.shuffle(rows)
    no_plan = 0
    if plans is not None:
        rows, no_plan = filter_planned(rows, plans)
        print(f"plan_sql: {len(rows)} rows have a plan | no_plan {no_plan} dropped", flush=True)
    if args.limit:
        rows = rows[: args.limit]
    t0 = time.time()
    train, dropped = encode(rows, tok, args.max_len, args.target_format, plans)
    print(f"train rows {len(rows)} | kept {len(train)} | dropped {dropped} longer than {args.max_len} tokens "
          f"| tokenized in {time.time() - t0:.0f}s", flush=True)

    dtype_kw = "dtype" if "dtype" in inspect.signature(AutoModelForCausalLM.from_pretrained).parameters else "torch_dtype"
    grad_ckpt = not args.no_grad_ckpt
    if args.base_precision == "4bit":  # QLoRA: frozen NF4 base
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb, device_map={"": 0},
                                                     **{dtype_kw: torch.float16})
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=grad_ckpt)
    else:  # plain LoRA: frozen fp16 base (no 4-bit dequantization on every matmul)
        model = AutoModelForCausalLM.from_pretrained(args.model, device_map={"": 0}, **{dtype_kw: torch.float16})
        if grad_ckpt:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    for prm in model.parameters():  # fp16 AMP cannot unscale fp16 grads: keep the trainable LoRA weights in fp32
        if prm.requires_grad:
            prm.data = prm.data.float()
    model.print_trainable_parameters()

    # transformers 5 renamed two arguments: warmup is a fractional warmup_steps, and length
    # grouping is train_sampling_strategy. Pick whichever this version accepts.
    accepted = inspect.signature(TrainingArguments.__init__).parameters
    version_kwargs = {}
    if "warmup_ratio" in accepted:
        version_kwargs["warmup_ratio"] = 0.03
    else:
        version_kwargs["warmup_steps"] = 0.03
    if "group_by_length" in accepted:
        version_kwargs["group_by_length"] = True
    else:
        version_kwargs["train_sampling_strategy"] = "group_by_length"
    targs = TrainingArguments(
        output_dir=str(out), num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr, lr_scheduler_type="cosine", weight_decay=0.0,
        fp16=True, optim="paged_adamw_8bit", gradient_checkpointing=grad_ckpt,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10, save_steps=args.save_steps, save_total_limit=2, report_to="none",
        remove_unused_columns=False, seed=args.seed, dataloader_num_workers=2, **version_kwargs,
    )
    trainer_cls = make_trainer_class() if args.loss == "target" else Trainer
    trainer = trainer_cls(model=model, args=targs, train_dataset=train, data_collator=Collator(tok.pad_token_id))
    # The target loss is already divided by the accumulated batch's target-token count, so the
    # Trainer must pass num_items_in_batch and must not divide by the accumulation steps again.
    trainer.model_accepts_loss_kwargs = True
    has_ckpt = any(out.glob("checkpoint-*"))
    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=True if (args.resume and has_ckpt) else None)
    minutes = (time.time() - t0) / 60
    trainer.save_model(str(out / "adapter"))
    tok.save_pretrained(str(out / "adapter"))

    config = {
        "args": vars(args), "prompt_version": PROMPT_VERSION, "git_commit": git_commit(),
        "target_format": args.target_format,
        "plan_format_version": PLAN_FORMAT_VERSION if args.target_format == "plan_sql" else None,
        "train_rows": len(rows), "kept": len(train), "dropped_over_max_len": dropped, "no_plan": no_plan,
        "loss_impl": args.loss, "base_precision": args.base_precision, "grad_ckpt": not args.no_grad_ckpt, "train_minutes": round(minutes, 1), "train_loss": result.training_loss,
        "global_steps": result.global_step, "gpu": torch.cuda.get_device_name(0),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }
    (out / "run_config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in config.items() if k != "args"}, indent=1), flush=True)

    if args.sample_file:
        sample = read_examples(args.sample_file)[: args.sample_n]
        sample_predictions(model, tok, sample, out / "sample_predictions.jsonl",
                           max_new_tokens=512 if args.target_format == "plan_sql" else 256,
                           target_format=args.target_format)
    return 0


if __name__ == "__main__":
    sys.exit(main())
