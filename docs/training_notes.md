# Training notes: prompt length and QLoRA on a T4

Track A notes for Track C, from runs on a single T4 (Nov 30, 2026). Model: Qwen2.5-Coder-1.5B (base). All Qwen2.5-Coder sizes share one tokenizer, so the token counts hold for every size.

**Recommendation:** train with `--max-len 3072` on the plain files. It keeps every Spider row and 94.8% of BIRD train. Run the sample-values ablation on Spider only, because sample values make BIRD prompts too long for a T4 (see below).

## Prompt + SQL length (tokens)

From `scripts/token_lengths.py` (prompt v1 + gold SQL + EOS). "Over" columns are the share of rows longer than that many tokens.

| File | Rows | Median | p95 | Max | Over 2048 | Over 3072 | Over 4096 |
|---|---|---|---|---|---|---|---|
| `spider_train` | 8,550 | 301 | 818 | 2,199 | 1.0% | 0% | 0% |
| `spider_train_sv` | 8,550 | 558 | 2,234 | 7,340 | 8.1% | 1.9% | 1.0% |
| `bird_train` | 8,968 | 518 | 4,193 | 4,367 | 7.5% | 5.2% | 5.2% |
| `bird_train_sv` | 8,968 | 1,591 | 19,311 | 19,485 | 34.8% | 16.5% | 12.7% |
| `spider_dev` | 1,034 | 236 | 707 | 796 | 0% | 0% | 0% |
| `spider_dev_sv` | 1,034 | 594 | 1,802 | 1,882 | 0% | 0% | 0% |
| `bird_dev` | 1,534 | 567 | 1,739 | 1,954 | 0% | 0% | 0% |
| `bird_dev_sv` | 1,534 | 2,505 | 5,447 | 5,662 | 50.1% | 20.9% | 8.4% |

Spider-Syn, Spider-Realistic and Spider-DK are within a few tokens of Spider dev (max 797 plain, 1,882 with sample values).

**Sample values and BIRD.** BIRD databases have many wide text columns, so three example values per column multiply the prompt: BIRD dev goes from a median of 567 tokens to 2,505. Training on `bird_train_sv` at any T4-friendly length drops 13–35% of rows, and the dropped rows are the largest schemas. That would bias the ablation. Options:

1. **Run the ablation on Spider only (current plan):** `spider_train` vs `spider_train_sv` at `--max-len 3072` (drops 0% and 1.9%), scored on Spider dev and its variants.
2. Shorten sample values for BIRD (fewer values, only text columns, shorter truncation). That is a new prompt version and needs the team's agreement.

## QLoRA setup that fits a T4

`scripts/train_qlora.py`:

- 4-bit NF4 base with double quantization, fp16 compute (T4 has no bf16 and no FlashAttention-2)
- LoRA r=16, alpha=32, dropout 0.05 on q/k/v/o/gate/up/down: 18.5M trainable parameters (1.2%)
- Loss on SQL and EOS tokens only; rows longer than `--max-len` are dropped, never truncated
- Paged 8-bit AdamW, lr 2e-4, cosine, 3% warmup, length-grouped batches, gradient checkpointing

**Micro-batch must be 1** (`--batch 1 --grad-accum 16`, effective batch 16). Qwen's vocabulary is 152k tokens, so the logits for 4 rows × 2,048 tokens alone take about 5 GB, and micro-batch 4 runs out of memory on the first (longest) batch. At micro-batch 1 the peak is 5.6 GB.

**Speed:** a 20-step test took 14 s per step (16 rows) on average, and the first steps are slowest because the longest batches come first. One epoch of Spider train is 535 steps; Spider + BIRD is about 1,060.

**Library versions on the VM:** transformers 5.20, peft 0.21, bitsandbytes 0.50, torch 2.9.1 (CUDA 12.9). The script also runs on transformers 4.x. The deep-learning VM image ships a broken `torchaudio`; uninstall it, since transformers imports it.

## Runs

All runs: Qwen2.5-Coder-1.5B, QLoRA (4-bit base), 1 epoch, effective batch 16 (micro-batch 1 x accumulation 16), lr 2e-4 cosine, `--max-len 3072`, seed 42.

| Run | Train file | Target | Status |
|---|---|---|---|
| `spider_1p5b_plain` | `spider_train` (8,550) | SQL | done: 535 steps, 127 min, final loss ~0.10 |
| `spider_1p5b_sv` | `spider_train_sv` (8,386 kept: 164 rows over 3,072 tokens dropped) | SQL | done: 525 steps, 216 min, train loss 0.177 |
| `spider_1p5b_plan` | `spider_train` (8,550) + sqlglot plans | plan, then SQL (exploratory) | done: 535 steps, 140 min, train loss 0.089 |
| `spider_bird_1p5b_plain` | `spider_train` + `bird_train` (17,054 kept: 464 BIRD rows over 3,072 tokens dropped) | SQL | done: 1,066 steps, 301 min, train loss 0.182 |

## Where the outputs are

Everything from these runs is in the shared Drive folder, under `text2sql_shared/trained/` (no GCP access needed; `README.txt` there explains the layout):

| Path | What it is |
|---|---|
| `trained/runs/spider_1p5b_plain/`, `spider_1p5b_sv/`, `spider_1p5b_plan/`, `spider_bird_1p5b_plain/` | Final LoRA adapter (`adapter/`), `run_config.json`, sample generations (intermediate checkpoints left out) |
| `trained/runs/*.log`, `*.sh` | Training logs and the exact commands that were run |
| `trained/preds/<model>_<set>.jsonl` | Predictions in the shared PredictionRow format, ready for Track B's harness |
| `trained/preds/<model>_<set>.score.txt`, `.rows.jsonl` | Quick-scorer results, overall and per question |
| `trained/preds_retry/spider_bird_1p5b_plain_<set>.jsonl` | Row 4: attempt 0 + retry rows for the Spider + BIRD model (score these instead of the originals) |
| `trained/results_official/` | Track B's harness on every prediction file, including row 4: `results.md`, `results.json`, `rows/` |

Model names: `base_fp16` (zero-shot), `base_zeroshot` (the same base model loaded in 4-bit; superseded by `base_fp16`), `spider_1p5b_plain`, `spider_bird_1p5b_plain`, `spider_1p5b_sv` (use the `_sv` eval files), `spider_1p5b_plan` (needs `--target-format plan_sql`). To predict with an adapter on Colab (T4):

```
SHARED=/content/drive/MyDrive/text2sql_shared
python scripts/predict.py --adapter $SHARED/trained/runs/spider_1p5b_plain/adapter \
  --examples $SHARED/examples/spider_dev.jsonl --out preds/x.jsonl --model-name spider_1p5b_plain
```

Track A keeps the master copy in a private GCS bucket (`gs://adsp-capstone-dhawal-t2s/trackc_runs/t2s_outputs_2026-12-03.tgz`, every run so far, plus the row-4 retry files) and publishes it to Drive with [notebooks/track_a_publish_models.ipynb](../notebooks/track_a_publish_models.ipynb). The training VM (`t2s-trackc-t4`) is stopped with its disk kept, in case more runs are needed.

## Official results (Track B's harness)

One frozen run of `scripts/evaluate.py` on every prediction file, Dec 3 (the files in `trained/preds_retry/` replace their originals), with the default 1,800 s gold timeout, so all 1,534 BIRD dev questions are scored for every system. Full output: [results/results.md](../results/results.md) (per-question rows are in the shared folder). Execution accuracy (%), Spider execution-match rule (any column order). Greedy decoding in fp16 from prompt v1; `spider_1p5b_sv` uses the sample-values prompt.

| Model | Spider dev | Spider-Syn | Spider-Realistic | Spider-DK | BIRD dev |
|---|---|---|---|---|---|
| Base, zero-shot (`base_fp16`) | 60.4 | 46.8 | 49.0 | 48.5 | 18.4 |
| Fine-tuned on Spider (`spider_1p5b_plain`) | 71.5 | 56.2 | 61.4 | 56.9 | 23.1 |
| Fine-tuned on Spider + BIRD (`spider_bird_1p5b_plain`) | 71.0 | 57.5 | 61.6 | 58.1 | **35.8** |
| Spider + BIRD + execute-and-retry (row 4, Dec 3; see [retry.md](retry.md)) | 71.0 | 57.6 | 61.6 | 58.2 | 35.9 |
| Ablation: Spider with sample values (`spider_1p5b_sv`) | 71.7 | **60.3** | **64.8** | **62.2** | not run |
| Exploratory: plan, then SQL (`spider_1p5b_plan`) | 71.5 | 56.6 | 61.6 | 55.8 | not run |

On BIRD's own leaderboard rule (result sets equal, column order matters), BIRD dev is 20.8 (base), 25.4 (Spider only), 40.1 (Spider + BIRD) and 40.2 (Spider + BIRD + retry). Earlier copies said 20.7 for the base model: one question (`bird_dev_1473`) returns a float that matches gold exactly on one machine and differs in the last bits on another, and BIRD's rule does not round. The main table rounds to 6 decimals and is the same on both.

Paired tests (exact McNemar on the harness's per-question rows, `scripts/compare_models.py --rows-dir`), net questions gained:

| Comparison | Spider dev | Syn | Realistic | DK | BIRD dev |
|---|---|---|---|---|---|
| Fine-tuned on Spider vs base | +114, p < 0.0001 | +97, p < 0.0001 | +63, p < 0.0001 | +45, p = 0.0001 | +72, p < 0.0001 |
| Spider + BIRD vs Spider only | -5, p = 0.71 | +14, p = 0.29 | +1, p = 1.00 | +6, p = 0.53 | **+195, p < 0.0001** |
| Sample values vs plain | +2, p = 0.93 | +42, p = 0.003 | +17, p = 0.09 | +28, p = 0.003 | |

**What the table says:**

- **Fine-tuning helps everywhere:** +11 points on Spider dev and +7 to +12 on the robustness sets.
- **Spider-only training transfers to BIRD, but only a little:** +4.7 points on BIRD dev.
- **Adding BIRD to training is the big BIRD gain:** 23.1 to 35.8 (+12.7, 195 more questions right). It costs nothing on the Spider sets (all differences within noise).
- **Sample values help on the robustness sets:** where questions don't name the column (Syn, DK significant; Realistic borderline), and not on Spider dev.
- **The robustness gap stays:** every model is 10–15 points lower on Syn, Realistic and DK than on Spider dev.

## Quick-scorer results (Nov 30)

Execution accuracy from `scripts/score.py` (Track A's quick scorer: results compared as multisets, in order only when the gold query has a top-level `ORDER BY`, no column reordering, so it can only be at or below the official test-suite metric). Track B's harness gives the reported numbers.

| Model | Spider dev | Spider-Syn | Spider-Realistic | Spider-DK |
|---|---|---|---|---|
| Base, zero-shot | 57.8% | 44.8% | 47.8% | 45.3% |
| Fine-tuned on Spider (`spider_1p5b_plain`) | **69.3%** | **54.5%** | **59.1%** | **55.4%** |
| Gain | +11.5 | +9.7 | +11.2 | +10.1 |
| Fine-tuned with sample values (`spider_1p5b_sv`, `_sv` eval files) | 69.5% | **58.4%** | **62.8%** | **60.9%** |
| Sample values vs plain | +0.2 | +4.0 | +3.7 | +5.4 |
| Plan, then SQL (`spider_1p5b_plan`, exploratory) | 69.3% | 54.8% | 58.7% | 55.2% |
| Plan vs plain | +0.0 | +0.4 | -0.4 | -0.2 |

**Sample-values ablation:** no effect on Spider dev, but a gain on every robustness set, where questions use synonyms, omit column names or need domain knowledge. Example values in the schema help the model find the right column when the question doesn't name it.

Paired test (exact McNemar, `scripts/compare_models.py`), counting questions only one model gets right:

| Comparison | Spider dev | Syn | Realistic | DK |
|---|---|---|---|---|
| Fine-tuned vs base | +119, p < 0.0001 | +100, p < 0.0001 | +57, p < 0.0001 | +54, p < 0.0001 |
| Sample values vs plain | +2, p = 0.93 | +41, p = 0.003 | +19, p = 0.06 | +29, p = 0.002 |
| Plan, then SQL vs plain | +0, p = 1.00 | +4, p = 0.84 | -2, p = 0.92 | -1, p = 1.00 |

**Plan-then-SQL (DAG) run:** the model learns to write the plan (lower train loss, since plans are predictable from the SQL), but the plan adds nothing to execution accuracy on any set. The two models disagree on about 9% of dev questions and split those evenly. The plan is derived from the gold SQL, so it gives the model no information beyond the SQL itself. Not worth pursuing further within the plan's scope (DAG/IR is listed as out of scope).

Caveats: one training run per setting, so the test covers question sampling, not seed-to-seed variation. The sample-values run trained on 1.9% fewer rows (the largest schemas did not fit in 3,072 tokens), which if anything works against it.

Both rows generate in fp16 (the fine-tuned model with its LoRA merged), greedy, from the same prompt. Fine-tuning adds about 10–11 points on every set; the robustness sets stay 10–15 points below Spider dev. (The base model in 4-bit scored 1–2 points lower: 56.5 / 42.5 / 47.8 / 43.6.)

## Throughput notes (T4)

Measured on 12 steps of Spider train, effective batch 16:

| Setup | s/step | Peak GPU memory |
|---|---|---|
| QLoRA, standard loss, micro-batch 1 | 14.0 | 6.4 GB |
| QLoRA, target-only logits, micro-batch 8 | 13.5 | 9.9 GB |
| LoRA on fp16 base, target-only logits, micro-batch 8 | 10.0 | 8.9 GB |
| Any setup without gradient checkpointing, micro-batch 4 | out of memory | |

The 4-bit kernels, not the batch size, limit QLoRA speed on a T4. LoRA on an fp16 base is 1.35x faster for this 1.5B model (`--base-precision fp16`), but the plan specifies QLoRA, so these runs keep it. The target-only loss (`--loss target`, the default) gives the same loss and gradients as the standard one (checked on GPU: 1.031540 vs 1.031540) with ~10x less logits memory.

Running predictions alongside training keeps the GPU busy: with prediction at batch 8 and `--max-batch-tokens 8192`, training slows ~20% and prediction runs at ~1.5 examples/s. At batch 32 the GPU fills (14.4 GB) and training's paged optimizer spills to CPU memory (120 s/step), so keep prediction small while training runs.
