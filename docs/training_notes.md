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

| Run | Train file | Max len | Status |
|---|---|---|---|
| `spider_1p5b_plain` | `spider_train` | 3072 | running |
| `spider_1p5b_sv` | `spider_train_sv` | 3072 | queued after the plain run |
