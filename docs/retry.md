# Execute-and-retry (Track D)

Row 4 of the results table: the best fine-tuned model, plus one regeneration when its SQL fails. The code is `t2s/retry.py` (pure helpers, no torch) and `scripts/retry.py` (the command); `notebooks/track_d_retry.ipynb` runs it on Colab for every eval set and scores the result.

## The rule

1. Take the model's first-attempt predictions (`attempt: 0`).
2. Run each one, read-only, on its own database. **The gold SQL is never run or read**: using it to choose what to retry would leak the answer.
3. Retry a prediction when it fails on its own:
   - an SQL error (`no such column`, syntax error, ...),
   - a timeout (default 30 s, `--exec-timeout`),
   - an empty `pred_sql` (nothing usable was generated).
4. Regenerate once, greedily, with the same model and adapter, from the retry prompt below. The new SQL is written as an `attempt: 1` row. There is no second retry, even if the new SQL fails too.

Not retried:

- A prediction that runs but returns the wrong rows. Without the gold result there is no way to know, so retry can only fix queries that fail outright. **The share of failing first attempts is the most retry can gain** on each set (the harness's "Outcomes" table shows it).
- `too_many_rows`: the harness counts it wrong only when gold returns fewer rows, which we cannot check without gold.

## Retry prompt (`retry-v1`)

The shared v1 prompt (`t2s.schema.build_prompt`, owned by Track A), with two sections inserted before `### SQL`:

```
### SQLite database schema
{schema_text}

### Question
{question}

### Previous SQL
{the failed SQL, or "(none)" if it was empty}

### Error
{the SQLite error without the exception class, at most 300 characters,
 or "the query did not finish within 30 seconds", or "no SQL query was produced"}

### SQL
```

The model was never trained on this prompt, so the fine-tuned model may simply repeat its failed SQL. The run summary counts those cases (`retry_same_sql`) so the report can say how often the feedback was used. The template is `RETRY_PROMPT_VERSION` in `t2s/retry.py`; bump it if the template changes.

## Running it

```bash
SHARED=/content/drive/MyDrive/text2sql_shared
python scripts/retry.py --adapter $SHARED/trained/runs/spider_bird_1p5b_plain/adapter \
    --examples /content/data/examples/spider_dev.jsonl \
    --preds $SHARED/trained/preds/spider_bird_1p5b_plain_spider_dev.jsonl \
    --out preds_retry/spider_bird_1p5b_plain_spider_dev.jsonl --data-root /content/data
```

| Option | Default | Meaning |
|---|---|---|
| `--preds` | required | Attempt-0 prediction file. A file that already has retries is refused |
| `--adapter`, `--model` | | The model that made `--preds`; `--model` defaults to the adapter's run config |
| `--exec-timeout` | 30 s | A prediction running longer counts as a timeout failure |
| `--exec-workers` | 8 | Threads running predictions on SQLite |
| `--batch`, `--max-batch-tokens`, `--max-new-tokens`, `--precision` | as `predict.py` | Generation settings |
| `--resume` | off | Skip ids already in `<out>.raw.jsonl` (after a disconnect) |
| `--dry-run` | off | Find the failures and write the retry prompts to `<out-stem>.prompts.jsonl`. No model, so it runs on a laptop |

Outputs:

| File | Contents |
|---|---|
| `<out>` | Every attempt-0 row unchanged, then one `attempt: 1` row per retried id |
| `<out-stem>.raw.jsonl` | `id`, `failure` (error / timeout / empty), `error`, `raw_generation` per retried id |
| `<out-stem>.retry.json` | Counts: predictions, retried (by kind and by error type), retries that now run, retries identical to the failed SQL |

## Scoring

Name the output `<model>_<set>.jsonl` and keep it in its own folder (the notebook uses `text2sql_shared/trained/preds_retry/`). Score it **instead of** the original file: `scripts/evaluate.py` refuses two files for the same model and set. It then reports two systems, `<model>` (attempt 0, the same numbers as the official table) and `<model> +retry` (attempt 1 where there is one), and a retry-effect table.

## Results

### Zero-shot base model (`base_fp16`), Dec 3

`notebooks/track_d_retry.ipynb` on a Colab T4. The executed notebook, with every output, is saved as [`notebooks/runs/track_d_retry_base_fp16_2026-12-03.ipynb`](../notebooks/runs/track_d_retry_base_fp16_2026-12-03.ipynb). Results are in `text2sql_shared/results/retry_2026-12-03_0438/`, and the retry files in `text2sql_shared/trained/preds_retry/`. The attempt-0 numbers match the official table exactly, which checks that the retry files are read as intended.

| Set | No retry | With retry | Gain | Retried (failed on execution) | Retry runs | Retry = same SQL | Fixed | Broken |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Spider dev | 60.4 | 61.3 | +0.9 | 97 | 15 | 65 (67%) | 9 | 0 |
| Spider-Syn | 46.8 | 47.4 | +0.6 | 146 | 19 | 104 (71%) | 6 | 0 |
| Spider-Realistic | 49.0 | 49.6 | +0.6 | 66 | 6 | 47 (71%) | 3 | 0 |
| Spider-DK | 48.5 | 50.0 | +1.5 | 74 | 13 | 51 (69%) | 8 | 0 |

"Retry runs" = the new SQL executes without an error; "Fixed" = the new SQL is also correct. Generation took under 2 minutes per set (about 2 examples/s at batch 16).

**What it shows:**

- **Retry works but gains little:** +0.6 to +1.5 points, and it never breaks a correct answer, since only failing queries are retried.
- **The model mostly ignores the feedback.** About 70% of retries are the exact same SQL that just failed. The base model was never trained on a prompt with `### Previous SQL` and `### Error`, and greedy decoding has no reason to pick a different query.
- **Most failures are invented columns** (`no such column`: 77 of 97 on Spider dev). The error names the bad column, but the model keeps using it.
- **The gains are concentrated in the hardest questions:** the "extra" tier rises 2–3 points on Spider dev, Realistic and DK.

### Best fine-tuned model (`spider_bird_1p5b_plain`, results row 4), Dec 3

Run by Track A on the training VM (T4) with `scripts/retry.py` (batch 32, `--max-new-tokens 512` for BIRD dev), scored with the harness at `--gold-timeout 600`. Retry files are in `text2sql_shared/trained/preds_retry/`, the full table in `text2sql_shared/trained/results_official/`.

| Set | No retry | With retry | Gain | Retried | Retry runs | Retry = same SQL | Fixed | Broken |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Spider dev | 71.0 | 71.0 | +0.0 | 70 | 4 | 64 (91%) | 0 | 0 |
| Spider-Syn | 57.5 | 57.6 | +0.1 | 106 | 10 | 95 (90%) | 1 | 0 |
| Spider-Realistic | 61.6 | 61.6 | +0.0 | 45 | 1 | 43 (96%) | 0 | 0 |
| Spider-DK | 58.1 | 58.2 | +0.2 | 35 | 4 | 27 (77%) | 1 | 0 |
| BIRD dev | 35.8 | 35.9 | +0.1 | 311 | 7 | 295 (95%) | 1 | 0 |

BIRD dev under BIRD's own rule: 40.1 without retry, 40.2 with it. BIRD dev failures: `no such column` 275, syntax error 30, `no such table` 2, `no such function` 2, other 1, timeout 1.

**What it shows:** the fine-tuned model ignores the feedback even more than the base model. About 90% of its retries repeat the failed SQL (70% for the base model), and only 3 questions are fixed across all five sets. The first attempt already gets the easy fixes right, and greedy decoding from a fine-tuned model is very confident in its original answer.

## Tests

`tests/test_retry.py`, with a small SQLite database and a fake model in place of the real one: failure detection (errors, timeouts, empty, read-only), the prompt layout, the output rows, `--dry-run`, `--resume`, and an end-to-end check that the harness scores `+retry` (25% to 75% on the toy set).
