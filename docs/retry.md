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

## Tests

`tests/test_retry.py`, with a small SQLite database and a fake model in place of the real one: failure detection (errors, timeouts, empty, read-only), the prompt layout, the output rows, `--dry-run`, `--resume`, and an end-to-end check that the harness scores `+retry` (25% to 75% on the toy set).
