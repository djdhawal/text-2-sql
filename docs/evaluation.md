# Evaluation (Track B)

Every number in the results table comes from `scripts/evaluate.py`. The scoring code is in `t2s/evaluation.py`; Spider difficulty levels come from `t2s/hardness.py`. `scripts/score.py` (Track A's quick scorer) stays available for quick checks, but it can only score at or below this harness, because it does not allow column reordering.

## Running it

```bash
# Every prediction file in a folder, against every eval set -> results/
python scripts/evaluate.py --preds $SHARED/trained/preds --examples-dir $SHARED/examples \
    --data-root $SHARED --out-dir results

# One file against one example file
python scripts/evaluate.py --preds data/preds/gold_as_pred.jsonl --examples data/spider_dev_100.jsonl
```

On Colab, copy the shared folder to local disk first (see [formats.md](formats.md#shared-drive-folder)), because SQLite reads from the Drive mount are slow.

| Option | Default | Meaning |
|---|---|---|
| `--preds` | required | Prediction files and/or folders (every `*.jsonl` in a folder) |
| `--examples-dir` / `--examples` | | Folder of `<set>.jsonl` example files, and/or individual files. `_train` files are skipped; when both `X.jsonl` and `X_sv.jsonl` exist, the plain one is used (same ids and gold SQL) |
| `--data-root` | `$T2S_DATA_ROOT`, else `./data` | Where `db_path` resolves |
| `--out-dir` | `results` | Output folder |
| `--sets`, `--models` | all | Only score these |
| `--pred-timeout`, `--pred-timeout-factor` | 30 s, 3 | A prediction may take max(30 s, 3 x the gold query's time) |
| `--gold-timeout` | 1,800 s | Long enough for every gold query on a laptop or a Colab CPU (`bird_dev_0701` takes 795 s on a laptop). Use the default for every reported number |
| `--max-rows` | 100,000 | Predictions returning more rows (and more than gold) are wrong |
| `--workers` | all CPUs | Worker processes; `1` runs in-process |
| `--allow-missing-db` | off | Score the rest when a database is missing. Otherwise the script exits 2 before scoring |

### Which file is which

A prediction file named `<model>_<set>.jsonl` is scored on `<set>`, e.g. `spider_1p5b_plain_spider_syn_dev.jsonl` gives model `spider_1p5b_plain` on `spider_syn_dev`. A `_sv` suffix on the set is accepted (`spider_1p5b_sv_spider_dev_sv.jsonl`). The longest matching set name wins, so `spider_syn_dev` is not mistaken for `spider_dev`. Files that match no set are skipped with a message. With only one eval set, every file is scored on it and named after its `model_name` field.

A file that contains retries (`attempt` > 0) gives two rows in the table: `<model>` (attempt 0 only) and `<model> +retry` (the highest attempt per question; questions without a retry keep attempt 0).

### Outputs

| File | Contents |
|---|---|
| `results.md` | Main table (systems x eval sets), BIRD dev under BIRD's own rule, execute-and-retry effect, accuracy by difficulty, Spider-DK by knowledge type, outcome shares (wrong result, no such column, syntax error, timeout, ...), notes on excluded questions |
| `results.json` | The same numbers, machine-readable |
| `rows/<system>__<set>.rows.jsonl` | One line per question: `id`, `db_id`, `level`, `dk_type`, `correct`, `ex_bird`, `pred_error`, `gold_error`, `pred_time_s`, `gold_time_s`. Input for the error analysis and for `scripts/compare_models.py` |

## The scoring rule

A prediction is **correct** when it runs and returns the same result as the gold SQL on the example's database. This is the Spider execution-match rule (`result_eq` in [taoyds/test-suite-sql-eval](https://github.com/taoyds/test-suite-sql-eval)):

- the same number of rows and columns;
- **any column order**: the prediction matches if some reordering of its columns makes the results equal, so `SELECT name, age` matches `SELECT age, name`. The reordering must be the same for every row;
- rows compared as a **multiset** (duplicates count), or as an **ordered list** when the gold query has a top-level `ORDER BY`;
- two empty results match;
- floats rounded to 6 decimals, and `1 == 1.0`.

**Wrong:** an SQL error, a timeout, more than `--max-rows` rows, an empty `pred_sql`, or no prediction for the question.

**BIRD rule.** For comparison with published BIRD numbers, each row also records `ex_bird`, BIRD's official rule: `set(pred_rows) == set(gold_rows)`. Under that rule duplicates and row order are ignored, columns must be in the same order, and floats are not rounded. `results.md` reports it for BIRD dev only. The main table uses the Spider rule on every set, so all columns are comparable. Because BIRD's rule does not round floats, a float result can match on one machine and not on another (`bird_dev_1473` for the base model: 20.8 on one machine, 20.7 on another); the Spider-rule numbers do not have this problem.

**Safety.** Databases are opened read-only, `ATTACH` is blocked, and a progress handler stops queries at the timeout.

### Differences from the official Spider script

| Point | Official | Here | Why |
|---|---|---|---|
| When order matters | `'order by'` anywhere in the gold SQL | Top-level `ORDER BY` only (via sqlglot) | An `ORDER BY ... LIMIT` inside a subquery does not order the output |
| Floats | Exact | Rounded to 6 decimals | Equivalent computations (`avg(x)` vs `sum(x)/count(x)`) can differ in the last bits |
| Column-permutation search | Random 20-row sample prunes candidates | Exact: candidates must have the same multiset of values | Deterministic |
| Timeouts | None for Spider, 30 s for BIRD | Relative to gold (see above) | Fair across machines (Colab CPU vs laptop) |

## Gold queries that fail, and the known quirks

A question whose gold SQL errors or times out (after `--gold-timeout`, 1,800 s) is **excluded for every system** and listed in the notes of `results.md`. All systems use the same denominator.

The three eval quirks Track A reported:

| id | Problem | How it is scored |
|---|---|---|
| `spider_dk_dev_0076` | Gold SQL has a syntax error | Excluded (gold error) |
| `bird_dev_0518`, `bird_dev_0701` | Gold takes over 30 s (`bird_dev_0701`: 300-600 s on Colab, 795 s on a laptop) | Scored. The gold timeout is 1,800 s (at 600 s `bird_dev_0701` still times out on a laptop and is excluded), and a prediction gets 3x the gold time, so a correct prediction is not cut off |

## Difficulty breakdowns

- **Spider sets** (Spider dev, Spider-Syn, Spider-Realistic, Spider-DK): the official Spider hardness levels (easy / medium / hard / extra), computed from each gold query by `t2s/hardness.py`. This is a port of `eval_hardness` from the official Spider evaluation script, quirks included, using sqlglot instead of Spider's parser.
- **BIRD dev**: BIRD's own `difficulty` labels (simple / moderate / challenging) from the meta file.
- **Spider-DK**: also broken down by `dk_type` from the meta file.

## Validation

| Check | Result |
|---|---|
| Gold-as-prediction, `data/spider_dev_100.jsonl` | 100.0% (100/100) |
| Gold-as-prediction, full Spider dev | 100.0% (1,034/1,034), about 10 s on a laptop |
| `t2s/hardness.py` vs the official labels (official rules run on the parsed SQL in Spider's `dev.json`) | Spider dev: 1,034/1,034 identical (easy 248, medium 446, hard 174, extra 166). Spider train: 8,656/8,659 (the 3 differences are parse errors in the official `sql` field) |
| Match rule vs the official `result_eq`, on gold SQL and broken versions of it (columns reversed, sort flipped or dropped, `DISTINCT` / `WHERE` dropped, `LIMIT` changed, `avg` rewritten) over all of Spider dev | Same verdict on all 2,642 pairs that ran (1,641 match, 1,001 no match). All 347 column-reversed queries match, as they should |
| Unit tests | `tests/test_evaluation.py` |
