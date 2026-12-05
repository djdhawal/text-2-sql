# Text-to-SQL Final Project: Scope

Nov 10, 2026 · @dhawal · **Dates revised Nov 29, 2026**: timeline compressed to finish Dec 6; scope unchanged.

## Summary

We fine-tune a small open code model to turn a database schema plus a natural-language question into SQLite SQL, and measure how well it generalizes to databases and phrasings it has never seen.

**Thesis:** schema-aware fine-tuning on varied data produces a text-to-SQL model that holds up on unseen databases, and execution feedback closes part of the remaining gap.

## Setup

| Piece | Decision |
| --- | --- |
| Model | One 1.5–7B code-tuned decoder (e.g. Qwen-Coder), size set by available GPU |
| Training method | QLoRA fine-tuning on a single GPU |
| Input format | Serialized schema (tables, columns, keys, optional sample values) + question |
| Target | SQL |
| Dialect | SQLite only |
| Training data | Spider train + BIRD train; extra datasets are a stretch goal |
| Metric | Execution accuracy (result sets match), nothing else |

## Evaluation

Every system is scored on the same evaluation sets, each testing a different kind of generalization.

| Eval set | What it tests |
| --- | --- |
| Spider dev | Unseen databases |
| BIRD dev | Unseen, messier databases with dirty values |
| Spider-Syn | Synonyms swapped into questions |
| Spider-Realistic | Questions that don't name columns explicitly |
| Spider-DK | Questions needing domain knowledge |
| Spider-only model on BIRD dev | Cross-dataset transfer |

**Results table rows:**

1. Base model, zero-shot
2. Fine-tuned on Spider only
3. Fine-tuned on Spider + BIRD
4. Best fine-tuned model + execute-and-retry (one regeneration on SQL error)

**Ablation:** schema with vs without sample values per column.

**Error analysis:** 100 failures from the best model, sorted into wrong table/column, wrong join, value mismatch, aggregation/grouping, and other.

## Shared file formats

All four tracks code against these two JSONL formats, agreed by Sun Nov 29. Until real files arrive, each person mocks upstream outputs with about 20 hand-made rows.

| File | Fields |
| --- | --- |
| Example file | id, db_id, db_path, question, schema_text, gold_sql, source |
| Prediction file | id, pred_sql, model_name, attempt |

The `source` field records which dataset an example came from, so training mixes can be filtered and weighted.

## Tracks

Data flows A → C → D → B: A builds prompts, C trains on them, D generates predictions, B scores them.

### Track A: Data and prompts

- Loaders for Spider, BIRD, Spider-Syn, Spider-Realistic and Spider-DK, all writing the example format
- Schema serializer with a sample-values flag (the ablation)
- Leakage check: no evaluation database or near-duplicate question in training
- After Dec 2: stretch datasets (KaggleDBQA as an extra unseen-database eval first, then extra training data), and lead the error analysis

### Track B: Evaluation harness

- Execution accuracy: run gold and predicted SQL on SQLite, compare result sets, handle timeouts and crashes
- Breakdowns by dataset, difficulty and robustness set
- One script that turns a folder of prediction files into the final results table

### Track C: Training

- GPU environment and QLoRA fine-tuning script, built first on hand-made test samples
- Runs: Spider-only, Spider + BIRD, sample-values ablation
- Owns checkpoints and training logs
- Hand-made samples test the loop only; all real runs use A's output

### Track D: Inference and retry

- Batched generation: checkpoint + example file → prediction file
- Zero-shot baseline predictions
- Execute-and-retry loop: on an SQL error, feed back the error and regenerate once
- Owns the report skeleton and results section

## Milestones

A milestone counts as done only when the person in the sign-off column has run it on their side. The Dec 1 gold-as-prediction check matters most: if evaluation is wrong, every later number is wrong.

| Due | Deliverable | Owner | Signed off by | Status |
| --- | --- | --- | --- | --- |
| Nov 29, 2026 | Agree on the two file formats | All | All | Done Nov 29 ([docs/formats.md](docs/formats.md)) |
| Nov 30, 2026 | 100 Spider dev rows in real format | A | B, D | Done: delivered Nov 29; signed off by B Dec 1 (every row validates and scores through the harness) and by D Dec 3 (every row validates; ids `spider_dev_0000`–`0099` on `concert_singer`, `pets_1`, `car_1`; `gold_as_pred.jsonl` matches row for row; every `schema_text` equals a fresh `serialize_schema` of its database; prompts and retry prompts build; D's Colab run executed the gold SQL of all 1,034 Spider dev questions, these included, with no gold errors) |
| Dec 1, 2026 | Eval scores gold-as-prediction at ~100% | B | All | Delivered Dec 1: 100% on `spider_dev_100` and on all 1,034 Spider dev rows ([docs/evaluation.md](docs/evaluation.md), PRs [#5](https://github.com/djdhawal/text-2-sql/pull/5), [#6](https://github.com/djdhawal/text-2-sql/pull/6)). A reports 100% on all five eval sets on the training VM ([PR #7](https://github.com/djdhawal/text-2-sql/pull/7)); signed off by D Dec 3 (100% on `spider_dev_100` on D's machine with both the harness and the quick scorer; a deliberately broken prediction file scores 13%, so the harness does reject wrong answers); signed off by C Dec 5 (ran `notebooks/eval_results.ipynb` on Colab: gold-as-prediction scores 100% on all five eval sets, 1,034 / 1,034 / 508 / 534 / 1,533 questions scored, and 100% on `spider_dev_100`; excluded for failing gold SQL: `spider_dk_dev_0076` and `bird_dev_0701` (timeout)) |
| Dec 1, 2026 | Training runs end to end on hand-made samples | C | D | Done Nov 30 (run by A, on a 640-row Spider train sample instead of hand-made rows): `trained/runs/smoke_1p5b.log`, 20 steps, loss 0.51 to 0.38, the adapter writes correct SQL for the first sample questions; then superseded by the four full runs. Signed off by D Dec 3 |
| Dec 1, 2026 | Inference writes predictions for 100 rows | D | B | Delivered Nov 30: `scripts/predict.py` wrote predictions for every eval set (run by A, see the progress log); signed off by B Dec 3 (every prediction file for the four Spider sets, 5 models, validates against the shared format, covers every question, and scores through the harness on B's machine; all 16 numbers match the official table exactly) |
| Dec 2, 2026 | All datasets + sample-values variant | A | C | Delivered Nov 29 to the shared Drive folder; `world` leakage fix merged ([PR #3](https://github.com/djdhawal/text-2-sql/pull/3)), `bird_train` 8,968 rows after re-clean; signed off by C Dec 4 (all seven example files match the stated row counts; every `_sv` file has the same ids, questions and gold SQL as its plain file; fields valid with no duplicate ids; leakage check over the training files against all five eval sets: 0 database overlaps, 0 near-duplicate questions, exit code 0; `notebooks/track_c_checks.ipynb`) |
| Dec 2, 2026 | Zero-shot numbers on Spider and BIRD dev | D, B | All | Delivered: `base_fp16` scored by B's harness on all five sets ([PR #9](https://github.com/djdhawal/text-2-sql/pull/9)); signed off by B Dec 3 (the frozen run reproduces all five numbers); awaiting sign-off (A, C, D) |
| Dec 3, 2026 | Spider-only and Spider + BIRD checkpoints | C | D | Spider-only: done Nov 30 (run by A; `trained/runs/spider_1p5b_plain/`: adapter and `run_config.json`, 8,550 rows, 535 steps, prompt v1), predictions on the four Spider sets scored by B's harness; signed off by D Dec 3. Spider + BIRD: trained Dec 2 ([PR #9](https://github.com/djdhawal/text-2-sql/pull/9)), published to `trained/runs/spider_bird_1p5b_plain/` on Drive Dec 3; awaiting D's sign-off |
| Dec 3, 2026 | Retry loop working on zero-shot outputs | D | B | Delivered Dec 3: `base_fp16` + retry on the four Spider sets, +0.6 to +1.5 points, nothing broken ([docs/retry.md](docs/retry.md#results)); signed off by B Dec 3 (re-scored D's `trained/preds_retry/` files on B's machine: the same 8 numbers, 97/146/66/74 retried, 0 broken, and `spider_dk_dev_0076` excluded as a gold error) |
| Dec 3, 2026 | Stretch data ready, or dropped | A | C | Dropped Dec 3 (hard cut-off; first in the cut order) |
| Dec 4, 2026 | Ablation checkpoint | C | D | Done Nov 30 (run by A; `trained/runs/spider_1p5b_sv/`: adapter and `run_config.json`, 8,386 of 8,550 rows kept at 3,072 tokens, 525 steps), predictions on the four Spider sets scored by B's harness. Signed off by D Dec 3 |
| Dec 4, 2026 | Full results table frozen | B | All | Frozen Dec 3: one harness run of every system on all five sets, 1,800 s gold timeout, all 1,534 BIRD dev questions scored ([results/results.md](results/results.md)); every number matches the official table; awaiting sign-off (All) |
| Dec 5, 2026 | Error analysis: 100 failures, 25 per person | A leads | D | Not started |
| Dec 6, 2026 | Report done, each person writes their track's section | D leads | All | Not started |

Each owner updates the status of their own rows. Last updated Dec 3, 2026 (results table frozen). Track A has also trained Spider-only checkpoints and run the sample-values ablation to help Track C (see the progress log); C and D own those rows and their sign-off.

## Progress log

Newest first.

| Date | Track | What happened |
| --- | --- | --- |
| Dec 3 | B | Results table frozen: one run of the harness on every prediction file (row-4 retry files in place of the originals), all five sets, on B's machine ([results/results.md](results/results.md), [results/results.json](results/results.json)). Every number matches the official table. The default gold timeout is now 1,800 s: `bird_dev_0701`'s gold query takes 795 s on a laptop, so at 300 or 600 s it was excluded on slower machines and rows 1-3 were scored on 1,533 BIRD questions instead of 1,534 (no number changes at one decimal). Under BIRD's own rule the base model is 20.8, not 20.7: one float result differs in the last bits between machines. |
| Dec 3 | A (for D) | Results row 4: execute-and-retry on the Spider + BIRD model, all five sets. Almost no gain (Spider dev 71.0 to 71.0, Syn +0.1, DK +0.2, BIRD dev 35.8 to 35.9; 3 questions fixed, none broken): about 90% of retries repeat the failed SQL. Every row of the results table now has numbers ([docs/retry.md](docs/retry.md), report section 7). Stretch datasets dropped at the Dec 3 cut-off. |
| Dec 3 | B | Sign-offs for D: re-ran the harness on B's machine on every Spider prediction file (5 models x 4 sets) and on D's retry files. Every number matches the official table and [docs/retry.md](docs/retry.md#results) exactly (e.g. Spider dev 60.4 to 61.3 with retry, Spider-DK 48.5 to 50.0). Inference and retry rows signed off. |
| Dec 3 | D | Sign-offs: A's 100 Spider dev rows, B's gold-as-prediction check (rerun locally: 100%), the training smoke run, the Spider-only checkpoint and the sample-values ablation checkpoint (checked on the shared Drive folder). Spider + BIRD waits until it is published to Drive. Report skeleton started in [report/report.md](report/report.md), with each section's owner and the results filled in so far. |
| Dec 3 | D | Retry on the zero-shot model (`base_fp16`, Colab T4): Spider dev 60.4 to 61.3, Syn 46.8 to 47.4, Realistic 49.0 to 49.6, DK 48.5 to 50.0, no correct answer broken. About 70% of retries repeat the SQL that just failed, so the model mostly ignores the error message; most failures are invented columns. Details in [docs/retry.md](docs/retry.md#results). |
| Dec 2 | D | Execute-and-retry loop: `scripts/retry.py` runs each first-attempt prediction on its database (gold is never run), and for each SQL error, timeout or empty prediction regenerates once from a retry prompt with the failed SQL and the SQLite error (`retry-v1`). Writes `attempt: 1` rows that B's harness scores as `+retry`. `notebooks/track_d_retry.ipynb` runs it on every eval set. See [docs/retry.md](docs/retry.md). |
| Dec 2 | A (for C) | Spider + BIRD fine-tune done (1,066 steps, 5 h on a T4). Official harness, BIRD dev: base 18.4, Spider-only 23.1, Spider + BIRD 35.8 (+12.7, p < 0.0001), with no loss on the Spider sets. Full table in [docs/training_notes.md](docs/training_notes.md#official-results-track-bs-harness). |
| Dec 1 | A | Colab eval notebook (`notebooks/eval_results.ipynb`): checks the harness with gold-as-prediction (100% on all five eval sets), scores every model, runs the paired tests, saves the table to Drive. |
| Dec 1 | B | Reviewed A's Colab eval notebook ([PR #7](https://github.com/djdhawal/text-2-sql/pull/7)): its `compare_models.py` reads the harness's `rows/` output correctly; tests pass. |
| Dec 1 | B | First harness run on A's Spider predictions (a partial local copy of the shared folder). Never below the quick scorer: 0 questions lost, and every gain checked (22 for `spider_1p5b_sv` on Spider dev) had the right columns in a different order, which the official Spider rule accepts. So the harness reads about 1–3 points above the numbers in `training_notes.md`. Small output fix merged ([PR #6](https://github.com/djdhawal/text-2-sql/pull/6)). |
| Dec 1 | B | Official evaluation harness: `scripts/evaluate.py` turns a folder of prediction files into the results table (Spider execution-match rule with column permutations, BIRD's own rule for BIRD dev, breakdowns by Spider hardness / BIRD difficulty / Spider-DK type, outcome shares, retry effect). Gold-as-prediction scores 100% on Spider dev; hardness matches the official labels on all 1,034 dev questions; the match rule agrees with the official one on 2,642 test queries. See [docs/evaluation.md](docs/evaluation.md) ([PR #5](https://github.com/djdhawal/text-2-sql/pull/5)). |
| Nov 30 | A (for C) | Exploratory plan-then-SQL run (the model writes a sqlglot query plan before the SQL): no gain over plain on any set. DAG/IR stays out of scope. |
| Nov 30 | A (for C) | Sample-values ablation on Spider: same on Spider dev (69.5%), +4 to +5.4 points on Syn, Realistic and DK (significant on Syn and DK). |
| Nov 30 | A (for C) | QLoRA fine-tune of Qwen2.5-Coder-1.5B on Spider train, one T4: Spider dev 57.8% zero-shot to 69.3% fine-tuned, +10 to +11.5 points on every robustness set. Details in [docs/training_notes.md](docs/training_notes.md). Adapters and predictions are in the shared Drive folder under `trained/`. |
| Nov 29 | A | Found that the leakage check missed BIRD train `world` ~ Spider dev `world_1` (a parser bug with types like `char(35)`). Fixed, with a re-clean notebook that removes about 95 `world` rows from `bird_train` on Drive ([PR #3](https://github.com/djdhawal/text-2-sql/pull/3)). |
| Nov 29 | A | Built every dataset on Colab and published it to the shared Drive folder `text2sql_shared` (3.5 GB: example files plus eval databases). Spider train 8,550 rows, BIRD train 9,067, Spider dev 1,034, BIRD dev 1,534, Spider-Syn 1,034, Spider-Realistic 508, Spider-DK 535, each with a sample-values (`_sv`) version. Leakage check removed `formula_1`, `soccer_1` and 12 near-duplicate questions from training ([PR #2](https://github.com/djdhawal/text-2-sql/pull/2)). |
| Nov 29 | A | Shared formats, schema serializer, Spider loader; `data/spider_dev_100.jsonl` and `data/preds/gold_as_pred.jsonl` committed for B and D ([PR #1](https://github.com/djdhawal/text-2-sql/pull/1)). |
| Nov 29 | All | Timeline compressed to finish Dec 6; file formats agreed. |

## Rules, cuts and out of scope

**Working rules**

- One prompt format, owned by Track A; every dataset goes through A's serializer.
- No evaluation database ever appears in training.
- If training slips, A helps C with runs after Dec 2.

**Cut order if time runs short**

1. Stretch datasets (hard cut-off Dec 3)
2. Sample-values ablation
3. Execute-and-retry loop

Rows 1–3 of the results table plus error analysis are a complete project on their own.

**Out of scope**

- Other SQL dialects (SQLite only)
- Custom architectures: DAG / intermediate representations, graph transformers
- Memorizing a single database's schema instead of reading it from the prompt
- More than one model size

**Parked for later:** a learned schema encoder whose embeddings are fed to the LLM as soft tokens and trained jointly, with a schema-reconstruction loss. Research question: can it match text serialization with far fewer tokens?

## Repo

- [docs/formats.md](docs/formats.md): the two JSONL formats, the `db_path` convention, the shared prompt template, the example files and the shared Drive folder
- **Data:** the example files and eval databases are in the shared Google Drive folder `text2sql_shared` (ask Track A for access); set `T2S_DATA_ROOT` to it
- **Trained models and predictions:** in the shared Drive folder under `text2sql_shared/trained/` (LoRA adapters and every prediction file; see [docs/training_notes.md](docs/training_notes.md#where-the-outputs-are)). Track A keeps the master copy in a private GCS bucket and publishes it with [notebooks/track_a_publish_models.ipynb](notebooks/track_a_publish_models.ipynb)
- [docs/evaluation.md](docs/evaluation.md): how predictions are scored, how to build the results table, the eval quirks and how the harness was validated
- [docs/retry.md](docs/retry.md): the execute-and-retry rule, the retry prompt, and how retry files are scored; [notebooks/track_d_retry.ipynb](notebooks/track_d_retry.ipynb) runs it on Colab
- [docs/training_notes.md](docs/training_notes.md): prompt lengths, the QLoRA setup that fits a T4, every run and its results
- [notebooks/track_a_step1.ipynb](notebooks/track_a_step1.ipynb): builds `data/spider_dev_100.jsonl` and `data/preds/gold_as_pred.jsonl`
- [notebooks/track_a_datasets.ipynb](notebooks/track_a_datasets.ipynb): downloads every dataset, builds every example file, runs the leakage check and publishes to Drive
- [notebooks/track_a_reclean.ipynb](notebooks/track_a_reclean.ipynb): re-runs the leakage cleaning on the Drive files without a rebuild
- `t2s/`: shared library (formats, schema serializer, dataset loaders, leakage check); `scripts/`: command-line entry points: data (`build_all.py`, `build_examples.py`, `check_leakage.py`, `make_gold_as_pred.py`, `token_lengths.py`, `build_plans.py`), training (`train_qlora.py`), inference (`predict.py`, `retry.py`) quick scoring (`score.py`, `compare_models.py`) and the official evaluation (`evaluate.py`)
