# Text-to-SQL Final Project: Scope

Nov 10, 2026 · @dhawal · **Dates revised Nov 29, 2026**: every date moved 17 days later; scope unchanged.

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
- After Dec 9: stretch datasets (KaggleDBQA as an extra unseen-database eval first, then extra training data), and lead the error analysis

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

A milestone counts as done only when the person in the sign-off column has run it on their side. The Dec 3 gold-as-prediction check matters most: if evaluation is wrong, every later number is wrong.

| Due | Deliverable | Owner | Signed off by | Status |
| --- | --- | --- | --- | --- |
| Nov 29, 2026 | Agree on the two file formats | All | All | Not started |
| Nov 30, 2026 | 100 Spider dev rows in real format | A | B, D | Not started |
| Dec 3, 2026 | Eval scores gold-as-prediction at ~100% | B | All | Not started |
| Dec 3, 2026 | Training runs end to end on hand-made samples | C | D | Not started |
| Dec 3, 2026 | Inference writes predictions for 100 rows | D | B | Not started |
| Dec 9, 2026 | All datasets + sample-values variant | A | C | Not started |
| Dec 9, 2026 | Zero-shot numbers on Spider and BIRD dev | D, B | All | Not started |
| Dec 16, 2026 | Spider-only and Spider + BIRD checkpoints | C | D | Not started |
| Dec 16, 2026 | Retry loop working on zero-shot outputs | D | B | Not started |
| Dec 16, 2026 | Stretch data ready, or dropped | A | C | Not started |
| Dec 22, 2026 | Ablation checkpoint | C | D | Not started |
| Dec 22, 2026 | Full results table frozen | B | All | Not started |
| Dec 25, 2026 | Error analysis: 100 failures, 25 per person | A leads | D | Not started |
| Dec 30, 2026 | Report done, each person writes their track's section | D leads | All | Not started |

## Rules, cuts and out of scope

**Working rules**

- One prompt format, owned by Track A; every dataset goes through A's serializer.
- No evaluation database ever appears in training.
- Christmas is Fri Dec 25, so front-load that week's work.
- If training slips, A helps C with runs after Dec 9.

**Cut order if time runs short**

1. Stretch datasets (hard cut-off Dec 16)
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

- [docs/formats.md](docs/formats.md): the two JSONL formats, the `db_path` convention and the shared prompt template
- [notebooks/track_a_step1.ipynb](notebooks/track_a_step1.ipynb): Colab notebook that downloads Spider and builds `data/spider_dev_100.jsonl` and `data/preds/gold_as_pred.jsonl`
- `t2s/`: shared library (formats, schema serializer, dataset loaders); `scripts/`: command-line entry points
