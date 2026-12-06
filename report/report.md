# Schema-Aware Fine-Tuning for Text-to-SQL: How Far Does a 1.5B Model Generalize?

*Final project report, December 6, 2026.*

## Abstract

We fine-tune a small open code model, Qwen2.5-Coder-1.5B, for SQLite text-to-SQL with QLoRA on a single T4 GPU, training on Spider and BIRD. We evaluate it on five held-out sets, each testing a different kind of generalization: unseen databases (Spider dev), larger and messier databases (BIRD dev), synonym substitution (Spider-Syn), questions that don't name the columns (Spider-Realistic) and questions that need domain knowledge (Spider-DK). Fine-tuning raises execution accuracy by 11 points on Spider dev and by 8 to 12 on the robustness sets. Adding BIRD to the training data raises BIRD dev by 12.7 points with no loss on Spider. Example column values in the schema add 3 to 5 points on the robustness sets but nothing on Spider dev. Execute-and-retry, which regenerates a query that fails to run, adds 0.6 to 1.5 points to the base model and at most one question per set to the fine-tuned model. An analysis of 100 failures shows why: 81 of them run without error but read the wrong table or column, join wrongly or filter on the wrong value. Schema-aware fine-tuning on varied data generalizes well; execution feedback, without training the model to use it, does not.

## 1 Introduction

Text-to-SQL maps a natural-language question and a database schema to an executable SQL query. Large models do well on standard benchmarks, but a model that is useful in practice has to work on databases it has never seen, with messy values, and with questions that do not use the schema's own words.

We fine-tune a small open code model, Qwen2.5-Coder-1.5B, with QLoRA on a single T4 GPU, and measure how well it generalizes along five axes: unseen databases (Spider dev), unseen and messier databases (BIRD dev), synonym substitution (Spider-Syn), questions without explicit column mentions (Spider-Realistic), and questions that need domain knowledge (Spider-DK).

**Thesis:** schema-aware fine-tuning on varied data produces a text-to-SQL model that holds up on unseen databases, and execution feedback closes part of the remaining gap.

**Contributions:**

1. A shared pipeline (data, training, inference, evaluation) with a leakage check that keeps every evaluation database out of training. It found three Spider/BIRD overlaps.
2. Fine-tuning results on five evaluation sets, with paired significance tests: +11 points on Spider dev, and +12.7 on BIRD dev from adding BIRD to the training data.
3. A sample-values ablation: example column values in the schema help where questions don't name the column.
4. An execute-and-retry loop that uses only the prediction's own execution, never the gold answer, and an analysis of why its gain is small.
5. An error analysis of 100 failures of the best model, which shows that most failures run without error and so are out of reach of execution feedback.

## 2 Related work

- **Benchmarks.** Spider (Yu et al., 2018) is the standard cross-domain text-to-SQL benchmark: about 10,000 questions over 200 databases, split so that the dev databases never appear in training, which tests generalization to unseen schemas. BIRD (Li et al., 2023) uses larger, real-world databases with dirty values and adds external-knowledge hints ("evidence") to each question; models score far lower on it than on Spider. Three variants of Spider dev test robustness to how the question is phrased. Spider-Syn (Gan et al., 2021a) replaces schema words in the question with synonyms, so the question no longer matches the column names. Spider-Realistic (Deng et al., 2021) removes explicit mentions of column names. Spider-DK (Gan et al., 2021b) adds questions that need domain knowledge, such as knowing that "oldest" means the earliest birth date. Together they let us separate generalization to new databases from robustness to the wording of the question.
- **Evaluation** (B). Spider introduced two metrics: exact set match, which compares the predicted and gold queries clause by clause, and execution accuracy, which compares their results (Yu et al., 2018). Exact match rejects correct queries written differently from the gold. Execution accuracy accepts wrong queries whose result happens to match on the one database provided. Zhong et al. (2020) reduce those false positives with test-suite accuracy: each query is run on a set of distilled databases built to tell close queries apart, and their `result_eq` matching rule is the one we use. BIRD (Li et al., 2023) reports execution accuracy with a simpler set comparison, plus a valid efficiency score that also rewards fast queries. We report execution accuracy with the test-suite matching rule on all five sets and BIRD's own rule on BIRD dev (section 6).
- **Parameter-efficient fine-tuning** (C). LoRA (Hu et al., 2021) keeps the pretrained weights fixed and trains small low-rank matrices added to each Transformer layer, so only a small share of the parameters is trained. QLoRA (Dettmers et al., 2023) backpropagates gradients through a frozen 4-bit quantized model into LoRA adapters, using three techniques: the 4-bit NormalFloat (NF4) data type, double quantization of the quantization constants, and paged optimizers that avoid memory spikes during gradient checkpointing. Our training script uses all three (4-bit NF4 with double quantization, and paged 8-bit AdamW), which lets a 1.5B model train on one T4. The base model is Qwen2.5-Coder-1.5B (Hui et al., 2024), part of a series of code models from 0.5B to 32B parameters built on the Qwen2.5 architecture and further pretrained on over 5.5 trillion tokens. We did not compare QLoRA with full fine-tuning or with other adapter methods, so we cannot say what it costs in accuracy here.
- **Execution feedback and self-correction.** Execution-guided decoding (Wang et al., 2018) runs partial queries during decoding and discards candidates that fail or return nothing. Self-debugging (Chen et al., 2023) prompts a large model to explain its code and revise it using execution results, and DIN-SQL (Pourreza and Rafiei, 2023) adds a self-correction step to a prompted pipeline. These methods rely on large models that follow instructions well, or on search over many candidates. Our execute-and-retry loop is the simplest version: one greedy regeneration with the SQLite error message, using only the prediction's own execution. We test whether it helps a small fine-tuned model that was never trained to read error messages (Sections 5 and 7.4).

## 3 Data and prompt

**Datasets.** We train on Spider train and BIRD train and evaluate on five held-out sets. Each file is a JSONL of examples with one shared format (`docs/formats.md`): an id, the database, the question, the serialized schema and the gold SQL. For BIRD, the question carries the dataset's evidence as a `Hint:` line.

| Set | Use | Rows | Tests |
|---|---|---:|---|
| Spider train | Training | 8,550 | |
| BIRD train | Training (Spider + BIRD model) | 8,968 | |
| Spider dev | Evaluation | 1,034 | Unseen databases |
| BIRD dev | Evaluation | 1,534 | Unseen, larger and dirtier databases |
| Spider-Syn | Evaluation | 1,034 | Synonyms for schema words |
| Spider-Realistic | Evaluation | 508 | No explicit column mentions |
| Spider-DK | Evaluation | 535 (534 scored) | Domain knowledge |

Training counts are after cleaning: we drop rows whose gold SQL fails to run (3 in Spider train, 361 in BIRD train) and the rows removed by the leakage check below.

**Prompt.** Every system uses one prompt template (v1, in `t2s/schema.py`):

```
### SQLite database schema
{schema_text}

### Question
{question}

### SQL
```

The schema has one line per table, listing each column with its declared type and marking primary keys, followed by the foreign keys:

```
table stadium: stadium_id (INTEGER, primary key), name (TEXT), capacity (INTEGER)
table concert: concert_id (INTEGER, primary key), stadium_id (TEXT)
foreign keys:
  concert.stadium_id -> stadium.stadium_id
```

For the sample-values ablation, each column also lists up to 3 distinct values read from the database, with text values cut to 40 characters, for example `country (TEXT) [examples: 'France', 'USA']`. Only the schema text changes; ids, questions and gold SQL are identical.

**Leakage check.** No evaluation database may appear in training. `scripts/check_leakage.py` flags a training and an evaluation database as the same if they share a name, have an identical schema, or have a similar schema (at least 8 shared table and column names, covering at least 80% of the smaller database's columns). The last rule catches one source database reused under a new name. It also flags near-duplicate questions (identical after normalization, or token-set Jaccard similarity of 0.9 or more). Spider and BIRD are not disjoint, and the check found three overlaps:

| Training database | Evaluation database | Match |
|---|---|---|
| Spider train `formula_1` | BIRD dev `formula_1` | Same name (Ergast F1 data) |
| Spider train `soccer_1` | BIRD dev `european_football_2` | Similar schema (Kaggle European Soccer) |
| BIRD train `world` | Spider dev `world_1` | Similar schema (MySQL `world` sample database) |

Every training row on these databases was removed, as were 12 near-duplicate Spider train questions: 106 Spider train rows and the BIRD `world` rows in all.

**Gold quirks.** One Spider-DK gold query has a syntax error (`spider_dk_dev_0076`), so that question is excluded for every system. Two BIRD dev gold queries take more than 30 s on a Colab CPU (`bird_dev_0518`, `bird_dev_0701`); the harness gives gold queries 1,800 s so they are scored on any machine (Section 6.2).

**Prompt length.** Counted with the Qwen tokenizer (prompt, gold SQL and end-of-sequence token), the median training row is 301 tokens for Spider and 518 for BIRD. Every Spider row fits in 3,072 tokens, and 94.8% of BIRD rows do. Sample values make prompts much longer, most of all on BIRD, whose databases have many wide text columns: BIRD train goes from a median of 518 to 1,591 tokens, with 16.5% of rows over 3,072, and BIRD dev from 567 to 2,505. Rows that long don't fit in T4 memory for training, and dropping them would remove the largest schemas and bias the comparison. So the sample-values ablation is run on Spider only (Section 7.3).

## 4 Training

**Method.** We fine-tune Qwen2.5-Coder-1.5B (base) with QLoRA on one NVIDIA T4 (which has no bf16 and no FlashAttention-2). The base model is loaded in 4-bit NF4 with double quantization and fp16 compute. LoRA adapters (r = 16, alpha = 32, dropout 0.05) sit on every attention and MLP projection (q, k, v, o, gate, up, down): 18.5M trainable parameters, 1.2% of the model. The model reads the prompt (schema + question, prompt v1) and the loss is computed on the SQL and end-of-sequence tokens only. We train for one epoch with an effective batch of 16, paged 8-bit AdamW, learning rate 2e-4 with a cosine schedule and 3% warmup, length-grouped batches and gradient checkpointing. All runs use seed 42.

**Sequence length.** Rows longer than 3,072 tokens are dropped, never truncated, because a truncated schema or SQL would teach the model something false. This keeps every Spider train row and 94.8% of BIRD train (464 of 8,968 BIRD rows dropped). BIRD has many wide text columns, so adding sample values makes its prompts far longer (median 518 tokens plain, 1,591 with sample values; 16.5% over 3,072). Training on that file would drop the largest schemas and bias the comparison, so the sample-values ablation runs on Spider only.

**Runs.**

| Run | Train data | Rows kept | Steps | Time (T4) | Mean train loss | Peak GPU memory |
|---|---|---:|---:|---:|---:|---:|
| Spider only | Spider train | 8,550 | 535 | 127 min | 0.181 | 6.6 GB |
| Spider + BIRD | Spider train + BIRD train | 17,054 | 1,066 | 301 min | 0.182 | 6.8 GB |
| Sample-values ablation | Spider train with sample values | 8,386 | 525 | 216 min | 0.177 | 7.2 GB |
| Exploratory: plan, then SQL | Spider train + sqlglot plans | 8,550 | 535 | 140 min | 0.089 | 6.9 GB |

Each setting was trained once. Track A ran the Spider-only, sample-values and plan runs on Nov 30 and the Spider + BIRD run on Dec 2, on Track C's behalf. The exact commands and logs are in `text2sql_shared/trained/runs/`. Mean train loss is the trainer's average training loss over the whole run (`train_loss` in each run's `run_config.json`), and peak memory is the `peak_gpu_mem_gb` recorded there; all four runs report a Tesla T4. Loss is not comparable across rows, because the data and prompts differ. The saved configs of the three later runs record 4-bit quantization and gradient checkpointing; the Spider-only run was made with an earlier version of the script and its config does not record those fields.

**Memory and throughput.** Qwen's vocabulary has 152k tokens, so the logits for even a few long rows take gigabytes. With a micro-batch of 4 the first (longest) batch runs out of memory on a T4, so we use a micro-batch of 1 with 16 gradient-accumulation steps. The recorded peak GPU memory of the four runs is 6.6 to 7.2 GB. The time per optimizer step (16 rows), from each run's time and step count, was 14.2 s for Spider-only, 16.9 s for Spider + BIRD, 24.7 s with sample values and 15.7 s for plan-then-SQL. In a separate 12-step throughput test, the 4-bit kernels rather than the batch size limited the speed. The three later runs used the standard loss (`loss: full` in their configs), which computes logits at every position of the sequence while the prompt tokens are masked out of the loss; the Spider-only config does not record its loss mode. The script also has a target-only option that computes logits only at SQL positions; in a GPU check it gave the same loss as the standard loss (1.031540 in both) with about 10x less logits memory, but these runs did not use it. On a fp16 base, plain LoRA was 1.35x faster in the throughput test (10.0 vs 13.5 s per step), but the plan specifies QLoRA, so every run uses it.

**What training bought.** Execution accuracy from Track B's frozen results (Section 7). Fine-tuning on Spider raises Spider dev from 60.4 to 71.5 (+11.1), Spider-Syn from 46.8 to 56.2 (+9.4), Spider-Realistic from 49.0 to 61.4 (+12.4) and Spider-DK from 48.5 to 56.9 (+8.4). Adding BIRD to the training data raises BIRD dev from 23.1 to 35.8 (+12.7; Spider-only fine-tuning had raised it from 18.4 to 23.1). On the four Spider sets the Spider + BIRD model differs from the Spider-only model by −0.5 to +1.3 points, and none of the differences is significant (paired tests, p = 0.29 to 1.00). The exploratory plan-then-SQL run (the model first writes a query plan derived from the gold SQL) gave no gain on any set (Section 7.5).

**Limitations of the training study.** One seed per setting, so the paired tests in Section 7 cover which questions were sampled, not run-to-run variation. One model size. The sample-values run kept 1.9% fewer rows than its plain counterpart, which if anything works against it.

## 5 Inference and execute-and-retry

**Inference.** For every system we decode greedily in fp16, with the LoRA weights merged into the base model. We batch prompts by length and stop at the first `###` section header. A post-processing step takes one SQL statement from the generation: it strips code fences and cuts at the first `;` outside quotes and comments. Every system uses the same prompt (v1), except the ablation, which uses the sample-values schema.

**Execute-and-retry.** After the first attempt, we run each predicted query read-only on its own database, with a 30 s timeout. If the query raises an SQL error, times out, or is empty, the model gets **one** more attempt from a retry prompt. The retry prompt is the original prompt with two sections inserted before `### SQL`:

```
### Previous SQL
{the failed query}

### Error
{the SQLite error message, e.g. "no such column: concert.Singer_ID"}
```

Only the prediction is executed to decide whether to retry. The gold query is never used, since using it would leak the answer. So a query that runs but returns the wrong rows is never retried: the loop can only fix queries that fail outright. That share of first attempts (9–15% per set, mostly `no such column`) caps the possible gain. The retry is written as a second prediction row (`attempt: 1`), and the harness scores the first attempt and the with-retry result side by side.

Retry is cheap because only failing queries are regenerated: on the base model, generation took under 2 minutes per evaluation set on a T4 (about 2 examples/s).

## 6 Evaluation

Every number in this report comes from one evaluation harness (`scripts/evaluate.py`), applied the same way to every system and every evaluation set. Its input is a folder of prediction files. Its output is the results table, the breakdowns below, and one row per question that the significance tests and the error analysis read.

### 6.1 Metric

We report **execution accuracy**: a prediction is correct when it runs on the question's database and returns the same result as the gold query. "The same result" follows the Spider execution-match rule (`result_eq` in the test-suite evaluation of Zhong et al., 2020):

- the two results have the same number of rows and columns;
- **column order does not matter:** the prediction matches if some reordering of its columns, the same for every row, makes the results equal, so `SELECT name, age` matches `SELECT age, name`;
- rows are compared as a **multiset** (duplicates count), or as an **ordered list** when the gold query has a top-level `ORDER BY`;
- two empty results match;
- floats are rounded to 6 decimals, and `1` equals `1.0` (section 6.3).

A prediction is **wrong** if it raises an SQL error, is empty or missing, returns more than 100,000 rows, or runs past its time limit. The time limit is max(30 s, 3× the gold query's own time), so the limit is relative to the machine and a correct but slow query on a large BIRD database is not cut off.

We use the same rule on all five sets, so the columns of the results table are comparable. For BIRD dev we also report **BIRD's official rule** (Li et al., 2023), which compares the two results as sets: duplicates and row order are ignored, but column order matters. That number is directly comparable with published BIRD results.

### 6.2 Running the queries

Databases are opened read-only and `ATTACH` is blocked, so a generated query cannot change or reach outside its database. Each gold query runs once per question and its result is shared by every system, which keeps the full table to about 16 minutes on a laptop CPU for 8 systems over 5 sets (4,645 questions).

A question whose gold query fails is excluded for every system, so all systems share one denominator. One gold query has a syntax error (`spider_dk_dev_0076`), which leaves 534 Spider-DK questions. The gold queries also get a time limit, of 1,800 s. The slowest one, `bird_dev_0701`, takes 300 to 600 s on a Colab CPU and 795 s on a laptop. At a shorter limit it would be dropped on some machines but not others, and the BIRD denominator would depend on where the table was built. With 1,800 s, all 1,534 BIRD dev questions are scored for every system.

### 6.3 Differences from the official scripts

We follow the official Spider execution rule with three changes, each chosen to make the verdict independent of how a query is written or where it runs:

| | Official Spider script | Our harness | Why |
|---|---|---|---|
| When row order matters | `order by` anywhere in the gold SQL | Only a top-level `ORDER BY` (parsed with sqlglot) | An `ORDER BY ... LIMIT` inside a subquery does not order the output |
| Floats | Compared exactly | Rounded to 6 decimals | Equivalent computations (`avg(x)` vs `sum(x) / count(x)`) can differ in the last bits |
| Column-order search | Pruned with a random sample of 20 rows | Exact: candidate columns must hold the same multiset of values | Deterministic |

The float rounding matters in practice. BIRD's own rule does not round, and one question (`bird_dev_1473`) returns a float that matches the gold result exactly on one machine and differs in the last bits on another. As a result, the base model's BIRD-rule score is 20.8 on one machine and 20.7 on the other. The Spider-rule numbers are the same on both.

### 6.4 Breakdowns

Besides the overall score, the harness breaks every result down three ways:

- **Spider difficulty.** The four Spider sets use the official hardness levels (easy, medium, hard, extra), computed from each gold query. Spider's evaluation script computes them from its own parsed representation of the SQL, which the robustness sets do not ship. We therefore ported the official `eval_hardness` rules to sqlglot, including their quirks, so every Spider-style set gets labels from the same code.
- **BIRD difficulty.** BIRD dev uses BIRD's own labels: simple, moderate and challenging, with 925, 464 and 145 questions.
- **Spider-DK knowledge type.** Spider-DK is also broken down by the kind of domain knowledge each question needs.

The harness also reports an **outcome share** for each system and set: correct, wrong result, `no such column`, syntax error, timeout, and so on. They show, for example, that `no such column` (an invented column name) is the most common execution error for every system on every set. Finally, it reports the **effect of execute-and-retry**: how many questions the retry fixes and how many it breaks.

### 6.5 Validation

We checked the harness against the official tools before scoring any model:

| Check | Result |
|---|---|
| Gold SQL scored as the prediction | 100% on every scored question of all five evaluation sets (e.g. 1,034 of 1,034 on Spider dev) |
| Hardness port vs the official labels | Identical on all 1,034 Spider dev questions (easy 248, medium 446, hard 174, extra 166); 8,656 of 8,659 on Spider train, where the 3 differences are parse errors in the official annotations |
| Match rule vs the official `result_eq` | Same verdict on all 2,642 query pairs that ran: the Spider dev gold queries and altered versions of them (columns reversed, sort flipped or dropped, `DISTINCT` or `WHERE` dropped, `LIMIT` changed, `avg` rewritten). 1,641 pairs match and 1,001 do not; all 347 column-reversed queries match, as they should |
| Reproducibility | The final table was built twice: on the training VM, and from the shared files on a laptop. Every number in the main table agrees |

### 6.6 Significance

Every system is scored on the same questions, so we compare two systems with an **exact two-sided McNemar test** on the questions where exactly one of them is correct (`scripts/compare_models.py`). We report the net number of questions gained and the p-value. The test accounts for which questions happen to be in each evaluation set. It does not account for training randomness: each setting was trained once, with one seed.

### 6.7 Limits of execution accuracy

Execution accuracy on a single database can accept a wrong query whose result happens to match. The clearest case is an empty gold result, which any query returning no rows matches. Of the Spider + BIRD model's 734 correct answers on Spider dev, 39 (5.3%) are on questions whose gold result is empty. The share is highest on Spider-DK: 43 of 310 correct answers (13.9%). No BIRD dev gold query returns an empty result.

Zhong et al. (2020) reduce these false positives by running each query on a suite of distilled databases, not just the one shipped database. Distilled test suites were released for Spider but not for BIRD, so to keep all five sets on one metric we use single-database execution accuracy everywhere. Our numbers should be read as an upper bound on what test-suite accuracy would give.

## 7 Results

### 7.1 Main table

Execution accuracy (%). All models are Qwen2.5-Coder-1.5B, greedy decoding, prompt v1.

| # | System | Spider dev | Spider-Syn | Spider-Realistic | Spider-DK | BIRD dev |
|---|---|---:|---:|---:|---:|---:|
| 1 | Base model, zero-shot | 60.4 | 46.8 | 49.0 | 48.5 | 18.4 |
| 2 | Fine-tuned on Spider | 71.5 | 56.2 | 61.4 | 56.9 | 23.1 |
| 3 | Fine-tuned on Spider + BIRD | 71.0 | 57.5 | 61.6 | 58.1 | **35.8** |
| 4 | Best fine-tuned model (Spider + BIRD) + execute-and-retry | 71.0 | 57.6 | 61.6 | 58.2 | 35.9 |
| | *n scored* | 1,034 | 1,034 | 508 | 534 | 1,534 |

Row 4 was run by A on Dec 3 (`scripts/retry.py` on a T4). The table was frozen on Dec 3 by one harness run over every prediction file with the same settings for every row ([results/results.md](../results/results.md)). The gold timeout is 1,800 s, so all 1,534 BIRD dev questions are scored for every system: the slowest gold query, `bird_dev_0701`, takes 300 to 600 s on a Colab CPU and 795 s on a laptop, and would otherwise be excluded on a slow machine. The frozen run reproduces every number in the table.

Under BIRD's own rule (result sets equal, column order matters), BIRD dev is 20.8 (base), 25.4 (Spider only), 40.1 (Spider + BIRD) and 40.2 (with retry).

### 7.2 What fine-tuning buys

Paired tests (exact McNemar), net questions gained by the second system:

| Comparison | Spider dev | Syn | Realistic | DK | BIRD dev |
|---|---|---|---|---|---|
| Fine-tuned on Spider vs base | +114, p < 0.0001 | +97, p < 0.0001 | +63, p < 0.0001 | +45, p = 0.0001 | +72, p < 0.0001 |
| Spider + BIRD vs Spider only | −5, p = 0.71 | +14, p = 0.29 | +1, p = 1.00 | +6, p = 0.53 | **+195, p < 0.0001** |

- **Fine-tuning helps on every set:** +11 points on Spider dev and +7 to +12 on the robustness sets.
- **Cross-dataset transfer is weak.** The Spider-only model gains only 4.7 points on BIRD dev (18.4 to 23.1), while training on BIRD as well gains another 12.7 (to 35.8), with no loss on any Spider set.
- **The robustness gap does not close.** Every model is 10–15 points lower on Syn, Realistic and DK than on Spider dev.

### 7.3 Ablation: sample values in the schema

Spider-only training, with and without up to 3 example values per column in the schema (Spider sets only: with sample values, BIRD prompts exceed what fits on a T4):

| System | Spider dev | Spider-Syn | Spider-Realistic | Spider-DK |
|---|---:|---:|---:|---:|
| Fine-tuned on Spider | 71.5 | 56.2 | 61.4 | 56.9 |
| + sample values | 71.7 | **60.3** | **64.8** | **62.2** |
| Net questions (McNemar p) | +2 (0.93) | +42 (0.003) | +17 (0.09) | +28 (0.003) |

Sample values make no difference on Spider dev but help on every robustness set, significantly on Syn and DK. When the question doesn't use the column's name, seeing the column's values helps the model find it.

### 7.4 Execute-and-retry

On the zero-shot base model (the Dec 3 milestone run):

| Set | No retry | With retry | Gain | Failed first try | Retry repeats failed SQL | Fixed | Broken |
|---|---:|---:|---:|---:|---:|---:|---:|
| Spider dev | 60.4 | 61.3 | +0.9 | 97 | 65 (67%) | 9 | 0 |
| Spider-Syn | 46.8 | 47.4 | +0.6 | 146 | 104 (71%) | 6 | 0 |
| Spider-Realistic | 49.0 | 49.6 | +0.6 | 66 | 47 (71%) | 3 | 0 |
| Spider-DK | 48.5 | 50.0 | +1.5 | 74 | 51 (69%) | 8 | 0 |

Retry never hurts, since only failing queries are retried, but it gains little. About 70% of retries repeat the exact query that just failed: the model was never trained to read an error message, and greedy decoding has no reason to change its answer. Most failures are invented column names (`no such column`: 77 of 97 on Spider dev).

On the best fine-tuned model (Spider + BIRD, row 4):

| Set | No retry | With retry | Gain | Failed first try | Retry repeats failed SQL | Fixed | Broken |
|---|---:|---:|---:|---:|---:|---:|---:|
| Spider dev | 71.0 | 71.0 | +0.0 | 70 | 64 (91%) | 0 | 0 |
| Spider-Syn | 57.5 | 57.6 | +0.1 | 106 | 95 (90%) | 1 | 0 |
| Spider-Realistic | 61.6 | 61.6 | +0.0 | 45 | 43 (96%) | 0 | 0 |
| Spider-DK | 58.1 | 58.2 | +0.2 | 35 | 27 (77%) | 1 | 0 |
| BIRD dev | 35.8 | 35.9 | +0.1 | 311 | 295 (95%) | 1 | 0 |

On the fine-tuned model retry does almost nothing: 3 questions fixed across all five sets. Fine-tuning makes the model more confident in its first answer, so it repeats the failed query even more often (77–96% against about 70% for the base model). On BIRD dev, 275 of the 311 failures are `no such column`, so the error-feedback idea targets the right failures; the model just doesn't use the feedback.

### 7.5 Exploratory: plan, then SQL

The model first writes a query plan derived from the gold SQL with sqlglot, then the SQL. On Spider dev this gives 71.5, Syn 56.6, Realistic 61.6, DK 55.8: no gain over plain SQL on any set. The plan is a function of the SQL, so it carries no information the SQL doesn't.

## 8 Error analysis

We sampled 100 failures of the best system, the Spider + BIRD model with execute-and-retry (row 4), from the harness's per-question rows: 20 from each evaluation set, with seed 20261204 (`scripts/sample_failures.py`). A failure is a scored question the system got wrong; questions whose gold query fails are already excluded. Each failure was given one of five categories, with a one-line note:

- **wrong table/column:** the query uses a table or column that doesn't exist, or the wrong one;
- **wrong join:** the right tables, joined wrongly or not at all, or on the wrong key;
- **value mismatch:** the wrong literal in a condition (spelling, case, format);
- **aggregation/grouping:** a wrong or missing aggregate, `GROUP BY`, `HAVING`, `DISTINCT`, `ORDER BY` or `LIMIT`;
- **other:** anything else, with a tag in the note (set logic, filter, output columns, gold issue, syntax, unclear).

The labels are in `analysis/errors_A.csv` to `errors_D.csv`.

### 8.1 What goes wrong

| Category | Spider dev | Syn | Realistic | DK | BIRD dev | All |
|---|---:|---:|---:|---:|---:|---:|
| wrong table/column | 6 | 7 | 12 | 4 | 9 | **38** |
| wrong join | 5 | 1 | 1 | 6 | 2 | 15 |
| value mismatch | 4 | 1 | 1 | 5 | 5 | 16 |
| aggregation/grouping | 1 | 2 | 2 | 5 | 1 | 11 |
| other | 4 | 9 | 4 | 0 | 3 | 20 |

The 20 `other` failures split into set logic (6), filter (5), gold issue (5), output columns (2), syntax (1) and unclear (1). With 20 failures per set, the per-set counts show which kinds of failure occur where, not precise rates.

**Most failures run without error.** 81 of the 100 queries run and return a wrong result. Only 19 raise an error: 16 `no such column`, 1 `no such table`, 1 syntax error and 1 other. Since this is the system with retry, each of those 19 was already retried once and failed again. Execute-and-retry can only act on queries that fail outright, so at best it reaches about a fifth of the failures (Section 7.4). The clearest case is the column `PetType` in the pets database, which the model writes as `pet_type` in 5 of the 100 failures, across three sets. Each raises `no such column: pet_type`, and the retried query still uses the same name.

**Reading the schema wrongly is the largest group (53 of 100: 38 wrong table or column, 15 wrong join).** Often the query is valid and plausible, but it reads the wrong table. For "Which language is the most popular in Aruba?" (`spider_dev_0712`) the model looks up Aruba in `city`, which returns no rows, where the gold uses `country` and returns `Papiamento`. In `spider_syn_dev_0195` ("How many airways are from USA?") it counts rows in `airports` and returns 0, where the gold counts `AIRLINES` and returns 12. In joins, the typical error is to skip a table, so a column is read from a table that doesn't have it (`spider_dk_dev_0504`, `no such column`), or a foreign-key id is compared with a name (`spider_dk_dev_0213` compares the airline id in `flights` with the text `'JetBlue'`).

**The paraphrased sets fail the way their changes predict.** Spider-Realistic removes column names from the question, and it has the most wrong-column failures (12 of 20). For example, "US territory nations" is read as `Continent = 'North America'` where the gold uses `GovernmentForm = 'US Territory'` (`spider_realistic_dev_0362`). Spider-Syn swaps schema words for synonyms, and the model often turns the synonym into an invented filter: "vocalists" becomes `Is_male = 0` (`spider_syn_dev_0002`) or `Citizenship = 'Vocalist'` (`spider_syn_dev_1025`). These are the failures that sample values could help with, and sample values do raise accuracy on these sets (Section 7.3). We did not rerun these 100 failures with sample values, so this link is a hypothesis, not a measured result.

**Value mismatches come from how values are stored.** Comparisons on text in SQLite are case-sensitive. In `spider_dev_0113` the model writes `'France'` where the stored value is `france`, so it counts 0 where the gold counts 3. In `bird_dev_0839`, `'brown'` against the stored `Brown` returns 0 rows instead of 91. Elsewhere the model shortens a name (`'JetBlue'` for `'JetBlue Airways'`, `spider_dk_dev_0179`) or ignores a format that BIRD's evidence gives (`'Euro'` for `'EUR'` in `bird_dev_1487`; `'double bond'` for `'='` in `bird_dev_0294`). Spider-DK and BIRD dev have the most value mismatches, 5 each. Even so, BIRD failures are mostly not value mismatches: 9 of its 20 are a wrong table or column, often a similar column in another table, such as `pitStops.time` (time of day) for `duration` in `bird_dev_1007`.

**Spider-DK's domain knowledge often shows up as sort order.** Four of its five aggregation/grouping failures return the right rows in the wrong order: "oldest" and "youngest" need to be mapped to the direction of a sort on a birth date or founding year, and the model gets the direction or the column wrong (`spider_dk_dev_0343`, `0385`, `0407`, `0412`).

**Some failures are gold-query problems.** In 5 of the 100, the gold query is questionable and the prediction may be right. In `spider_realistic_dev_0192` the gold filter compares against a lowercase string that never matches the stored `Little Lever Urban District`, so it excludes nobody; the model's query excludes the one matching teacher, which answers the question correctly. In `spider_dev_0961` the gold uses `max(age)` for "youngest". These count against the model because the harness compares with the gold, so the error rate is slightly overstated (see also Section 6.7).

### 8.2 Decisions and limits of this analysis

- The 25 failures in `errors_C.csv` were labeled by reading the SQL and then checked by running the gold and predicted queries on the real databases (read-only, 30 s limit). The other 75 were labeled from the SQL alone. As a consistency check, we labeled C's 25 independently from the SQL alone: the two labelings agree on 20 of 25. Four of the five disagreements are between wrong table/column, wrong join and aggregation/grouping; the fifth is an invented filter value labeled `other` in one and `value mismatch` in the other.
- Many failures fit two categories. We recorded the main one and noted the other. By convention, a wrong table counts as `wrong table/column`, the right tables joined wrongly as `wrong join`, and a wrong sort direction as `aggregation/grouping`.
- One failure (`bird_dev_1032`) looks equivalent to the gold query when read and is labeled `unclear`; it was not checked on the database.
- 20 failures per set give coarse counts. A 95% interval on a count of 12 of 20 is roughly 36% to 81%.

## 9 Limitations and conclusion

**Limitations.**

- **One model size and one seed.** Every result is for Qwen2.5-Coder-1.5B, and each setting was trained once with seed 42. The paired tests account for which questions are in each evaluation set, not for variation between training runs.
- **The sample-values ablation is Spider-only.** With sample values, BIRD prompts are too long to train on a T4 without dropping the largest schemas (Section 3), so we don't know whether sample values help on BIRD.
- **Execution accuracy on one database.** A wrong query can return the gold result by coincidence, most often when the gold result is empty (Section 6.7), and a few gold queries are themselves questionable (Section 8). Our numbers are an upper bound on what test-suite accuracy would give.
- **Retry only reaches failing queries.** It only fires when a query fails to run, which is 9–15% of first attempts and 19 of the 100 failures we analyzed. We did not test richer feedback, such as listing a table's real columns in the error message or rejecting a repeated query, nor training the model on retry examples.
- **The error analysis is a sample.** 100 failures, 20 per set, mostly labeled from the SQL alone (Section 8.2).

**Conclusion.** Our thesis was that schema-aware fine-tuning on varied data produces a text-to-SQL model that holds up on unseen databases, and that execution feedback closes part of the remaining gap. The first half holds. QLoRA fine-tuning of a 1.5B model on one T4 raises execution accuracy by 11 points on Spider dev and by 8 to 12 points on the three robustness sets, and adding BIRD to the training data raises BIRD dev by 12.7 points at no cost on Spider. Showing the model example values helps where the question doesn't use the schema's words. But every model remains 10 to 15 points lower on the robustness sets than on Spider dev. The second half does not hold for our setup. Execute-and-retry adds at most 1.5 points to the base model and almost nothing to the fine-tuned one, because the model usually repeats the failed query, and because most failures are valid queries that read the wrong table, column or value and never raise an error. Closing the remaining gap will need better grounding in the schema and its values, such as sample values for BIRD or schema linking, rather than error messages alone. Training the model to use execution feedback is the natural next step for the retry loop.

## Appendix: reproduction

- **Data:** `notebooks/track_a_datasets.ipynb` builds every example file; the shared Drive folder `text2sql_shared` holds the outputs.
- **Training:** `scripts/train_qlora.py`. The exact commands are in `text2sql_shared/trained/runs/*.sh`.
- **Inference:** `scripts/predict.py`.
- **Retry:** `notebooks/track_d_retry.ipynb`; the executed zero-shot run is in `notebooks/runs/track_d_retry_base_fp16_2026-12-03.ipynb`.
- **Evaluation:** `notebooks/eval_results.ipynb`, which runs `scripts/evaluate.py` and `scripts/compare_models.py`.
- **Error analysis:** `scripts/sample_failures.py sample` (seed 20261204) builds `analysis/errors_*.csv`; `scripts/sample_failures.py tally --out-dir analysis` prints the table in Section 8.
- **Tests:** `python -m pytest`.

## References

- Chen, X., Lin, M., Schärli, N., and Zhou, D. (2023). Teaching large language models to self-debug. arXiv:2304.05128 (ICLR 2024).
- Deng, X., Awadallah, A. H., Meek, C., Polozov, O., Sun, H., and Richardson, M. (2021). Structure-grounded pretraining for text-to-SQL. NAACL.
- Dettmers, T., Pagnoni, A., Holtzman, A., and Zettlemoyer, L. (2023). QLoRA: Efficient finetuning of quantized LLMs. NeurIPS.
- Gan, Y., Chen, X., Huang, Q., Purver, M., Woodward, J. R., Xie, J., and Huang, P. (2021a). Towards robustness of text-to-SQL models against synonym substitution. ACL-IJCNLP.
- Gan, Y., Chen, X., and Purver, M. (2021b). Exploring underexplored limitations of cross-domain text-to-SQL generalization. EMNLP.
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., and Chen, W. (2021). LoRA: Low-rank adaptation of large language models. arXiv:2106.09685 (ICLR 2022).
- Hui, B., Yang, J., Cui, Z., et al. (2024). Qwen2.5-Coder technical report. arXiv:2409.12186.
- Li, J., Hui, B., Qu, G., et al. (2023). Can LLM already serve as a database interface? A BIg bench for large-scale database grounded text-to-SQLs. NeurIPS Datasets and Benchmarks.
- Pourreza, M., and Rafiei, D. (2023). DIN-SQL: Decomposed in-context learning of text-to-SQL with self-correction. NeurIPS.
- Wang, C., Tatwawadi, K., Brockschmidt, M., Huang, P.-S., Mao, Y., Polozov, O., and Singh, R. (2018). Robust text-to-SQL generation with execution-guided decoding. arXiv:1807.03100.
- Yu, T., Zhang, R., Yang, K., et al. (2018). Spider: A large-scale human-labeled dataset for complex and cross-domain semantic parsing and text-to-SQL task. EMNLP.
- Zhong, R., Yu, T., and Klein, D. (2020). Semantic evaluation for text-to-SQL with distilled test suites. EMNLP.
