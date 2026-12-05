# Schema-Aware Fine-Tuning for Text-to-SQL: How Far Does a 1.5B Model Generalize?

*Final project report, draft skeleton (Dec 3, 2026). Track D leads the report; each person writes their own track's section. Due Dec 6.*

> **How to edit:** work on a branch and open a PR, as for code. Each section names its owner. Replace every `TODO` and delete these notes before submitting. All numbers come from Track B's harness (`scripts/evaluate.py`) unless a section says otherwise. If a number changes, update it here and in `docs/`.

| Section | Owner | Status |
|---|---|---|
| Abstract, 1 Introduction, 9 Conclusion | D (lead), everyone reviews | Draft below, finish last |
| 2 Related work | All (one paragraph per track) | Evaluation paragraph (B) drafted; others TODO |
| 3 Data and prompt | A | TODO, outline below |
| 4 Training | C (A ran the runs) | Draft below (C to review) |
| 5 Inference and execute-and-retry | D | Draft below |
| 6 Evaluation | B | Draft below |
| 7 Results | D | Draft below; row 4 pending |
| 8 Error analysis | A leads, 25 failures per person | TODO (Dec 5) |
| Appendix: reproduction | All | Outline below |

---

## Abstract

*Owner: D. Write last.*

TODO (about 150 words): task; model (Qwen2.5-Coder-1.5B, QLoRA, one T4); data (Spider + BIRD train); evaluation on five held-out sets that each test a different kind of generalization; headline numbers (fine-tuning +11 points on Spider dev; adding BIRD +12.7 on BIRD dev; sample values +3 to +5 on the robustness sets; execute-and-retry +0.6 to +1.5 on the base model but only +0.0 to +0.1 on the fine-tuned model); one-sentence takeaway.

## 1 Introduction

*Owner: D.*

Text-to-SQL maps a natural-language question and a database schema to an executable SQL query. Large models do well on standard benchmarks, but a model that is useful in practice has to work on databases it has never seen, with messy values, and with questions that do not use the schema's own words.

We fine-tune a small open code model, Qwen2.5-Coder-1.5B, with QLoRA on a single T4 GPU, and measure how well it generalizes along five axes: unseen databases (Spider dev), unseen and messier databases (BIRD dev), synonym substitution (Spider-Syn), questions without explicit column mentions (Spider-Realistic), and questions that need domain knowledge (Spider-DK).

**Thesis:** schema-aware fine-tuning on varied data produces a text-to-SQL model that holds up on unseen databases, and execution feedback closes part of the remaining gap.

**Contributions** (TODO: tighten once the results are final):

1. A shared pipeline (data, training, inference, evaluation) with a leakage check that keeps every evaluation database out of training. It found three Spider/BIRD overlaps.
2. Fine-tuning results on five evaluation sets, with paired significance tests.
3. A sample-values ablation: example column values in the schema help where questions don't name the column.
4. An execute-and-retry loop that uses only the prediction's own execution, never the gold answer, and an analysis of why its gain is small.
5. An error analysis of 100 failures of the best model.

## 2 Related work

*Owner: all, one paragraph per track. Check every citation before submitting.*

- **Benchmarks:** Spider (Yu et al., 2018); BIRD (Li et al., 2023); Spider-Syn (Gan et al., 2021); Spider-Realistic (Deng et al., 2021); Spider-DK (Gan et al., 2021). TODO (A)
- **Evaluation** (B). Spider introduced two metrics: exact set match, which compares the predicted and gold queries clause by clause, and execution accuracy, which compares their results (Yu et al., 2018). Exact match rejects correct queries written differently from the gold. Execution accuracy accepts wrong queries whose result happens to match on the one database provided. Zhong et al. (2020) reduce those false positives with test-suite accuracy: each query is run on a set of distilled databases built to tell close queries apart, and their `result_eq` matching rule is the one we use. BIRD (Li et al., 2023) reports execution accuracy with a simpler set comparison, plus a valid efficiency score that also rewards fast queries. We report execution accuracy with the test-suite matching rule on all five sets and BIRD's own rule on BIRD dev (section 6).
- **Parameter-efficient fine-tuning** (C). LoRA (Hu et al., 2021) keeps the pretrained weights fixed and trains small low-rank matrices added to each Transformer layer, so only a small share of the parameters is trained. QLoRA (Dettmers et al., 2023) backpropagates gradients through a frozen 4-bit quantized model into LoRA adapters, using three techniques: the 4-bit NormalFloat (NF4) data type, double quantization of the quantization constants, and paged optimizers that avoid memory spikes during gradient checkpointing. Our training script uses all three (4-bit NF4 with double quantization, and paged 8-bit AdamW), which lets a 1.5B model train on one T4. The base model is Qwen2.5-Coder-1.5B (Hui et al., 2024), part of a series of code models from 0.5B to 32B parameters built on the Qwen2.5 architecture and further pretrained on over 5.5 trillion tokens. We did not compare QLoRA with full fine-tuning or with other adapter methods, so we cannot say what it costs in accuracy here.
- **Execution feedback and self-correction:** e.g. self-debugging with execution results (Chen et al., 2023); execution-guided decoding. TODO (D)

## 3 Data and prompt

*Owner: A. Sources: `docs/formats.md`, `docs/training_notes.md`.*

TODO. Suggested content:

- **Datasets and sizes.** Training: Spider train (8,550 rows), BIRD train (8,968 after cleaning). Evaluation: Spider dev (1,034), BIRD dev (1,534), Spider-Syn (1,034), Spider-Realistic (508), Spider-DK (535).
- **Shared formats:** the example and prediction JSONL files, and one prompt template (v1).
- **Schema serialization:** tables, typed columns, primary and foreign keys; the optional sample values (up to 3 per column).
- **Leakage check:** no evaluation database in training, by name, schema hash or similar schema, plus no near-duplicate questions. Three overlaps found: `formula_1`, `soccer_1` ~ `european_football_2`, and `world` ~ `world_1`.
- **Gold quirks:** `spider_dk_dev_0076` (syntax error, excluded); two slow BIRD queries.
- **Prompt lengths:** why BIRD with sample values does not fit a T4, and why the ablation is Spider-only.

## 4 Training

*Owner: C. Source: `docs/training_notes.md`.*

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

*Owner: D. Sources: `scripts/predict.py`, `docs/retry.md`.*

**Inference.** For every system we decode greedily in fp16, with the LoRA weights merged into the base model. We batch prompts by length and stop at the first `###` section header. A post-processing step takes one SQL statement from the generation: it strips code fences and cuts at the first `;` outside quotes and comments. Every system uses the same prompt (v1), except the ablation, which uses the sample-values schema.

**Execute-and-retry.** After the first attempt, we run each predicted query read-only on its own database, with a 30 s timeout. If the query raises an SQL error, times out, or is empty, the model gets **one** more attempt from a retry prompt. The retry prompt is the original prompt with two sections inserted before `### SQL`:

```
### Previous SQL
{the failed query}

### Error
{the SQLite error message, e.g. "no such column: concert.Singer_ID"}
```

Only the prediction is executed to decide whether to retry. The gold query is never used, since using it would leak the answer. So a query that runs but returns the wrong rows is never retried: the loop can only fix queries that fail outright. That share of first attempts (9–15% per set, mostly `no such column`) caps the possible gain. The retry is written as a second prediction row (`attempt: 1`), and the harness scores the first attempt and the with-retry result side by side.

TODO (D): one sentence on cost: under 2 minutes per evaluation set on a T4, since only failing queries are regenerated.

## 6 Evaluation

*Owner: B. Source: `docs/evaluation.md`.*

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

*Owner: D. Numbers from `docs/training_notes.md` (Dec 2 official table) and `docs/retry.md` (Dec 3).*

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

TODO (D): if time allows, test whether a richer error message (listing the table's real columns) or rejecting a repeated query helps.

### 7.5 Exploratory: plan, then SQL

The model first writes a query plan derived from the gold SQL with sqlglot, then the SQL. On Spider dev this gives 71.5, Syn 56.6, Realistic 61.6, DK 55.8: no gain over plain SQL on any set. The plan is a function of the SQL, so it carries no information the SQL doesn't.

## 8 Error analysis

*Owner: A leads; 25 failures per person; signed off by D. Due Dec 5.*

TODO. Plan:

1. Take 100 failures of the best model (row 3 or row 4) from the harness's per-question rows (`rows/<system>__<set>.rows.jsonl`), sampled across all five sets. Use a fixed seed and record it here.
2. Each person labels 25 into: wrong table/column, wrong join, value mismatch, aggregation/grouping, other.
3. Report a table of counts per category and set, plus 3–5 short examples.
4. Link back to the results: e.g. do `no such column` errors match the sample-values gains, and are BIRD failures mostly value mismatches?

### 8.1 Track C's 25 failures

*Written by C. Tracks A, B and D add their own 25 and the combined table. The sheet (`analysis/errors_C.csv`) holds 100 failures of `spider_bird_1p5b_plain +retry` sampled with seed 20261204, 20 per eval set; Track C's 25 are 5 per set. We labeled each failure by reading the gold and predicted SQL, then ran both on the real database (read-only, 30 s limit) to check each label against the actual results.*

Of the 25 failures, 22 ran and returned a wrong result, and 3 raised an error (2 `no such column`, 1 `no such table`).

| Category | Spider dev | Syn | Realistic | DK | BIRD dev | All |
|---|---:|---:|---:|---:|---:|---:|
| wrong table/column | 1 | 2 | 2 | 0 | 3 | 8 |
| wrong join | 2 | 0 | 1 | 2 | 1 | 6 |
| value mismatch | 1 | 1 | 0 | 1 | 1 | 4 |
| aggregation/grouping | 0 | 1 | 0 | 2 | 0 | 3 |
| other | 1 | 1 | 2 | 0 | 0 | 4 |

With only 25 rows (5 per set), these counts show what kinds of failures occur, not how common each is.

- **Wrong table, column or join is the largest group (14 of 25).** In several the query returns a different answer from the gold because it reads the wrong table. For example, for "Which language is the most popular in Aruba?" (`spider_dev_0712`) the model looks up Aruba in `city`, which returns 0 rows, where the gold uses `country` and returns `Papiamento`. In `spider_syn_dev_0195` ("How many airways are from USA?") it queries `airports` and counts 0, where the gold queries `AIRLINES` and counts 12.
- **Value mismatch (4 of 25) comes from the string in the filter, not the query structure.** In `spider_dev_0113` the model writes `'France'` but the stored value is `france` (exact matches 0, case-insensitive 1), so the count is 0 where the gold gives 3. `bird_dev_0839` has the same cause (`'brown'` vs stored `Brown`; 0 rows vs 91). In `spider_dk_dev_0511` the model writes `'French'`, which is in no column (the stored value is `France`), and `spider_syn_dev_1025` invents a `Citizenship = 'Vocalist'` filter whose value is also in no column.
- **Two failures return the right rows in the wrong order** (`spider_dk_dev_0385`, `spider_dk_dev_0412`): the question asks for ascending age, and the model sorts by the wrong column or in the wrong direction.
- **One failure is a gold-query problem, not a model error** (`spider_realistic_dev_0192`). The gold filter compares against a lowercase string that does not equal the stored `Little Lever Urban District`, so it excludes nobody and returns 7 teachers. The model's query excludes the one matching teacher and returns 6, which is the correct answer to the question. It is counted as a failure because the harness compares against the gold.

### 8.2 Decisions and limits of this analysis

- Categories are our judgment from the SQL and its results. Several failures fit two categories; we recorded the main one and noted the other in the `notes` column.
- We did not test whether these failures are fixed by sample values, so we make no claim linking them to the ablation in Section 7.3.

## 9 Limitations and conclusion

*Owner: D, everyone reviews.*

TODO. Points to cover:

- One model size (1.5B) and one training seed per setting: the significance tests cover question sampling, not seed-to-seed variation.
- The sample-values ablation is Spider-only (BIRD prompts too long for a T4).
- Execution accuracy can count a query correct by coincidence; we use a single database per question, not the test-suite metric's distilled databases.
- Retry only covers queries that fail outright, about 10–15% of questions.
- Conclusion: restate the thesis against the evidence. Fine-tuning and data variety clearly help; execution feedback helps only a little without training on it.

## Appendix: reproduction

*Owner: all.*

- **Data:** `notebooks/track_a_datasets.ipynb` builds every example file; the shared Drive folder `text2sql_shared` holds the outputs.
- **Training:** `scripts/train_qlora.py`. The exact commands are in `text2sql_shared/trained/runs/*.sh`.
- **Inference:** `scripts/predict.py`.
- **Retry:** `notebooks/track_d_retry.ipynb`; the executed zero-shot run is in `notebooks/runs/track_d_retry_base_fp16_2026-12-03.ipynb`.
- **Evaluation:** `notebooks/eval_results.ipynb`, which runs `scripts/evaluate.py` and `scripts/compare_models.py`.
- **Tests:** `python -m pytest`.
