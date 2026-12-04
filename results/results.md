# Results

Execution accuracy (%), Spider execution-match rule. Generated 2026-12-03 23:31 by `scripts/evaluate.py`.

## Main table

| System | Spider dev | Spider-Syn | Spider-Realistic | Spider-DK | BIRD dev |
| --- | ---: | ---: | ---: | ---: | ---: |
| base_fp16 | 60.4 | 46.8 | 49.0 | 48.5 | 18.4 |
| base_fp16 +retry | 61.3 | 47.4 | 49.6 | 50.0 | - |
| base_zeroshot | 59.5 | 44.8 | 49.6 | 46.8 | - |
| spider_1p5b_plain | 71.5 | 56.2 | 61.4 | 56.9 | 23.1 |
| spider_1p5b_plan | 71.5 | 56.6 | 61.6 | 55.8 | - |
| spider_1p5b_sv | 71.7 | 60.3 | 64.8 | 62.2 | - |
| spider_bird_1p5b_plain | 71.0 | 57.5 | 61.6 | 58.1 | 35.8 |
| spider_bird_1p5b_plain +retry | 71.0 | 57.6 | 61.6 | 58.2 | 35.9 |
| *n scored* | 1034 | 1034 | 508 | 534 | 1534 |

BIRD dev under BIRD's own leaderboard rule (result *sets* equal, column order matters), for comparison with published BIRD numbers:

| System | Spider rule | BIRD rule |
| --- | ---: | ---: |
| base_fp16 | 18.4 | 20.8 |
| spider_1p5b_plain | 23.1 | 25.4 |
| spider_bird_1p5b_plain | 35.8 | 40.1 |
| spider_bird_1p5b_plain +retry | 35.9 | 40.2 |

## Execute-and-retry

"With retry" uses the highest attempt per question. Execution errors are SQL errors and timeouts.

| Model | Set | No retry | With retry | Gain | Exec errors before | Exec errors after | Fixed | Broken |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base_fp16 | Spider dev | 60.4 | 61.3 | +0.9 | 97 | 82 | 9 | 0 |
| spider_bird_1p5b_plain | Spider dev | 71.0 | 71.0 | +0.0 | 70 | 66 | 0 | 0 |
| base_fp16 | Spider-Syn | 46.8 | 47.4 | +0.6 | 146 | 127 | 6 | 0 |
| spider_bird_1p5b_plain | Spider-Syn | 57.5 | 57.6 | +0.1 | 106 | 96 | 1 | 0 |
| base_fp16 | Spider-Realistic | 49.0 | 49.6 | +0.6 | 66 | 60 | 3 | 0 |
| spider_bird_1p5b_plain | Spider-Realistic | 61.6 | 61.6 | +0.0 | 45 | 44 | 0 | 0 |
| base_fp16 | Spider-DK | 48.5 | 50.0 | +1.5 | 74 | 61 | 8 | 0 |
| spider_bird_1p5b_plain | Spider-DK | 58.1 | 58.2 | +0.2 | 35 | 31 | 1 | 0 |
| spider_bird_1p5b_plain | BIRD dev | 35.8 | 35.9 | +0.1 | 312 | 305 | 1 | 0 |

## By difficulty

Spider sets: official Spider hardness from the gold SQL (`t2s/hardness.py`). BIRD dev: BIRD's difficulty labels.

**Spider dev**

| System | easy (n=248) | medium (n=446) | hard (n=174) | extra (n=166) | all |
| --- | ---: | ---: | ---: | ---: | ---: |
| base_fp16 | 81.5 | 65.5 | 43.1 | 33.7 | 60.4 |
| base_fp16 +retry | 81.9 | 66.1 | 43.1 | 36.7 | 61.3 |
| base_zeroshot | 80.2 | 64.6 | 46.0 | 28.9 | 59.5 |
| spider_1p5b_plain | 87.5 | 76.7 | 55.7 | 50.0 | 71.5 |
| spider_1p5b_plan | 84.7 | 77.1 | 61.5 | 47.0 | 71.5 |
| spider_1p5b_sv | 87.5 | 76.9 | 58.0 | 48.2 | 71.7 |
| spider_bird_1p5b_plain | 85.9 | 75.3 | 58.6 | 50.0 | 71.0 |
| spider_bird_1p5b_plain +retry | 85.9 | 75.3 | 58.6 | 50.0 | 71.0 |

**Spider-Syn**

| System | easy (n=248) | medium (n=440) | hard (n=177) | extra (n=169) | all |
| --- | ---: | ---: | ---: | ---: | ---: |
| base_fp16 | 62.9 | 49.1 | 36.2 | 28.4 | 46.8 |
| base_fp16 +retry | 64.1 | 49.5 | 36.2 | 29.0 | 47.4 |
| base_zeroshot | 62.1 | 46.6 | 34.5 | 25.4 | 44.8 |
| spider_1p5b_plain | 70.6 | 58.6 | 50.3 | 34.9 | 56.2 |
| spider_1p5b_plan | 67.3 | 61.4 | 48.0 | 37.3 | 56.6 |
| spider_1p5b_sv | 73.0 | 64.1 | 53.1 | 39.1 | 60.3 |
| spider_bird_1p5b_plain | 71.0 | 61.4 | 50.3 | 35.5 | 57.5 |
| spider_bird_1p5b_plain +retry | 71.0 | 61.6 | 50.3 | 35.5 | 57.6 |

**Spider-Realistic**

| System | easy (n=109) | medium (n=203) | hard (n=99) | extra (n=97) | all |
| --- | ---: | ---: | ---: | ---: | ---: |
| base_fp16 | 68.8 | 56.7 | 36.4 | 23.7 | 49.0 |
| base_fp16 +retry | 68.8 | 57.1 | 36.4 | 25.8 | 49.6 |
| base_zeroshot | 69.7 | 54.7 | 42.4 | 23.7 | 49.6 |
| spider_1p5b_plain | 78.0 | 66.5 | 57.6 | 36.1 | 61.4 |
| spider_1p5b_plan | 75.2 | 69.0 | 58.6 | 34.0 | 61.6 |
| spider_1p5b_sv | 84.4 | 71.4 | 54.5 | 39.2 | 64.8 |
| spider_bird_1p5b_plain | 76.1 | 69.5 | 56.6 | 34.0 | 61.6 |
| spider_bird_1p5b_plain +retry | 76.1 | 69.5 | 56.6 | 34.0 | 61.6 |

**Spider-DK**

| System | easy (n=110) | medium (n=245) | hard (n=74) | extra (n=105) | all |
| --- | ---: | ---: | ---: | ---: | ---: |
| base_fp16 | 69.1 | 51.0 | 31.1 | 33.3 | 48.5 |
| base_fp16 +retry | 70.0 | 52.7 | 31.1 | 36.2 | 50.0 |
| base_zeroshot | 67.3 | 51.4 | 31.1 | 25.7 | 46.8 |
| spider_1p5b_plain | 70.0 | 61.6 | 40.5 | 43.8 | 56.9 |
| spider_1p5b_plan | 68.2 | 62.4 | 40.5 | 38.1 | 55.8 |
| spider_1p5b_sv | 79.1 | 64.1 | 52.7 | 46.7 | 62.2 |
| spider_bird_1p5b_plain | 67.3 | 63.3 | 41.9 | 47.6 | 58.1 |
| spider_bird_1p5b_plain +retry | 67.3 | 63.7 | 41.9 | 47.6 | 58.2 |

**BIRD dev**

| System | simple (n=925) | moderate (n=464) | challenging (n=145) | all |
| --- | ---: | ---: | ---: | ---: |
| base_fp16 | 26.3 | 7.1 | 4.1 | 18.4 |
| spider_1p5b_plain | 31.9 | 9.9 | 9.0 | 23.1 |
| spider_bird_1p5b_plain | 44.2 | 23.9 | 20.0 | 35.8 |
| spider_bird_1p5b_plain +retry | 44.3 | 23.9 | 20.0 | 35.9 |

**Spider-DK by domain-knowledge type** (0 = none needed, 1-5 = T1-T5)

| System | 0 (n=270) | 1 (n=75) | 2 (n=63) | 3 (n=69) | 4 (n=20) | 5 (n=33) | 23 (n=2) | 34 (n=2) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base_fp16 | 61.5 | 20.0 | 38.1 | 50.7 | 10.0 | 45.5 | 100.0 | 0.0 |
| base_fp16 +retry | 64.1 | 21.3 | 38.1 | 50.7 | 10.0 | 45.5 | 100.0 | 0.0 |
| base_zeroshot | 59.3 | 21.3 | 31.7 | 49.3 | 10.0 | 48.5 | 100.0 | 0.0 |
| spider_1p5b_plain | 70.7 | 42.7 | 44.4 | 43.5 | 15.0 | 54.5 | 100.0 | 0.0 |
| spider_1p5b_plan | 66.7 | 36.0 | 47.6 | 47.8 | 25.0 | 63.6 | 100.0 | 0.0 |
| spider_1p5b_sv | 69.6 | 36.0 | 46.0 | 63.8 | 95.0 | 66.7 | 100.0 | 50.0 |
| spider_bird_1p5b_plain | 71.9 | 48.0 | 34.9 | 50.7 | 20.0 | 51.5 | 100.0 | 0.0 |
| spider_bird_1p5b_plain +retry | 71.9 | 48.0 | 34.9 | 50.7 | 20.0 | 54.5 | 100.0 | 0.0 |

## Outcomes

Share of scored questions per outcome. "wrong result" = the SQL ran but returned a different result.

| System | Set | correct | wrong result | no such column | no such table | ambiguous column | syntax error | no such function | aggregate misuse | other SQL error | timeout | too many rows |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base_fp16 | Spider dev | 60.4 | 30.2 | 7.4 | 0.1 | 0.6 | 0.7 | 0.3 | 0.2 | 0.1 |  |  |
| base_fp16 +retry | Spider dev | 61.3 | 30.8 | 5.8 | 0.1 | 0.7 | 0.9 | 0.3 | 0.1 | 0.1 |  |  |
| base_zeroshot | Spider dev | 59.5 | 28.4 | 10.4 |  | 0.4 | 0.8 |  | 0.4 | 0.1 |  |  |
| spider_1p5b_plain | Spider dev | 71.5 | 18.8 | 8.2 | 0.7 | 0.2 | 0.3 |  | 0.4 |  |  |  |
| spider_1p5b_plan | Spider dev | 71.5 | 22.5 | 5.1 |  | 0.1 | 0.1 |  |  | 0.7 |  |  |
| spider_1p5b_sv | Spider dev | 71.7 | 18.4 | 9.1 | 0.2 | 0.6 |  |  | 0.1 |  |  |  |
| spider_bird_1p5b_plain | Spider dev | 71.0 | 22.2 | 5.8 |  | 0.3 |  |  | 0.6 | 0.1 |  |  |
| spider_bird_1p5b_plain +retry | Spider dev | 71.0 | 22.6 | 5.6 |  | 0.3 |  |  | 0.4 | 0.1 |  |  |
| base_fp16 | Spider-Syn | 46.8 | 39.1 | 10.3 | 1.9 | 0.4 | 1.0 | 0.3 | 0.2 | 0.1 |  |  |
| base_fp16 +retry | Spider-Syn | 47.4 | 40.3 | 8.8 | 1.7 | 0.4 | 0.9 | 0.3 | 0.1 | 0.1 |  |  |
| base_zeroshot | Spider-Syn | 44.8 | 38.8 | 12.2 | 2.4 | 0.5 | 1.0 |  | 0.1 | 0.3 |  |  |
| spider_1p5b_plain | Spider-Syn | 56.2 | 29.0 | 12.1 | 1.3 | 0.3 | 0.2 |  | 0.9 | 0.1 |  |  |
| spider_1p5b_plan | Spider-Syn | 56.6 | 33.9 | 6.3 | 2.3 | 0.2 | 0.3 |  |  | 0.4 |  |  |
| spider_1p5b_sv | Spider-Syn | 60.3 | 26.0 | 12.1 | 1.2 | 0.4 | 0.1 |  |  |  |  |  |
| spider_bird_1p5b_plain | Spider-Syn | 57.5 | 32.2 | 9.2 | 0.4 | 0.1 | 0.1 |  | 0.4 | 0.1 |  |  |
| spider_bird_1p5b_plain +retry | Spider-Syn | 57.6 | 33.1 | 8.3 | 0.4 | 0.1 | 0.1 |  | 0.3 | 0.1 |  |  |
| base_fp16 | Spider-Realistic | 49.0 | 38.0 | 11.4 |  | 0.6 | 0.8 |  | 0.2 |  |  |  |
| base_fp16 +retry | Spider-Realistic | 49.6 | 38.6 | 10.0 |  | 0.6 | 1.0 |  | 0.2 |  |  |  |
| base_zeroshot | Spider-Realistic | 49.6 | 35.8 | 12.8 | 0.2 | 0.8 | 0.8 |  |  |  |  |  |
| spider_1p5b_plain | Spider-Realistic | 61.4 | 25.6 | 12.2 | 0.6 |  |  |  | 0.2 |  |  |  |
| spider_1p5b_plan | Spider-Realistic | 61.6 | 29.7 | 8.3 |  |  | 0.2 |  |  | 0.2 |  |  |
| spider_1p5b_sv | Spider-Realistic | 64.8 | 23.2 | 11.4 | 0.4 |  |  |  | 0.2 |  |  |  |
| spider_bird_1p5b_plain | Spider-Realistic | 61.6 | 29.5 | 7.9 |  |  |  |  | 0.8 | 0.2 |  |  |
| spider_bird_1p5b_plain +retry | Spider-Realistic | 61.6 | 29.7 | 7.9 |  |  |  |  | 0.6 | 0.2 |  |  |
| base_fp16 | Spider-DK | 48.5 | 37.6 | 10.9 |  | 0.9 | 0.6 | 0.6 | 0.7 |  | 0.2 |  |
| base_fp16 +retry | Spider-DK | 50.0 | 38.6 | 8.8 |  | 0.7 | 0.9 | 0.6 | 0.2 |  | 0.2 |  |
| base_zeroshot | Spider-DK | 46.8 | 38.6 | 12.5 |  | 0.6 | 0.7 | 0.2 | 0.2 | 0.4 |  |  |
| spider_1p5b_plain | Spider-DK | 56.9 | 30.3 | 11.8 |  |  | 0.6 |  | 0.4 |  |  |  |
| spider_1p5b_plan | Spider-DK | 55.8 | 34.1 | 9.2 |  | 0.4 | 0.2 |  |  | 0.4 |  |  |
| spider_1p5b_sv | Spider-DK | 62.2 | 26.6 | 10.3 |  | 0.6 |  |  | 0.4 |  |  |  |
| spider_bird_1p5b_plain | Spider-DK | 58.1 | 35.4 | 5.1 |  | 0.6 |  |  | 0.9 |  |  |  |
| spider_bird_1p5b_plain +retry | Spider-DK | 58.2 | 36.0 | 4.5 |  | 0.6 |  |  | 0.7 |  |  |  |
| base_fp16 | BIRD dev | 18.4 | 32.8 | 36.7 | 0.1 | 1.1 | 6.4 | 2.6 | 1.0 | 0.6 | 0.3 | 0.1 |
| spider_1p5b_plain | BIRD dev | 23.1 | 35.3 | 33.5 | 0.3 | 0.3 | 4.6 | 2.2 | 0.4 | 0.1 | 0.2 | 0.1 |
| spider_bird_1p5b_plain | BIRD dev | 35.8 | 43.9 | 17.9 | 0.1 |  | 2.0 | 0.1 |  | 0.1 | 0.1 | 0.1 |
| spider_bird_1p5b_plain +retry | BIRD dev | 35.9 | 44.3 | 17.5 | 0.1 |  | 2.0 | 0.1 |  | 0.1 | 0.1 | 0.1 |

## Notes

- **Spider dev**: `$SHARED/examples/spider_dev.jsonl`, 1034 questions, 1034 scored.
- **Spider-Syn**: `$SHARED/examples/spider_syn_dev.jsonl`, 1034 questions, 1034 scored.
- **Spider-Realistic**: `$SHARED/examples/spider_realistic_dev.jsonl`, 508 questions, 508 scored.
- **Spider-DK**: `$SHARED/examples/spider_dk_dev.jsonl`, 535 questions, 534 scored.
  - excluded, gold SQL failed: `spider_dk_dev_0076`: OperationalError: near ".": syntax error
- **BIRD dev**: `$SHARED/examples/bird_dev.jsonl`, 1534 questions, 1534 scored.
  - slowest gold queries: `bird_dev_0701` 755.8s, `bird_dev_0518` 168.8s, `bird_dev_0646` 36.5s

Rule: a prediction is correct if it returns the same rows as the gold SQL, as a multiset (in order when the gold query has a top-level ORDER BY), allowing any column order, floats rounded to 6 decimals. SQL errors, empty or missing predictions, more than 100,000 rows, and timeouts count as wrong. Prediction timeout: max(30 s, 3 x the gold query's time). Gold timeout 1800 s. Questions whose gold SQL fails are excluded for every system and listed above.
