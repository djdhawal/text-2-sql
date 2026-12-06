# Error analysis (report section 8)

100 failures of the best system, `spider_bird_1p5b_plain +retry` (results table row 4): 20 from each eval set, seed 20261204, made with `scripts/sample_failures.py sample` from the frozen run's per-question rows. Each track labels its own file, 25 rows, 5 from each set:

| Track | File |
| --- | --- |
| A | `errors_A.csv` |
| B | `errors_B.csv` |
| C | `errors_C.csv` |
| D | `errors_D.csv` |

## How to label

For each row, compare `pred_sql` with `gold_sql` (and `pred_error`, if the query failed), then fill in:

- `category`: exactly one of these, spelled as written:
  - `wrong table/column`: used a table or column that doesn't exist or isn't the one asked for
  - `wrong join`: missing, extra or wrong join, or the wrong join key
  - `value mismatch`: wrong literal in a condition (spelling, case, format, a value the question implies)
  - `aggregation/grouping`: wrong or missing aggregate, `GROUP BY`, `HAVING`, `DISTINCT`, `ORDER BY` / `LIMIT`
  - `other`: anything else (explain in `notes`)
- `notes`: one short line on what went wrong. If two categories apply, pick the main one and mention the other here.

`errors_C.csv` is final (Track C, checked by running gold and predicted SQL on the databases). `errors_A.csv`, `errors_B.csv` and `errors_D.csv` have first-pass labels from reading the SQL (Track A, Dec 4), so Tracks B and D **review** their own file: change any `category` or `notes` you disagree with. Edit only your own file, keep the columns as they are, and open a PR.

Notes on `other` start with a tag so section 8 can split it: `set logic` (OR/AND/!= where INTERSECT/EXCEPT/NOT IN is needed), `filter` (a spurious or missing condition), `output columns`, `gold issue` (the gold SQL is questionable; the prediction may be right), `syntax`, `unclear`. Conventions: using the wrong table or column entirely is `wrong table/column`; the right tables joined wrongly or not at all is `wrong join`; `ORDER BY` direction (e.g. "oldest") is `aggregation/grouping`. When all four are in:

```bash
python scripts/sample_failures.py tally --out-dir analysis
```

prints the category x set table for the report, and lists any blank or misspelled label.
