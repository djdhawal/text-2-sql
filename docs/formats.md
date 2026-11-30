# Data formats (Track A)

This is the contract between the tracks. Track A writes **example files**, Track C trains on them, Track D reads them and writes **prediction files**, and Track B scores predictions against examples.

```
A (examples) -> C (training) -> D (inference: predictions) -> B (evaluation)
```

Both files are **JSONL**: one JSON object per line, UTF-8, written with `ensure_ascii=False` (non-ASCII characters appear as-is), keys in the field order shown below. Blank lines are ignored on read.

Use the helpers in `t2s/formats.py` instead of hand-rolled JSON. They validate every row.

```python
from t2s.formats import read_examples, write_predictions, PredictionRow, resolve_db_path

examples = read_examples("data/spider_dev_100.jsonl")
db_file = resolve_db_path(examples[0].db_path)   # -> data/spider/database/.../x.sqlite
```

## Example file

Path pattern: `data/examples/<source>_<split>[_sv].jsonl` (full files, `_sv` = sample-values variant), for example `data/examples/bird_dev.jsonl`. The step-1 subset keeps its old name `data/spider_dev_100.jsonl`. Every example file has a [sidecar meta file](#sidecar-meta-files).
Dataclass: `t2s.formats.ExampleRow`. Field order: `t2s.formats.EXAMPLE_FIELDS`.

| Field | Type | Rules | Example |
|---|---|---|---|
| `id` | str | Unique within the file and stable across rebuilds. See the id scheme below. | `"spider_dev_0000"` |
| `db_id` | str | Database name as given by the dataset. | `"concert_singer"` |
| `db_path` | str | SQLite file path **relative to the data root**, POSIX `/` separators. | `"spider/database/concert_singer/concert_singer.sqlite"` |
| `question` | str | Natural-language question, whitespace-stripped. BIRD adds its evidence as a hint line, see [BIRD hints](#bird-hints). | `"How many singers do we have?"` |
| `schema_text` | str | Output of `t2s.schema.serialize_schema` for this DB. Already serialized, so nobody downstream needs to touch the DB to build a prompt. | `"table singer: singer_id (INTEGER, primary key), ..."` |
| `gold_sql` | str | Reference SQLite query, whitespace-stripped. | `"SELECT count(*) FROM singer"` |
| `source` | str | One of the source values below. | `"spider"` |

Every field is required and must be a non-empty string. Missing, extra, empty or wrongly-typed fields raise `ValueError` naming the field.

## Prediction file

Path pattern: `data/preds/<model_name>[_<dataset>].jsonl`, for example `data/preds/gold_as_pred.jsonl`.
Dataclass: `t2s.formats.PredictionRow`. Field order: `t2s.formats.PREDICTION_FIELDS`.

| Field | Type | Rules | Example |
|---|---|---|---|
| `id` | str | The `id` of the example this answers. Non-empty. | `"spider_dev_0000"` |
| `pred_sql` | str | The model's SQL, post-processed to a single statement. **May be `""`** if the model produced nothing usable. That counts as wrong, not as an error. | `"SELECT count(*) FROM singer"` |
| `model_name` | str | Short run name. Non-empty. Use `"gold"` for the gold-as-prediction file. | `"qwen2.5-coder-1.5b-qlora"` |
| `attempt` | int | `0` = first try, `1` = retry after execution feedback. Must be an int `>= 0` (not a bool or a string). | `0` |

A prediction file may hold several rows with the same `id` and different `attempt` values. Track B scores `attempt 0` as "no retry" and the highest attempt per id as "with retry".

## `db_path` and `T2S_DATA_ROOT`

`db_path` is always stored **relative** to a data root, so the same JSONL works on a laptop and on Colab. To get a real file path:

```python
resolve_db_path(row.db_path)                    # uses $T2S_DATA_ROOT, else ./data
resolve_db_path(row.db_path, data_root="/content/data")
```

- If `data_root` is passed, it is used.
- Otherwise the `T2S_DATA_ROOT` environment variable is used.
- Otherwise the root is `./data`, relative to the current working directory, so run from the repo root.
- An absolute `db_path` is returned unchanged. Only use one for local experiments, never in committed files.
- When building files, the dataset folder must sit under the data root (a symlink such as `data/spider -> ~/Downloads/spider_data` is fine; it is not followed). Otherwise the loader raises `ValueError` instead of writing a `../` path.

The expected layout under the data root is the official release layout of each dataset (the `track_a_datasets` notebook downloads and normalizes it):

```
data/
  spider/             # Spider 1.0: dev.json, train_spider.json, train_others.json, database/<db>/<db>.sqlite
  bird/
    train/            # train.json, train_databases/<db>/<db>.sqlite
    dev/              # dev.json, dev_databases/<db>/<db>.sqlite
  spider_syn/         # Spider-Syn dev.json (uses Spider's databases)
  spider_realistic/   # spider-realistic.json (uses Spider's dev databases)
  spider_dk/          # Spider-DK.json + database/ (3 modified DBs; the rest come from Spider)
  examples/           # generated example files + .meta.jsonl sidecars (committed)
  spider_dev_100.jsonl
  preds/gold_as_pred.jsonl
```

Raw dataset folders and `*.sqlite` files are git-ignored. Only the JSONL files listed in `.gitignore` (including everything in `data/examples/`) are committed.

## id scheme

`<source>_<split>_<index:04d>`, where `index` is the row's position in the original dataset file (for Spider train: the position across `train_spider.json` followed by `train_others.json`).

- `spider_dev_0000` ... `spider_dev_1033`
- `spider_train_0000` ... (train_spider.json, then train_others.json)
- `bird_dev_0000` ..., `bird_train_0000` ... (position in `dev.json` / `train.json`)
- The Spider variants use their own source and the split name `dev`: `spider_syn_dev_0042`, `spider_realistic_dev_0007`, `spider_dk_dev_0100`.

Training files built with `--drop-bad-gold` have gaps in their ids: a dropped row's id is simply missing and the other ids do not shift, so ids stay stable across rebuilds.

Ids stay the same when you take a `--limit` subset, so `spider_dev_100.jsonl` holds `spider_dev_0000`..`spider_dev_0099`.

## `source` values

| Value | Dataset |
|---|---|
| `spider` | Spider 1.0 |
| `bird` | BIRD |
| `spider_syn` | Spider-Syn |
| `spider_realistic` | Spider-Realistic |
| `spider_dk` | Spider-DK |

These are listed in `t2s.formats.SOURCES`.

## BIRD hints

BIRD gives each question an `evidence` string (external knowledge such as "eligible free rate = Free Meal Count / Enrollment"). It is part of the question we evaluate on, so the loader appends it as one line:

```python
question = original_question.strip() + ("\nHint: " + evidence.strip() if evidence.strip() else "")
gold_sql = entry["SQL"].strip()
```

So a BIRD `question` may contain a newline followed by `Hint: ...`. Use it as is in `build_prompt`. The raw evidence and the question without the hint are in the meta file.

## Sidecar meta files

Next to each example file `X.jsonl` the builder writes `X.meta.jsonl`: one JSON object per example, **in the same order**, always with `id` and otherwise only the keys that apply:

| Key | Datasets | Meaning |
|---|---|---|
| `id` | all | Same id as the example row. |
| `difficulty` | BIRD (when present) | `simple`, `moderate` or `challenging`. Use it to break BIRD scores down. |
| `evidence` | BIRD | Raw evidence string (`""` if none). |
| `original_question` | BIRD; Spider-Syn | BIRD: the question without the hint. Spider-Syn: the original Spider question. |
| `spider_id` | Spider-Syn, Spider-Realistic | Matching `spider_dev_XXXX` id, only when it could be matched reliably. |
| `dk_type` | Spider-DK | The release's `type` field (0 = no domain knowledge, 1-5 = T1-T5, combined codes like 34). |

`ExampleRow` itself never changes; tracks that do not need metadata can ignore these files.

## Prompt template

There is exactly **one** prompt format, owned by Track A, in `t2s/schema.py`:

```python
from t2s.schema import build_prompt, PROMPT_VERSION   # PROMPT_VERSION == "v1"
prompt = build_prompt(row.schema_text, row.question)
```

Template (`v1`):

```
### SQLite database schema
{schema_text}

### Question
{question}

### SQL
```

The prompt ends with a newline after `### SQL`. For training (Track C) the target is `gold_sql`, appended right after the prompt. For inference (Track D) the model continues from the prompt. Do not build prompts by hand: if the template changes, `PROMPT_VERSION` is bumped. Record the version you trained with.

`schema_text` format (from `serialize_schema`), one line per table, then foreign keys:

```
table stadium: stadium_id (INTEGER, primary key), name (TEXT), capacity (INTEGER)
table concert: concert_id (INTEGER, primary key), stadium_id (TEXT)
foreign keys:
  concert.stadium_id -> stadium.stadium_id
```

Foreign-key names are matched case-insensitively and printed with the table's and column's real declared names. A foreign key whose parent table or column does not exist is left out, with a logged warning.

With `--sample-values`, each column also gets up to 3 distinct example values, for example `country (TEXT) [examples: 'France', 'USA']`. This is the sample-values ablation. It is off by default.

## Two-row examples

`data/spider_dev_100.jsonl` (schema shortened here):

```json
{"id": "spider_dev_0000", "db_id": "concert_singer", "db_path": "spider/database/concert_singer/concert_singer.sqlite", "question": "How many singers do we have?", "schema_text": "table stadium: Stadium_ID (INT, primary key), Location (TEXT), ...\nforeign keys:\n  concert.Stadium_ID -> stadium.Stadium_ID", "gold_sql": "SELECT count(*) FROM singer", "source": "spider"}
{"id": "spider_dev_0001", "db_id": "concert_singer", "db_path": "spider/database/concert_singer/concert_singer.sqlite", "question": "What is the total number of singers?", "schema_text": "table stadium: Stadium_ID (INT, primary key), Location (TEXT), ...\nforeign keys:\n  concert.Stadium_ID -> stadium.Stadium_ID", "gold_sql": "SELECT count(*) FROM singer", "source": "spider"}
```

`data/preds/gold_as_pred.jsonl`:

```json
{"id": "spider_dev_0000", "pred_sql": "SELECT count(*) FROM singer", "model_name": "gold", "attempt": 0}
{"id": "spider_dev_0001", "pred_sql": "SELECT count(*) FROM singer", "model_name": "gold", "attempt": 0}
```

## Example files

Row counts are from the Nov 29 build (gold OK = gold SQL that executes within the timeout).

| File | Use | Rows | Gold OK | Size (plain / `_sv`) |
|---|---|---|---|---|
| `spider_train[_sv].jsonl` | Training (Track C, Spider-only checkpoint) | 8,550 | all (3 bad dropped) | 13.5 / 21.4 MB |
| `bird_train[_sv].jsonl` | Training (Spider+BIRD checkpoint) | 9,067, about 8,970 after the `world` re-clean | all (361 bad dropped) | 29.5 / 60.4 MB |
| `spider_dev[_sv].jsonl` | Evaluation | 1,034 | 1,034 | 1.3 / 2.2 MB |
| `bird_dev[_sv].jsonl` | Evaluation | 1,534 | 1,532 | 4.0 / 8.9 MB |
| `spider_syn_dev[_sv].jsonl` | Evaluation (synonyms) | 1,034 | 1,034 | 1.3 / 2.2 MB |
| `spider_realistic_dev[_sv].jsonl` | Evaluation (no explicit column mentions) | 508 | 508 | 0.6 / 1.0 MB |
| `spider_dk_dev[_sv].jsonl` | Evaluation (domain knowledge) | 535 | 534 | 0.7 / 1.2 MB |

Training rows removed by the leakage check: 106 from Spider train (`formula_1`, `soccer_1`, 12 near-duplicate questions), plus the BIRD `world` rows in the re-clean (see "Leakage check").

**Eval gold quirks (Track B decides how to score them, and reports it):** `bird_dev_0518` and `bird_dev_0701` take over 30 s on a Colab CPU; `spider_dk_dev_0076` has a gold query with a syntax error. They stay in the eval files.

All are built into `data/examples/` and published to the shared Drive folder, each with a `.meta.jsonl`. `_sv` files differ only in `schema_text` (sample values, the ablation); ids, questions and gold SQL are identical to the plain file.

Evaluation files keep every row, even if a gold query fails (the build reports the count). Training files drop rows whose gold SQL errors or exceeds the timeout (10 s for Spider, 30 s for BIRD).

The example files are distributed through the shared Drive folder, not git (`bird_train_sv` is over 50 MB, and one copy avoids drift). Only `data/spider_dev_100.jsonl` and `data/preds/gold_as_pred.jsonl` are in the repo.

## Shared Drive folder

Track A publishes everything to a Google Drive folder, `text2sql_shared`, shared with the team. It uses the same layout as the data root, so every `db_path` resolves as-is:

```
text2sql_shared/
  examples/          every example file + .meta.jsonl (including the ones too big for git)
  spider/            Spider 1.0, with database/
  bird/dev/          BIRD dev, with dev_databases/
  spider_syn/  spider_realistic/  spider_dk/
  README.txt
```

BIRD train databases are not in it (~33 GB). Nothing downstream needs them, because `schema_text` is already in the example files.

To use it on Colab:

1. In Drive, open "Shared with me", then `text2sql_shared`, then Organize > Add shortcut > My Drive.
2. Mount Drive and set the data root:

   ```python
   from google.colab import drive
   drive.mount("/content/drive")
   import os
   os.environ["T2S_DATA_ROOT"] = "/content/drive/MyDrive/text2sql_shared"
   ```

3. Read `$T2S_DATA_ROOT/examples/*.jsonl` with `read_examples`; `resolve_db_path(row.db_path)` gives the SQLite file.

SQLite reads straight off the Drive mount are slow. For a full evaluation run, copy the folder to local disk first (`cp -r /content/drive/MyDrive/text2sql_shared /content/data`) and set `T2S_DATA_ROOT=/content/data`.

## Leakage check

Rule from the plan: no evaluation database ever appears in training, and no near-duplicate evaluation question appears in training.

```bash
python scripts/check_leakage.py --train data/examples/spider_train.jsonl data/examples/bird_train.jsonl \
    --eval data/examples/spider_dev.jsonl data/examples/bird_dev.jsonl data/examples/spider_syn_dev.jsonl \
           data/examples/spider_realistic_dev.jsonl data/examples/spider_dk_dev.jsonl \
    [--threshold 0.9] [--write-clean data/examples/train_clean.jsonl]
```

- **Database overlap** (exit code 1): a train and an eval db with the same `db_id`, the same schema (sha1 of `schema_text` with the `[examples: ...]` parts removed, so `_sv` files compare equal), or a **similar schema**: at least 8 shared (table, column) names (case-insensitive, types ignored) covering at least 80% of the smaller db's columns. That last rule catches one source database reused under a new name with extra tables.
- **Near-duplicate questions** (reported, exit 0 on their own): same text after lowercasing, removing punctuation and collapsing spaces, or token-set Jaccard >= the threshold. For BIRD only the part before `\nHint:` is compared.
- `--write-clean OUT` writes the training rows minus every row on an overlapping train database and every near-duplicate train row (and a filtered `.meta.jsonl`). The exit code still describes the inputs.
- The Spider variants share Spider's dev databases by design. That is eval vs eval and is fine; only train vs eval counts.

**Spider and BIRD are not disjoint.** On the full data there are three overlaps (checked against the released `tables.json` files). The Nov 29 build caught the first two; the third was missed because of a parser bug, fixed afterwards, and its rows are removed by `notebooks/track_a_reclean.ipynb`:

| Train db | Eval db | Reason |
|---|---|---|
| Spider train `formula_1` | BIRD dev `formula_1` | same db_id (Ergast F1 data) |
| Spider train `soccer_1` | BIRD dev `european_football_2` | similar schema (Kaggle European Soccer; BIRD adds `Match`) |
| BIRD train `world` | Spider dev `world_1` | similar schema (MySQL `world` sample db) |

`build_all.py` therefore removes those train rows by default (see below), so the `spider_train*.jsonl` and `bird_train*.jsonl` in the shared Drive folder are the cleaned files and are what Track C trains on.

## Making files

Everything at once (what the notebook runs). It builds every dataset whose raw files exist, plain and `_sv`, checks gold SQL, runs the leakage check, removes leaking train rows (rows on an overlapping database and near-duplicate questions) from every train file in place, runs the check again, and prints a table of file, rows, distinct dbs, MB and gold OK/total (rows after cleaning):

```bash
python scripts/build_all.py --data-root data --out-dir data/examples
#   --only spider bird_dev     build only these datasets or dataset_split names
#   --skip-sv                  no sample-values files
#   --keep-bad-gold-train      keep training rows whose gold fails (default: drop them)
#   --keep-leaky-train         report leakage but do not remove train rows (then exit 1 on db overlap)
#   --limit 50                 first 50 rows per split (smoke test)
#   --clean-only               build nothing; re-check and clean the files already in --out-dir
```

`--clean-only` re-runs only the leakage check and cleaning on files that already exist, so a fix to the check can be applied without the 45-minute rebuild (`notebooks/track_a_reclean.ipynb` does this on the shared Drive folder).

A missing dataset is skipped with a message. The exit code is 1 if a build failed or, after cleaning (or with `--keep-leaky-train`), a training database still overlaps an evaluation one.

One file at a time:

```bash
# examples (Track A; needs the Spider release under data/spider)
python scripts/build_examples.py --dataset spider --spider-root data/spider --split dev --limit 100 \
    --out data/spider_dev_100.jsonl --check-gold

# any dataset: --dataset spider|bird|spider_syn|spider_realistic|spider_dk
python scripts/build_examples.py --dataset bird --root data/bird --split train \
    --out data/examples/bird_train.jsonl --drop-bad-gold          # writes bird_train.meta.jsonl too
python scripts/build_examples.py --dataset spider_syn --root data/spider_syn --spider-root data/spider \
    --out data/examples/spider_syn_dev_sv.jsonl --sample-values --check-gold
```

`--root` defaults to `<data-root>/<dataset>`, `--data-root` to the parent of `--root` (else `$T2S_DATA_ROOT` or `./data`), and `--out` to `data/examples/<dataset>_<split>[_sv].jsonl`. `--check-gold` exits 1 on any failure; `--drop-bad-gold` drops the failing rows instead and exits 0; `--gold-timeout` sets seconds per query.

Gold-as-prediction sanity file (Track B should score ~100% on it):

```bash
python scripts/make_gold_as_pred.py --examples data/spider_dev_100.jsonl --out data/preds/gold_as_pred.jsonl
```
