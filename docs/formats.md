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

Path pattern: `data/<source>_<split>[_<n>].jsonl`, for example `data/spider_dev_100.jsonl`.
Dataclass: `t2s.formats.ExampleRow`. Field order: `t2s.formats.EXAMPLE_FIELDS`.

| Field | Type | Rules | Example |
|---|---|---|---|
| `id` | str | Unique within the file and stable across rebuilds. See the id scheme below. | `"spider_dev_0000"` |
| `db_id` | str | Database name as given by the dataset. | `"concert_singer"` |
| `db_path` | str | SQLite file path **relative to the data root**, POSIX `/` separators. | `"spider/database/concert_singer/concert_singer.sqlite"` |
| `question` | str | Natural-language question, whitespace-stripped. | `"How many singers do we have?"` |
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

The expected layout under the data root is the official release layout of each dataset:

```
data/
  spider/            # Spider 1.0 release: dev.json, train_spider.json, database/<db_id>/<db_id>.sqlite
  bird/              # later
  spider_dev_100.jsonl
  preds/gold_as_pred.jsonl
```

Raw dataset folders and `*.sqlite` files are git-ignored. Only the small JSONL files listed in `.gitignore` are committed.

## id scheme

`<source>_<split>_<index:04d>`, where `index` is the row's position in the original dataset file (for Spider train: the position across `train_spider.json` followed by `train_others.json`).

- `spider_dev_0000` ... `spider_dev_1033`
- `spider_train_0000` ... 
- Variants follow the same pattern with their own source, for example `spider_syn_dev_0042`.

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

## Making files

```bash
# examples (Track A; needs the Spider release under data/spider)
python scripts/build_examples.py --dataset spider --spider-root data/spider --split dev --limit 100 \
    --out data/spider_dev_100.jsonl --check-gold

# gold-as-prediction sanity file (Track B should score ~100% on it)
python scripts/make_gold_as_pred.py --examples data/spider_dev_100.jsonl --out data/preds/gold_as_pred.jsonl
```
