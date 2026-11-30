"""Tests for t2s.loaders.bird using a tiny fake BIRD root."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

import t2s.loaders.bird as bird_mod
from t2s.formats import read_examples, write_examples
from t2s.loaders.bird import bird_question, load_bird

DEV = [
    {"question_id": 0, "db_id": "schools", "question": " How many schools? ",
     "evidence": " count = COUNT(id) ", "SQL": "SELECT COUNT(id) FROM school ", "difficulty": "simple"},
    {"question_id": 1, "db_id": "movies", "question": "List titles.",
     "evidence": "", "SQL": "SELECT title FROM movie", "difficulty": "moderate"},
    {"question_id": 2, "db_id": "schools", "question": "Name of school 1?",
     "evidence": None, "SQL": "SELECT name FROM school WHERE id = 1", "difficulty": "challenging"},
]
TRAIN = [
    {"db_id": "movies", "question": "Count movies.", "evidence": "", "SQL": "SELECT count(*) FROM movie"},
    {"db_id": "movies", "question": "Longest movie?", "evidence": "longest refers to MAX(length)",
     "SQL": "SELECT title FROM movie ORDER BY length DESC LIMIT 1"},
]


def _make_db(path: Path, script: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(script)
    conn.commit()
    conn.close()


@pytest.fixture
def bird_root(tmp_path: Path) -> Path:
    root = tmp_path / "data" / "bird"
    school = "CREATE TABLE school (id INTEGER PRIMARY KEY, name TEXT); INSERT INTO school VALUES (1, 'Oak');"
    movie = "CREATE TABLE movie (id INTEGER PRIMARY KEY, title TEXT, length INTEGER); INSERT INTO movie VALUES (1, 'Up', 96);"
    _make_db(root / "dev" / "dev_databases" / "schools" / "schools.sqlite", school)
    _make_db(root / "dev" / "dev_databases" / "movies" / "movies.sqlite", movie)
    _make_db(root / "train" / "train_databases" / "movies" / "movies.sqlite", movie)
    (root / "dev" / "dev.json").write_text(json.dumps(DEV), encoding="utf-8")
    (root / "train" / "train.json").write_text(json.dumps(TRAIN), encoding="utf-8")
    return root


def test_bird_question_hint_rule() -> None:
    assert bird_question(" Q? ", " ev ") == "Q?\nHint: ev"
    assert bird_question("Q?", "  ") == "Q?"
    assert bird_question("Q?", None) == "Q?"


def test_dev_rows(bird_root: Path) -> None:
    rows = load_bird(bird_root)
    assert [r.id for r in rows] == ["bird_dev_0000", "bird_dev_0001", "bird_dev_0002"]
    assert rows[0].question == "How many schools?\nHint: count = COUNT(id)"
    assert rows[1].question == "List titles."
    assert rows[2].question == "Name of school 1?"
    assert rows[0].gold_sql == "SELECT COUNT(id) FROM school"
    assert rows[0].db_path == "bird/dev/dev_databases/schools/schools.sqlite"
    assert (bird_root.parent / rows[0].db_path).is_file()
    assert all(r.source == "bird" for r in rows)
    assert "table school" in rows[0].schema_text


def test_dev_meta(bird_root: Path) -> None:
    meta: list = []
    rows = load_bird(bird_root, meta=meta)
    assert [m["id"] for m in meta] == [r.id for r in rows]
    assert meta[0] == {"id": "bird_dev_0000", "difficulty": "simple",
                       "evidence": "count = COUNT(id)", "original_question": "How many schools?"}
    assert meta[2]["evidence"] == "" and meta[2]["difficulty"] == "challenging"


def test_train_split_no_difficulty(bird_root: Path) -> None:
    meta: list = []
    rows = load_bird(bird_root, split="train", meta=meta)
    assert [r.id for r in rows] == ["bird_train_0000", "bird_train_0001"]
    assert rows[0].db_path == "bird/train/train_databases/movies/movies.sqlite"
    assert rows[1].question == "Longest movie?\nHint: longest refers to MAX(length)"
    assert "difficulty" not in meta[0]
    assert meta[1]["original_question"] == "Longest movie?"


def test_limit_and_custom_data_root(bird_root: Path) -> None:
    rows = load_bird(bird_root, limit=1, data_root=bird_root.parent.parent)
    assert [r.id for r in rows] == ["bird_dev_0000"]
    assert rows[0].db_path == "data/bird/dev/dev_databases/schools/schools.sqlite"


def test_outside_data_root_raises(bird_root: Path, tmp_path: Path) -> None:
    other = tmp_path / "elsewhere"
    other.mkdir()
    with pytest.raises(ValueError, match="not under the data root"):
        load_bird(bird_root, data_root=other)


def test_errors(bird_root: Path) -> None:
    with pytest.raises(ValueError):
        load_bird(bird_root, split="test")
    (bird_root / "dev" / "dev_databases" / "movies" / "movies.sqlite").unlink()
    with pytest.raises(FileNotFoundError, match="movies"):
        load_bird(bird_root)
    (bird_root / "train" / "train.json").unlink()
    with pytest.raises(FileNotFoundError):
        load_bird(bird_root, split="train")


def test_schema_cached_and_sample_values(bird_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list = []

    def fake_serialize(db_file, sample_values=False, n_samples=3):
        calls.append((Path(db_file).name, sample_values))
        return f"schema of {Path(db_file).stem}"

    monkeypatch.setattr(bird_mod, "serialize_schema", fake_serialize)
    rows = load_bird(bird_root, sample_values=True)
    assert sorted(calls) == [("movies.sqlite", True), ("schools.sqlite", True)]
    assert rows[0].schema_text == rows[2].schema_text == "schema of schools"


def test_sample_values_and_roundtrip(bird_root: Path, tmp_path: Path) -> None:
    rows = load_bird(bird_root, sample_values=True)
    assert "[examples: 'Oak']" in rows[0].schema_text
    out = tmp_path / "bird_dev_sv.jsonl"
    write_examples(rows, out)
    assert read_examples(out) == rows
