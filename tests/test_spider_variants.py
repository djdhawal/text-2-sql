"""Tests for t2s.loaders.spider_variants using tiny fake Spider / variant roots."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from t2s.loaders.spider_variants import load_spider_dk, load_spider_realistic, load_spider_syn

SPIDER_DEV = [
    {"db_id": "concert", "question": "How many singers do we have?", "query": "SELECT count(*) FROM singer"},
    {"db_id": "concert", "question": "What is the total number of singers?", "query": "SELECT count(*) FROM singer"},
    {"db_id": "concert", "question": "Show name, country for all singers.", "query": "SELECT name, country FROM singer"},
    {"db_id": "concert", "question": "What are the names and countries of singers?", "query": "SELECT name, country FROM singer"},
    {"db_id": "pets", "question": "List pet names.", "query": "SELECT name FROM pet"},
]

SYN_DEV = [
    {"db_id": "concert", "SpiderQuestion": "How many singers do we have?", "SpiderSynQuestion": " How many vocalists do we have? ", "query": "SELECT count(*) FROM singer"},
    {"db_id": "concert", "SpiderQuestion": "What is the total number of singers ?", "SpiderSynQuestion": "Total number of musicians?", "query": "SELECT count(*)  FROM singer"},
    # question and query both differ from Spider dev row 2 -> no spider_id
    {"db_id": "concert", "SpiderQuestion": "Show everything.", "SpiderSynQuestion": "Show all.", "query": "SELECT * FROM singer"},
    # db_id differs from Spider dev row 3 -> no spider_id
    {"db_id": "pets", "SpiderQuestion": "List pet names.", "SpiderSynQuestion": "List animal names.", "query": "SELECT name FROM pet"},
]

REALISTIC = [
    # run of 1 for a 2-candidate query -> ambiguous, omitted
    {"db_id": "concert", "question": "How many are there?", "query": "SELECT count(*) FROM singer"},
    # run of 2 for a 2-candidate query -> assigned in order
    {"db_id": "concert", "question": "Show info for all singers.", "query": "SELECT name ,  country FROM singer"},
    {"db_id": "concert", "question": "What is the info of singers?", "query": "SELECT name, country FROM singer"},
    # unique candidate
    {"db_id": "pets", "question": "List their names.", "query": "SELECT name FROM pet"},
]

DK = [
    {"type": 0, "db_id": "new_concert", "question": "How many singers?", "query": "SELECT count(*) FROM singer"},
    {"type": 2, "db_id": "pets", "question": "List the names of old pets.", "query": "SELECT name FROM pet WHERE age > 4"},
]


def _make_db(path: Path, script: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(script)
    conn.commit()
    conn.close()


def _write(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def data(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    spider = data / "spider"
    _make_db(spider / "database" / "concert" / "concert.sqlite",
             "CREATE TABLE singer (singer_id INTEGER PRIMARY KEY, name TEXT, country TEXT);"
             "INSERT INTO singer VALUES (1, 'Ann', 'France');")
    _make_db(spider / "database" / "pets" / "pets.sqlite",
             "CREATE TABLE pet (pet_id INTEGER PRIMARY KEY, name TEXT, age INTEGER);"
             "INSERT INTO pet VALUES (1, 'Rex', 3);")
    _write(spider / "dev.json", SPIDER_DEV)
    _write(data / "spider_syn" / "dev.json", SYN_DEV)
    _write(data / "spider_realistic" / "spider-realistic.json", REALISTIC)
    dk = data / "spider_dk"
    _write(dk / "Spider-DK.json", DK)
    _make_db(dk / "database" / "new_concert" / "new_concert.sqlite",
             "CREATE TABLE singer (singer_id INTEGER PRIMARY KEY, name TEXT, birth_year INTEGER);")
    return data


def test_syn_rows_and_meta(data: Path) -> None:
    meta: list = []
    rows = load_spider_syn(data / "spider_syn", meta=meta)
    assert [r.id for r in rows] == [f"spider_syn_dev_{i:04d}" for i in range(4)]
    assert rows[0].question == "How many vocalists do we have?"
    assert rows[1].gold_sql == "SELECT count(*)  FROM singer"
    assert rows[0].db_path == "spider/database/concert/concert.sqlite"
    assert rows[3].db_path == "spider/database/pets/pets.sqlite"
    assert all(r.source == "spider_syn" for r in rows)
    assert "singer" in rows[0].schema_text
    assert [m["id"] for m in meta] == [r.id for r in rows]
    assert meta[0] == {"id": "spider_syn_dev_0000", "original_question": "How many singers do we have?",
                       "spider_id": "spider_dev_0000"}
    assert meta[1]["spider_id"] == "spider_dev_0001"  # punctuation/spacing normalized
    assert "spider_id" not in meta[2] and "spider_id" not in meta[3]


def test_syn_repo_layout_and_missing_spider_dev(data: Path) -> None:
    alt = data / "syn_repo"
    _write(alt / "Spider-Syn" / "dev.json", SYN_DEV)
    (data / "spider" / "dev.json").unlink()
    meta: list = []
    rows = load_spider_syn(alt, meta=meta, spider_root=data / "spider")
    assert len(rows) == 4
    assert all("spider_id" not in m for m in meta)
    assert meta[0]["original_question"] == "How many singers do we have?"


def test_realistic_spider_ids(data: Path) -> None:
    meta: list = []
    rows = load_spider_realistic(data / "spider_realistic", meta=meta)
    assert [r.id for r in rows] == [f"spider_realistic_dev_{i:04d}" for i in range(4)]
    assert all(r.source == "spider_realistic" for r in rows)
    assert meta == [
        {"id": "spider_realistic_dev_0000"},
        {"id": "spider_realistic_dev_0001", "spider_id": "spider_dev_0002"},
        {"id": "spider_realistic_dev_0002", "spider_id": "spider_dev_0003"},
        {"id": "spider_realistic_dev_0003", "spider_id": "spider_dev_0004"},
    ]


def test_realistic_limit_keeps_ids_and_meta(data: Path) -> None:
    meta: list = []
    rows = load_spider_realistic(data / "spider_realistic", limit=2, meta=meta)
    assert [r.id for r in rows] == ["spider_realistic_dev_0000", "spider_realistic_dev_0001"]
    assert meta[1] == {"id": "spider_realistic_dev_0001", "spider_id": "spider_dev_0002"}


def test_dk_prefers_own_database(data: Path) -> None:
    meta: list = []
    rows = load_spider_dk(data / "spider_dk", meta=meta)
    assert rows[0].db_path == "spider_dk/database/new_concert/new_concert.sqlite"
    assert "birth_year" in rows[0].schema_text
    assert rows[1].db_path == "spider/database/pets/pets.sqlite"
    assert all(r.source == "spider_dk" for r in rows)
    assert meta == [{"id": "spider_dk_dev_0000", "dk_type": 0}, {"id": "spider_dk_dev_0001", "dk_type": 2}]


def test_dk_missing_db_raises(data: Path) -> None:
    _write(data / "spider_dk" / "Spider-DK.json", DK + [{"type": 0, "db_id": "nope", "question": "q", "query": "SELECT 1"}])
    with pytest.raises(FileNotFoundError, match="nope"):
        load_spider_dk(data / "spider_dk")


def test_sample_values_and_custom_data_root(data: Path) -> None:
    rows = load_spider_syn(data / "spider_syn", sample_values=True, data_root=data.parent)
    assert "[examples: 'Ann']" in rows[0].schema_text
    assert rows[0].db_path == "data/spider/database/concert/concert.sqlite"


def test_db_outside_data_root_raises(data: Path, tmp_path: Path) -> None:
    other = tmp_path / "elsewhere"
    other.mkdir()
    with pytest.raises(ValueError, match="not under the data root"):
        load_spider_realistic(data / "spider_realistic", data_root=other)


def test_unknown_split_and_missing_file(data: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        load_spider_realistic(data / "spider_realistic", split="train")
    with pytest.raises(ValueError):
        load_spider_dk(data / "spider_dk", split="test")
    with pytest.raises(FileNotFoundError):
        load_spider_syn(tmp_path / "missing", spider_root=data / "spider")
