"""Tests for t2s.loaders.spider and scripts/build_examples.py using a fake Spider root."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

import t2s.loaders.spider as spider_mod
from t2s.formats import read_examples
from t2s.loaders.spider import load_spider

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "build_examples.py"

DEV = [
    {"db_id": "concert", "question": " How many singers? ", "query": "SELECT count(*) FROM singer "},
    {"db_id": "pets", "question": "List pet names.", "query": "SELECT name FROM pet"},
    {"db_id": "concert", "question": "Singer names from France.", "query": "SELECT name FROM singer WHERE country = 'France'"},
]
TRAIN_SPIDER = [
    {"db_id": "pets", "question": "Count pets.", "query": "SELECT count(*) FROM pet"},
    {"db_id": "concert", "question": "All singers.", "query": "SELECT * FROM singer"},
]
TRAIN_OTHERS = [
    {"db_id": "pets", "question": "Oldest pet.", "query": "SELECT name FROM pet ORDER BY age DESC LIMIT 1"},
]


def _make_db(path: Path, script: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(script)
    conn.commit()
    conn.close()


@pytest.fixture
def spider_root(tmp_path: Path) -> Path:
    root = tmp_path / "data" / "spider"
    _make_db(
        root / "database" / "concert" / "concert.sqlite",
        "CREATE TABLE singer (singer_id INTEGER PRIMARY KEY, name TEXT, country TEXT);"
        "INSERT INTO singer VALUES (1, 'Ann', 'France'), (2, 'Bo', 'USA');",
    )
    _make_db(
        root / "database" / "pets" / "pets.sqlite",
        "CREATE TABLE pet (pet_id INTEGER PRIMARY KEY, name TEXT, age INTEGER);"
        "INSERT INTO pet VALUES (1, 'Rex', 3), (2, 'Tom', 5);",
    )
    for name, data in [("dev.json", DEV), ("train_spider.json", TRAIN_SPIDER), ("train_others.json", TRAIN_OTHERS)]:
        (root / name).write_text(json.dumps(data), encoding="utf-8")
    return root


def test_dev_ids_fields_and_db_path(spider_root: Path) -> None:
    rows = load_spider(spider_root)
    assert [r.id for r in rows] == ["spider_dev_0000", "spider_dev_0001", "spider_dev_0002"]
    assert rows[0].db_path == "spider/database/concert/concert.sqlite"
    assert rows[1].db_path == "spider/database/pets/pets.sqlite"
    assert rows[0].question == "How many singers?"
    assert rows[0].gold_sql == "SELECT count(*) FROM singer"
    assert all(r.source == "spider" for r in rows)
    assert "singer" in rows[0].schema_text and "pet" in rows[1].schema_text
    # db_path resolves from the default data root (spider_root.parent)
    assert (spider_root.parent / rows[0].db_path).is_file()


def test_custom_data_root(spider_root: Path) -> None:
    rows = load_spider(spider_root, data_root=spider_root.parent.parent)
    assert rows[0].db_path == "data/spider/database/concert/concert.sqlite"
    assert "\\" not in rows[0].db_path


def test_symlinked_spider_dir_keeps_link_path(spider_root: Path, tmp_path: Path) -> None:
    repo_data = tmp_path / "repo" / "data"
    repo_data.mkdir(parents=True)
    link = repo_data / "spider"
    try:
        link.symlink_to(spider_root, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not supported here")
    rows = load_spider(link)
    assert rows[0].db_path == "spider/database/concert/concert.sqlite"
    assert (repo_data / rows[0].db_path).is_file()


def test_spider_root_outside_data_root_raises(spider_root: Path, tmp_path: Path) -> None:
    other = tmp_path / "elsewhere"
    other.mkdir()
    with pytest.raises(ValueError, match="not under the data root"):
        load_spider(spider_root, data_root=other)


def test_limit_keeps_original_indices(spider_root: Path) -> None:
    rows = load_spider(spider_root, limit=2)
    assert [r.id for r in rows] == ["spider_dev_0000", "spider_dev_0001"]


def test_train_concatenates_files(spider_root: Path) -> None:
    rows = load_spider(spider_root, split="train")
    assert [r.id for r in rows] == ["spider_train_0000", "spider_train_0001", "spider_train_0002"]
    assert rows[2].question == "Oldest pet."
    assert rows[2].db_id == "pets"


def test_unknown_split_raises(spider_root: Path) -> None:
    with pytest.raises(ValueError):
        load_spider(spider_root, split="test")


def test_schema_serialized_once_per_db(spider_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list = []

    def fake_serialize(db_file, sample_values=False, n_samples=3):
        calls.append((Path(db_file).name, sample_values))
        return f"schema of {Path(db_file).stem}"

    monkeypatch.setattr(spider_mod, "serialize_schema", fake_serialize)
    rows = load_spider(spider_root, sample_values=True)
    assert sorted(calls) == [("concert.sqlite", True), ("pets.sqlite", True)]
    assert rows[0].schema_text == rows[2].schema_text == "schema of concert"


def _run_cli(spider_root: Path, out: Path, *extra: str) -> subprocess.CompletedProcess:
    cmd = [
        sys.executable, str(SCRIPT), "--dataset", "spider", "--spider-root", str(spider_root),
        "--split", "dev", "--out", str(out), *extra,
    ]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO))


def test_cli_writes_file_and_checks_gold(spider_root: Path, tmp_path: Path) -> None:
    out = tmp_path / "out" / "spider_dev.jsonl"
    res = _run_cli(spider_root, out, "--limit", "3", "--check-gold")
    assert res.returncode == 0, res.stdout + res.stderr
    assert "wrote 3 rows" in res.stdout
    assert "distinct dbs: 2" in res.stdout
    assert "gold SQL ran OK: 3/3" in res.stdout
    rows = read_examples(out)
    assert [r.id for r in rows] == ["spider_dev_0000", "spider_dev_0001", "spider_dev_0002"]


def test_cli_check_gold_fails_on_bad_sql(spider_root: Path, tmp_path: Path) -> None:
    bad = DEV + [{"db_id": "pets", "question": "Broken.", "query": "SELECT nope FROM pet"}]
    (spider_root / "dev.json").write_text(json.dumps(bad), encoding="utf-8")
    res = _run_cli(spider_root, tmp_path / "bad.jsonl", "--check-gold")
    assert res.returncode != 0
    assert "gold SQL ran OK: 3/4" in res.stdout
    assert "spider_dev_0003" in res.stdout
