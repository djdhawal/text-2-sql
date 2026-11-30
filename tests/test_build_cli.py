"""Tests for the loader registry, scripts/build_examples.py and scripts/build_all.py.

Fixture data roots are built in tmp_path; the scripts run as subprocesses.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import pytest

from t2s.formats import SOURCES, read_examples
from t2s.loaders import LOADERS, get_loader, load_spider

REPO = Path(__file__).resolve().parent.parent
BUILD = REPO / "scripts" / "build_examples.py"
BUILD_ALL = REPO / "scripts" / "build_all.py"

SLOW_SQL = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT count(*) FROM c"

SPIDER_DEV = [
    {"db_id": "concert", "question": "How many singers?", "query": "SELECT count(*) FROM singer"},
    {"db_id": "concert", "question": "Singer names.", "query": "SELECT name FROM singer"},
]
SPIDER_TRAIN = [
    {"db_id": "pets", "question": "Count pets.", "query": "SELECT count(*) FROM pet"},
    {"db_id": "pets", "question": "Broken.", "query": "SELECT nope FROM pet"},
]
SPIDER_OTHERS = [{"db_id": "pets", "question": "Oldest pet.", "query": "SELECT name FROM pet ORDER BY age DESC LIMIT 1"}]
BIRD_DEV = [
    {"question_id": 0, "db_id": "school", "question": " How many schools? ", "evidence": "",
     "SQL": "SELECT count(*) FROM schools", "difficulty": "simple"},
    {"question_id": 1, "db_id": "school", "question": "Rich schools?", "evidence": " rich means budget > 100 ",
     "SQL": "SELECT name FROM schools WHERE budget > 100", "difficulty": "moderate"},
]
BIRD_TRAIN = [
    {"db_id": "shop", "question": "Count items.", "evidence": "", "SQL": "SELECT count(*) FROM items"},
    {"db_id": "shop", "question": "Bad column.", "evidence": "", "SQL": "SELECT nope FROM items"},
    {"db_id": "shop", "question": "Slow one.", "evidence": "", "SQL": SLOW_SQL},
    {"db_id": "shop", "question": "Cheap items.", "evidence": "cheap means price < 5",
     "SQL": "SELECT name FROM items WHERE price < 5"},
]


def _make_db(path: Path, script: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(script)
    conn.commit()
    conn.close()


def _write_json(path: Path, data: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def data_root(tmp_path: Path) -> Path:
    """A data root with tiny Spider and BIRD releases (dev and train use different DBs)."""
    root = tmp_path / "data"
    sp = root / "spider"
    _make_db(sp / "database" / "concert" / "concert.sqlite",
             "CREATE TABLE singer (singer_id INTEGER PRIMARY KEY, name TEXT, country TEXT);"
             "INSERT INTO singer VALUES (1, 'Ann', 'France'), (2, 'Bo', 'USA');")
    _make_db(sp / "database" / "pets" / "pets.sqlite",
             "CREATE TABLE pet (pet_id INTEGER PRIMARY KEY, name TEXT, age INTEGER);"
             "INSERT INTO pet VALUES (1, 'Rex', 3), (2, 'Tom', 5);")
    _write_json(sp / "dev.json", SPIDER_DEV)
    _write_json(sp / "train_spider.json", SPIDER_TRAIN)
    _write_json(sp / "train_others.json", SPIDER_OTHERS)
    bird = root / "bird"
    _make_db(bird / "dev" / "dev_databases" / "school" / "school.sqlite",
             "CREATE TABLE schools (id INTEGER PRIMARY KEY, name TEXT, budget REAL);"
             "INSERT INTO schools VALUES (1, 'Oak', 50.5), (2, 'Elm', 200.0);")
    _make_db(bird / "train" / "train_databases" / "shop" / "shop.sqlite",
             "CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT, price REAL);"
             "INSERT INTO items VALUES (1, 'pen', 1.5), (2, 'bag', 20.0);")
    _write_json(bird / "dev" / "dev.json", BIRD_DEV)
    _write_json(bird / "train" / "train.json", BIRD_TRAIN)
    return root


def _run(script: Path, *args: str, cwd: Path = REPO) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True, cwd=str(cwd))


def _meta(path: Path) -> List[Dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# --- registry and load_spider(meta=...) ------------------------------------------------------

def test_registry_covers_all_sources() -> None:
    assert set(LOADERS) == set(SOURCES)
    assert get_loader("spider") is load_spider
    with pytest.raises(ValueError, match="unknown dataset"):
        get_loader("wikisql")


def test_load_spider_meta(data_root: Path) -> None:
    meta: list = []
    rows = load_spider(data_root / "spider", meta=meta)
    assert meta == [{"id": r.id} for r in rows]
    assert load_spider(data_root / "spider") == rows  # unchanged without meta


# --- build_examples.py -----------------------------------------------------------------------

def test_spider_via_root_writes_meta(data_root: Path, tmp_path: Path) -> None:
    out = tmp_path / "out" / "spider_dev.jsonl"
    res = _run(BUILD, "--dataset", "spider", "--root", str(data_root / "spider"), "--out", str(out), "--check-gold")
    assert res.returncode == 0, res.stdout + res.stderr
    assert "gold SQL ran OK: 2/2" in res.stdout
    rows = read_examples(out)
    assert rows[0].db_path == "spider/database/concert/concert.sqlite"
    assert _meta(tmp_path / "out" / "spider_dev.meta.jsonl") == [{"id": r.id} for r in rows]


def test_default_root_and_out_from_data_root(data_root: Path, tmp_path: Path) -> None:
    res = _run(BUILD, "--dataset", "spider", "--data-root", str(data_root), "--sample-values", cwd=tmp_path)
    assert res.returncode == 0, res.stdout + res.stderr
    out = tmp_path / "data" / "examples" / "spider_dev_sv.jsonl"
    assert "[examples:" in read_examples(out)[0].schema_text
    assert (tmp_path / "data" / "examples" / "spider_dev_sv.meta.jsonl").is_file()


def test_bird_dev_hint_and_meta(data_root: Path, tmp_path: Path) -> None:
    out = tmp_path / "bird_dev.jsonl"
    res = _run(BUILD, "--dataset", "bird", "--root", str(data_root / "bird"), "--out", str(out), "--check-gold")
    assert res.returncode == 0, res.stdout + res.stderr
    rows = read_examples(out)
    assert [r.id for r in rows] == ["bird_dev_0000", "bird_dev_0001"]
    assert rows[0].question == "How many schools?"
    assert rows[1].question == "Rich schools?\nHint: rich means budget > 100"
    assert rows[0].db_path == "bird/dev/dev_databases/school/school.sqlite"
    meta = _meta(tmp_path / "bird_dev.meta.jsonl")
    assert [m["id"] for m in meta] == ["bird_dev_0000", "bird_dev_0001"]
    assert meta[1]["difficulty"] == "moderate"
    assert meta[1]["original_question"] == "Rich schools?"


def test_check_gold_fails_on_bad_bird_train(data_root: Path, tmp_path: Path) -> None:
    res = _run(BUILD, "--dataset", "bird", "--root", str(data_root / "bird"), "--split", "train",
               "--out", str(tmp_path / "t.jsonl"), "--check-gold", "--gold-timeout", "0.5")
    assert res.returncode == 1
    assert "gold SQL ran OK: 2/4" in res.stdout
    assert "bird_train_0001" in res.stdout and "FAIL bird_train_0002: TimeoutError" in res.stdout


def test_drop_bad_gold_drops_errors_and_timeouts(data_root: Path, tmp_path: Path) -> None:
    out = tmp_path / "bird_train.jsonl"
    res = _run(BUILD, "--dataset", "bird", "--root", str(data_root / "bird"), "--split", "train",
               "--out", str(out), "--drop-bad-gold", "--gold-timeout", "0.5")
    assert res.returncode == 0, res.stdout + res.stderr
    assert "dropped 2 rows" in res.stdout
    assert [r.id for r in read_examples(out)] == ["bird_train_0000", "bird_train_0003"]
    assert [m["id"] for m in _meta(tmp_path / "bird_train.meta.jsonl")] == ["bird_train_0000", "bird_train_0003"]


def test_spider_syn_dispatch_uses_spider_dbs(data_root: Path, tmp_path: Path) -> None:
    syn = [{"db_id": "concert", "SpiderQuestion": "How many singers?",
            "SpiderSynQuestion": "How many vocalists?", "query": "SELECT count(*) FROM singer"}]
    _write_json(data_root / "spider_syn" / "dev.json", syn)
    out = tmp_path / "syn.jsonl"
    res = _run(BUILD, "--dataset", "spider_syn", "--root", str(data_root / "spider_syn"),
               "--spider-root", str(data_root / "spider"), "--out", str(out), "--check-gold")
    assert res.returncode == 0, res.stdout + res.stderr
    row = read_examples(out)[0]
    assert (row.id, row.question, row.source) == ("spider_syn_dev_0000", "How many vocalists?", "spider_syn")
    assert row.db_path == "spider/database/concert/concert.sqlite"
    assert _meta(tmp_path / "syn.meta.jsonl")[0]["original_question"] == "How many singers?"


def test_bad_split_and_flags_rejected(data_root: Path, tmp_path: Path) -> None:
    res = _run(BUILD, "--dataset", "spider_dk", "--split", "train", "--data-root", str(data_root))
    assert res.returncode == 2 and "no split 'train'" in res.stderr
    res = _run(BUILD, "--dataset", "bird", "--spider-root", str(data_root / "spider"))
    assert res.returncode == 2


# --- build_all.py ----------------------------------------------------------------------------

def test_build_all_builds_present_and_skips_missing(data_root: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "examples"
    res = _run(BUILD_ALL, "--data-root", str(data_root), "--out-dir", str(out_dir), "--gold-timeout", "0.5")
    assert res.returncode == 0, res.stdout + res.stderr
    for name in ("spider_syn_dev", "spider_realistic_dev", "spider_dk_dev"):
        assert f"SKIP {name}" in res.stdout
    expected = [f"{d}_{s}{sv}" for d in ("spider", "bird") for s in ("dev", "train") for sv in ("", "_sv")]
    assert sorted(p.name for p in out_dir.glob("*.jsonl") if not p.name.endswith(".meta.jsonl")) == \
        sorted(f"{n}.jsonl" for n in expected)
    for n in expected:
        rows = read_examples(out_dir / f"{n}.jsonl")
        assert [m["id"] for m in _meta(out_dir / f"{n}.meta.jsonl")] == [r.id for r in rows]
    # train: bad gold dropped in both variants; eval: every row kept
    assert [r.id for r in read_examples(out_dir / "bird_train_sv.jsonl")] == ["bird_train_0000", "bird_train_0003"]
    assert len(read_examples(out_dir / "spider_train.jsonl")) == 2
    assert "[examples:" in read_examples(out_dir / "spider_train_sv.jsonl")[0].schema_text
    assert "gold OK/total" in res.stdout and "2/4" in res.stdout
    assert "leakage" in res.stdout.lower()


def test_build_all_only_and_keep_bad_gold(data_root: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "examples"
    res = _run(BUILD_ALL, "--data-root", str(data_root), "--out-dir", str(out_dir), "--only", "bird_train",
               "--skip-sv", "--keep-bad-gold-train", "--gold-timeout", "0.5")
    assert res.returncode == 0, res.stdout + res.stderr
    assert sorted(p.name for p in out_dir.iterdir()) == ["bird_train.jsonl", "bird_train.meta.jsonl"]
    assert len(read_examples(out_dir / "bird_train.jsonl")) == 4
    assert "leakage check skipped" in res.stdout


def test_build_all_flags_db_overlap(data_root: Path, tmp_path: Path) -> None:
    _write_json(data_root / "spider" / "train_spider.json",
                [{"db_id": "concert", "question": "Countries of singers.", "query": "SELECT country FROM singer"}])
    res = _run(BUILD_ALL, "--data-root", str(data_root), "--out-dir", str(tmp_path / "ex"),
               "--only", "spider", "--skip-sv", "--keep-leaky-train")
    assert res.returncode == 1
    assert "LEAKAGE" in res.stdout
    assert len(read_examples(tmp_path / "ex" / "spider_train.jsonl")) == 2  # kept, incl. train_others


def test_build_all_cleans_leaky_train_rows(data_root: Path, tmp_path: Path) -> None:
    _write_json(data_root / "spider" / "train_spider.json", [
        {"db_id": "concert", "question": "Countries of singers.", "query": "SELECT country FROM singer"},
        {"db_id": "pets", "question": "How many singers?", "query": "SELECT count(*) FROM pet"},
        {"db_id": "pets", "question": "Count pets.", "query": "SELECT count(*) FROM pet"},
    ])
    out_dir = tmp_path / "ex"
    res = _run(BUILD_ALL, "--data-root", str(data_root), "--out-dir", str(out_dir), "--only", "spider")
    assert res.returncode == 0, res.stdout + res.stderr
    assert "same db_id" in res.stdout and "train files cleaned" in res.stdout
    for name in ("spider_train", "spider_train_sv"):
        rows = read_examples(out_dir / f"{name}.jsonl")
        assert [r.id for r in rows] == ["spider_train_0002", "spider_train_0003"]  # 0000 concert, 0001 near-dup
        assert [m["id"] for m in _meta(out_dir / f"{name}.meta.jsonl")] == [r.id for r in rows]
    assert len(read_examples(out_dir / "spider_dev.jsonl")) == 2


def test_build_all_clean_only_recleans_existing_files(data_root: Path, tmp_path: Path) -> None:
    _write_json(data_root / "spider" / "train_spider.json", [
        {"db_id": "concert", "question": "Countries of singers.", "query": "SELECT country FROM singer"},
        {"db_id": "pets", "question": "Count pets.", "query": "SELECT count(*) FROM pet"},
    ])
    out_dir = tmp_path / "ex"
    res = _run(BUILD_ALL, "--data-root", str(data_root), "--out-dir", str(out_dir), "--only", "spider",
               "--keep-leaky-train")
    assert res.returncode == 1  # built, leak left in place
    assert len(read_examples(out_dir / "spider_train.jsonl")) == 3
    before = (out_dir / "spider_dev.jsonl").read_text(encoding="utf-8")

    # Re-clean without raw data: an empty data root must not matter.
    res = _run(BUILD_ALL, "--clean-only", "--data-root", str(tmp_path / "no_raw"), "--out-dir", str(out_dir))
    assert res.returncode == 0, res.stdout + res.stderr
    assert "==" in res.stdout and "spider_dev (eval)" not in res.stdout  # nothing rebuilt
    for name in ("spider_train", "spider_train_sv"):
        rows = read_examples(out_dir / f"{name}.jsonl")
        assert [r.id for r in rows] == ["spider_train_0001", "spider_train_0002"]
        assert [m["id"] for m in _meta(out_dir / f"{name}.meta.jsonl")] == [r.id for r in rows]
    assert (out_dir / "spider_dev.jsonl").read_text(encoding="utf-8") == before

    res = _run(BUILD_ALL, "--clean-only", "--out-dir", str(out_dir))
    assert res.returncode == 0 and "nothing to clean" in res.stdout
    res = _run(BUILD_ALL, "--clean-only", "--out-dir", str(tmp_path / "empty"))
    assert res.returncode == 1 and "leakage check skipped" in res.stdout


def test_build_all_empty_root_and_bad_only(tmp_path: Path) -> None:
    res = _run(BUILD_ALL, "--data-root", str(tmp_path / "nothing"), "--out-dir", str(tmp_path / "ex"))
    assert res.returncode == 0, res.stdout + res.stderr
    assert res.stdout.count("SKIP") == 7 and "no files written" in res.stdout
    res = _run(BUILD_ALL, "--data-root", str(tmp_path), "--only", "wikisql")
    assert res.returncode == 2 and "unknown --only" in res.stderr
