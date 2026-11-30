"""Tests for t2s.leakage and scripts/check_leakage.py."""

from __future__ import annotations

import json
import random
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import List

import pytest

from t2s.formats import ExampleRow, read_examples, write_examples
from t2s.leakage import (
    check_leakage,
    format_summary,
    leaky_train_ids,
    normalize_question,
    schema_columns,
    schema_fingerprint,
    strip_sample_values,
)
from t2s.schema import serialize_schema

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "check_leakage.py"

SCHEMA_A = "table singer: singer_id (INTEGER, primary key), name (TEXT)"
SCHEMA_B = "table pet: pet_id (INTEGER, primary key), name (TEXT), age (INTEGER)"


def row(id_: str, question: str, db_id: str = "db_a", schema: str = SCHEMA_A, source: str = "spider") -> ExampleRow:
    return ExampleRow(
        id=id_, db_id=db_id, db_path=f"{source}/database/{db_id}/{db_id}.sqlite",
        question=question, schema_text=schema, gold_sql="SELECT 1", source=source,
    )


def test_strip_sample_values_matches_plain_serialization(tmp_path: Path) -> None:
    db = tmp_path / "x.sqlite"
    conn = sqlite3.connect(db)
    conn.executescript(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT, score REAL, note TEXT);"
        "INSERT INTO t VALUES (1, 'O''Brien, [jr]', -2.5, 'a]b'), (2, 'x', 1e20, ''''),"
        " (3, 'line\nbreak', 3.0, '" + "z" * 60 + "');"
        "CREATE TABLE u (t_id INTEGER REFERENCES t(id), blank TEXT);"
    )
    conn.commit()
    conn.close()
    plain = serialize_schema(db)
    sv = serialize_schema(db, sample_values=True)
    assert "[examples:" in sv
    assert strip_sample_values(sv) == plain
    assert schema_fingerprint(sv) == schema_fingerprint(plain)


def test_normalize_question_and_hint() -> None:
    assert normalize_question("  How many   Singers?? ") == "how many singers"
    assert normalize_question("Name,age of pets.\nHint: age refers to Age") == "name age of pets"


def test_db_overlap_same_id_and_same_schema() -> None:
    train = [row("spider_train_0000", "q one", "db_a", SCHEMA_A), row("bird_train_0000", "q two", "renamed", SCHEMA_B + " [examples: 1, 'x']", "bird")]
    eval_ = [row("spider_dev_0000", "q three", "DB_A", SCHEMA_B), row("spider_dev_0001", "q four", "other", SCHEMA_B)]
    rep = check_leakage(train, eval_)
    assert ("db_a", "DB_A", "same db_id") in rep.db_overlap
    assert ("renamed", "other", "same schema") in rep.db_overlap
    assert ("renamed", "DB_A", "same schema") in rep.db_overlap
    assert len(rep.db_overlap) == 3


def _soccer(extra_table: str = "") -> str:
    lines = [
        "table Player: id (INTEGER, primary key), player_api_id (INTEGER), player_name (TEXT), birthday (TEXT), height (INTEGER), weight (INTEGER)",
        "table Team: id (INTEGER, primary key), team_api_id (INTEGER), team_long_name (TEXT), team_short_name (TEXT)",
        "table League: id (INTEGER, primary key), country_id (INTEGER), name (TEXT)",
    ]
    return "\n".join(lines + ([extra_table] if extra_table else []))


def test_similar_schema_under_new_name() -> None:
    # Spider train soccer_1 vs BIRD dev european_football_2: same Kaggle tables, BIRD adds Match.
    match = "table Match: id (INTEGER, primary key), " + ", ".join(f"c{i} (INTEGER)" for i in range(40))
    train = [row("spider_train_0000", "q a", "soccer_1", _soccer())]
    eval_ = [row("bird_dev_0000", "q b", "european_football_2", _soccer(match).replace("(INTEGER)", "(INT)") + " [examples: 1]", "bird")]
    rep = check_leakage(train, eval_)
    assert rep.db_overlap == [("soccer_1", "european_football_2", "similar schema")]
    assert ("player", "player_name") in schema_columns(_soccer())
    # small generic overlaps (a few shared id/name columns) are not flagged
    small = [row("spider_dev_0000", "q c", "club", "table League: id (INTEGER, primary key), country_id (INTEGER), name (TEXT)\ntable club: x (TEXT)")]
    assert check_leakage(train, small).db_overlap == []


def test_nested_type_parens_and_parens_in_names() -> None:
    # Spider dev world_1 (MySQL-style types such as char(35), float(10,2)) vs BIRD train world
    # (same tables, plain types). The first real Colab run missed this pair.
    spider_world_1 = "\n".join([
        "table city: ID (INTEGER, primary key), Name (char(35)), CountryCode (char(3)), District (char(20)), Population (INTEGER)",
        "table country: Code (char(3), primary key), Name (char(52)), Continent (TEXT), Region (char(26)), "
        "SurfaceArea (float(10,2)), IndepYear (INTEGER), Population (INTEGER), LifeExpectancy (float(3,1)), "
        "GNP (float(10,2)), GNPOld (float(10,2)), LocalName (char(45)), GovernmentForm (char(45)), "
        "HeadOfState (char(60)), Capital (INTEGER), Code2 (char(2))",
        "table countrylanguage: CountryCode (char(3), primary key), Language (char(30), primary key), "
        "IsOfficial (TEXT), Percentage (float(4,1))",
    ])
    bird_world = "\n".join([
        "table City: ID (INTEGER, primary key), Name (TEXT), CountryCode (TEXT), District (TEXT), Population (INTEGER)",
        "table Country: Code (TEXT, primary key), Name (TEXT), Continent (TEXT), Region (TEXT), SurfaceArea (REAL), "
        "IndepYear (INTEGER), Population (INTEGER), LifeExpectancy (REAL), GNP (REAL), GNPOld (REAL), LocalName (TEXT), "
        "GovernmentForm (TEXT), HeadOfState (TEXT), Capital (INTEGER), Code2 (TEXT)",
        "table CountryLanguage: CountryCode (TEXT, primary key), Language (TEXT, primary key), IsOfficial (TEXT), Percentage (REAL)",
    ])
    cols = schema_columns(spider_world_1)
    assert len(cols) == 24
    assert ("country", "surfacearea") in cols and ("city", "name") in cols
    assert schema_columns(bird_world) == cols
    train = [row("bird_train_0000", "q a", "world", bird_world, "bird")]
    eval_ = [row("spider_dev_0000", "q b", "world_1", spider_world_1 + " [examples: 'x']")]
    assert check_leakage(train, eval_).db_overlap == [("world", "world_1", "similar schema")]
    # BIRD names that contain parentheses keep them; only the trailing type group is dropped.
    bird = "table frpm: CDSCode (TEXT, primary key), Enrollment (K-12) (REAL), Charter School (Y/N) (INTEGER)"
    assert schema_columns(bird) == {("frpm", "cdscode"), ("frpm", "enrollment (k-12)"), ("frpm", "charter school (y/n)")}


def test_leaky_train_ids() -> None:
    train = [row("t0", "q one", "f1"), row("t1", "q two", "f1"), row("t2", "how many cars", "ok", SCHEMA_B), row("t3", "q four", "ok", SCHEMA_B)]
    eval_ = [row("e0", "something", "F1"), row("e1", "How many cars?", "other", "table z: q (TEXT)")]
    rep = check_leakage(train, eval_)
    assert leaky_train_ids(rep, train) == {"t0", "t1", "t2"}


def test_no_overlap_and_eval_vs_eval_ignored() -> None:
    train = [row("spider_train_0000", "list all pets", "pets", SCHEMA_B)]
    eval_ = [
        row("spider_dev_0000", "how many singers", "concert", SCHEMA_A),
        row("spider_syn_dev_0000", "how many vocalists", "concert", SCHEMA_A, "spider_syn"),
    ]
    rep = check_leakage(train, eval_)
    assert rep.db_overlap == [] and rep.near_dups == [] and rep.exact_dups == 0


def test_data_root_same_file(tmp_path: Path) -> None:
    train = [row("spider_train_0000", "a", "x", SCHEMA_A)]
    other = row("spider_dev_0000", "b", "y", SCHEMA_B)
    other.db_path = train[0].db_path
    assert check_leakage(train, [other]).db_overlap == []
    assert check_leakage(train, [other], data_root=str(tmp_path)).db_overlap == [("x", "y", "same schema")]


def test_near_dups_exact_jaccard_and_threshold() -> None:
    train = [
        row("t0", "How many singers do we have?", "a"),
        row("t1", "What are the names of all the singers from France in the database", "a"),
        row("t2", "List the pets.", "a"),
        row("t3", "Show the oldest pet.\nHint: oldest refers to max(age)", "a", source="bird"),
    ]
    eval_ = [
        row("e0", "how many singers do we have", "b"),
        row("e1", "What are the names of all the singers from France in the database ?!", "b"),
        row("e2", "What are the names of all singers from Spain in the database", "b"),
        row("e3", "Show the oldest pet.\nHint: something else entirely", "b", source="bird"),
    ]
    rep = check_leakage(train, eval_)
    got = {(t, e): s for t, e, s in rep.near_dups}
    assert got[("t0", "e0")] == 1.0
    assert got[("t1", "e1")] == 1.0
    assert got[("t3", "e3")] == 1.0
    assert ("t1", "e2") not in got  # Jaccard 10/12 < 0.9
    assert rep.exact_dups == 3
    assert rep.near_dup_train_ids == {"t0", "t1", "t3"}
    loose = check_leakage(train, eval_, near_dup_threshold=0.7)
    assert dict(((t, e), s) for t, e, s in loose.near_dups)[("t1", "e2")] == 0.8333


def test_duplicate_ids_counted_once() -> None:
    plain = row("spider_train_0000", "count singers", "a")
    sv = row("spider_train_0000", "count singers", "a", SCHEMA_A + " [examples: 1]")
    rep = check_leakage([plain, sv], [row("spider_dev_0000", "Count singers.", "b", SCHEMA_B)])
    assert rep.near_dups == [("spider_train_0000", "spider_dev_0000", 1.0)] and rep.exact_dups == 1


@pytest.mark.parametrize("threshold", [0.5, 0.7, 0.8, 0.9, 1.0])
def test_prefix_filter_matches_brute_force(threshold: float) -> None:
    rng = random.Random(threshold)
    vocab = [f"w{i}" for i in range(30)]

    def q() -> str:
        return " ".join(rng.sample(vocab, rng.randint(1, 12)))

    train = [row(f"t{i}", q()) for i in range(300)]
    eval_ = [row(f"e{i}", q()) for i in range(150)] + [row("e_copy", train[5].question)]
    expected = set()
    for t in train:
        a = set(normalize_question(t.question).split())
        for e in eval_:
            b = set(normalize_question(e.question).split())
            if len(a & b) / len(a | b) >= threshold - 1e-9:
                expected.add((t.id, e.id))
    got = {(t, e) for t, e, _ in check_leakage(train, eval_, near_dup_threshold=threshold).near_dups}
    assert got == expected and ("t5", "e_copy") in got


def test_format_summary_lists_offenders() -> None:
    train = [row("t0", "How many singers?", "a")]
    eval_ = [row("e0", "how many singers", "a")]
    rep = check_leakage(train, eval_)
    text = format_summary(rep, train, eval_)
    assert "DB OVERLAP" in text and "t0" in text and "e0" in text


def _write(path: Path, rows: List[ExampleRow], meta: bool = True) -> Path:
    write_examples(rows, path)
    if meta:
        with path.with_name(path.name.replace(".jsonl", ".meta.jsonl")).open("w") as fh:
            for r in rows:
                fh.write(json.dumps({"id": r.id, "difficulty": "simple"}) + "\n")
    return path


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True)


def test_cli_near_dups_exit0_and_write_clean(tmp_path: Path) -> None:
    tr1 = _write(tmp_path / "spider_train.jsonl", [row("spider_train_0000", "How many singers?", "a"), row("spider_train_0001", "List pets", "a")])
    tr2 = _write(tmp_path / "bird_train.jsonl", [row("bird_train_0000", "Total sales?\nHint: sum", "c", SCHEMA_B, "bird")], meta=False)
    ev = _write(tmp_path / "spider_dev.jsonl", [row("spider_dev_0000", "how many singers", "b", SCHEMA_B)])
    out = tmp_path / "clean" / "train_clean.jsonl"
    res = _run("--train", str(tr1), str(tr2), "--eval", str(ev), "--write-clean", str(out))
    assert res.returncode == 1, res.stdout + res.stderr  # bird_train db "c" shares SCHEMA_B with eval db "b"
    assert "same schema" in res.stdout
    # spider_train_0000 is a near-duplicate; bird_train_0000 sits on the overlapping db "c".
    assert [r.id for r in read_examples(out)] == ["spider_train_0001"]
    metas = [json.loads(line) for line in (tmp_path / "clean" / "train_clean.meta.jsonl").read_text().splitlines()]
    assert metas == [{"id": "spider_train_0001", "difficulty": "simple"}]

    res = _run("--train", str(tr1), "--eval", str(ev))
    assert res.returncode == 0, res.stdout + res.stderr
    assert "spider_train_0000" in res.stdout and "OK" in res.stdout


def test_cli_db_overlap_exit1(tmp_path: Path) -> None:
    tr = _write(tmp_path / "train.jsonl", [row("spider_train_0000", "q a", "concert")], meta=False)
    ev = _write(tmp_path / "dev.jsonl", [row("spider_dev_0000", "q b", "concert")], meta=False)
    res = _run("--train", str(tr), "--eval", str(ev))
    assert res.returncode == 1
    assert "same db_id" in res.stdout and "FAIL" in res.stdout
