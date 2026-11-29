"""Tests for t2s.schema: exact serialization, sample values, edge cases, prompt template."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from t2s.schema import PROMPT_VERSION, build_prompt, serialize_schema


def _make_db(path: Path, script: str) -> Path:
    conn = sqlite3.connect(path)
    conn.executescript(script)
    conn.commit()
    conn.close()
    return path


CONCERT_SQL = """
CREATE TABLE stadium (stadium_id INTEGER PRIMARY KEY, name TEXT, capacity INT);
CREATE TABLE singer (singer_id INTEGER PRIMARY KEY, name TEXT, country TEXT);
CREATE TABLE concert (
    concert_id INTEGER PRIMARY KEY,
    stadium_id INTEGER,
    year TEXT,
    FOREIGN KEY (stadium_id) REFERENCES stadium(stadium_id)
);
CREATE TABLE singer_in_concert (
    concert_id INTEGER,
    singer_id INTEGER,
    PRIMARY KEY (concert_id, singer_id),
    FOREIGN KEY (concert_id) REFERENCES concert(concert_id),
    FOREIGN KEY (singer_id) REFERENCES singer(singer_id)
);
INSERT INTO stadium VALUES (1, 'Wembley', 90000), (2, 'Hampden', 52000);
INSERT INTO singer VALUES (1, 'Joe', 'France'), (2, 'Ann', 'USA'), (3, 'Bo', 'USA'),
                          (4, 'Cy', NULL), (5, 'Di', 'Spain');
INSERT INTO concert VALUES (1, 1, '2014'), (2, 2, '2015');
INSERT INTO singer_in_concert VALUES (1, 1), (1, 2), (2, 3);
"""


@pytest.fixture()
def concert_db(tmp_path: Path) -> Path:
    return _make_db(tmp_path / "concert.sqlite", CONCERT_SQL)


def test_exact_output_without_samples(concert_db: Path) -> None:
    expected = (
        "table stadium: stadium_id (INTEGER, primary key), name (TEXT), capacity (INT)\n"
        "table singer: singer_id (INTEGER, primary key), name (TEXT), country (TEXT)\n"
        "table concert: concert_id (INTEGER, primary key), stadium_id (INTEGER), year (TEXT)\n"
        "table singer_in_concert: concert_id (INTEGER, primary key), "
        "singer_id (INTEGER, primary key)\n"
        "foreign keys:\n"
        "  concert.stadium_id -> stadium.stadium_id\n"
        "  singer_in_concert.concert_id -> concert.concert_id\n"
        "  singer_in_concert.singer_id -> singer.singer_id"
    )
    assert serialize_schema(concert_db) == expected


def test_exact_output_with_samples(concert_db: Path) -> None:
    expected = (
        "table stadium: stadium_id (INTEGER, primary key) [examples: 1, 2], "
        "name (TEXT) [examples: 'Wembley', 'Hampden'], capacity (INT) [examples: 90000, 52000]\n"
        "table singer: singer_id (INTEGER, primary key) [examples: 1, 2], "
        "name (TEXT) [examples: 'Joe', 'Ann'], country (TEXT) [examples: 'France', 'USA']\n"
        "table concert: concert_id (INTEGER, primary key) [examples: 1, 2], "
        "stadium_id (INTEGER) [examples: 1, 2], year (TEXT) [examples: '2014', '2015']\n"
        "table singer_in_concert: concert_id (INTEGER, primary key) [examples: 1, 2], "
        "singer_id (INTEGER, primary key) [examples: 1, 2]\n"
        "foreign keys:\n"
        "  concert.stadium_id -> stadium.stadium_id\n"
        "  singer_in_concert.concert_id -> concert.concert_id\n"
        "  singer_in_concert.singer_id -> singer.singer_id"
    )
    assert serialize_schema(concert_db, sample_values=True, n_samples=2) == expected


def test_default_three_samples_distinct_non_null(concert_db: Path) -> None:
    text = serialize_schema(concert_db, sample_values=True)
    # 'USA' appears twice and a NULL exists; we still get 3 distinct non-null values.
    assert "country (TEXT) [examples: 'France', 'USA', 'Spain']" in text


def test_deterministic(concert_db: Path) -> None:
    assert serialize_schema(concert_db) == serialize_schema(concert_db)
    assert serialize_schema(concert_db, sample_values=True) == serialize_schema(
        concert_db, sample_values=True
    )


def test_does_not_modify_db(concert_db: Path) -> None:
    before = concert_db.read_bytes()
    serialize_schema(concert_db, sample_values=True)
    assert concert_db.read_bytes() == before


def test_no_fk_section_when_none(tmp_path: Path) -> None:
    db = _make_db(tmp_path / "a.sqlite", "CREATE TABLE t (a INTEGER, b TEXT);")
    assert serialize_schema(db) == "table t: a (INTEGER), b (TEXT)"


def test_weird_names_nulls_and_untyped(tmp_path: Path) -> None:
    db = _make_db(
        tmp_path / "weird.sqlite",
        """
        CREATE TABLE "order" ("select" TEXT, "my col" INTEGER, "quo""te" TEXT, untyped);
        CREATE TABLE "my table" (id INTEGER PRIMARY KEY, "order id" INTEGER,
            FOREIGN KEY ("order id") REFERENCES "order"("my col"));
        INSERT INTO "order" VALUES ('x', 1, 'it''s', NULL), (NULL, 2, NULL, NULL);
        INSERT INTO "my table" VALUES (1, 1);
        """,
    )
    assert serialize_schema(db) == (
        "table order: select (TEXT), my col (INTEGER), quo\"te (TEXT), untyped\n"
        "table my table: id (INTEGER, primary key), order id (INTEGER)\n"
        "foreign keys:\n"
        "  my table.order id -> order.my col"
    )
    with_samples = serialize_schema(db, sample_values=True)
    assert "select (TEXT) [examples: 'x']" in with_samples
    assert "my col (INTEGER) [examples: 1, 2]" in with_samples
    assert "quo\"te (TEXT) [examples: 'it''s']" in with_samples
    # all-NULL column gets no examples bracket at all
    assert "untyped\n" in with_samples


def test_long_strings_truncated_and_single_line(tmp_path: Path) -> None:
    long = "a" * 100
    db = _make_db(
        tmp_path / "long.sqlite",
        f"CREATE TABLE t (s TEXT); INSERT INTO t VALUES ('{long}'), ('two\nlines');",
    )
    text = serialize_schema(db, sample_values=True)
    assert text == f"table t: s (TEXT) [examples: '{'a' * 40}', 'two lines']"


def test_blob_and_bad_bytes(tmp_path: Path) -> None:
    db = tmp_path / "blob.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE t (id INTEGER, data BLOB, txt TEXT, r REAL)")
    # invalid UTF-8 stored in a TEXT column, plus a real BLOB
    conn.execute(
        "INSERT INTO t VALUES (1, ?, CAST(? AS TEXT), 1.5)", (b"\xff\x00ab", b"caf\xe9")
    )
    conn.commit()
    conn.close()
    text = serialize_schema(db, sample_values=True)
    assert text.startswith("table t: id (INTEGER) [examples: 1], data (BLOB) [examples: '")
    assert "txt (TEXT) [examples: 'caf�']" in text
    assert "r (REAL) [examples: 1.5]" in text
    assert "\n" not in text


def test_skips_internal_tables(tmp_path: Path) -> None:
    db = _make_db(
        tmp_path / "auto.sqlite",
        "CREATE TABLE t (id INTEGER PRIMARY KEY AUTOINCREMENT, v TEXT);"
        "INSERT INTO t (v) VALUES ('x');",
    )
    assert serialize_schema(db) == "table t: id (INTEGER, primary key), v (TEXT)"


def test_implicit_fk_target_resolves_to_parent_pk(tmp_path: Path) -> None:
    db = _make_db(
        tmp_path / "fk.sqlite",
        "CREATE TABLE p (pid INTEGER PRIMARY KEY);"
        "CREATE TABLE c (cid INTEGER, pid INTEGER REFERENCES p);",
    )
    assert serialize_schema(db).endswith("foreign keys:\n  c.pid -> p.pid")


def test_fk_targets_matched_case_insensitively(tmp_path: Path) -> None:
    db = _make_db(
        tmp_path / "case.sqlite",
        "CREATE TABLE Stadium (Stadium_ID INTEGER PRIMARY KEY, name TEXT);"
        "CREATE TABLE c (x INTEGER REFERENCES stadium, y INTEGER REFERENCES STADIUM(stadium_id));",
    )
    out = serialize_schema(db)
    assert out.endswith("foreign keys:\n  c.x -> Stadium.Stadium_ID\n  c.y -> Stadium.Stadium_ID")
    assert "?" not in out


def test_fk_to_missing_table_or_column_is_skipped(tmp_path: Path) -> None:
    db = _make_db(
        tmp_path / "bad_fk.sqlite",
        "CREATE TABLE Stadium (stadium_id INTEGER PRIMARY KEY);"
        "CREATE TABLE nopk (a TEXT);"
        "CREATE TABLE c (cid INTEGER, y INTEGER REFERENCES ghost(id),"
        " z INTEGER REFERENCES Stadium(nope), w INTEGER REFERENCES nopk,"
        " s INTEGER REFERENCES Stadium(stadium_id));",
    )
    out = serialize_schema(db)
    assert "ghost" not in out and "nope" not in out and "?" not in out
    assert "-> nopk." not in out
    assert out.endswith("foreign keys:\n  c.s -> Stadium.stadium_id")


def test_only_invalid_fks_omits_section(tmp_path: Path) -> None:
    db = _make_db(
        tmp_path / "ghost.sqlite",
        "CREATE TABLE c (cid INTEGER, y INTEGER REFERENCES ghost(id));",
    )
    assert serialize_schema(db) == "table c: cid (INTEGER), y (INTEGER)"


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        serialize_schema(tmp_path / "nope.sqlite")
    assert not (tmp_path / "nope.sqlite").exists()


def test_build_prompt_template() -> None:
    assert PROMPT_VERSION == "v1"
    prompt = build_prompt("table t: a (INTEGER)", "How many rows?")
    assert prompt == (
        "### SQLite database schema\ntable t: a (INTEGER)\n\n"
        "### Question\nHow many rows?\n\n### SQL\n"
    )


def test_build_prompt_with_braces() -> None:
    # str.format must not choke on braces inside the inputs
    assert "{x}" in build_prompt("table t: {x}", "what is {y}?")
