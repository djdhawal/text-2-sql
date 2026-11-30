"""Tests for t2s.exec_eval and scripts/score.py on small fixture SQLite DBs."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import List

import pytest

from t2s.exec_eval import (
    MissingDatabaseError, execute, needs_order, results_match, score, select_predictions,
)
from t2s.formats import ExampleRow, PredictionRow, write_examples, write_predictions

REPO = Path(__file__).resolve().parent.parent
SCORE = REPO / "scripts" / "score.py"
SLOW_SQL = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT count(*) FROM c"
DB_REL = "spider/database/concert/concert.sqlite"


@pytest.fixture
def data_root(tmp_path: Path) -> Path:
    """A data root with one Spider-style DB: singer (with duplicate ages) and a float table."""
    db = tmp_path / DB_REL
    db.parent.mkdir(parents=True)
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE singer (singer_id INTEGER PRIMARY KEY, name TEXT, country TEXT, age INT);
        INSERT INTO singer VALUES (1, 'Ann', 'France', 30), (2, 'Bob', 'France', 30),
                                  (3, 'Cid', 'Spain', 41), (4, 'Dee', 'Spain', 25);
        CREATE TABLE price (id INTEGER PRIMARY KEY, amount REAL);
        INSERT INTO price VALUES (1, 1.0), (2, 2.5), (3, 0.1);
        """
    )
    conn.commit()
    conn.close()
    return tmp_path


def _ex(i: int, gold: str, db_path: str = DB_REL) -> ExampleRow:
    return ExampleRow(id=f"ex_{i}", db_id="concert", db_path=db_path, question="q?",
                      schema_text="table singer: name (TEXT)", gold_sql=gold, source="spider")


def _pred(i: int, sql: str, attempt: int = 0) -> PredictionRow:
    return PredictionRow(id=f"ex_{i}", pred_sql=sql, model_name="m", attempt=attempt)


GOLDS: List[str] = [
    "SELECT count(*) FROM singer",
    "SELECT name FROM singer WHERE country = 'France'",
    "SELECT name FROM singer ORDER BY age DESC, name",
    "SELECT age FROM singer",
    "SELECT avg(age) FROM singer",
    "SELECT country, count(*) FROM singer GROUP BY country",
    "SELECT name FROM singer WHERE age > (SELECT avg(age) FROM singer)",
    "SELECT name FROM singer WHERE country = 'France' INTERSECT SELECT name FROM singer WHERE age = 30",
]


# --- execute ---------------------------------------------------------------------------

def test_execute_rows_and_errors(data_root: Path) -> None:
    db = data_root / DB_REL
    rows, err = execute(db, "SELECT name FROM singer WHERE singer_id = 1")
    assert (rows, err) == ([("Ann",)], None)
    rows, err = execute(db, "SELECT nope FROM singer")
    assert rows is None and err.startswith("OperationalError") and "nope" in err
    rows, err = execute(data_root / "missing.sqlite", "SELECT 1")
    assert rows is None and "not found" in err
    assert not (data_root / "missing.sqlite").exists()


def test_execute_is_read_only(data_root: Path) -> None:
    db = data_root / DB_REL
    rows, err = execute(db, "DELETE FROM singer")
    assert rows is None and "readonly" in err.lower()
    _, err = execute(db, f"ATTACH DATABASE '{data_root / 'new.db'}' AS x")
    assert err is not None and not (data_root / "new.db").exists()
    _, err = execute(db, "SELECT 1; SELECT 2")
    assert err is not None
    assert execute(db, "SELECT count(*) FROM singer")[0] == [(4,)]


def test_execute_timeout(data_root: Path) -> None:
    rows, err = execute(data_root / DB_REL, SLOW_SQL, timeout_s=0.2)
    assert (rows, err) == (None, "timeout")


def test_execute_tolerates_bad_utf8(tmp_path: Path) -> None:
    db = tmp_path / "bad.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE t (x TEXT)")
    conn.execute("INSERT INTO t VALUES (CAST(X'61FF62' AS TEXT))")
    conn.commit()
    conn.close()
    rows, err = execute(db, "SELECT x FROM t")
    assert err is None and rows == [("a�b",)]


# --- results_match / needs_order --------------------------------------------------------

def test_results_match_order_sensitivity() -> None:
    assert results_match([(1,), (2,)], [(2,), (1,)], ordered=False)
    assert not results_match([(1,), (2,)], [(2,), (1,)], ordered=True)
    assert results_match([(1,), (2,)], [(1,), (2,)], ordered=True)


def test_results_match_multiset_duplicates() -> None:
    assert not results_match([(1,), (1,), (2,)], [(1,), (2,), (2,)], ordered=False)
    assert not results_match([(1,), (1,)], [(1,)], ordered=False)
    assert results_match([(1,), (2,), (1,)], [(1,), (1,), (2,)], ordered=False)


def test_results_match_float_int_and_columns() -> None:
    assert results_match([(1, 2.5)], [(1.0, 2.5000000001)], ordered=True)
    assert not results_match([(1.0,)], [(1.001,)], ordered=False)
    assert not results_match([(1, 2)], [(2, 1)], ordered=False)  # columns are not reordered
    assert not results_match([(1,)], [(1, 1)], ordered=False)
    assert not results_match([("1",)], [(1,)], ordered=False)
    assert results_match([], [], ordered=True)
    assert results_match([(None,)], [(None,)], ordered=False)


@pytest.mark.parametrize("sql,expected", [
    ("SELECT name FROM singer ORDER BY age", True),
    ("select name from singer order by age desc limit 1", True),
    ("SELECT name FROM singer", False),
    ("SELECT name FROM singer WHERE age IN (SELECT age FROM singer ORDER BY age LIMIT 1)", False),
    ("SELECT a FROM t UNION SELECT b FROM u ORDER BY a", True),
    ("SELECT a FROM t EXCEPT SELECT b FROM u", False),
    ("WITH x AS (SELECT a FROM t ORDER BY a) SELECT a FROM x", False),
    ("SELECT name FROM singer WHERE name = 'order by x'", False),
    ("(SELECT name FROM singer ORDER BY name)", True),
])
def test_needs_order(sql: str, expected: bool) -> None:
    assert needs_order(sql) is expected


@pytest.mark.parametrize("sql,expected", [
    ("SELECT x FROM t ORDER BY x ;; garbage ((", True),
    ("SELECT x FROM t WHERE y IN (SELECT y FROM u ORDER BY y) ;; ((", False),
    ("SELECT \"order by\" FROM t /* order by */ -- order by\n ;; ((", False),
])
def test_needs_order_fallback_on_unparseable(sql: str, expected: bool) -> None:
    assert needs_order(sql) is expected


# --- score ------------------------------------------------------------------------------

def test_gold_as_pred_is_100_percent(data_root: Path) -> None:
    examples = [_ex(i, g) for i, g in enumerate(GOLDS)]
    preds = [_pred(i, g) for i, g in enumerate(GOLDS)]
    report = score(examples, preds, data_root=str(data_root))
    assert (report.n, report.n_scored, report.correct, report.accuracy) == (len(GOLDS),) * 3 + (1.0,)
    assert all(r["pred_error"] is None and r["gold_error"] is None for r in report.per_row)


def test_score_wrong_missing_empty_error_timeout(data_root: Path) -> None:
    examples = [_ex(i, "SELECT name FROM singer ORDER BY age, name") for i in range(6)]
    preds = [
        _pred(0, "SELECT name FROM singer ORDER BY age, name"),  # correct
        _pred(1, "SELECT name FROM singer ORDER BY name"),  # same multiset, wrong order
        _pred(2, "   "),  # empty
        _pred(3, "SELECT nope FROM singer"),  # error
        _pred(4, SLOW_SQL),  # timeout
        # ex_5: missing
        _pred(99, "SELECT 1"),  # extra id: ignored
    ]
    report = score(examples, preds, data_root=str(data_root), timeout_s=0.3)
    by_id = {r["id"]: r for r in report.per_row}
    assert [by_id[f"ex_{i}"]["correct"] for i in range(6)] == [True] + [False] * 5
    assert by_id["ex_1"]["pred_error"] is None
    assert by_id["ex_2"]["pred_error"] == "empty"
    assert by_id["ex_3"]["pred_error"].startswith("OperationalError")
    assert by_id["ex_4"]["pred_error"] == "timeout"
    assert by_id["ex_5"]["pred_error"] == "missing"
    assert (report.n, report.n_scored, report.correct) == (6, 6, 1)
    assert report.accuracy == pytest.approx(1 / 6)


def test_score_unordered_gold_accepts_any_order(data_root: Path) -> None:
    report = score([_ex(0, "SELECT name FROM singer")],
                   [_pred(0, "SELECT name FROM singer ORDER BY name DESC")], data_root=str(data_root))
    assert report.correct == 1


def test_gold_errors_excluded_from_denominator(data_root: Path) -> None:
    examples = [
        _ex(0, "SELECT count(*) FROM singer"),
        _ex(1, "SELECT nope FROM singer"),  # broken gold
        _ex(2, SLOW_SQL),  # gold timeout
        _ex(3, "SELECT name FROM singer"),
    ]
    preds = [_pred(0, "SELECT count(*) FROM singer"), _pred(1, "SELECT nope FROM singer"),
             _pred(2, "SELECT 1"), _pred(3, "SELECT country FROM singer")]
    report = score(examples, preds, data_root=str(data_root), timeout_s=0.1, gold_timeout_s=0.2)
    assert (report.n, report.n_scored, report.n_gold_error, report.correct) == (4, 2, 2, 1)
    assert (report.n_gold_timeout, report.n_db_missing) == (1, 0)
    assert report.accuracy == 0.5
    gold_err = {r["id"]: r["gold_error"] for r in report.per_row if r["gold_error"]}
    assert set(gold_err) == {"ex_1", "ex_2"} and gold_err["ex_2"] == "timeout"
    assert all(not r["correct"] for r in report.per_row if r["gold_error"])
    assert report.by_group(lambda r: "all") == {"all": (1, 2)}


def test_gold_gets_longer_timeout_than_pred(data_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import t2s.exec_eval as ee

    seen = []
    real = ee.execute

    def spy(db_file, sql, timeout_s=30.0):  # type: ignore[no-untyped-def]
        seen.append((sql, timeout_s))
        return real(db_file, sql, timeout_s)

    monkeypatch.setattr(ee, "execute", spy)
    score([_ex(0, "SELECT 1 AS gold")], [_pred(0, "SELECT 1 AS pred")], data_root=str(data_root),
          timeout_s=5.0)
    timeouts = dict(seen)
    assert timeouts["SELECT 1 AS gold"] == 20.0 and timeouts["SELECT 1 AS pred"] == 5.0
    # an explicit gold_timeout_s is used, and a gold timeout is counted as such
    report = score([_ex(0, SLOW_SQL)], [_pred(0, SLOW_SQL)], data_root=str(data_root),
                   timeout_s=0.1, gold_timeout_s=0.2)
    assert report.per_row[0]["gold_error"] == "timeout" and report.n_gold_timeout == 1


def test_missing_database_raises_by_default(data_root: Path, tmp_path: Path) -> None:
    bad = tmp_path / "spider/database/junk/junk.sqlite"
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"not a database at all" * 10)
    examples = [
        _ex(0, "SELECT count(*) FROM singer"),
        _ex(1, "SELECT 1", db_path="spider/database/gone/gone.sqlite"),  # missing file
        _ex(2, "SELECT 1", db_path="spider/database/junk/junk.sqlite"),  # unreadable file
    ]
    preds = [_pred(i, "SELECT count(*) FROM singer") for i in range(3)]
    with pytest.raises(MissingDatabaseError, match="2 database"):
        score(examples, preds, data_root=str(data_root))
    report = score(examples, preds, data_root=str(data_root), allow_missing_db=True)
    assert (report.n, report.n_scored, report.n_db_missing, report.n_gold_error) == (3, 1, 2, 0)
    assert report.correct == 1
    assert all(r["gold_error"].startswith("db_missing: ") for r in report.per_row[1:])


def test_attempt_first_vs_best(data_root: Path) -> None:
    examples = [_ex(0, "SELECT count(*) FROM singer"), _ex(1, "SELECT count(*) FROM singer")]
    preds = [
        _pred(0, "SELECT 0", attempt=0), _pred(0, "SELECT count(*) FROM singer", attempt=1),
        _pred(1, "SELECT count(*) FROM singer", attempt=1),  # no attempt 0
    ]
    first = score(examples, preds, data_root=str(data_root), attempt="first")
    best = score(examples, preds, data_root=str(data_root), attempt="best")
    assert first.correct == 0 and first.per_row[1]["pred_error"] == "missing"
    assert best.correct == 2
    assert select_predictions([_pred(0, "a"), _pred(0, "b")], "first")["ex_0"].pred_sql == "a"
    with pytest.raises(ValueError):
        select_predictions([], "last")


def test_duplicate_example_ids_rejected(data_root: Path) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        score([_ex(0, "SELECT 1"), _ex(0, "SELECT 2")], [], data_root=str(data_root))


def test_by_group(data_root: Path) -> None:
    examples = [_ex(i, "SELECT count(*) FROM singer") for i in range(3)]
    preds = [_pred(0, "SELECT count(*) FROM singer"), _pred(1, "SELECT 4"), _pred(2, "SELECT 5")]
    report = score(examples, preds, data_root=str(data_root))
    groups = report.by_group(lambda r: "even" if r["id"] in ("ex_0", "ex_2") else "odd")
    assert groups == {"even": (1, 2), "odd": (1, 1)}


# --- scripts/score.py -------------------------------------------------------------------

def test_score_cli(data_root: Path, tmp_path: Path) -> None:
    examples = [_ex(i, g) for i, g in enumerate(GOLDS)]
    ex_file, pred_file = tmp_path / "ex.jsonl", tmp_path / "preds.jsonl"
    out_file, meta_file = tmp_path / "out" / "rows.jsonl", tmp_path / "ex.meta.jsonl"
    write_examples(examples, ex_file)
    write_predictions([_pred(i, g) for i, g in enumerate(GOLDS[:-1])], pred_file)  # last missing
    meta_file.write_text("".join(
        json.dumps({"id": ex.id, "difficulty": "simple" if i % 2 else "hard", "evidence": f"e{i}"}) + "\n"
        for i, ex in enumerate(examples)), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(SCORE), "--examples", str(ex_file), "--preds", str(pred_file),
         "--data-root", str(data_root), "--out", str(out_file), "--meta", str(meta_file)],
        capture_output=True, text=True, cwd=tmp_path, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    n = len(GOLDS)
    assert f"execution accuracy: {100 * (n - 1) / n:.2f}%" in proc.stdout
    assert "missing=1" in proc.stdout
    assert "worst 10 db_id:" in proc.stdout and "concert" in proc.stdout
    assert "by difficulty:" in proc.stdout and "by evidence:" in proc.stdout  # 8 distinct values <= 20
    rows = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == n and sum(r["correct"] for r in rows) == n - 1
    assert set(rows[0]) == {"id", "correct", "pred_error", "gold_error"}


def test_score_cli_refuses_missing_db(data_root: Path, tmp_path: Path) -> None:
    ex_file, pred_file = tmp_path / "ex.jsonl", tmp_path / "preds.jsonl"
    write_examples([_ex(0, "SELECT count(*) FROM singer"),
                    _ex(1, "SELECT 1", db_path="spider/database/gone/gone.sqlite")], ex_file)
    write_predictions([_pred(0, "SELECT count(*) FROM singer"), _pred(1, "SELECT 1")], pred_file)
    cmd = [sys.executable, str(SCORE), "--examples", str(ex_file), "--preds", str(pred_file),
           "--data-root", str(data_root)]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=tmp_path, check=False)
    assert proc.returncode == 2 and "missing or unreadable" in proc.stderr
    assert "execution accuracy" not in proc.stdout
    proc = subprocess.run(cmd + ["--allow-missing-db"], capture_output=True, text=True,
                          cwd=tmp_path, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "db_missing=1" in proc.stdout and "execution accuracy: 100.00% (PARTIAL" in proc.stdout
