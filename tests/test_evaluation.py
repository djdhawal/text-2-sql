"""Tests for the official evaluation harness (t2s/evaluation.py, t2s/hardness.py, scripts/evaluate.py)."""

import json
import sqlite3
import sys
from pathlib import Path

import pytest

from t2s.evaluation import (
    EvalConfig, TOO_MANY_ROWS_ERROR, bird_match, evaluate, run_query, select_attempt, spider_match,
)
from t2s.exec_eval import MissingDatabaseError
from t2s.formats import ExampleRow, PredictionRow, write_examples, write_predictions
from t2s.hardness import components, hardness

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import evaluate as evaluate_cli  # noqa: E402

SERIAL = EvalConfig(workers=1)


@pytest.fixture()
def data_root(tmp_path):
    db_dir = tmp_path / "toy"
    db_dir.mkdir()
    conn = sqlite3.connect(db_dir / "toy.sqlite")
    conn.executescript(
        """
        CREATE TABLE singer (id INTEGER PRIMARY KEY, name TEXT, age INTEGER, country TEXT);
        INSERT INTO singer VALUES (1, 'Ann', 30, 'France'), (2, 'Bob', 25, 'USA'),
                                  (3, 'Cy', 41, 'USA'), (4, 'Di', 25, 'France');
        CREATE TABLE big (x INTEGER);
        WITH RECURSIVE c(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM c WHERE i < 2000)
        INSERT INTO big SELECT i FROM c;
        """
    )
    conn.commit()
    conn.close()
    return tmp_path


def ex(i, gold, source="spider"):
    return ExampleRow(id=f"t_{i:04d}", db_id="toy", db_path="toy/toy.sqlite", question="q",
                      schema_text="s", gold_sql=gold, source=source)


def pred(i, sql, attempt=0, model="m"):
    return PredictionRow(id=f"t_{i:04d}", pred_sql=sql, model_name=model, attempt=attempt)


# ----------------------------------------------------------------- comparison rule

def test_column_permutation_matches():
    assert spider_match([(1, "a"), (2, "b")], [("a", 1), ("b", 2)], ordered=False)
    assert spider_match([(1, "a"), (2, "b")], [("a", 1), ("b", 2)], ordered=True)


def test_permutation_must_be_consistent_across_rows():
    # Each column has the same values, but no single column order makes the rows equal.
    gold = [(1, 2), (2, 1), (1, 1)]
    pred = [(1, 2), (1, 2), (2, 1)]
    assert not spider_match(gold, pred, ordered=False)


def test_duplicates_matter_and_order():
    assert not spider_match([(1,), (1,), (2,)], [(1,), (2,), (2,)], ordered=False)
    assert spider_match([(1,), (2,)], [(2,), (1,)], ordered=False)
    assert not spider_match([(1,), (2,)], [(2,), (1,)], ordered=True)


def test_shape_and_empty():
    assert spider_match([], [], ordered=False)
    assert not spider_match([(1,)], [], ordered=False)
    assert not spider_match([(1, 2)], [(1,)], ordered=False)


def test_float_rounding_and_int_float():
    assert spider_match([(0.1 + 0.2,)], [(0.3,)], ordered=False)
    assert spider_match([(1,)], [(1.0,)], ordered=False)
    assert not spider_match([(0.3,)], [(0.31,)], ordered=False)


def test_bird_rule_is_set_equality():
    assert bird_match([(1,), (1,), (2,)], [(2,), (1,)])
    assert not bird_match([(1, "a")], [("a", 1)])  # column order matters for BIRD


# ----------------------------------------------------------------- execution

def test_run_query_read_only_and_row_cap(data_root):
    db = data_root / "toy" / "toy.sqlite"
    rows, err, _ = run_query(db, "SELECT count(*) FROM singer", 5)
    assert rows == [(4,)] and err is None
    _, err, _ = run_query(db, "DELETE FROM singer", 5)
    assert err is not None and "readonly" in err.lower().replace(" ", "")
    _, err, _ = run_query(db, "SELECT * FROM big", 5, max_rows=100)
    assert err == TOO_MANY_ROWS_ERROR


def test_run_query_timeout(data_root):
    db = data_root / "toy" / "toy.sqlite"
    _, err, _ = run_query(db, "SELECT count(*) FROM big a, big b, big c", 0.2)
    assert err == "timeout"


# ----------------------------------------------------------------- evaluate()

def test_evaluate_outcomes(data_root):
    examples = [
        ex(0, "SELECT name, age FROM singer WHERE country = 'USA'"),
        ex(1, "SELECT name FROM singer ORDER BY age DESC"),
        ex(2, "SELECT count(*) FROM singer"),
        ex(3, "SELECT nonsense FROM singer"),  # gold error: excluded
        ex(4, "SELECT avg(age) FROM singer"),
        ex(5, "SELECT max(age) FROM singer"),
    ]
    preds = {p.id: p for p in [
        pred(0, "SELECT age, name FROM singer WHERE country = 'USA'"),  # permuted: correct
        pred(1, "SELECT name FROM singer ORDER BY age ASC"),          # wrong order
        pred(2, "SELECT count(*) FROM singr"),                        # SQL error
        pred(3, "SELECT 1"),
        pred(4, ""),                                                  # empty
        # 5 missing
    ]}
    res = evaluate(examples, {"m": preds}, SERIAL, str(data_root))["m"]
    by_id = {r["id"]: r for r in res.rows}
    assert by_id["t_0000"]["correct"] and by_id["t_0000"]["ex_bird"] is False
    assert not by_id["t_0001"]["correct"] and by_id["t_0001"]["pred_error"] is None
    assert "no such table" in by_id["t_0002"]["pred_error"]
    assert by_id["t_0003"]["gold_error"] is not None
    assert by_id["t_0004"]["pred_error"] == "empty"
    assert by_id["t_0005"]["pred_error"] == "missing"
    assert (res.n, res.n_scored, res.correct) == (6, 5, 1)


def test_evaluate_shares_gold_across_systems_and_parallel(data_root):
    examples = [ex(i, f"SELECT name FROM singer WHERE id = {i % 4 + 1}") for i in range(8)]
    gold = {e.id: PredictionRow(e.id, e.gold_sql, "gold", 0) for e in examples}
    wrong = {e.id: PredictionRow(e.id, "SELECT 'x'", "w", 0) for e in examples}
    res = evaluate(examples, {"gold": gold, "wrong": wrong}, EvalConfig(workers=2), str(data_root))
    assert res["gold"].accuracy == 1.0 and res["wrong"].accuracy == 0.0


def test_missing_database_raises(data_root):
    bad = ExampleRow("t_0000", "x", "nope/nope.sqlite", "q", "s", "SELECT 1", "spider")
    with pytest.raises(MissingDatabaseError):
        evaluate([bad], {"m": {}}, SERIAL, str(data_root))
    res = evaluate([bad], {"m": {}}, SERIAL, str(data_root), allow_missing_db=True)["m"]
    assert res.n_scored == 0 and res.rows[0]["gold_error"].startswith("db_missing")


def test_select_attempt():
    rows = [pred(0, "a"), pred(0, "b", attempt=1), pred(1, "c"), pred(0, "z")]
    assert {k: v.pred_sql for k, v in select_attempt(rows, "first").items()} == {"t_0000": "a", "t_0001": "c"}
    assert {k: v.pred_sql for k, v in select_attempt(rows, "retry").items()} == {"t_0000": "b", "t_0001": "c"}


# ----------------------------------------------------------------- hardness

@pytest.mark.parametrize("sql,level", [
    ("SELECT count(*) FROM singer", "easy"),
    ("SELECT name, country, age FROM singer ORDER BY age DESC", "medium"),
    ("SELECT avg(age), min(age), max(age) FROM singer WHERE country = 'France'", "medium"),
    ("SELECT T2.name, count(*) FROM concert AS T1 JOIN stadium AS T2 ON T1.stadium_id = T2.stadium_id "
     "GROUP BY T1.stadium_id", "medium"),
    ("SELECT name FROM stadium WHERE stadium_id NOT IN (SELECT stadium_id FROM concert)", "hard"),
    ("SELECT name FROM a WHERE x IN (SELECT x FROM b UNION SELECT y FROM c)", "hard"),
    ("SELECT country FROM singer WHERE age > 40 INTERSECT SELECT country FROM singer WHERE age < 30", "hard"),
    ("SELECT T1.name FROM a AS T1 JOIN b AS T2 ON T1.id = T2.id WHERE T2.x = 1 "
     "INTERSECT SELECT name FROM a WHERE y = 2", "extra"),
    ("not sql at all (", "unknown"),
])
def test_hardness_examples(sql, level):
    assert hardness(sql) == level


def test_components_counts():
    # where + group + order + limit + 1 join + 1 OR + 1 LIKE = 7
    sql = ("SELECT a.x FROM a JOIN b ON a.id = b.id WHERE a.y LIKE '%z%' OR a.y = 1 "
           "GROUP BY a.x ORDER BY count(*) DESC LIMIT 1")
    assert components(sql)[0] == 7


# ----------------------------------------------------------------- CLI

def test_cli_end_to_end(data_root, tmp_path):
    examples = [ex(0, "SELECT count(*) FROM singer"), ex(1, "SELECT name FROM singer WHERE age = 25")]
    ex_dir = tmp_path / "examples"
    write_examples(examples, ex_dir / "spider_dev.jsonl")
    write_examples(examples, ex_dir / "spider_dev_sv.jsonl")  # ignored: plain preferred
    pdir = tmp_path / "preds"
    write_predictions([pred(0, "SELECT count(*) FROM singer", model="base"),
                       pred(1, "SELECT name FROM singer", model="base"),
                       pred(1, "SELECT name FROM singer WHERE age = 25", attempt=1, model="base")],
                      pdir / "base_spider_dev.jsonl")
    write_predictions([pred(0, "SELECT 4", model="ft"), pred(1, "SELECT 'Bob'", model="ft")],
                      pdir / "ft_spider_dev_sv.jsonl")
    out = tmp_path / "out"
    rc = evaluate_cli.main(["--preds", str(pdir), "--examples-dir", str(ex_dir), "--data-root",
                            str(data_root), "--out-dir", str(out), "--workers", "1"])
    assert rc == 0
    res = json.loads((out / "results.json").read_text(encoding="utf-8"))
    acc = res["sets"]["spider_dev"]["accuracy"]
    assert acc == {"base": 0.5, "base +retry": 1.0, "ft": 0.5}
    md = (out / "results.md").read_text(encoding="utf-8")
    assert "Execute-and-retry" in md and "| base +retry | 100.0 |" in md
    assert (out / "rows" / "base+retry__spider_dev.rows.jsonl").is_file()


def test_match_pred_file():
    sets = ["spider_dev", "spider_syn_dev", "bird_dev"]
    m = evaluate_cli.match_pred_file
    assert m(Path("spider_1p5b_plain_spider_syn_dev.jsonl"), sets) == ("spider_1p5b_plain", "spider_syn_dev")
    assert m(Path("x_sv_spider_dev_sv.jsonl"), sets) == ("x_sv", "spider_dev")
    assert m(Path("base_fp16_bird_dev.jsonl"), sets) == ("base_fp16", "bird_dev")
    assert m(Path("spider_dev.jsonl"), sets) is None
