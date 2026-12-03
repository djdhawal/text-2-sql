"""Tests for t2s.retry and scripts/retry.py (a fake generator stands in for the model)."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from typing import List

import pytest

from t2s.evaluation import select_attempt
from t2s.formats import ExampleRow, PredictionRow, read_predictions, write_examples, write_predictions
from t2s.retry import (
    RETRY_PROMPT_VERSION, build_retry_input, check_prediction, describe_error, find_failures,
    first_attempts, merge_attempts,
)
from t2s.schema import build_prompt

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

import retry as retry_cli  # noqa: E402
import evaluate as evaluate_cli  # noqa: E402

SCHEMA = "table singer: singer_id (INTEGER, primary key), name (TEXT), country (TEXT), age (INTEGER)"
DB_PATH = "spider/database/concert_singer/concert_singer.sqlite"
INFINITE = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT count(*) FROM c"


@pytest.fixture
def data_root(tmp_path: Path) -> Path:
    db = tmp_path / DB_PATH
    db.parent.mkdir(parents=True)
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE singer (singer_id INTEGER PRIMARY KEY, name TEXT, country TEXT, age INTEGER)")
    conn.executemany("INSERT INTO singer VALUES (?, ?, ?, ?)",
                     [(1, "Ana", "France", 30), (2, "Bo", "USA", 40), (3, "Cy", "France", 50)])
    conn.commit()
    conn.close()
    return tmp_path


def _ex(i: int, question: str, gold: str) -> ExampleRow:
    return ExampleRow(id=f"spider_dev_{i:04d}", db_id="concert_singer", db_path=DB_PATH, question=question,
                      schema_text=SCHEMA, gold_sql=gold, source="spider")


EXAMPLES = [
    _ex(0, "How many singers are there?", "SELECT count(*) FROM singer"),
    _ex(1, "What is the average age of singers from France?", "SELECT avg(age) FROM singer WHERE country = 'France'"),
    _ex(2, "List the names of all singers.", "SELECT name FROM singer"),
    _ex(3, "What is the oldest age?", "SELECT max(age) FROM singer"),
]
FIRST = {
    "spider_dev_0000": "SELECT count(*) FROM singer",                        # runs, right
    "spider_dev_0001": "SELECT avg(singer_age) FROM singer WHERE country = 'France'",  # no such column
    "spider_dev_0002": "SELECT name FROM singer WHERE age > 100",             # runs, wrong: never retried
    "spider_dev_0003": "",                                                    # empty
}
FIXED = {
    "spider_dev_0001": "SELECT avg(age) FROM singer WHERE country = 'France'",
    "spider_dev_0003": "SELECT max(age) FROM singer",
}


def _preds(model: str = "m") -> List[PredictionRow]:
    return [PredictionRow(id=i, pred_sql=s, model_name=model, attempt=0) for i, s in FIRST.items()]


def _write_inputs(tmp_path: Path):
    ex_file, pred_file = tmp_path / "spider_dev.jsonl", tmp_path / "in" / "m_spider_dev.jsonl"
    write_examples(EXAMPLES, ex_file)
    pred_file.parent.mkdir()
    write_predictions(_preds(), pred_file)
    return ex_file, pred_file


class FakeModel:
    """Answers each retry prompt with the fixed SQL for its question, and records the prompts."""

    def __init__(self, fail: bool = False):
        self.prompts: List[str] = []
        self.fail = fail

    def generate(self, prompts: List[str]) -> List[str]:
        if self.fail:
            raise AssertionError("generation should not run")
        self.prompts += prompts
        out = []
        for p in prompts:
            ex = next(e for e in EXAMPLES if f"### Question\n{e.question}\n" in p)
            out.append(" " + FIXED.get(ex.id, "SELECT 1") + ";\n### extra")
        return out

    def gen(self):
        return self.generate, lambda prompts: [len(p) for p in prompts]


# --------------------------------------------------------------------------- helpers

def test_describe_error_drops_class_and_truncates():
    assert describe_error("OperationalError: no such column: singer_age", 30) == "no such column: singer_age"
    assert describe_error("timeout", 30) == "the query did not finish within 30 seconds"
    long = describe_error("OperationalError: " + "x " * 400, 30)
    assert len(long) == 300 and long.endswith("...")
    assert describe_error("weird", 30) == "weird"


def test_check_prediction_kinds(data_root: Path):
    db = data_root / DB_PATH
    assert check_prediction("SELECT count(*) FROM singer", db) is None
    f = check_prediction("SELECT nope FROM singer", db)
    assert f.kind == "error" and f.message == "no such column: nope" and f.raw.startswith("OperationalError")
    assert check_prediction("   ", db).kind == "empty"
    assert check_prediction("SELCT 1", db).kind == "error"
    assert check_prediction(INFINITE, db, timeout_s=0.2).kind == "timeout"
    assert check_prediction("SELECT * FROM singer", db, max_rows=1) is None  # too many rows: not retried
    with pytest.raises(FileNotFoundError):
        check_prediction("SELECT 1", data_root / "missing.sqlite")


def test_check_prediction_is_read_only(data_root: Path):
    db = data_root / DB_PATH
    assert check_prediction("DELETE FROM singer", db).kind == "error"
    assert check_prediction("SELECT count(*) FROM singer", db) is None
    assert sqlite3.connect(db).execute("SELECT count(*) FROM singer").fetchone() == (3,)


def test_build_retry_input_layout():
    q = "How many singers?"
    prompt = build_retry_input(SCHEMA, q, "SELECT nope FROM singer;", "no such column: nope")
    base = build_prompt(SCHEMA, q)
    assert prompt.startswith(base[: -len("### SQL\n")])
    assert prompt.endswith("### Previous SQL\nSELECT nope FROM singer;\n\n### Error\nno such column: nope\n\n### SQL\n")
    assert "(none)" in build_retry_input(SCHEMA, q, "  ", "no SQL query was produced")
    assert RETRY_PROMPT_VERSION == "retry-v1"


def test_first_attempts_rejects_retries():
    rows = _preds() + [PredictionRow(id="spider_dev_0000", pred_sql="x", model_name="m", attempt=0)]
    assert first_attempts(rows)["spider_dev_0000"].pred_sql == FIRST["spider_dev_0000"]
    with pytest.raises(ValueError, match="already has retries"):
        first_attempts(_preds() + [PredictionRow(id="spider_dev_0001", pred_sql="x", model_name="m", attempt=1)])


@pytest.mark.parametrize("workers", [1, 4])
def test_find_failures_uses_prediction_only(data_root: Path, workers: int):
    first = first_attempts(_preds())
    del first["spider_dev_0000"]  # no prediction: skipped, not retried
    fails = find_failures(EXAMPLES, first, str(data_root), workers=workers)
    assert sorted(fails) == ["spider_dev_0001", "spider_dev_0003"]  # 0002 runs (wrong), not retried
    assert fails["spider_dev_0003"].kind == "empty"


def test_merge_attempts_order():
    first = first_attempts(_preds())
    rows = merge_attempts(EXAMPLES, first, {"spider_dev_0003": "B", "spider_dev_0001": "A"}, "m2")
    assert [(r.id, r.attempt) for r in rows] == [
        ("spider_dev_0000", 0), ("spider_dev_0001", 0), ("spider_dev_0002", 0), ("spider_dev_0003", 0),
        ("spider_dev_0001", 1), ("spider_dev_0003", 1)]
    assert {r.model_name for r in rows} == {"m2"}


# --------------------------------------------------------------------------- CLI

def test_cli_end_to_end_and_harness(tmp_path: Path, data_root: Path, capsys):
    ex_file, pred_file = _write_inputs(tmp_path)
    out = tmp_path / "out" / "m_spider_dev.jsonl"
    fake = FakeModel()
    assert retry_cli.main(["--examples", str(ex_file), "--preds", str(pred_file), "--out", str(out),
                           "--data-root", str(data_root), "--exec-workers", "1"], generator=fake.gen()) == 0

    assert len(fake.prompts) == 2
    assert all(p.endswith("### SQL\n") and "### Error\n" in p for p in fake.prompts)
    rows = read_predictions(out)
    assert [(r.id, r.attempt) for r in rows][-2:] == [("spider_dev_0001", 1), ("spider_dev_0003", 1)]
    retry = select_attempt(rows, "retry")
    assert retry["spider_dev_0001"].pred_sql == FIXED["spider_dev_0001"]  # extract_sql cut at ';'
    assert retry["spider_dev_0002"].attempt == 0

    summary = json.loads((tmp_path / "out" / "m_spider_dev.retry.json").read_text())
    assert summary["retried"] == 2 and summary["retry_runs"] == 2
    assert summary["retried_by_kind"] == {"error": 1, "empty": 1}
    assert summary["retried_by_error"] == {"no such column": 1, "empty": 1}
    raw = [json.loads(l) for l in (tmp_path / "out" / "m_spider_dev.raw.jsonl").read_text().splitlines()]
    assert {r["id"] for r in raw} == {"spider_dev_0001", "spider_dev_0003"}

    # the harness reads the output folder: m (attempt 0) = 1/4, m +retry = 3/4
    capsys.readouterr()
    res = tmp_path / "results"
    assert evaluate_cli.main(["--preds", str(out.parent), "--examples", str(ex_file),
                              "--data-root", str(data_root), "--out-dir", str(res), "--workers", "1"]) == 0
    md = (res / "results.md").read_text()
    assert "| m | 25.0 | 25.0 |" in md
    assert "| m +retry | 75.0 | 75.0 |" in md


def test_cli_dry_run_needs_no_model(tmp_path: Path, data_root: Path, capsys):
    ex_file, pred_file = _write_inputs(tmp_path)
    out = tmp_path / "out" / "m_spider_dev.jsonl"
    assert retry_cli.main(["--examples", str(ex_file), "--preds", str(pred_file), "--out", str(out),
                           "--data-root", str(data_root), "--dry-run"], generator=FakeModel(fail=True).gen()) == 0
    prompts = [json.loads(l) for l in (tmp_path / "out" / "m_spider_dev.prompts.jsonl").read_text().splitlines()]
    assert [p["id"] for p in prompts] == ["spider_dev_0001", "spider_dev_0003"]
    assert "no such column: singer_age" in prompts[0]["prompt"]
    assert not out.exists()


def test_cli_resume_skips_generated(tmp_path: Path, data_root: Path, capsys):
    ex_file, pred_file = _write_inputs(tmp_path)
    out = tmp_path / "out" / "m_spider_dev.jsonl"
    argv = ["--examples", str(ex_file), "--preds", str(pred_file), "--out", str(out), "--data-root", str(data_root)]
    assert retry_cli.main(argv, generator=FakeModel().gen()) == 0
    first_run = out.read_text()
    out.unlink()
    assert retry_cli.main(argv + ["--resume"], generator=FakeModel(fail=True).gen()) == 0
    assert out.read_text() == first_run


def test_model_settings_from_run_config(tmp_path: Path):
    import argparse

    adapter = tmp_path / "run" / "adapter"
    adapter.mkdir(parents=True)
    cfg = tmp_path / "run" / "run_config.json"
    cfg.write_text(json.dumps({"args": {"model": "Qwen/Qwen2.5-Coder-1.5B", "target_format": "sql"}}))
    args = argparse.Namespace(adapter=str(adapter), model=None, max_new_tokens=None)
    retry_cli.resolve_model_settings(args)
    assert (args.model, args.target_format, args.max_new_tokens) == ("Qwen/Qwen2.5-Coder-1.5B", "sql", 256)
    cfg.write_text(json.dumps({"args": {"model": "Qwen/Qwen2.5-Coder-1.5B", "target_format": "plan_sql"}}))
    with pytest.raises(ValueError, match="'sql' target format only"):
        retry_cli.resolve_model_settings(argparse.Namespace(adapter=str(adapter), model=None, max_new_tokens=None))


def test_cli_refuses_bad_inputs(tmp_path: Path, data_root: Path, capsys):
    ex_file, pred_file = _write_inputs(tmp_path)
    with pytest.raises(SystemExit):
        retry_cli.main(["--examples", str(ex_file), "--preds", str(pred_file), "--out", str(pred_file)])
    retried = tmp_path / "in" / "r_spider_dev.jsonl"
    write_predictions(_preds() + [PredictionRow(id="spider_dev_0001", pred_sql="x", model_name="m", attempt=1)], retried)
    with pytest.raises(SystemExit):
        retry_cli.main(["--examples", str(ex_file), "--preds", str(retried), "--out", str(tmp_path / "o.jsonl")])
