"""Tests for t2s.generation and the torch-free parts of scripts/train_qlora.py and scripts/predict.py."""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Dict, List

import pytest

from t2s.formats import ExampleRow, read_predictions
from t2s.generation import (
    PLAN_FORMAT_VERSION,
    TARGET_FORMATS,
    build_input,
    build_target,
    extract_sql,
    filter_planned,
    length_sorted_batches,
    read_plans,
)
from t2s.schema import build_prompt

REPO = Path(__file__).resolve().parent.parent
SCHEMA = "table singer: singer_id (INTEGER, primary key), name (TEXT), country (TEXT), age (INTEGER)"
QUESTION = "What is the average age of singers from France?"
GOLD = "SELECT avg(age) FROM singer WHERE country = 'France'"
PLAN = "#1 SCAN singer WHERE singer.country = 'France'\n#2 AGGREGATE #1 -> AVG(singer.age)"


def _row(i: int, gold: str = GOLD) -> ExampleRow:
    return ExampleRow(id=f"spider_train_{i:04d}", db_id="concert_singer",
                      db_path="spider/database/concert_singer/concert_singer.sqlite",
                      question=QUESTION, schema_text=SCHEMA, gold_sql=gold, source="spider")


def _load_script(name: str, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Import scripts/<name>.py with torch/transformers/peft blocked, proving the module needs none."""
    for mod in ("torch", "transformers", "peft"):
        monkeypatch.setitem(sys.modules, mod, None)
    spec = importlib.util.spec_from_file_location(f"_test_{name}", REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeTokenizer:
    """Character-level stand-in for a HF tokenizer (eos id 0)."""

    eos_token_id = 0

    def __call__(self, texts: List[str], add_special_tokens: bool = False) -> Dict[str, List[List[int]]]:
        assert add_special_tokens is False
        return {"input_ids": [[ord(c) for c in t] for t in texts]}

    @staticmethod
    def decode(ids: List[int]) -> str:
        return "".join("<eos>" if i == 0 else chr(i) for i in ids)


# ---- build_input / build_target -------------------------------------------------------------


def test_constants() -> None:
    assert TARGET_FORMATS == ("sql", "plan_sql")
    assert PLAN_FORMAT_VERSION == "plan-v1"


def test_build_input_sql_is_shared_prompt() -> None:
    assert build_input(SCHEMA, QUESTION, "sql") == build_prompt(SCHEMA, QUESTION)


def test_build_input_plan_sql_swaps_last_header() -> None:
    prompt = build_prompt(SCHEMA, QUESTION)
    text = build_input(SCHEMA, QUESTION, "plan_sql")
    assert text.endswith("\n### Plan\n")
    assert text == prompt[: -len("### SQL\n")] + "### Plan\n"
    assert "### SQLite database schema" in text  # only the final header changes


def test_build_target() -> None:
    assert build_target(GOLD, "sql") == GOLD
    assert build_target(GOLD, "plan_sql", PLAN) == PLAN + "\n\n### SQL\n" + GOLD
    with pytest.raises(ValueError):
        build_target(GOLD, "plan_sql")
    with pytest.raises(ValueError):
        build_target(GOLD, "plan_sql", "  ")
    with pytest.raises(ValueError):
        build_input(SCHEMA, QUESTION, "dag")


# ---- extract_sql -----------------------------------------------------------------------------


@pytest.mark.parametrize("raw, expected", [
    (GOLD, GOLD),
    ("  SELECT 1  \n", "SELECT 1"),
    ("SELECT name FROM singer;\nSELECT 2;", "SELECT name FROM singer"),
    ("SELECT name FROM singer WHERE name = 'a;b'; junk", "SELECT name FROM singer WHERE name = 'a;b'"),
    ('SELECT "x;y" FROM t; junk', 'SELECT "x;y" FROM t'),
    ("SELECT name FROM singer\n\n### Question\nHow many?\n### SQL\nSELECT 2", "SELECT name FROM singer"),
    ("```sql\nSELECT name\nFROM singer;\n```\nExplanation", "SELECT name\nFROM singer"),
    ("```\nSELECT 1\n```", "SELECT 1"),
    ("`SELECT 1`", "SELECT 1"),
    ("SELECT `name` FROM `singer`", "SELECT `name` FROM `singer`"),
    ("SELECT 1 -- note; x\nFROM t; junk", "SELECT 1 -- note; x\nFROM t"),
    ("", ""),
    ("### SQL\nSELECT 1", ""),  # an immediate new section means nothing usable
    (";", ""),
])
def test_extract_sql_sql_format(raw: str, expected: str) -> None:
    assert extract_sql(raw, "sql") == expected


def test_extract_sql_plan_format() -> None:
    target = build_target(GOLD, "plan_sql", PLAN)
    assert extract_sql(target, "plan_sql") == GOLD
    # the last "### SQL" line wins; text after the SQL is cut
    raw = "#1 SCAN t\n### SQL\nSELECT 0\n### SQL\nSELECT 1;\n### Question\nmore"
    assert extract_sql(raw, "plan_sql") == "SELECT 1"
    assert extract_sql(PLAN, "plan_sql") == ""  # truncated before the SQL
    assert extract_sql("#1 SCAN t\n### SQL:\n```sql\nSELECT 2\n```", "plan_sql") == "SELECT 2"
    # "### SQLite ..." is not the SQL marker
    assert extract_sql("### SQLite database schema\nSELECT 3", "plan_sql") == ""


@pytest.mark.parametrize("bad", [None, 123, "'unterminated; SELECT", "/* open comment ;"])
def test_extract_sql_never_raises(bad) -> None:
    assert isinstance(extract_sql(bad, "sql"), str)
    assert extract_sql("SELECT 1", "nope") == ""


# ---- plans and batching ----------------------------------------------------------------------


def test_read_plans_and_filter(tmp_path: Path) -> None:
    a, b = tmp_path / "a.plan.jsonl", tmp_path / "b.plan.jsonl"
    a.write_text(json.dumps({"id": "spider_train_0000", "plan": PLAN}) + "\n\n", encoding="utf-8")
    b.write_text(json.dumps({"id": "spider_train_0002", "plan": "#1 SCAN t"}) + "\n"
                 + json.dumps({"id": "spider_train_0000", "plan": PLAN}) + "\n", encoding="utf-8")
    plans = read_plans([a, b])
    assert plans == {"spider_train_0000": PLAN, "spider_train_0002": "#1 SCAN t"}
    kept, no_plan = filter_planned([_row(0), _row(1), _row(2)], plans)
    assert [r.id for r in kept] == ["spider_train_0000", "spider_train_0002"] and no_plan == 1

    b.write_text(json.dumps({"id": "spider_train_0000", "plan": "other"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="two different plans"):
        read_plans([a, b])
    b.write_text(json.dumps({"id": "x", "plan": ""}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_plans([b])


def test_length_sorted_batches() -> None:
    lengths = [5, 50, 10, 50, 1, 30, 20]
    batches = length_sorted_batches(lengths, batch_size=3)
    assert batches == [[1, 3, 5], [6, 2, 0], [4]]
    assert sorted(i for b in batches for i in b) == list(range(len(lengths)))
    # token cap: 2 x 50 > 90, so the long rows go alone; a single over-cap row still gets a batch
    capped = length_sorted_batches(lengths, batch_size=8, max_tokens=90)
    assert capped[:2] == [[1], [3]]
    assert all(len(b) * lengths[b[0]] <= 90 for b in capped[2:])
    assert sorted(i for b in capped for i in b) == list(range(len(lengths)))
    assert length_sorted_batches([], 4) == []
    with pytest.raises(ValueError):
        length_sorted_batches([1], 0)


# ---- train_qlora.encode with a fake tokenizer ------------------------------------------------


def test_encode_sql_matches_previous_behaviour(monkeypatch: pytest.MonkeyPatch) -> None:
    tq = _load_script("train_qlora", monkeypatch)
    tok = FakeTokenizer()
    rows = [_row(0), _row(1, "SELECT count(*) FROM singer")]
    out, dropped = tq.encode(rows, tok, max_len=10_000)
    assert dropped == 0
    for r, ex in zip(rows, out):  # the pre-change formula, inlined
        p = [ord(c) for c in build_prompt(r.schema_text, r.question)]
        t = [ord(c) for c in r.gold_sql] + [0]
        assert ex == {"input_ids": p + t, "labels": [tq.IGNORE] * len(p) + t}
    assert tq.encode(rows, tok, max_len=10_000, target_format="sql") == (out, 0)


def test_encode_plan_sql_masks_prompt_only(monkeypatch: pytest.MonkeyPatch) -> None:
    tq = _load_script("train_qlora", monkeypatch)
    tok = FakeTokenizer()
    out, dropped = tq.encode([_row(0)], tok, max_len=10_000, target_format="plan_sql",
                             plans={"spider_train_0000": PLAN})
    assert dropped == 0
    ids, labels = out[0]["input_ids"], out[0]["labels"]
    n_prompt = len(build_input(SCHEMA, QUESTION, "plan_sql"))
    assert labels[:n_prompt] == [tq.IGNORE] * n_prompt
    assert tok.decode(ids[:n_prompt]).endswith("### Plan\n")
    assert tok.decode(labels[n_prompt:]) == PLAN + "\n\n### SQL\n" + GOLD + "<eos>"
    assert labels[n_prompt:] == ids[n_prompt:]


def test_encode_drops_long_rows_and_needs_plans(monkeypatch: pytest.MonkeyPatch) -> None:
    tq = _load_script("train_qlora", monkeypatch)
    tok = FakeTokenizer()
    n_sql = len(build_prompt(SCHEMA, QUESTION)) + len(GOLD) + 1
    assert tq.encode([_row(0)], tok, max_len=n_sql)[1] == 0
    assert tq.encode([_row(0)], tok, max_len=n_sql - 1) == ([], 1)
    with pytest.raises(ValueError):  # a plan_sql row without a plan is a caller bug
        tq.encode([_row(0)], tok, max_len=10_000, target_format="plan_sql", plans={})


def test_train_cli_plan_sql_requires_plans() -> None:
    res = subprocess.run([sys.executable, str(REPO / "scripts" / "train_qlora.py"), "--train", "x.jsonl",
                          "--out", "runs/x", "--target-format", "plan_sql"], capture_output=True, text=True)
    assert res.returncode == 2 and "--plans" in res.stderr


# ---- predict.py pure helpers -----------------------------------------------------------------


def _ns(**kw) -> argparse.Namespace:
    base = dict(model=None, adapter=None, target_format=None, max_new_tokens=None)
    base.update(kw)
    return argparse.Namespace(**base)


def test_predict_raw_path(monkeypatch: pytest.MonkeyPatch) -> None:
    pr = _load_script("predict", monkeypatch)
    assert pr.raw_path("data/preds/m_spider_dev.jsonl") == Path("data/preds/m_spider_dev.raw.jsonl")
    assert pr.raw_path("out/preds.txt") == Path("out/preds.txt.raw.jsonl")


def test_predict_settings_from_run_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pr = _load_script("predict", monkeypatch)
    adapter = tmp_path / "run" / "adapter"
    adapter.mkdir(parents=True)
    (tmp_path / "run" / "run_config.json").write_text(json.dumps(
        {"args": {"model": "Qwen/Qwen2.5-Coder-1.5B", "target_format": "plan_sql"}}), encoding="utf-8")
    args = pr.resolve_settings(_ns(adapter=str(adapter)))
    assert (args.model, args.target_format, args.max_new_tokens) == ("Qwen/Qwen2.5-Coder-1.5B", "plan_sql", 512)
    # explicit flags win
    args = pr.resolve_settings(_ns(adapter=str(adapter), model="m", target_format="sql", max_new_tokens=99))
    assert (args.model, args.target_format, args.max_new_tokens) == ("m", "sql", 99)


def test_predict_settings_without_run_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pr = _load_script("predict", monkeypatch)
    assert pr.resolve_settings(_ns(model="base")).target_format == "sql"
    assert pr.resolve_settings(_ns(model="base")).max_new_tokens == 256
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "Qwen/x"}),
                                                 encoding="utf-8")
    assert pr.resolve_settings(_ns(adapter=str(adapter))).model == "Qwen/x"
    with pytest.raises(ValueError):
        pr.resolve_settings(_ns())


def test_predict_build_predictions_and_resume_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pr = _load_script("predict", monkeypatch)
    from t2s.formats import write_predictions

    raw_file = tmp_path / "p.raw.jsonl"
    raw_file.write_text(json.dumps({"id": "spider_train_0001", "raw_generation": "SELECT 1;\n### x"}) + "\n",
                        encoding="utf-8")
    raw = pr.read_raw(raw_file)
    assert pr.read_raw(tmp_path / "missing.raw.jsonl") == {}
    preds = pr.build_predictions([_row(0), _row(1)], raw, "sql", "m", 0)
    assert [(r.id, r.pred_sql) for r in preds] == [("spider_train_0000", ""), ("spider_train_0001", "SELECT 1")]
    write_predictions(preds, tmp_path / "p.jsonl")
    assert read_predictions(tmp_path / "p.jsonl") == preds


def test_predict_help_runs_without_gpu() -> None:
    res = subprocess.run([sys.executable, str(REPO / "scripts" / "predict.py"), "--help"],
                         capture_output=True, text=True)
    assert res.returncode == 0 and "--target-format" in res.stdout
