"""Tests for t2s.formats and scripts/make_gold_as_pred.py."""

from __future__ import annotations

import json
import sys
from dataclasses import fields
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from t2s.formats import (  # noqa: E402
    EXAMPLE_FIELDS,
    PREDICTION_FIELDS,
    ExampleRow,
    PredictionRow,
    read_examples,
    read_predictions,
    resolve_db_path,
    validate_example,
    validate_prediction,
    write_examples,
    write_predictions,
)


def _example(**overrides: object) -> dict:
    d = {
        "id": "spider_dev_0000",
        "db_id": "concert_singer",
        "db_path": "spider/database/concert_singer/concert_singer.sqlite",
        "question": "How many singers do we have?",
        "schema_text": "table singer: singer_id (INTEGER, primary key), name (TEXT)",
        "gold_sql": "SELECT count(*) FROM singer",
        "source": "spider",
    }
    d.update(overrides)
    return d


def _pred(**overrides: object) -> dict:
    d = {"id": "spider_dev_0000", "pred_sql": "SELECT 1", "model_name": "gold", "attempt": 0}
    d.update(overrides)
    return d


def test_field_tuples_match_dataclasses() -> None:
    assert EXAMPLE_FIELDS == tuple(f.name for f in fields(ExampleRow))
    assert PREDICTION_FIELDS == tuple(f.name for f in fields(PredictionRow))
    assert EXAMPLE_FIELDS == ("id", "db_id", "db_path", "question", "schema_text", "gold_sql", "source")
    assert PREDICTION_FIELDS == ("id", "pred_sql", "model_name", "attempt")


def test_validate_example_ok() -> None:
    row = validate_example(_example())
    assert isinstance(row, ExampleRow)
    assert row.db_id == "concert_singer"


@pytest.mark.parametrize("field", EXAMPLE_FIELDS)
def test_validate_example_missing_field(field: str) -> None:
    d = _example()
    del d[field]
    with pytest.raises(ValueError, match=field):
        validate_example(d)


@pytest.mark.parametrize("field", EXAMPLE_FIELDS)
def test_validate_example_empty_field(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        validate_example(_example(**{field: "  "}))


def test_validate_example_extra_and_wrong_type() -> None:
    with pytest.raises(ValueError, match="bogus"):
        validate_example(_example(bogus=1))
    with pytest.raises(ValueError, match="question"):
        validate_example(_example(question=5))


def test_validate_prediction_rules() -> None:
    assert validate_prediction(_pred(pred_sql="")).pred_sql == ""
    assert validate_prediction(_pred(attempt=1)).attempt == 1
    for bad in (-1, "0", 1.0, True, None):
        with pytest.raises(ValueError, match="attempt"):
            validate_prediction(_pred(attempt=bad))
    with pytest.raises(ValueError, match="model_name"):
        validate_prediction(_pred(model_name=""))
    with pytest.raises(ValueError, match="pred_sql"):
        validate_prediction(_pred(pred_sql=None))
    with pytest.raises(ValueError, match="extra"):
        validate_prediction(_pred(extra="x"))


def test_examples_roundtrip_and_key_order(tmp_path: Path) -> None:
    rows = [
        validate_example(_example()),
        validate_example(_example(id="spider_dev_0001", question="Wie viele Sänger gibt es? 歌手")),
    ]
    out = tmp_path / "sub" / "ex.jsonl"
    write_examples(rows, out)
    text = out.read_text(encoding="utf-8")
    assert "Sänger" in text and "歌手" in text  # ensure_ascii=False
    lines = text.splitlines()
    assert len(lines) == 2
    assert tuple(json.loads(lines[0]).keys()) == EXAMPLE_FIELDS
    assert read_examples(out) == rows


def test_predictions_roundtrip_and_key_order(tmp_path: Path) -> None:
    rows = [PredictionRow("a", "SELECT 1", "m", 0), PredictionRow("a", "", "m", 1)]
    out = tmp_path / "p.jsonl"
    write_predictions(rows, out)
    first = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert tuple(first.keys()) == PREDICTION_FIELDS
    assert read_predictions(out) == rows


def test_write_rejects_invalid_row(tmp_path: Path) -> None:
    bad = ExampleRow(**_example(gold_sql=""))
    with pytest.raises(ValueError, match="gold_sql"):
        write_examples([bad], tmp_path / "x.jsonl")


def test_read_reports_line_number(tmp_path: Path) -> None:
    p = tmp_path / "ex.jsonl"
    good = json.dumps(_example())
    bad = json.dumps(_example(source=""))
    p.write_text(good + "\n\n" + bad + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r":3: .*source"):
        read_examples(p)
    p.write_text("{not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match=":1: invalid JSON"):
        read_examples(p)


def test_resolve_db_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rel = "spider/database/x/x.sqlite"
    monkeypatch.delenv("T2S_DATA_ROOT", raising=False)
    assert resolve_db_path(rel) == Path("./data") / rel
    monkeypatch.setenv("T2S_DATA_ROOT", str(tmp_path))
    assert resolve_db_path(rel) == tmp_path / rel
    assert resolve_db_path(rel, data_root="/other") == Path("/other") / rel
    absolute = str(tmp_path / "abs.sqlite")
    assert resolve_db_path(absolute, data_root="/other") == Path(absolute)


def test_make_gold_as_pred(tmp_path: Path) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_gold_as_pred

    ex_path = tmp_path / "ex.jsonl"
    rows = [
        validate_example(_example()),
        validate_example(_example(id="spider_dev_0001", gold_sql="SELECT name FROM singer")),
    ]
    write_examples(rows, ex_path)
    out = tmp_path / "preds" / "gold_as_pred.jsonl"
    assert make_gold_as_pred.main(["--examples", str(ex_path), "--out", str(out)]) == 0
    preds = read_predictions(out)
    assert [p.id for p in preds] == [r.id for r in rows]
    assert [p.pred_sql for p in preds] == [r.gold_sql for r in rows]
    assert all(p.model_name == "gold" and p.attempt == 0 for p in preds)
