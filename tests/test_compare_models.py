import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import compare_models as cm  # noqa: E402


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_mcnemar_known_values():
    assert cm.mcnemar(0, 0) == 1.0
    assert cm.mcnemar(5, 5) == 1.0
    assert abs(cm.mcnemar(10, 0) - 2 / 1024) < 1e-12


def test_find_rows_prefers_evaluate_naming(tmp_path):
    _write(tmp_path / "m__spider_dev.rows.jsonl", [])
    _write(tmp_path / "m_spider_dev.rows.jsonl", [])
    assert cm.find_rows(tmp_path, "m", "spider_dev").name == "m__spider_dev.rows.jsonl"
    (tmp_path / "m__spider_dev.rows.jsonl").unlink()
    assert cm.find_rows(tmp_path, "m", "spider_dev").name == "m_spider_dev.rows.jsonl"
    assert cm.find_rows(tmp_path, "m", "bird_dev") is None


def test_compare_excludes_gold_errors_and_counts_discordant(tmp_path, capsys):
    a = [{"id": "1", "correct": True}, {"id": "2", "correct": False}, {"id": "3", "correct": False},
         {"id": "4", "correct": False, "gold_error": "syntax"}]
    b = [{"id": "1", "correct": True}, {"id": "2", "correct": True}, {"id": "3", "correct": True},
         {"id": "4", "correct": True}]
    _write(tmp_path / "A__spider_dev.rows.jsonl", a)
    _write(tmp_path / "B__spider_dev.rows.jsonl", b)
    r = cm.compare(cm.load(tmp_path / "A__spider_dev.rows.jsonl"), cm.load(tmp_path / "B__spider_dev.rows.jsonl"))
    assert (r["n"], r["only_b"], r["only_a"]) == (3, 2, 0)
    assert cm.main(["A:B", "--rows-dir", str(tmp_path), "--sets", "spider_dev", "bird_dev"]) == 0
    out = capsys.readouterr().out
    assert "B-only right   2" in out and "bird_dev" in out and "(missing)" in out
