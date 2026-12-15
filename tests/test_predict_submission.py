"""Test-day submission format (competition notes: id/franco in, id/arabic out, same lines)."""
import importlib.util
from pathlib import Path

from src.preprocessing.reader import detect_layout

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("predict_script", ROOT / "scripts" / "predict.py")
predict = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(predict)


def test_lowercase_competition_header_is_a_test_file():
    assert detect_layout(["id", "franco"]) is False
    assert detect_layout(["ID", "Franco"]) is False


def test_submission_columns_and_line_structure(tmp_path):
    out = tmp_path / "solution.csv"
    ids, franco = ["7", "8"], ["ana\n\nenta", "7elw"]
    predict.write_submission(out, ids, ["أنا\n\nانت", "حلو"], ("id", "arabic"))
    assert out.read_text(encoding="utf-8").splitlines()[0] == "id,arabic"
    assert predict.check_submission(out, ids, franco, ("id", "arabic"))
    predict.write_submission(out, ids, ["أنا انت", "حلو"], ("id", "arabic"))   # lost the line breaks
    assert not predict.check_submission(out, ids, franco, ("id", "arabic"))
