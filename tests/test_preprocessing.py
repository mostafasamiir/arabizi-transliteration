"""
Tests for the data pipeline (Member 1).

Each test builds a tiny fake CSV containing one of the traps found in the real
dataset.csv, so the reader and the conversion can be checked in seconds
instead of running on 3.25 GB.

Run from the project root:
    .venv\\Scripts\\python.exe -m pytest tests\\test_preprocessing.py -v
"""

import sys
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from src.preprocessing.reader import BadRow, detect_layout, parse_row, read_batches

# scripts/ is not a package, so we add it to the import path to test it.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import preprocess  # noqa: E402


# A miniature dataset.csv with every trap:
#   - a BOM at the start                 (﻿)
#   - Windows line endings between rows  (\r\n)
#   - line breaks INSIDE quoted text     (row 1)
#   - the text "NA", which pandas would turn into a missing value (row 2)
#   - a quote and a comma inside the text (row 3)
#   - a broken row with only 2 fields    (row 4)
#   - an ID that is not a number         (row "x5")
#   - an empty Franco field, which must be KEPT (row 6)
FAKE_TRAIN_CSV = (
    "﻿ID,Franco,Egyptian\r\n"
    '1,"ana 3ayza\naroo7 el gam3a","أنا عايزة\nأروح الجامعة"\r\n'
    "2,NA,نا\r\n"
    '3,"he said ""ezayak"", ya 3am","قال ""إزيك""، يا عم"\r\n'
    "4,only two fields\r\n"
    "x5,bad id,رقم غلط\r\n"
    '6,"",فاضي\r\n'
)


@pytest.fixture
def train_csv(tmp_path):
    """Write FAKE_TRAIN_CSV to a temporary file and return its path."""
    path = tmp_path / "dataset.csv"
    path.write_bytes(FAKE_TRAIN_CSV.encode("utf-8"))
    return path


def test_detect_layout():
    assert detect_layout(["ID", "Franco", "Egyptian"]) is True
    assert detect_layout(["ID", "Franco"]) is False
    with pytest.raises(ValueError):
        detect_layout(["id", "text"])


def test_parse_row_good_and_bad():
    values, problem = parse_row(["7", "ana", "أنا"], 3, 10)
    assert values == [7, "ana", "أنا"] and problem is None

    values, problem = parse_row(["8", "ana"], 3, 11)
    assert values is None and problem.reason == "expected 3 fields, found 2"


def test_reader_handles_every_trap(train_csv):
    bad = []
    batches = list(read_batches(train_csv, batch_size=100, bad_rows=bad))
    batch = batches[0]

    # Rows 1, 2, 3 and 6 are valid; 4 and x5 are broken.
    assert batch.ids == [1, 2, 3, 6]
    # The BOM did not end up in the data, and line breaks inside text survived.
    assert batch.franco[0] == "ana 3ayza\naroo7 el gam3a"
    assert batch.egyptian[0] == "أنا عايزة\nأروح الجامعة"
    # "NA" stayed text (pandas would have turned it into a missing value).
    assert batch.franco[1] == "NA"
    # Doubled quotes became one quote; the comma stayed inside the text.
    assert batch.franco[2] == 'he said "ezayak", ya 3am'
    # Empty text is kept (the cleaning step decides what to drop).
    assert batch.franco[3] == ""

    assert [b.reason for b in bad] == [
        "expected 3 fields, found 2",
        "ID is not an integer: 'x5'",
    ]
    # Row 1 has TWO line breaks inside it (one in Franco, one in Egyptian), so
    # it spans lines 2-4. Rows 2 and 3 are on lines 5 and 6, so the broken
    # rows start on lines 7 and 8.
    assert [b.line for b in bad] == [7, 8]


def test_reader_batches_split_correctly(train_csv):
    sizes = [len(b) for b in read_batches(train_csv, batch_size=3)]
    assert sizes == [3, 1]  # 4 valid rows → one full batch of 3, then 1


def test_reader_test_layout(tmp_path):
    path = tmp_path / "test.csv"
    path.write_bytes("﻿ID,Franco\r\n1,ana\r\n2,enta\r\n".encode("utf-8"))
    batch = next(read_batches(path))
    assert batch.ids == [1, 2] and batch.egyptian is None


def test_convert_round_trip(train_csv, tmp_path):
    out = tmp_path / "raw.parquet"
    stats = preprocess.convert_csv_to_parquet(train_csv, out, batch_size=2)

    assert stats.rows_written == 4
    assert len(stats.bad_rows) == 2
    assert stats.ids_increasing

    table = pq.read_table(out)
    assert table.column_names == ["ID", "Franco", "Egyptian"]
    assert table["ID"].to_pylist() == [1, 2, 3, 6]
    # Text is byte-for-byte the same as what the reader produced.
    assert table["Egyptian"].to_pylist()[0] == "أنا عايزة\nأروح الجامعة"

    totals = preprocess.read_back_totals(out)
    # No scan numbers passed: only written-vs-read-back checks run.
    assert preprocess.verify(stats, totals) == []
    # With the full dataset's scan numbers, the tiny file must FAIL the check.
    assert preprocess.verify(stats, totals, preprocess.DATASET_SCAN) != []
