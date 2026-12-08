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


# ---------------------------------------------------------------------------
# Cleaning (INTERFACES.md §4)
# ---------------------------------------------------------------------------

from src.preprocessing.cleaner import RowFilter, clean_egyptian, clean_franco  # noqa: E402
from src.preprocessing.normalizer import lowercase, normalize_spaces  # noqa: E402


def test_clean_franco_keeps_case_digits_punctuation_and_repeats():
    # P4: nothing but invisible characters, tabs, apostrophes and spaces change.
    text = "ENTA 3amel eh?? Gedaaan 7elw!! 2/3 https://x.com/A?b=1 😂😂 ههههه"
    assert clean_franco(text) == text


def test_clean_franco_rules_p1_p2_p3():
    raw = "\ufeff  Ana  3ayza\taroo7 \u200fel gam3a\u00a0’ "
    assert clean_franco(raw) == "Ana 3ayza aroo7 el gam3a '"
    # Every apostrophe variant becomes a straight one (3' = غ in Arabizi).
    assert clean_franco("3’ 3‘ 3` 3´") == "3' 3' 3' 3'"
    # The zero-width joiner inside an emoji sequence is kept.
    family = "\U0001F468\u200d\U0001F469\u200d\U0001F467"
    assert clean_franco(family) == family


def test_clean_franco_keeps_line_breaks_and_empty_lines():
    # Leading / trailing / repeated empty lines must survive: the predictor
    # copies them into the output in the same positions.
    raw = "\nsatr 1  \n   \n\n  satr 2\n"
    assert clean_franco(raw) == "\nsatr 1\n\n\nsatr 2\n"
    assert clean_franco(raw).count("\n") == raw.count("\n")
    # Windows line breaks inside a field become "\n" (one line break, not two).
    assert clean_franco("a\r\nb\rc") == "a\nb\nc"
    # Unicode line / paragraph separators and NEL also become "\n".
    assert clean_franco("a b c\u0085d") == "a\nb\nc\nd"


def test_clean_franco_never_fails_and_is_idempotent():
    for odd in (None, float("nan"), 3, "", "   ", "\u200f\u200e"):
        assert isinstance(clean_franco(odd), str)
    assert clean_franco("   ") == "" and clean_franco("\u200f") == ""
    sample = "  Ana\t 3ayza\u202b ’ \r\n\n x  "
    once = clean_franco(sample)
    assert clean_franco(once) == once


def test_clean_egyptian_whitespace_only():
    # Diacritics (tanween), alef/yaa forms, Latin words, digits and invisible
    # marks are kept exactly; only whitespace changes.
    raw = "  جداً   على\tفي إيه NASA 2020\u200f\u00a0\n  آه  "
    assert clean_egyptian(raw) == "جداً على في إيه NASA 2020\u200f\nآه"
    assert clean_egyptian(None) == ""


def test_normalize_spaces_and_lowercase():
    assert normalize_spaces(" a  b \n  c ") == "a b\nc"
    assert lowercase("Ana 3ayza A7MED") == "ana 3ayza a7med"


def test_row_filter_drops_empty_and_duplicates_across_batches():
    f = RowFilter()
    assert f.keep_mask([1, 2, 3], ["ana", "", "enta"], ["أنا", "ب", ""]) == [True, False, False]
    # Second batch: an exact copy of row 1 is a duplicate; same Franco with a
    # different Arabic text is real data and is kept.
    assert f.keep_mask([4, 5], ["ana", "ana"], ["أنا", "انا"]) == [False, True]
    assert f.dropped == {"empty text": [2, 3], "duplicate pair": [4]}
    assert f.n_dropped == 3


def test_clean_stage_end_to_end(train_csv, tmp_path):
    raw = tmp_path / "raw.parquet"
    preprocess.convert_csv_to_parquet(train_csv, raw)
    out = tmp_path / "rows_clean.parquet"
    stats = preprocess.clean_parquet(raw, out)

    # Rows 1, 2, 3 survive; row 6 has empty Franco and is dropped.
    assert stats.rows_in == 4 and stats.rows_kept == 3
    assert stats.dropped["empty text"] == [6]
    assert preprocess.verify_cleaning(stats, out) == []
    assert not (tmp_path / "rows_clean.parquet.tmp").exists()

    table = pq.read_table(out)
    assert table.column_names == ["ID", "Franco", "Franco_clean", "Egyptian"]
    # The raw Franco text is kept next to the cleaned one.
    assert table["Franco"].to_pylist()[0] == "ana 3ayza\naroo7 el gam3a"
    assert table["Franco_clean"].to_pylist()[0] == "ana 3ayza\naroo7 el gam3a"


# ---------------------------------------------------------------------------
# Splitting (INTERFACES.md §3.2)
# ---------------------------------------------------------------------------

import pyarrow as pa  # noqa: E402

from src.preprocessing import splitter  # noqa: E402


def test_allocate_and_buckets():
    assert sum(splitter.allocate(3000, [136208, 136542, 133551, 136620])) == 3000
    assert splitter.allocate(200, [50, 50, 50, 50]) == [50, 50, 50, 50]
    assert [splitter.length_bucket(n) for n in (1399, 1400, 3100)] == [0, 1, 3]


def test_select_stratified_keeps_groups_whole_and_is_deterministic():
    ids = list(range(1, 401))
    lengths = [500 + (i % 4) * 1000 for i in ids]  # 100 rows in each bucket
    keys = [splitter.group_key(f"text {i}") for i in ids]
    # Rows 1 and 5 share a text (same bucket): they must be chosen together or not at all.
    keys[4] = keys[0]
    for seed in range(20):
        chosen = set(splitter.select_stratified(ids, lengths, keys, 40, seed))
        assert len(chosen) == 40
        assert (1 in chosen) == (5 in chosen)
        per_bucket = [sum(splitter.length_bucket(lengths[i - 1]) == b for i in chosen) for b in range(4)]
        assert per_bucket == [10, 10, 10, 10]
    assert splitter.select_stratified(ids, lengths, keys, 40, 42) == \
        splitter.select_stratified(list(reversed(ids)), list(reversed(lengths)), list(reversed(keys)), 40, 42)


def test_sample_ids_fixed():
    chunk_ids = [f"{i}_0" for i in range(1000)]
    a = splitter.sample_ids(chunk_ids, 100, seed=42)
    assert a == splitter.sample_ids(chunk_ids, 100, seed=42) and len(set(a)) == 100
    assert splitter.sample_ids(chunk_ids[:5], 100, seed=42) == chunk_ids[:5]


def test_split_stage_end_to_end(tmp_path):
    n = 120
    texts = [f"satr {i} ana 3ayza\nsatr tani {i}" + "x" * (i * 30) for i in range(1, n + 1)]
    texts[1] = texts[0]  # rows 1 and 2: same Franco text → same side
    table = pa.Table.from_pydict(
        {"ID": list(range(1, n + 1)), "Franco": texts, "Franco_clean": texts,
         "Egyptian": ["عربي"] * n},
        schema=preprocess.ROWS_SCHEMA,
    )
    rows = tmp_path / "rows_clean.parquet"
    pq.write_table(table, rows, row_group_size=50)
    cfg = {"seed": 42, "split": {"dev_rows": 20, "dev_small_rows": 8, "length_buckets": [1400, 2000, 3100]}}

    report = preprocess.split_rows(rows, tmp_path, tmp_path / "splits", cfg)
    assert preprocess.verify_split(report, rows, tmp_path, tmp_path / "splits") == []
    s = report["splits"]
    assert (s["train"]["rows"], s["dev"]["rows"], s["dev_small"]["rows"]) == (100, 20, 8)

    dev = set(splitter.read_ids(tmp_path / "splits" / "dev_ids.txt"))
    assert (1 in dev) == (2 in dev)
    assert pq.read_table(tmp_path / "rows_dev.parquet").column_names == \
        ["ID", "Franco", "Franco_clean", "Egyptian"]
