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
    # P4: case, digits, punctuation, URLs and repeats survive; only the
    # emoji go (P5).
    text = "ENTA 3amel eh?? Gedaaan 7elw!! 2/3 https://x.com/A?b=1 😂😂 ههههه"
    assert clean_franco(text) == "ENTA 3amel eh?? Gedaaan 7elw!! 2/3 https://x.com/A?b=1 ههههه"


def test_clean_franco_rules_p1_p2_p3():
    raw = "\ufeff  Ana  3ayza\taroo7 \u200fel gam3a\u00a0’ "
    assert clean_franco(raw) == "Ana 3ayza aroo7 el gam3a '"
    # Every apostrophe variant becomes a straight one (3' = غ in Arabizi).
    assert clean_franco("3’ 3‘ 3` 3´") == "3' 3' 3' 3'"
    # An emoji sequence goes as a whole, joiners included (P5).
    family = "\U0001F468\u200d\U0001F469\u200d\U0001F467"
    assert clean_franco("yalla " + family + " bina") == "yalla bina"
    # A zero-width joiner outside emoji (letter shaping) is kept.
    assert clean_franco("a\u200db") == "a\u200db"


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


def test_clean_egyptian_rules():
    # Diacritics (tanween), alef/yaa forms, Latin words and invisible marks
    # are kept exactly; whitespace is cleaned (P3), digits become Arabic-Indic
    # (P6) and emoji go (P5).
    raw = "  جداً   على\tفي إيه NASA 2020\u200f\u00a0\n  آه \U0001F60A "
    assert clean_egyptian(raw) == "جداً على في إيه NASA \u0662\u0660\u0662\u0660\u200f\nآه"
    # Persian digits too; Franco digits are never changed (3, 7 are letters).
    assert clean_egyptian("\u06f1\u06f2") == "\u0661\u0662"
    assert clean_franco("3ayza 7aga 2024") == "3ayza 7aga 2024"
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
    assert f.dropped == {"Franco mostly Arabic script": [], "empty text": [2, 3], "duplicate pair": [4]}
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


# ---------------------------------------------------------------------------
# Chunking (INTERFACES.md §3.4)
# ---------------------------------------------------------------------------

from src.preprocessing import chunker  # noqa: E402


def _round_trip(text, max_chars=chunker.MAX_CHARS):
    plan = chunker.split_row(text, max_chars)
    return chunker.join_row(plan, [c.text for c in plan.chunks]), plan


def test_split_join_round_trip_on_tricky_rows():
    tricky = [
        "",
        "ana",
        "\nsatr 1\n\n\nsatr 2\n",                      # leading / trailing / repeated empty lines
        "3.5 kilo... w 7.2? aywa! tamam. ",            # dots without spaces, trailing space-free end
        "x" * 700 + " y",                              # one word longer than 3 chunks
        " ".join(["kalma"] * 200),                     # a 1,199-character sentence
        "a. " * 150 + "b",                             # 151 tiny sentences
        "عرض تقديمي 7addit 3an؟ tamam",                # Arabic question mark
    ]
    for text in tricky:
        text = clean_franco(text)
        joined, plan = _round_trip(text)
        assert joined == text
        assert all(len(c.text) <= chunker.MAX_CHARS for c in plan.chunks)
        assert all(c.text for c in plan.chunks)        # no empty chunk is sent to the model


def test_split_row_packs_like_the_example_row():
    # The sentence lengths of dev row 5860, lines 0 and 2.
    def sentences(*lens):
        return " ".join(("s" * (n - 1)) + "." for n in lens)
    plan = chunker.split_row(sentences(32, 90, 126, 166) + "\n\n" + sentences(97, 160, 49))
    assert [(c.line, len(c.text)) for c in plan.chunks] == [(0, 250), (0, 166), (2, 97), (2, 210)]
    assert plan.n_lines == 3


def test_chunks_never_cross_a_line_break():
    plan = chunker.split_row("a\nb\nc")
    assert [(c.line, c.text) for c in plan.chunks] == [(0, "a"), (1, "b"), (2, "c")]


def test_join_row_puts_empty_lines_back_and_checks_count():
    plan = chunker.split_row("\nana gay.\n\nenta fein?")
    assert chunker.join_row(plan, ["أنا جاي.", "أنت فين؟"]) == "\nأنا جاي.\n\nأنت فين؟"
    with pytest.raises(ValueError):
        chunker.join_row(plan, ["one output only"])


def test_align_row_pairs_lines_and_sentences():
    fr = "ana gay. enta fein?\n\ntamam keda"
    eg = "أنا جاي. أنت فين؟\nتمام كده"
    r = chunker.align_row(fr, eg, max_chars=12)
    assert r.pairs == [("ana gay.", "أنا جاي."), ("enta fein?", "أنت فين؟"), ("tamam keda", "تمام كده")]
    assert (r.sentence_lines, r.whole_lines, r.row_dropped) == (2, 0, False)


def test_align_row_keeps_line_whole_when_sentence_counts_differ():
    r = chunker.align_row("ana gay. enta fein?", "أنا جاي وأنت فين؟")
    assert r.pairs == [("ana gay. enta fein?", "أنا جاي وأنت فين؟")]
    assert r.whole_lines == 1


def test_align_row_drops_bad_pieces():
    # Different numbers of non-empty lines → the row is skipped.
    assert chunker.align_row("a\nb", "ا").row_dropped
    # Arabic far shorter than Franco (ratio < 0.6) → noise.
    r = chunker.align_row("ana mesh 3aref 7aga khales", "لا")
    assert r.pairs == [] and r.dropped == {chunker.DROP_NOISE: 1}
    # A sentence over max_chars that cannot be paired finer is dropped; the
    # rest of the line survives.
    long_fr = "k" * 30 + "."
    r = chunker.align_row(long_fr + " ana gay.", "ك" * 30 + ". أنا جاي.", max_chars=20)
    assert r.pairs == [("ana gay.", "أنا جاي.")]
    assert r.dropped == {chunker.DROP_TOO_LONG: 1}


def test_chunk_stage_end_to_end(tmp_path):
    rows = pa.Table.from_pydict(
        {"ID": [1, 2, 3],
         "Franco": ["x", "x", "x"],
         "Franco_clean": ["ana gay. enta fein?\n\ntamam keda", "satr 1\nsatr 2", "ana 3ayza aroo7"],
         "Egyptian": ["أنا جاي. أنت فين؟\nتمام كده", "سطر واحد", "أنا عايزة أروح"]},
        schema=preprocess.ROWS_SCHEMA,
    )
    rows_path = tmp_path / "rows_train.parquet"
    pq.write_table(rows, rows_path)
    cfg = {"seed": 42, "chunking": {"max_chars": 12, "noise_filter": [0.6, 1.2]}}
    stats = preprocess.chunk_rows(rows_path, tmp_path / "chunks_train.parquet", cfg)

    assert (stats["rows_aligned"], stats["rows_dropped"]) == (2, 1)
    table = pq.read_table(tmp_path / "chunks_train.parquet")
    assert table.column_names == ["chunk_id", "ID", "k", "Franco_clean", "Egyptian"]
    # Row 2: line counts differ → skipped. Row 3: one 15-character sentence
    # over max_chars=12 that cannot be paired finer → dropped.
    assert table["chunk_id"].to_pylist() == ["1_0", "1_1", "1_2"]
    assert stats["dropped"][chunker.DROP_TOO_LONG] == 1
    assert stats["_chunk_ids"] == table["chunk_id"].to_pylist()
    # Round trip on the same rows.
    rt = preprocess.check_round_trip(rows_path, 12)
    assert rt["failed"] == 0 and rt["chunks_over_max"] == 0


def test_fix1_sentence_ends_after_closing_quotes():
    line = 'zy msaln "hena kelma madrasa?" "sa7, 7ot sab3\'ak." (keda!) tamam'
    assert chunker.split_sentences(line) == [
        'zy msaln "hena kelma madrasa?"', '"sa7, 7ot sab3\'ak."', "(keda!)", "tamam"]
    # Without the fix no boundary is found: every end is followed by a quote or bracket.
    assert len(chunker.split_sentences(line, closers=False)) == 1
    # Arabic side: closing ” and » count too.
    assert chunker.split_sentences("قال ”إزيك؟” وبعدين «تمام.» خلاص") == ["قال ”إزيك؟”", "وبعدين «تمام.»", "خلاص"]


def test_fix2_long_sentence_cut_at_commas_and_round_trip():
    # 102-character clauses: packing between words would fill chunks to ~256
    # and cut mid-clause; comma splitting cuts after 2 clauses (205 characters).
    clause = "kalma " * 16 + "kalma,"
    sentence = " ".join([clause] * 4) + " akher"
    plan = chunker.split_row(sentence)
    assert all(c.text.endswith(",") for c in plan.chunks[:-1])   # every cut is at a comma
    assert chunker.join_row(plan, [c.text for c in plan.chunks]) == sentence
    # Without comma_split the cuts can land between any two words.
    plain = chunker.split_row(sentence, comma_split=False)
    assert not all(c.text.endswith(",") for c in plain.chunks[:-1])


def test_fix2_align_pairs_long_sentences_by_clause():
    fr_clause, eg_clause = "ana gay bokra " * 9 + "ya basha,", "أنا جاي بكرة " * 9 + "يا باشا،"
    fr = " ".join([fr_clause] * 3)                # one 405-character sentence, 3 clauses
    eg = " ".join([eg_clause] * 3)
    r = chunker.align_row(fr, eg)
    assert r.comma_pieces == 1 and not r.dropped
    assert " ".join(f for f, _ in r.pairs) == fr and " ".join(e for _, e in r.pairs) == eg
    # Different comma counts → cannot be paired finer → dropped as before.
    r = chunker.align_row(fr, eg.replace("،", "", 1))
    assert r.pairs == [] and r.dropped == {chunker.DROP_TOO_LONG: 1}
    # With the switch off, the long pair is dropped.
    assert chunker.align_row(fr, eg, comma_split=False).dropped == {chunker.DROP_TOO_LONG: 1}
