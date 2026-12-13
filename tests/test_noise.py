"""Tests for the course-notes noise rules: P5 emoji, P6 digits, P7 copied words, noisy pieces."""

import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from src.preprocessing.chunker import align_row
from src.preprocessing.cleaner import clean_egyptian, remove_emoji, to_arabic_digits
from src.preprocessing.noise import (
    NOISE_FOREIGN,
    NOISE_NUMBER_WORDS,
    noise_reason,
    remove_copied_words,
)
from src.preprocessing import splitter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import preprocess  # noqa: E402

# Arabic-Indic digits built from code points, so this file stays plain text.
AR = {d: chr(0x0660 + d) for d in range(10)}
SMILE = chr(0x1F60A)


# --- P5 / P6 ---------------------------------------------------------------

def test_remove_emoji_keeps_text_symbols():
    assert remove_emoji("tamam " + SMILE + SMILE + " yalla") == "tamam  yalla"
    flag = chr(0x1F1EA) + chr(0x1F1EC)
    assert remove_emoji("masr " + flag) == "masr "
    thumbs = chr(0x1F44D) + chr(0x1F3FC)            # skin tone goes too
    assert remove_emoji(thumbs + "!") == "!"
    heart = chr(0x2764) + chr(0xFE0F)                # dingbat + variation selector
    assert remove_emoji("ba7bak " + heart) == "ba7bak "
    arrow, star = chr(0x2192), chr(0x2605)
    assert remove_emoji("a " + arrow + " b " + star) == "a " + arrow + " b " + star


def test_arabic_digits_on_arabic_side_only():
    assert to_arabic_digits("2024") == AR[2] + AR[0] + AR[2] + AR[4]
    persian_12 = chr(0x06F1) + chr(0x06F2)
    assert to_arabic_digits(persian_12) == AR[1] + AR[2]
    assert clean_egyptian("سنة 1999 " + SMILE) == "سنة " + AR[1] + AR[9] + AR[9] + AR[9]


# --- P7: copied words ------------------------------------------------------

def test_copied_arabic_word_removed_from_both_sides():
    fr, eg, s = remove_copied_words("ana ruht في el madrasa", "أنا روحت في المدرسة")
    assert (fr, eg, s.removed) == ("ana ruht el madrasa", "أنا روحت المدرسة", 1)


def test_copied_latin_word_removed_with_brackets_keeping_sentence_punctuation():
    fr, eg, s = remove_copied_words("el marad (PDR). w kaman", "المرض (PDR). وكمان")
    assert fr == "el marad. w kaman"
    assert eg == "المرض. وكمان"
    assert s.removed == 1 and s.egyptian_foreign_left == 0


def test_copy_matching_ignores_digit_form_and_case():
    eg = clean_egyptian("الميه H2O مهمة")             # becomes H + Arabic 2 + O
    fr, eg2, s = remove_copied_words("el mayya h2o mohema", eg)
    assert s.removed == 1
    assert fr == "el mayya mohema" and eg2 == "الميه مهمة"


def test_copy_too_far_away_is_not_matched():
    # "x" at the start of Franco, "x" at the end of Arabic: not the same word.
    fr_text = "x " + " ".join(["kalam"] * 10)
    eg_text = " ".join(["كلام"] * 10) + " x"
    fr, eg, s = remove_copied_words(fr_text, eg_text)
    assert s.removed == 0 and s.egyptian_foreign_left == 1
    assert (fr, eg) == (fr_text, eg_text)


def test_broken_word_has_no_copy_and_lines_are_kept():
    fr, eg, s = remove_copied_words("felدرس dah\n\nfي", "في الدرس ده\n\nفي")
    assert fr.split("\n")[0] == "felدرس dah"
    assert fr.count("\n") == 2 and eg.count("\n") == 2
    assert s.franco_foreign_left == 2


def test_rows_without_foreign_words_are_untouched():
    fr, eg, s = remove_copied_words("ana gay", "أنا جاي")
    assert (fr, eg, s.removed) == ("ana gay", "أنا جاي", 0)


# --- noisy pieces in training alignment ------------------------------------

def test_noise_reason():
    assert noise_reason("ana gay", "أنا جاي") is None
    assert noise_reason("felدرس dah", "في الدرس ده") == NOISE_FOREIGN
    assert noise_reason("el DNA", "الـ دي إن إيه") is None
    assert noise_reason("ana", "أنا OK") == NOISE_FOREIGN
    assert noise_reason("ba2alhom 4 ayam", "بقالهم أربع أيام") == NOISE_NUMBER_WORDS
    assert noise_reason("sana 2024.", "سنة " + AR[2] + AR[0] + AR[2] + AR[4] + ".") is None
    # Digits inside a word are letters, not numbers.
    assert noise_reason("3ayza 7aga", "عايزة حاجة") is None


def test_align_row_drops_only_the_noisy_sentence():
    fr = "ana gay. felدرس dah. enta fein?"
    eg = "أنا جاي. في الدرس ده. أنت فين؟"
    r = align_row(fr, eg, max_chars=12)
    assert r.pairs == [("ana gay.", "أنا جاي."), ("enta fein?", "أنت فين؟")]
    assert r.dropped == {NOISE_FOREIGN: 1}
    # The noisy piece breaks the run: the two clean sentences are not packed
    # together across it even when they would fit.
    r = align_row(fr, eg, max_chars=40)
    assert r.pairs == [("ana gay.", "أنا جاي."), ("enta fein?", "أنت فين؟")]
    # Turned off, the piece is kept.
    r = align_row(fr, eg, max_chars=12, noise_range=(0.0, 9.9), drop_noisy=False)
    assert len(r.pairs) == 3


# --- split stage reuses frozen IDs -----------------------------------------

def test_split_reuses_frozen_ids(tmp_path):
    rows = tmp_path / "rows_clean.parquet"
    table = pa.Table.from_pydict(
        {"ID": [1, 2, 4, 5], "Franco": ["a", "b", "d", "e"],
         "Franco_clean": ["a", "b", "d", "e"], "Egyptian": ["ا", "ب", "د", "ه"]},
        schema=preprocess.ROWS_SCHEMA,
    )
    pq.write_table(table, rows)
    splits = tmp_path / "splits"
    splits.mkdir()
    # ID 3 was in train before; the new cleaning dropped it.
    splitter.write_ids(splits / "train_ids.txt", [1, 3, 5])
    splitter.write_ids(splits / "dev_ids.txt", [2, 4])
    splitter.write_ids(splits / "dev_small_ids.txt", [4])
    cfg = {"seed": 42, "split": {"length_buckets": [1400, 2000, 3100]}}

    report = preprocess.split_from_ids(rows, tmp_path, splits, cfg)
    assert preprocess.verify_split_from_ids(report, tmp_path, splits) == []
    got = {n: pq.read_table(tmp_path / f"rows_{n}.parquet")["ID"].to_pylist()
           for n in ("train", "dev", "dev_small")}
    assert got == {"train": [1, 5], "dev": [2, 4], "dev_small": [4]}
    assert report["splits"]["train"]["missing_after_cleaning"] == 1
    # The ID files themselves are never rewritten.
    assert splitter.read_ids(splits / "train_ids.txt") == [1, 3, 5]


def test_align_row_drops_piece_without_letters():
    # A sentence left as bare punctuation must not crash the length ratio.
    r = align_row("... ana gay.", "... أنا جاي.", max_chars=12)
    assert r.pairs == [("ana gay.", "أنا جاي.")]
    assert sum(r.dropped.values()) == 1


def test_row_filter_drops_rows_whose_franco_is_mostly_arabic():
    from src.preprocessing.cleaner import DROP_MOSTLY_ARABIC, RowFilter
    from src.preprocessing.noise import MOSTLY_ARABIC, arabic_share
    texts = ["ana ruht في el madrasa", "علاج المدى عشان يقلل"]
    flags = [arabic_share(x) > MOSTLY_ARABIC for x in texts]
    assert flags == [False, True]
    f = RowFilter()
    assert f.keep_mask([1, 2], texts, ["أنا روحت في المدرسة", "علاج"], flags) == [True, False]
    assert f.dropped[DROP_MOSTLY_ARABIC] == [2]


def test_copy_removal_keeps_line_structure_when_line_counts_differ():
    fr = "ana gay\n\nel DNA mohem\nkhalas"
    eg = "أنا جاي\nالـ DNA مهم خلاص"
    fr2, eg2, s = remove_copied_words(fr, eg)
    assert s.removed == 1
    assert fr2 == "ana gay\n\nel mohem\nkhalas"
    assert eg2 == "أنا جاي\nالـ مهم خلاص"
    assert "  " not in fr2 and "  " not in eg2


def test_split_join_round_trip_after_copy_removal():
    from src.preprocessing.chunker import join_row, split_row
    fr, _, _ = remove_copied_words("ana في gay.\n\nDNA. tamam", "أنا في جاي. DNA. تمام")
    plan = split_row(fr, max_chars=10)
    assert join_row(plan, [c.text for c in plan.chunks]) == fr


def test_output_formatting_follows_the_faq_symbols():
    # Project FAQ Q5/Q6: , ? ; % in Arabic form, also inside numbers; dot and quotes stay.
    comma, qmark, semi, pct = chr(0x060C), chr(0x061F), chr(0x061B), chr(0x066A)
    assert to_arabic_digits("1,250,000") == AR[1] + comma + AR[2] + AR[5] + AR[0] + comma + AR[0] * 3
    assert to_arabic_digits("3.75") == AR[3] + "." + AR[7] + AR[5]
    assert to_arabic_digits("50%") == AR[5] + AR[0] + pct
    assert to_arabic_digits("fein? ah; tab") == "fein" + qmark + " ah" + semi + " tab"
    assert to_arabic_digits("\"x\" 'y'") == "\"x\" 'y'"
    # The data pipeline still converts digits only (training data unchanged).
    assert clean_egyptian("50%") == AR[5] + AR[0] + "%"


def test_metrics_format_dev_answers_like_the_test():
    from src.evaluation.metrics import corpus_metrics
    # A dev answer written with % and a correct prediction with the Arabic sign match.
    m = corpus_metrics(["نسبة 50%"], ["نسبة " + AR[5] + AR[0] + chr(0x066A)])
    assert m["cer"] == 0.0 and m["exact_matches"] == 1


def test_faq_exclusion_reason_and_test_like_scoring(tmp_path):
    import pytest
    from src.preprocessing.noise import (
        TEST_LIKE_ARABIC, TEST_LIKE_LATIN, TEST_LIKE_NUMBER, faq_exclusion_reason,
    )
    assert faq_exclusion_reason("ana gay", "أنا جاي") is None
    assert faq_exclusion_reason("el DNA", "الـ DNA") == TEST_LIKE_LATIN
    assert faq_exclusion_reason("khلال", "خلال") == TEST_LIKE_ARABIC
    assert faq_exclusion_reason("4 ayam", "أربع أيام") == TEST_LIKE_NUMBER
    assert faq_exclusion_reason("4 ayam", AR[4] + " أيام") is None
    # Arabic punctuation alone is not an Arabic word.
    assert faq_exclusion_reason("dah" + chr(0x060C) + " tamam", "ده، تمام") is None

    import score_test_like
    dev = tmp_path / "rows_dev.parquet"
    pq.write_table(pa.Table.from_pydict({
        "ID": [1, 2, 3],
        "Franco": ["ana", "el DNA", "ana في gay"],            # raw column
        "Franco_clean": ["ana", "el DNA", "ana gay"],         # P7 removed the copied word
        "Egyptian": ["أنا", "الـ DNA", "أنا جاي"],
    }), dev)
    d = score_test_like.load_dev(dev)
    assert d["reason"] == [None, TEST_LIKE_LATIN, None]
    assert d["untouched"] == [True, True, False]

    def preds(name, franco, ids=(1, 2, 3), refs=("أنا", "الـ DNA", "أنا جاي")):
        p = tmp_path / f"m1_f1_2026-12-13_{name}_predictions.parquet"
        pq.write_table(pa.Table.from_pydict({"ID": list(ids), "Franco": list(franco), "Egyptian": list(refs),
                                             "Predicted": ["أنا", "الـ دي إن إيه", "أنا جاي"][:len(ids)]}), p)
        return p

    r = score_test_like.score_file(preds("paired", ["ana", "el DNA", "ana gay"]), d)
    assert r["input"] == "paired (Franco_clean)"
    assert r["test_like"]["rows"] == 2 and r["test_like"]["cer"] == 0.0 and r["full_dev"]["cer"] > 0
    assert r["untouched_by_p7"]["rows"] == 2

    raw = preds("raw", ["ana", "el DNA", "ana في gay"])
    with pytest.raises(score_test_like.StaleFile):
        score_test_like.score_file(raw, d)
    assert score_test_like.score_file(raw, d, allow_raw=True)["input"] == "raw input"
    with pytest.raises(score_test_like.StaleFile):                 # older split: other IDs
        score_test_like.score_file(preds("old", ["ana", "el DNA"], ids=(1, 2), refs=("أنا", "الـ DNA")), d)


def test_dev_small_evaluator_reads_the_paired_input(tmp_path):
    # Regression: the training callback must read Franco_clean, not raw Franco (INTERFACES §8.1).
    from src.training.callbacks import read_dev_rows
    p = tmp_path / "rows_dev_small.parquet"
    pq.write_table(pa.Table.from_pydict({"ID": [1], "Franco": ["ana في gay"], "Franco_clean": ["ana gay"],
                                         "Egyptian": ["أنا جاي"]}), p)
    ids, franco, egyptian = read_dev_rows(p)
    assert (ids, franco, egyptian) == ([1], ["ana gay"], ["أنا جاي"])


def test_number_check_compares_values_not_just_presence():
    from src.preprocessing.noise import TEST_LIKE_NUMBER, faq_exclusion_reason
    five_as_word = AR[4] + " وخمسة"
    assert faq_exclusion_reason("4 5", five_as_word) == TEST_LIKE_NUMBER      # was wrongly accepted
    assert faq_exclusion_reason("4 5", AR[4] + " " + AR[5]) is None
    assert faq_exclusion_reason("4 4", AR[4]) == TEST_LIKE_NUMBER             # counts matter


def test_number_check_handles_percent_and_decimals():
    from src.preprocessing.noise import TEST_LIKE_NUMBER, faq_exclusion_reason
    assert faq_exclusion_reason("50%", "خمسين بالمية") == TEST_LIKE_NUMBER
    assert faq_exclusion_reason("50%", AR[5] + AR[0] + chr(0x066A)) is None
    assert faq_exclusion_reason("3.75", AR[3] + AR[7] + AR[5]) == TEST_LIKE_NUMBER
    assert faq_exclusion_reason("3.75", AR[3] + "." + AR[7] + AR[5]) is None
    assert faq_exclusion_reason("12:30 w 2024.", AR[1] + AR[2] + ":" + AR[3] + AR[0] + " و " + AR[2] + AR[0] + AR[2] + AR[4] + ".") is None


def test_matched_structure_view(tmp_path):
    import json
    from src.preprocessing.noise import line_mask, structure_matches
    assert line_mask("\na\n\nb\n") == [False, True, False, True, False]
    assert structure_matches("ana\n\ngay", "أنا\n\nجاي")
    assert not structure_matches("ana\ngay", "أنا\n\nجاي")
    assert structure_matches("lyh 72 fiha", "ليه حق فيها")
    import score_test_like
    dev = tmp_path / "rows_dev.parquet"
    pq.write_table(pa.Table.from_pydict({"ID": [1, 2], "Franco": ["ana\n\ngay", "a\nb"],
                                         "Franco_clean": ["ana\n\ngay", "a\nb"],
                                         "Egyptian": ["أنا\n\nجاي", "ا\n\nب"]}), dev)
    d = score_test_like.load_dev(dev)
    assert d["matched"] == [True, False]
    score_test_like.write_manifest(d, tmp_path / "m.json")
    m = json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))
    assert m["views"]["matched_structure"] == [1] and m["counts"]["full_dev"] == 2


def test_manifest_is_checked_against_the_dev_data(tmp_path):
    import score_test_like
    dev = tmp_path / "rows_dev.parquet"
    table = {"ID": [1, 2], "Franco": ["ana\n\ngay", "a\nb"], "Franco_clean": ["ana\n\ngay", "a\nb"],
             "Egyptian": ["أنا\n\nجاي", "ا\n\nب"]}
    pq.write_table(pa.Table.from_pydict(table), dev)
    d = score_test_like.load_dev(dev)
    m = tmp_path / "manifest.json"
    score_test_like.write_manifest(d, m)
    assert score_test_like.check_manifest(d, m) == []
    changed = dict(table, Egyptian=["أنا\n\nجاي!", "ا\n\nب"])           # another data version
    pq.write_table(pa.Table.from_pydict(changed), dev)
    problems = score_test_like.check_manifest(score_test_like.load_dev(dev), m)
    assert any("data version" in p for p in problems)
