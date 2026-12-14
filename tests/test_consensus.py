import pytest

from src.inference.consensus import combine, guarded_vote, medoid, prefer_base, vote


def test_medoid_tie_and_majority():
    assert medoid(("أ", "ب", "ج")) == "أ"
    assert medoid(("قال", "قل", "قل")) == "قل"


def test_only_identical_aligned_edits_win():
    assert vote("abcdef", "aXYbcdf", "ZaXYbcdf") == "aXYbcdf"
    # The final exclamation can make an optimal alignment use two
    # substitutions instead of a deletion plus insertion. Abstain on that tie.
    assert vote("abcdef", "aXYbcdf", "aXYbcdf!") in ("aXYbcdef", "aXYbcdf")
    assert vote("abcdef", "aXYbcdf", "aZbcdef") == "abcdef"
    assert vote("abc", "aXc", "aXc!") == "aXc"
    assert vote("abc", "aXc!", "aXc!", substitutions_only=True) == "aXc"
    assert vote("ال بيت", "البيت", "البيت!") == "البيت"


@pytest.mark.parametrize("strategy", ["medoid", "vote", "substitutions", "words"])
def test_layout_and_missing_lines(strategy):
    source = "\nlyh 72 fiha\n\n72 sa3a\n"
    good = "\nليه حق فيها\n\n٧٢ ساعة\n"
    assert combine(source, [good, good, good], strategy) == good
    assert combine(source, ["", good, "خطأ"], strategy) == good
    with pytest.raises(ValueError):
        combine(source, ["", "", ""], strategy, strict=True)
    with pytest.warns(UserWarning, match="Unresolved layout for row 42"):
        assert combine(source, ["", "x", "y"], strategy, row_id=42) == "x"


def test_recover_missing_and_misplaced_blanks_without_reordering():
    assert guarded_vote("a\n\nb", ["", "aa\nbb", "xx\nyy"]) == "aa\n\nbb"
    source = "\na\n \n\nb\n"
    assert guarded_vote(source, ["short", "aa\nbb\n\n", ""]) == "\naa\n \n\nbb\n"
    # An exact later model outranks a repairable earlier one.
    assert guarded_vote("a\n\nb", ["aa\nbb", "", "x\n\ny"]) == "x\n\ny"
    with pytest.raises(ValueError):
        combine("a\n\nb", ["", "aa\nbb", "xx\nyy"], strict=True)


def test_unresolved_fallback_keeps_content_and_reports_row():
    with pytest.warns(UserWarning, match="row 17.*using candidate 2"):
        assert guarded_vote("a\nb", [" \n", "x\ny\nz", "q"], row_id=17) == "x\ny\nz"
    with pytest.warns(UserWarning, match="row 18.*all predictions empty"):
        assert guarded_vote("a", ["", " ", "\n"], row_id=18) == ""
    assert guarded_vote("\n", ["x", "y", "z"]) == "\n"


def test_no_vote_across_lines():
    assert combine("a\nb", ["ا\nب", "أ\nب", "أ\nت"]) == "أ\nب"


def test_word_vote_keeps_multiword_insertion():
    assert combine("a b", ["a b", "a x y b", "a x y b z"], "words") == "a x y b"


def test_guard_boundary_and_layout():
    base = "a" * 100
    small = "bb" + base[2:]
    large = "bbb" + base[3:]
    assert guarded_vote("x", [base, small, small]) == small
    assert guarded_vote("x", [base, large, large]) == base
    assert guarded_vote("x\ny", [base, "", "a\nb"]) == "a\nb"
    assert guarded_vote("", ["", "", ""]) == ""
    with pytest.warns(UserWarning):                       # no layout kept: M2, no crash
        assert guarded_vote("x\ny", [base, "", "a"]) == base
    with pytest.raises(ValueError):
        prefer_base("x", base, small, 0)


def test_control_digest_detects_layout_and_order_changes():
    from scripts.verify_ensemble_control import prediction_digest
    expected = prediction_digest([1, 2], ["a\n", "b"])
    assert expected != prediction_digest([1, 2], ["a", "b"])
    assert expected != prediction_digest([2, 1], ["b", "a\n"])
    with pytest.raises(ValueError):
        prediction_digest([1, 2], ["a"])
