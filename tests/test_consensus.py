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


@pytest.mark.parametrize("strategy", ["medoid", "vote", "substitutions"])
def test_layout_and_missing_lines(strategy):
    source = "\nlyh 72 fiha\n\n72 sa3a\n"
    good = "\nليه حق فيها\n\n٧٢ ساعة\n"
    assert combine(source, [good, good, good], strategy) == good
    assert combine(source, ["", good, "خطأ"], strategy) == good
    with pytest.raises(ValueError):
        combine(source, ["", "", ""], strategy, strict=True)
    with pytest.warns(UserWarning):
        assert combine(source, ["", "x", "y"], strategy) == ""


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
