import pytest

from src.evaluation.metrics import clean_metric_text, corpus_metrics


def test_hand_calculated_metric_cases():
    cases = [
        (["abc"], ["axc"], 1 / 3, 1.0, 0.0),
        (["a b"], ["a"], 2 / 3, 1 / 2, 0.0),
        (["a\nb"], ["a b"], 1 / 3, 0.0, 0.0),
        (["أَ"], ["أ"], 1 / 2, 1.0, 0.0),
        (["😊"], ["😊"], 0.0, 0.0, 1.0),
        (["a"], ["aaaa"], 3.0, 1.0, 0.0),
    ]
    for refs, hyps, cer, wer, exact in cases:
        result = corpus_metrics(refs, hyps)
        assert result["cer"] == pytest.approx(cer)
        assert result["wer"] == pytest.approx(wer)
        assert result["exact_match"] == pytest.approx(exact)


def test_micro_average_multiline_and_p3_only():
    result = corpus_metrics(["a", "abcd"], ["b", "abcd"])
    assert result["cer"] == pytest.approx(1 / 5)
    assert result["wer"] == pytest.approx(1 / 2)
    assert result["exact_match"] == pytest.approx(1 / 2)
    assert clean_metric_text(" a  b \r\n c ") == "a b\nc"
    assert corpus_metrics([" a  b \r\n c "], ["a b\nc"])["exact_match"] == 1.0
    # Meaningful Arabic spelling and diacritics remain scoreable.
    assert corpus_metrics(["أ"], ["ا"])["cer"] == 1.0
    assert corpus_metrics(["بَ"], ["ب"])["cer"] == pytest.approx(1 / 2)
    assert corpus_metrics(["إيه؟"], ["إيه"])["cer"] == pytest.approx(1 / 4)


def test_insertions_deletions_and_empty_denominators():
    assert corpus_metrics([""], ["x"])["cer"] is None
    empty = corpus_metrics([""], [""])
    assert empty["cer"] == 0.0 and empty["wer"] == 0.0 and empty["exact_match"] == 1.0
    assert corpus_metrics([], [])["exact_match"] is None
    assert corpus_metrics(["abc"], [""])["char_errors"] == 3
    assert corpus_metrics([""], ["word"])["wer"] is None


def test_row_id_validation_does_not_zip_truncate():
    with pytest.raises(ValueError, match="lengths differ"):
        corpus_metrics(["a", "b"], ["a"])
    with pytest.raises(ValueError, match="duplicate reference IDs"):
        corpus_metrics(["a", "b"], ["a", "b"], reference_ids=[1, 1], prediction_ids=[1, 1])
    with pytest.raises(ValueError, match="IDs/order"):
        corpus_metrics(["a", "b"], ["a", "b"], reference_ids=[1, 2], prediction_ids=[2, 1])


def test_predictions_use_arabic_indic_digits_before_scoring():
    reference = "\u0633\u0646\u0629 \u0662\u0660\u0662\u0664"
    prediction = "\u0633\u0646\u0629 2024"
    result = corpus_metrics([reference], [prediction])
    assert result["cer"] == 0.0
    assert result["exact_match"] == 1.0
