"""Official corpus-level CER, WER, and exact-match metrics (INTERFACES §8.1).

Lecture 10, p. 11 motivates sequence outputs; edit-distance scoring is a
project-specific extension. References and predictions both receive P6
formatting (Arabic-Indic digits; , ? ; % in Arabic form, as in the test
answers) and then P3 whitespace cleanup. No Arabic spelling, casing, other
punctuation, or diacritic normalization is applied.
"""

from __future__ import annotations

from typing import Sequence

from src.preprocessing.cleaner import to_arabic_digits
from src.preprocessing.normalizer import SPACE_TABLE, normalize_spaces, unify_line_breaks

try:  # RapidFuzz is the production fast path and is declared in requirements.
    from rapidfuzz.distance import Levenshtein as _Levenshtein
except ImportError:  # Small exact fallback keeps metric unit tests standalone.
    _Levenshtein = None


def clean_metric_text(text: str) -> str:
    """Apply exactly P3 whitespace cleanup to a reference or prediction."""
    if not isinstance(text, str):
        raise TypeError("metric inputs must be strings")
    return normalize_spaces(unify_line_breaks(text.translate(SPACE_TABLE)))


def edit_distance(left: Sequence, right: Sequence) -> int:
    """Unit-cost Levenshtein distance for strings or token sequences."""
    if _Levenshtein is not None:
        return int(_Levenshtein.distance(left, right))
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def _validate_pairs(references: Sequence[str], predictions: Sequence[str],
                    reference_ids: Sequence | None, prediction_ids: Sequence | None) -> None:
    if len(references) != len(predictions):
        raise ValueError(f"reference/prediction lengths differ: {len(references)} != {len(predictions)}")
    if reference_ids is None and prediction_ids is None:
        return
    if reference_ids is None or prediction_ids is None:
        raise ValueError("both reference_ids and prediction_ids must be supplied together")
    if len(reference_ids) != len(references) or len(prediction_ids) != len(predictions):
        raise ValueError("ID count must match the corresponding text count")
    if len(set(reference_ids)) != len(reference_ids):
        raise ValueError("duplicate reference IDs")
    if len(set(prediction_ids)) != len(prediction_ids):
        raise ValueError("duplicate prediction IDs")
    if list(reference_ids) != list(prediction_ids):
        raise ValueError("reference and prediction IDs/order do not match")


def corpus_metrics(
    references: Sequence[str],
    predictions: Sequence[str],
    *,
    reference_ids: Sequence | None = None,
    prediction_ids: Sequence | None = None,
) -> dict:
    """Compute micro-averaged metrics over complete rows.

    Returned ratios are fractions (not percentages); CER/WER may exceed 1.
    If a nonempty corpus has no reference units but has edits, the associated
    ratio is ``None`` and its numerator/denominator remain available.
    """
    _validate_pairs(references, predictions, reference_ids, prediction_ids)
    # The dev answers get the same P6 formatting as predictions, so they are
    # written like the test answers (Project FAQ Q5/Q6: , ? ; % in Arabic
    # form). Their digits are already Arabic-Indic, so only symbols change.
    refs = [clean_metric_text(to_arabic_digits(x)) for x in references]
    hyps = [clean_metric_text(to_arabic_digits(x)) for x in predictions]
    char_errors = sum(edit_distance(r, h) for r, h in zip(refs, hyps))
    char_total = sum(map(len, refs))
    ref_words = [r.split() for r in refs]
    hyp_words = [h.split() for h in hyps]
    word_errors = sum(edit_distance(r, h) for r, h in zip(ref_words, hyp_words))
    word_total = sum(map(len, ref_words))
    n_rows = len(refs)
    exact = sum(r == h for r, h in zip(refs, hyps))
    return {
        "cer": char_errors / char_total if char_total else (0.0 if char_errors == 0 else None),
        "wer": word_errors / word_total if word_total else (0.0 if word_errors == 0 else None),
        "exact_match": exact / n_rows if n_rows else None,
        "char_errors": char_errors,
        "reference_characters": char_total,
        "word_errors": word_errors,
        "reference_words": word_total,
        "exact_matches": exact,
        "rows": n_rows,
    }


def calculate_metrics(references: Sequence[str], predictions: Sequence[str], **kwargs) -> dict:
    """Compatibility spelling for :func:`corpus_metrics`."""
    return corpus_metrics(references, predictions, **kwargs)


def cer(references: Sequence[str], predictions: Sequence[str], **kwargs) -> float | None:
    return corpus_metrics(references, predictions, **kwargs)["cer"]


def wer(references: Sequence[str], predictions: Sequence[str], **kwargs) -> float | None:
    return corpus_metrics(references, predictions, **kwargs)["wer"]


def exact_match(references: Sequence[str], predictions: Sequence[str], **kwargs) -> float | None:
    return corpus_metrics(references, predictions, **kwargs)["exact_match"]
