"""
Foreign words and numbers written as words: noise rules from the course notes.

The notes (2026-12-09) say the test set contains none of these, so training
data should not teach the model to produce them:

  note 2  Arabic-script words in the Franco text   (17.1% of rows, 3.5% of words)
  note 3  Latin words in the Arabic text           (33.0% of rows, 0.8% of words)
  note 6  a Franco number written as Arabic words  (about 0.85% of rows)

Two tools, used in this order:

1. remove_copied_words(franco, egyptian)   (rule P7, clean stage, every row)
   Most foreign words were COPIED unchanged: "في" sits in the Franco text and
   the same "في" in the Arabic text; "DNA" is in both. Such a word is removed
   from both sides, which is the word-level fix the notes ask for. A copy is
   found by comparing a key (letters lowercased, punctuation stripped, digits
   unified) at a similar relative position in the line.

2. noise_reason(franco_piece, egyptian_piece)   (chunk stage, training only)
   What is left after step 1 has no copy to remove: broken words such as
   "felدرس" (half Latin, half Arabic), or a Latin word whose Franco side was
   transliterated. The aligned sentence pair holding it is dropped, not the
   whole row, so most of the row's data is kept.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import List, Optional, Tuple

ARABIC_LETTER = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
LATIN_LETTER = re.compile(r"[A-Za-z]")
# NOTE: ARABIC_LETTER is the whole Arabic block, so it also matches Arabic
# punctuation, digits and tanween (dah،, 3adaً). The frozen pipeline (data
# version 2) used it as is: about 0.17% of training Franco characters were
# dropped as "foreign word left" for punctuation alone. Kept for
# reproducibility; new checks use ARABIC_WORD_LETTER (letters only).
ARABIC_WORD_LETTER = re.compile(r"[\u0621-\u063A\u0641-\u064A\u066E-\u066F\u0671-\u06D3\u06FA-\u06FF\uFB50-\uFDFF\uFE70-\uFEFC]")

# Characters stripped from a word's edges before comparing it with a word on
# the other side: brackets, quotes and sentence punctuation in both scripts.
_EDGE = "()[]{}<>\"'\u00AB\u00BB\u201C\u201D\u2018\u2019*_-\u2013\u2014\u2026/\\|"
_TRAIL_KEEP = ".,!?;:\u060C\u061F\u061B"  # . , ! ? ; : and Arabic ، ؟ ؛
_STRIP = _EDGE + _TRAIL_KEEP

# Digits are compared in one form: 0-9, Persian and Arabic-Indic all count as
# the same digit, so "H2O" in Franco matches "H٢O" in the cleaned Arabic.
_DIGITS_TO_ASCII = {
    **{0x0660 + d: str(d) for d in range(10)},
    **{0x06F0 + d: str(d) for d in range(10)},
}

# Arabic spelling variants count as the same word when looking for a copy:
# "ان" in Franco and "إن" in the Arabic text are one word written two ways.
# Alef forms become a bare alef, final yaa / taa marbuta are unified, and
# diacritics and the tatweel are dropped. Only the KEY is normalized; the text
# itself is never changed.
_ARABIC_KEY = {
    **{o: "\u0627" for o in (0x0622, 0x0623, 0x0625, 0x0671)},
    0x0649: "\u064A",
    0x0629: "\u0647",
    **{o: None for o in range(0x064B, 0x0653)},
    0x0640: None,
}

# How far apart (as a share of the line length) a word and its copy may be.
MAX_SHIFT = 0.25


def word_key(token: str) -> str:
    """
    The form a word is compared in: edges stripped, lowercased, digits unified.

    >>> word_key("(PDR).")
    'pdr'
    >>> word_key("\\u0625\\u0646") == word_key("\\u0627\\u0646")   # alef forms
    True
    >>> word_key("H\\u0662O") == word_key("h2o")
    True
    """
    return token.strip(_STRIP).lower().translate(_DIGITS_TO_ASCII).translate(_ARABIC_KEY)


def _leftover(token: str) -> str:
    """Sentence punctuation that followed the removed word, kept in place."""
    core = token.strip(_STRIP)
    if not core:
        return ""
    tail = token[token.rfind(core) + len(core):]
    return "".join(ch for ch in tail if ch in _TRAIL_KEEP)


def _rebuild(tokens: List[str], removed: List[bool]) -> str:
    """Join the kept tokens; a removed word's trailing punctuation sticks to the previous word."""
    out: List[str] = []
    for tok, gone in zip(tokens, removed):
        if not gone:
            out.append(tok)
            continue
        rest = _leftover(tok)
        if rest and out:
            out[-1] += rest
    return " ".join(out)


# A row whose Franco side is mostly Arabic script is not Arabizi at all: the
# Franco column was filled with Arabic text. On the full data the share is
# two-humped: 3.4% of rows are over 80% Arabic-script words, almost none sit
# between 20% and 80%, and ordinary rows are under 5% (a few copied words).
# Rows over this share are dropped whole (course note 2 allows it).
MOSTLY_ARABIC = 0.2


def arabic_share(franco_clean: str) -> float:
    """
    Share of Franco words that contain Arabic script.

    >>> arabic_share("ana ruht في el madrasa")
    0.2
    >>> arabic_share("")
    0.0
    """
    words = franco_clean.split()
    if not words:
        return 0.0
    return sum(1 for w in words if ARABIC_LETTER.search(w)) / len(words)


@dataclass
class CopyStats:
    """What remove_copied_words did to one row."""

    removed: int = 0            # words removed from EACH side
    franco_foreign_left: int = 0     # Arabic-script words still in Franco
    egyptian_foreign_left: int = 0   # Latin words still in the Arabic text


def _match(fr: List[str], eg: List[str], stats: CopyStats) -> Tuple[List[bool], List[bool]]:
    """Mark copied foreign words in two token lists; returns the removed flags."""
    fr_gone = [False] * len(fr)
    eg_gone = [False] * len(eg)
    n_fr, n_eg = max(len(fr), 1), max(len(eg), 1)

    # Every word on one side that is foreign there looks for its copy on the
    # other side: Arabic script in Franco, Latin letters in the Arabic text.
    jobs = [(i, fr, fr_gone, n_fr, eg, eg_gone, n_eg) for i, t in enumerate(fr) if ARABIC_LETTER.search(t)]
    jobs += [(j, eg, eg_gone, n_eg, fr, fr_gone, n_fr) for j, t in enumerate(eg) if LATIN_LETTER.search(t)]
    for i, src, src_gone, n_src, dst, dst_gone, n_dst in jobs:
        if src_gone[i]:
            continue
        key = word_key(src[i])
        if not key:
            continue
        best: Optional[int] = None
        best_shift = MAX_SHIFT
        for j, t in enumerate(dst):
            if dst_gone[j] or word_key(t) != key:
                continue
            shift = abs(i / n_src - j / n_dst)
            if shift <= best_shift:
                best, best_shift = j, shift
        if best is not None:
            src_gone[i] = dst_gone[best] = True
            stats.removed += 1

    stats.franco_foreign_left += sum(
        1 for t, g in zip(fr, fr_gone) if not g and ARABIC_LETTER.search(t))
    stats.egyptian_foreign_left += sum(
        1 for t, g in zip(eg, eg_gone) if not g and LATIN_LETTER.search(t))
    return fr_gone, eg_gone


def _lines_to_tokens(text: str) -> List[List[str]]:
    return [line.split(" ") if line else [] for line in text.split("\n")]


def _tokens_to_text(lines: List[List[str]], gone: List[List[bool]]) -> str:
    return "\n".join(_rebuild(toks, g) for toks, g in zip(lines, gone))


def remove_copied_words(franco_clean: str, egyptian: str) -> Tuple[str, str, CopyStats]:
    """
    Remove words that were copied unchanged between the two sides (rule P7).

    Lines are matched one to one when both sides have the same number of
    lines; otherwise a copy is looked for anywhere in the row. Either way
    every word stays on its own line, so line breaks and empty lines are kept
    exactly. Expects cleaned text (single spaces).

    Examples
    --------
    >>> fr, eg, s = remove_copied_words("ana ruht في el madrasa", "أنا روحت في المدرسة")
    >>> fr, eg, s.removed
    ('ana ruht el madrasa', 'أنا روحت المدرسة', 1)

    >>> fr, eg, s = remove_copied_words("el DNA (PDR) mohem.", "الـ DNA (PDR) مهم.")
    >>> fr, eg
    ('el mohem.', 'الـ مهم.')

    A broken word has no copy, so it stays and is counted:

    >>> fr, eg, s = remove_copied_words("felدرس dah", "في الدرس ده")
    >>> fr, s.franco_foreign_left
    ('felدرس dah', 1)

    Different line counts: the copy is found on another line, lines stay:

    >>> remove_copied_words("ana\\n\\nDNA kwayes", "أنا DNA\\nكويس")[:2]
    ('ana\\n\\nkwayes', 'أنا\\nكويس')
    """
    stats = CopyStats()
    if not (ARABIC_LETTER.search(franco_clean) or LATIN_LETTER.search(egyptian)):
        return franco_clean, egyptian, stats
    fr_lines = _lines_to_tokens(franco_clean)
    eg_lines = _lines_to_tokens(egyptian)
    if len(fr_lines) == len(eg_lines):
        pairs = [_match(f, e, stats) for f, e in zip(fr_lines, eg_lines)]
        fr_gone = [p[0] for p in pairs]
        eg_gone = [p[1] for p in pairs]
    else:
        # Match over the whole row, then cut the flags back into lines.
        flat_fr = [t for line in fr_lines for t in line]
        flat_eg = [t for line in eg_lines for t in line]
        f_flags, e_flags = _match(flat_fr, flat_eg, stats)
        fr_gone, eg_gone = [], []
        k = 0
        for line in fr_lines:
            fr_gone.append(f_flags[k:k + len(line)])
            k += len(line)
        k = 0
        for line in eg_lines:
            eg_gone.append(e_flags[k:k + len(line)])
            k += len(line)
    if stats.removed == 0:
        return franco_clean, egyptian, stats
    return _tokens_to_text(fr_lines, fr_gone), _tokens_to_text(eg_lines, eg_gone), stats


# ---------------------------------------------------------------------------
# Sentence-pair filter (training chunks)
# ---------------------------------------------------------------------------

NOISE_FOREIGN = "foreign word left"
NOISE_NUMBER_WORDS = "number written as words"

# A Franco word that is only a number: 4, 2024, 3.5, 12:30. Digits inside a
# word (3ayza, 7elw) are letters, not numbers.
_NUMBER_TOKEN = re.compile(r"(?:^|\s)[(\[]?\d+(?:[.,:/-]\d+)*[)\].,!?;:]*(?=\s|$)")
_ANY_DIGIT = re.compile(r"[0-9\u0660-\u0669\u06F0-\u06F9]")


def noise_reason(franco_piece: str, egyptian_piece: str) -> Optional[str]:
    """
    Why an aligned (Franco, Arabic) piece should not be trained on, or None.

    >>> noise_reason("ana gay", "أنا جاي") is None
    True
    >>> noise_reason("felدرس dah", "في الدرس ده")
    'foreign word left'
    >>> noise_reason("ba2alhom 4 ayam", "بقالهم أربع أيام")
    'number written as words'
    >>> noise_reason("sana 2024", "سنة \\u0662\\u0660\\u0662\\u0664") is None
    True
    """
    if ARABIC_LETTER.search(franco_piece) or LATIN_LETTER.search(egyptian_piece):
        return NOISE_FOREIGN
    if _NUMBER_TOKEN.search(franco_piece) and not _ANY_DIGIT.search(egyptian_piece):
        return NOISE_NUMBER_WORDS
    return None


# Number values, for the test-like check: every Franco number must appear
# with the same value in the answer, as often as in the Franco. Separators and
# digit scripts are ignored ("1,250,000" = "\u0661\u060c\u0662..."), so "4 5" against
# "\u0664 \u0648\u062e\u0645\u0633\u0629" (4, then five as a word) is caught.
_ANSWER_NUMBER = re.compile(r"[0-9\u0660-\u0669\u06F0-\u06F9]+(?:[.,:/\-\u060C\u066B][0-9\u0660-\u0669\u06F0-\u06F9]+)*")
_TO_ASCII_DIGIT = {**{0x0660 + d: str(d) for d in range(10)}, **{0x06F0 + d: str(d) for d in range(10)}}


# The Franco side of the value check: a whole number token, also with a
# percent sign (50%). Separate from _NUMBER_TOKEN, which the frozen chunk
# stage uses and must not change.
_FRANCO_NUMBER = re.compile(r"(?:^|(?<=\s))[(\[]?\d+(?:[.,:/-]\d+)*%?(?=[)\].,!?;:]*(?:\s|$))")


def _value(number: str) -> str:
    """
    The value of a number as text: digits in one script, grouping commas
    dropped, the decimal point and : / - kept, a percent sign ignored
    (3.75 and 375 differ; 1,250,000 equals its Arabic-comma form).
    """
    s = number.translate(_TO_ASCII_DIGIT).replace(chr(0x066B), ".").replace(chr(0x060C), ",")
    s = s.strip(" ([!?;)]").rstrip("%" + chr(0x066A)).strip(".,:")
    return s.replace(",", "")


def numbers_missing(franco: str, answer: str) -> "Counter":
    """
    Franco number values that the answer does not contain (with counts).

    >>> sorted(numbers_missing("4 5", "\u0664 \u0648\u062e\u0645\u0633\u0629").elements())
    ['5']
    >>> numbers_missing("1,250,000 w 3.75", "\u0661\u060c\u0662\u0665\u0660\u060c\u0660\u0660\u0660 \u0648 \u0663.\u0667\u0665")
    Counter()
    """
    fr = Counter(_value(m.group()) for m in _FRANCO_NUMBER.finditer(franco))
    ans = Counter(_value(m.group()) for m in _ANSWER_NUMBER.finditer(answer))
    return fr - ans


# ---------------------------------------------------------------------------
# Test-like dev rows (Project FAQ, 2026-12-13)
# ---------------------------------------------------------------------------
# The FAQ says the hidden test set has no Latin words left in the Arabic (Q1),
# no Arabic words in the Franco (Q2), and every Franco number written with
# digits in the Arabic (Q5). The dev rows that still break one of these rules
# cannot occur in the test, so the "test-like" dev score leaves them out. It
# is reported NEXT TO the official full-dev score (INTERFACES.md §8.1), never
# instead of it.

TEST_LIKE_LATIN = "Latin word in the answer (FAQ Q1)"
TEST_LIKE_ARABIC = "Arabic script in the Franco (FAQ Q2)"
TEST_LIKE_NUMBER = "number written as words (FAQ Q5)"


def faq_exclusion_reason(franco_clean: str, reference: str) -> Optional[str]:
    """
    Why a dev row could not occur in the test set, or None if it could.

    `reference` is the answer as stored (digits are compared in any form).
    The number check pairs lines when both sides have the same number of
    non-empty lines, otherwise it looks at the whole row.

    >>> faq_exclusion_reason("ana gay", "أنا جاي") is None
    True
    >>> faq_exclusion_reason("el DNA", "الـ DNA")
    'Latin word in the answer (FAQ Q1)'
    >>> faq_exclusion_reason("felدرس dah", "في الدرس ده")
    'Arabic script in the Franco (FAQ Q2)'
    >>> faq_exclusion_reason("ah, tamam، 3adaً", "آه، تمام، عادةً") is None   # Arabic comma, tanween
    True
    >>> faq_exclusion_reason("ba2alhom 4 ayam", "بقالهم أربع أيام")
    'number written as words (FAQ Q5)'
    >>> faq_exclusion_reason("sana 2024\\nfe 4 ayam", "سنة 2024\\nفي 4 أيام") is None
    True
    """
    if LATIN_LETTER.search(reference):
        return TEST_LIKE_LATIN
    if ARABIC_WORD_LETTER.search(franco_clean):
        return TEST_LIKE_ARABIC
    fr_lines = [l for l in franco_clean.split("\n") if l.strip()]
    eg_lines = [l for l in reference.split("\n") if l.strip()]
    pairs = zip(fr_lines, eg_lines) if len(fr_lines) == len(eg_lines) else [(franco_clean, reference)]
    for f, e in pairs:
        if numbers_missing(f, e):
            return TEST_LIKE_NUMBER
    return None


# ---------------------------------------------------------------------------
# Matched-structure dev rows (TA answers, 2026-12-13)
# ---------------------------------------------------------------------------
# The TA confirmed that in the test set the content corresponds line by line
# and blank lines match exactly. Dev rows whose two sides have a different
# line layout (often: the answer has text with no Franco counterpart) cannot
# occur in the test. This view keeps the rows that could: same blank-line
# pattern, no Arabic letter in the Franco, no Latin word in the answer.
# Digit-only tokens are NOT checked here, because the TA confirmed they can
# be Arabizi words (72 = haq).


def line_mask(text: str) -> List[bool]:
    """True for each line with content, False for each blank line (all kept)."""
    return [bool(line.strip()) for line in text.split("\n")]


def structure_matches(franco_clean: str, reference: str) -> bool:
    """
    Could this dev row occur in the test set, line layout included?

    >>> structure_matches("ana\\n\\ngay", "أنا\\n\\nجاي")
    True
    >>> structure_matches("ana\\ngay", "أنا\\n\\nجاي")          # blank line only in the answer
    False
    >>> structure_matches("lyh 72 fiha", "ليه حق فيها")         # a digit word is allowed
    True
    >>> structure_matches("el DNA", "الـ DNA")
    False
    """
    return (line_mask(franco_clean) == line_mask(reference)
            and not ARABIC_WORD_LETTER.search(franco_clean)
            and not LATIN_LETTER.search(reference))
