"""
The shared cleaning function (INTERFACES.md §4) and the row filter.

Two jobs live here:

1. Text cleaning, one string at a time
   - clean_franco(text):   rules P1 + P2 + P3 + P5 on the Franco input
   - clean_egyptian(text): rules P3 + P5 + P6 on the Arabic target

   Training, evaluation, test prediction and the demo MUST all call
   clean_franco(), so the model always sees input cleaned the same way.

2. Row filtering, over the whole dataset (data pipeline only)
   - RowFilter drops rows whose text is empty after cleaning and exact
     duplicate pairs, and remembers which IDs it dropped and why.

Rules added after the course notes (2026-12-09):
   P5  emoji are removed from both sides (the test set has none)
   P6  digits on the ARABIC side become Arabic-Indic: 0-9 and Persian
       digits become the digits U+0660..U+0669, because the test answers write
       numbers that way. Franco digits are never touched: 3, 2, 7 are letters.

What the cleaning does NOT do (rule P4): no lowercasing, no digit removal,
no squashing of repeated letters, no punctuation splitting, no URL removal,
no diacritic removal, no alef / yaa normalization, no Unicode normalization.
Each of those would either delete information the model needs or change the
Arabic reference the score is computed against.

Removing copied foreign words (rule P7) needs both texts of a row, so it is
not here: see src/preprocessing/noise.py.

    Franco  "﻿Ana  3ayza\taroo7 ‏el gam3a ’ \r\nbokra"
        P1  remove invisible characters   → "Ana  3ayza\taroo7 el gam3a ’ \r\nbokra"
        P2  tabs/NBSP → space, ’ → '      → "Ana  3ayza aroo7 el gam3a ' \r\nbokra"
        P3  line breaks, spaces per line  → "Ana 3ayza aroo7 el gam3a '\nbokra"
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from src.preprocessing.normalizer import SPACE_TABLE, normalize_spaces, unify_line_breaks

# ---------------------------------------------------------------------------
# P1: invisible characters (Franco only)
# ---------------------------------------------------------------------------
# Counts on the full dataset, Franco side: RLE 262, PDF 218, RLM 114, LRM 53,
# Arabic letter mark 20, zero-width space 3, LRE / LRI / PDI 2 each.
# They have no width, carry no sound, and differ between keyboards, so they
# only add noise to the input.
#
# Kept on purpose: the zero-width JOINER (U+200D, 24 in Franco) and NON-JOINER
# (U+200C) are part of letter shaping. A joiner inside an emoji sequence is
# removed together with the emoji by rule P5.
INVISIBLE_CHARS = (
    "​"      # zero-width space
    "‎"      # left-to-right mark
    "‏"      # right-to-left mark
    "‪‫‬‭‮"  # LRE, RLE, PDF, LRO, RLO
    "⁠"      # word joiner
    "⁦⁧⁨⁩"        # LRI, RLI, FSI, PDI
    "﻿"      # byte-order mark / zero-width no-break space
    "­"      # soft hyphen
    "؜"      # Arabic letter mark
)

# ---------------------------------------------------------------------------
# P2: apostrophe variants (Franco only)
# ---------------------------------------------------------------------------
# In Arabizi the apostrophe is a letter modifier (3' = غ, 7' = خ), and people
# type whichever variant their keyboard gives. Counts in a 5% sample:
# ' 364,871 · ’ 5,209 · ‘ ` ´ under 100 each.
APOSTROPHE_VARIANTS = "’‘`´"  # ’ ‘ ` ´

# One translation table for P1 + P2 on the Franco side, so each string is
# walked once by str.translate (fast, in C).
_FRANCO_TABLE: Dict[int, "str | None"] = {
    **{ord(c): None for c in INVISIBLE_CHARS},
    **SPACE_TABLE,
    **{ord(c): "'" for c in APOSTROPHE_VARIANTS},
}



# ---------------------------------------------------------------------------
# P5: emoji (both sides)
# ---------------------------------------------------------------------------
# 7,184 rows (1.3%) contain emoji. Covered: the pictograph planes
# U+1F000..U+1FAFF (faces, flags, skin tones), misc symbols and dingbats
# U+2600..U+27BF (except the stars U+2605/U+2606, which are text symbols),
# U+2B00..U+2BFF stars/arrows used as emoji, and the joiners that glue an
# emoji sequence together: variation selector U+FE0F, keycap U+20E3 and a
# zero-width joiner U+200D next to an emoji. Arrows (U+2190..U+21FF) are
# punctuation in this data, so they stay.
_EMOJI_CHAR = (
    "[\U0001F000-\U0001FAFF\u2600-\u2604\u2607-\u27BF\u2B00-\u2BFF]"
)
EMOJI = re.compile(
    "(?:\u200D?" + _EMOJI_CHAR + "[\uFE0F\u20E3]?)+\u200D?|[\uFE0F\u20E3]"
)


def remove_emoji(text: str) -> str:
    """
    Remove emoji characters and emoji sequences (rule P5).

    Spaces are not touched here; the cleaning functions collapse them after.

    >>> remove_emoji("tamam \U0001F60A\U0001F60A")
    'tamam '
    >>> remove_emoji("masr \U0001F1EA\U0001F1EC!")
    'masr !'
    >>> remove_emoji("a \u2192 b \u2605")          # arrows and stars stay
    'a \u2192 b \u2605'
    """
    return EMOJI.sub("", text)


# ---------------------------------------------------------------------------
# P6: Arabic-Indic digits (Arabic side only)
# ---------------------------------------------------------------------------
# 66.6% of target rows write numbers with 0-9, 11.8% with the Arabic-Indic
# digits, 13 rows with Persian digits. The test answers use Arabic-Indic.
ARABIC_DIGITS = "".join(chr(0x0660 + d) for d in range(10))
_DIGIT_TABLE: Dict[int, str] = {
    **{ord(str(d)): ARABIC_DIGITS[d] for d in range(10)},
    **{0x06F0 + d: ARABIC_DIGITS[d] for d in range(10)},
}


# Project FAQ (Q5, Q6, 2026-12-13): in the test answers , ? ; % are always
# written in their Arabic forms, also the comma inside a number (1,250,000
# keeps its separators as Arabic commas). The decimal dot and quotation marks
# stay as they are. On dev, % appears in 11% of answers and a comma inside a
# number in 6%.
ARABIC_SYMBOLS: Dict[int, str] = {
    ord(","): chr(0x060C),   # Arabic comma
    ord("?"): chr(0x061F),   # Arabic question mark
    ord(";"): chr(0x061B),   # Arabic semicolon
    ord("%"): chr(0x066A),   # Arabic percent sign
}
_OUTPUT_TABLE: Dict[int, str] = {**_DIGIT_TABLE, **ARABIC_SYMBOLS}


def to_arabic_digits(text: str) -> str:
    """
    Write digits and the symbols , ? ; % the way the test answers do (rule P6).

    0-9 and Persian digits become Arabic-Indic digits; , ? ; % become their
    Arabic forms (Project FAQ Q5, Q6). The decimal dot and quotes stay.

    Use it on Arabic text only: model outputs before they are scored or
    submitted, and dev answers inside the metrics. Never on Franco input.
    The data pipeline (clean_egyptian) converts digits only, so the training
    data did not change when the symbols were added.

    >>> to_arabic_digits("2024") == "".join(chr(0x0660 + d) for d in (2, 0, 2, 4))
    True
    >>> to_arabic_digits("50%, 3.75?") == "".join(map(chr, (0x665, 0x660, 0x66A, 0x60C, 0x20,
    ...                                                      0x663, 0x2E, 0x667, 0x665, 0x61F)))
    True
    """
    return text.translate(_OUTPUT_TABLE)


# The Arabic side: tabs (144 in the target) and no-break spaces (444) become
# spaces (P3), digits become Arabic-Indic (P6). Letters are never changed,
# because the hidden reference is scored exactly as written.
_EGYPTIAN_TABLE: Dict[int, str] = {**SPACE_TABLE, **_DIGIT_TABLE}


def clean_franco(text) -> str:
    """
    THE shared cleaning function: one raw Franco string → one cleaned string.

    Deterministic and never fails: anything that is not a string (None, a
    NaN float from pandas) becomes "". Line breaks and empty lines are kept.

    Examples
    --------
    >>> clean_franco("  Ana   3ayza\\taroo7 el gam3a  ")
    'Ana 3ayza aroo7 el gam3a'

    Case, digits, punctuation and repeated letters survive:

    >>> clean_franco("ENTA 3amel eh?? gedaaan 7elw!!")
    'ENTA 3amel eh?? gedaaan 7elw!!'

    Invisible marks disappear and curly apostrophes become straight:

    >>> clean_franco("\\u200fsha3’er")
    "sha3'er"

    Line breaks are kept, Windows ones are unified, spaces next to them go:

    >>> clean_franco("satr 1 \\r\\n\\r\\n  satr 2")
    'satr 1\\n\\nsatr 2'

    >>> clean_franco(None)
    ''
    """
    if not isinstance(text, str):
        return ""
    text = remove_emoji(text.translate(_FRANCO_TABLE))
    text = unify_line_breaks(text)
    return normalize_spaces(text)


def clean_egyptian(text) -> str:
    """
    Clean the Arabic target (training and dev data).

    Tabs and no-break spaces become spaces, line breaks are unified, and
    spaces are collapsed and trimmed inside each line (P3); emoji are removed
    (P5); digits become Arabic-Indic (P6). Letters, diacritics, Latin words
    and invisible marks are left exactly as they are.

    Examples
    --------
    >>> clean_egyptian("  أنا   عايزة\\tأروح  ")
    'أنا عايزة أروح'
    >>> clean_egyptian("جداً\\u200f")          # diacritics and marks are kept
    'جداً\\u200f'
    >>> clean_egyptian("سنة 2024 \U0001F60A") == "سنة \u0662\u0660\u0662\u0664"
    True
    >>> clean_egyptian(None)
    ''
    """
    if not isinstance(text, str):
        return ""
    text = remove_emoji(text.translate(_EGYPTIAN_TABLE))
    text = unify_line_breaks(text)
    return normalize_spaces(text)


# ---------------------------------------------------------------------------
# Row filtering
# ---------------------------------------------------------------------------

DROP_EMPTY = "empty text"
DROP_DUPLICATE = "duplicate pair"
DROP_MOSTLY_ARABIC = "Franco mostly Arabic script"


@dataclass
class RowFilter:
    """
    Decides which rows of the dataset are kept, batch after batch.

    A row is dropped when
      - the caller marked its Franco side as mostly Arabic script
        ("Franco mostly Arabic script", see noise.MOSTLY_ARABIC), or
      - its cleaned Franco or cleaned Arabic text is empty ("empty text"), or
      - the same (cleaned Franco, cleaned Arabic) pair was already seen in an
        earlier row ("duplicate pair"); the FIRST copy is kept.

    The filter remembers a 16-byte hash of every pair it kept, so duplicates
    are found across batches (542,947 rows → about 40 MB of hashes).

    Rows that share the same Franco text but have a different Arabic text are
    NOT dropped: both translations are real data. The splitter keeps such rows
    on the same side of the train/dev split instead.

    Example
    -------
    >>> f = RowFilter()
    >>> f.keep_mask([1, 2, 3, 4], ["ana", "", "ana", "enta"], ["أنا", "ب", "أنا", "أنت"])
    [True, False, False, True]
    >>> f.dropped
    {'Franco mostly Arabic script': [], 'empty text': [2], 'duplicate pair': [3]}
    """

    dropped: Dict[str, List[int]] = field(
        default_factory=lambda: {DROP_MOSTLY_ARABIC: [], DROP_EMPTY: [], DROP_DUPLICATE: []}
    )
    _seen: set = field(default_factory=set, repr=False)

    def keep_mask(
        self,
        ids: Sequence[int],
        franco_clean: Sequence[str],
        egyptian_clean: Sequence[str],
        mostly_arabic: Optional[Sequence[bool]] = None,
    ) -> List[bool]:
        """
        Return one True (keep) / False (drop) per row of the batch, and record
        the dropped IDs in self.dropped.
        """
        mask = []
        flags = mostly_arabic if mostly_arabic is not None else [False] * len(ids)
        for row_id, fr, eg, arabic in zip(ids, franco_clean, egyptian_clean, flags):
            if arabic:
                self.dropped[DROP_MOSTLY_ARABIC].append(row_id)
                mask.append(False)
                continue
            if not fr or not eg:
                self.dropped[DROP_EMPTY].append(row_id)
                mask.append(False)
                continue
            # "\x00" cannot appear in either text, so ("ab", "c") and
            # ("a", "bc") hash differently.
            key = hashlib.md5(f"{fr}\x00{eg}".encode("utf-8")).digest()
            if key in self._seen:
                self.dropped[DROP_DUPLICATE].append(row_id)
                mask.append(False)
                continue
            self._seen.add(key)
            mask.append(True)
        return mask

    @property
    def n_dropped(self) -> int:
        """Total number of rows dropped so far, for any reason."""
        return sum(len(v) for v in self.dropped.values())
