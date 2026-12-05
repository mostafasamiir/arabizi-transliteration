"""
The shared cleaning function (INTERFACES.md §4) and the row filter.

Two jobs live here:

1. Text cleaning, one string at a time
   - clean_franco(text):   rules P1 + P2 + P3 on the Franco input
   - clean_egyptian(text): whitespace clean-up only on the Arabic target

   Training, evaluation, test prediction and the demo MUST all call
   clean_franco(), so the model always sees input cleaned the same way.

2. Row filtering, over the whole dataset (data pipeline only)
   - RowFilter drops rows whose text is empty after cleaning and exact
     duplicate pairs, and remembers which IDs it dropped and why.

What the cleaning does NOT do (rule P4): no lowercasing, no digit removal,
no squashing of repeated letters, no punctuation splitting, no emoji or URL
removal, no diacritic removal, no alef / yaa normalization, no Unicode
normalization. Each of those would either delete information the model needs
(3, 2, 7 are letters in Arabizi) or change the Arabic reference the score is
computed against.

    Franco  "﻿Ana  3ayza\taroo7 ‏el gam3a ’ \r\nbokra"
        P1  remove invisible characters   → "Ana  3ayza\taroo7 el gam3a ’ \r\nbokra"
        P2  tabs/NBSP → space, ’ → '      → "Ana  3ayza aroo7 el gam3a ' \r\nbokra"
        P3  line breaks, spaces per line  → "Ana 3ayza aroo7 el gam3a '\nbokra"
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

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
# (U+200C). They are part of emoji sequences (👨‍👩‍👧) and of letter shaping;
# the target keeps them, so the model must be able to copy them.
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

# The Arabic side gets whitespace clean-up only: tabs (144 in the target) and
# no-break spaces (444) become spaces. Nothing else changes, because the
# hidden reference is scored exactly as written.
_EGYPTIAN_TABLE: Dict[int, str] = dict(SPACE_TABLE)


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
    text = text.translate(_FRANCO_TABLE)
    text = unify_line_breaks(text)
    return normalize_spaces(text)


def clean_egyptian(text) -> str:
    """
    Whitespace clean-up of the Arabic target (training data only).

    Tabs and no-break spaces become spaces, line breaks are unified, and
    spaces are collapsed and trimmed inside each line. Letters, diacritics,
    Latin words, digits, emojis and invisible marks are left exactly as they
    are.

    Examples
    --------
    >>> clean_egyptian("  أنا   عايزة\\tأروح  ")
    'أنا عايزة أروح'
    >>> clean_egyptian("جداً\\u200f")          # diacritics and marks are kept
    'جداً\\u200f'
    >>> clean_egyptian(None)
    ''
    """
    if not isinstance(text, str):
        return ""
    text = text.translate(_EGYPTIAN_TABLE)
    text = unify_line_breaks(text)
    return normalize_spaces(text)


# ---------------------------------------------------------------------------
# Row filtering
# ---------------------------------------------------------------------------

DROP_EMPTY = "empty text"
DROP_DUPLICATE = "duplicate pair"


@dataclass
class RowFilter:
    """
    Decides which rows of the dataset are kept, batch after batch.

    A row is dropped when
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
    {'empty text': [2], 'duplicate pair': [3]}
    """

    dropped: Dict[str, List[int]] = field(
        default_factory=lambda: {DROP_EMPTY: [], DROP_DUPLICATE: []}
    )
    _seen: set = field(default_factory=set, repr=False)

    def keep_mask(
        self,
        ids: Sequence[int],
        franco_clean: Sequence[str],
        egyptian_clean: Sequence[str],
    ) -> List[bool]:
        """
        Return one True (keep) / False (drop) per row of the batch, and record
        the dropped IDs in self.dropped.
        """
        mask = []
        for row_id, fr, eg in zip(ids, franco_clean, egyptian_clean):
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
