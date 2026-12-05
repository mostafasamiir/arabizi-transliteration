"""
Whitespace rules shared by the Franco input and the Arabic target.

This file holds rule P3 of INTERFACES.md §4 (plus the line-break and
space-variant clean-up that P3 needs) and the optional lowercasing used only
by the ablation. It changes WHITESPACE ONLY: letters, digits, punctuation,
diacritics and emojis are never touched here.

    "  ana   3ayza \r\n  aroo7 el gam3a  "
        │ unify_line_breaks   →  "\r\n" becomes "\n"
        │ (space variants)    →  NBSP / tab become " "   (done by the caller's
        │                                                  translation table)
        │ normalize_spaces    →  collapse, trim every line
        ▼
    "ana 3ayza\naroo7 el gam3a"

Line breaks are KEPT, and so are empty lines: the chunker needs them, and the
predictor copies empty Franco lines into the output (INTERFACES.md §3.4).
"""

from __future__ import annotations

import re

# Characters that act like a normal space. Measured on the full dataset
# (raw.parquet): tab 92 Franco / 144 Arabic, no-break space 132 / 444, en
# space 1 / 0, thin space 1 / 0. The others never appear but are cheap to
# cover, in case test.csv was typed somewhere else.
SPACE_VARIANTS = (
    "\t"          # tab
    "\u000b"      # vertical tab
    "\u000c"      # form feed
    " "      # no-break space
    " "      # ogham space mark
    "           "  # en/em/thin... spaces
    " "      # narrow no-break space
    " "      # medium mathematical space
    "　"      # ideographic space
)

# Every space variant → one normal space. Callers merge this into their own
# str.translate() table so the text is walked only once.
SPACE_TABLE = {ord(c): " " for c in SPACE_VARIANTS}

# Line separators other than "\n". None appear in dataset.csv (0 "\r"
# inside fields), but test.csv may have been saved with Windows line endings
# inside its quoted fields.
_OTHER_LINE_BREAKS = re.compile("\r\n|[\r\u0085\u2028\u2029]")

# Two or more spaces in a row.
_MULTI_SPACE = re.compile(" {2,}")

# Spaces touching a line break, on either side: "ana \n  enta" → "ana\nenta".
_SPACE_AROUND_NEWLINE = re.compile(" *\n *")


def unify_line_breaks(text: str) -> str:
    """
    Turn every kind of line break into a single "\\n".

    Examples
    --------
    >>> unify_line_breaks("ana\\r\\nenta\\rhowa")
    'ana\\nenta\\nhowa'
    >>> unify_line_breaks("no breaks")
    'no breaks'
    """
    if "\r" not in text and "\u0085" not in text and "\u2028" not in text and "\u2029" not in text:
        return text  # fast path: true for every row of dataset.csv
    return _OTHER_LINE_BREAKS.sub("\n", text)


def normalize_spaces(text: str) -> str:
    """
    Rule P3: inside each line, collapse repeated spaces into one and trim
    both ends of the line. Line breaks and empty lines are kept.

    Only the normal space " " is handled; turn tabs and other space variants
    into " " first (see SPACE_TABLE).

    Examples
    --------
    >>> normalize_spaces("  ana   3ayza  ")
    'ana 3ayza'
    >>> normalize_spaces("ana  \\n   enta ")
    'ana\\nenta'

    Empty lines (and lines of spaces only) stay as empty lines:

    >>> normalize_spaces("para 1\\n   \\n\\npara 2\\n")
    'para 1\\n\\n\\npara 2\\n'
    """
    text = _MULTI_SPACE.sub(" ", text)
    text = _SPACE_AROUND_NEWLINE.sub("\n", text)
    # The first and last line have only one neighbour line break, so their
    # outer ends are trimmed here.
    return text.strip(" ")


def lowercase(text: str) -> str:
    """
    The lowercasing ablation (INTERFACES.md §4). NOT part of the shared
    cleaning: the team keeps case unless the ablation lowers dev CER by more
    than 0.002.

    Arabic letters, digits and punctuation have no case and do not change.

    Examples
    --------
    >>> lowercase("Ana Fe CAIRO, 3ayza A7MED")
    'ana fe cairo, 3ayza a7med'
    >>> lowercase("أنا Ahmed")
    'أنا ahmed'
    """
    return text.lower()
