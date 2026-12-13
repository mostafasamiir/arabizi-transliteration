"""Lossless character and lightweight word tokenizers.

Character tokenization follows Unicode code points (Lecture 1, pp. 20–24).
The optional word clitic splitter is a heuristic for exploratory word-level
features; it is deliberately not used by the character models.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List


def tokenize_chars(text: str) -> List[str]:
    """Return the Unicode code points in *text* without normalization."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    return list(text)


def detokenize_chars(tokens: List[str]) -> str:
    """Inverse of :func:`tokenize_chars` before vocabulary mapping."""
    if any(not isinstance(token, str) or len(token) != 1 for token in tokens):
        raise ValueError("character tokens must each contain one Unicode code point")
    return "".join(tokens)


@dataclass(frozen=True)
class WordToken:
    """A whitespace-delimited token and its half-open source character span."""

    text: str
    start: int
    end: int


_WORD_RE = re.compile(r"\S+", flags=re.UNICODE)
_CLITIC_PREFIXES = ("el", "w", "l", "b")


def _split_one(token: WordToken, min_stem_chars: int) -> List[WordToken]:
    """Apply conservative deterministic clitic heuristics to one token.

    ``el`` is treated as a prefix when a nonempty stem remains. Single-letter
    ``w/l/b`` prefixes are split only before ``el`` or an Arabizi digit. This
    avoids many false splits in English words (``welcome``, ``blue``), while
    still handling common forms such as ``wel2amar`` and ``b2estekhdam``.
    It can miss valid clitics and can still split an unrelated digit-bearing
    token; callers can disable it with ``split_clitics=False``.
    """
    lowered = token.text.lower()
    for prefix in _CLITIC_PREFIXES:  # longest prefix first
        if not lowered.startswith(prefix):
            continue
        rest = token.text[len(prefix):]
        if len(rest) < min_stem_chars:
            continue
        followed_by_el = (rest.lower().startswith("el") and len(rest) > 2 and
                          (rest[2].isdigit() or rest[2] in "-_'"))
        if prefix in {"w", "l", "b"} and not (
            followed_by_el or (rest and rest[0].isdigit())
        ):
            continue
        head = WordToken(token.text[:len(prefix)], token.start, token.start + len(prefix))
        tail = WordToken(rest, token.start + len(prefix), token.end)
        # A single-letter clitic followed by el may itself precede a stem.
        if prefix != "el" and followed_by_el:
            return [head, WordToken("el", tail.start, tail.start + 2),
                    WordToken(tail.text[2:], tail.start + 2, tail.end)]
        return [head, tail]
    return [token]


def tokenize_word_spans(
    text: str, *, split_clitics: bool = False, min_stem_chars: int = 2
) -> List[WordToken]:
    """Tokenize non-whitespace runs, retaining exact offsets.

    Punctuation remains attached to its run so joining tokens is never
    mistaken for reconstructing the original text. Clitic splitting is
    optional and uses a documented heuristic, not a learned lexicon.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    if min_stem_chars < 1:
        raise ValueError("min_stem_chars must be positive")
    words = [WordToken(m.group(), m.start(), m.end()) for m in _WORD_RE.finditer(text)]
    if split_clitics:
        result: List[WordToken] = []
        for word in words:
            result.extend(_split_one(word, min_stem_chars))
        return result
    return words


def tokenize_words(
    text: str, *, split_clitics: bool = False, min_stem_chars: int = 2
) -> List[str]:
    """Return whitespace tokens, optionally split by the clitic heuristic."""
    return [t.text for t in tokenize_word_spans(
        text, split_clitics=split_clitics, min_stem_chars=min_stem_chars
    )]


# Explicit aliases make the common tokenizer names easy to discover.
character_tokenize = tokenize_chars
word_tokenize = tokenize_words
