"""
Chunking (INTERFACES.md §3.4): cut rows into pieces of at most 256 Franco
characters, align them with the Arabic for training, and join predicted
chunks back into full rows.

Three jobs
----------
1. split_row(franco_clean)            training, dev, test, demo
       lines → sentences → (long sentences → clauses → words)
             → packs of ≤ 256 characters (never across a line)
       Returns a RowPlan: the chunks plus what is needed to rebuild the row.

2. align_row(franco_clean, egyptian)  training data only
       pairs non-empty lines, then sentences inside line pairs, then the
       clauses of over-long sentence pairs; packs by the Franco length and
       drops noisy chunks. Returns (Franco, Arabic) chunk pairs and the
       reasons anything was dropped.

3. join_row(plan, outputs)            predictor (Member 4)
       glues one output per chunk back into a row: chunks of a line joined
       with a space (or nothing after a mid-word cut), lines with "\\n", and
       empty lines put back in their original positions.

Guarantee (tested on every dev row):
    join_row(plan, [c.text for c in plan.chunks]) == franco_clean

Two rule switches (configs/base.yaml → chunking), both on by default
--------------------------------------------------------------------
closers      A sentence also ends when . ! ? ؟ are followed by up to two
             closing quotes / brackets and then a space:
                 'kelma madrasa?" "sa7, 7ot'  →  'kelma madrasa?"' | '"sa7, 7ot'
comma_split  A sentence longer than 256 characters is cut at commas (, or ،)
             before falling back to word boundaries. In training, a long
             sentence pair is paired clause by clause when both sides have the
             same number of commas, instead of being dropped.

Example (dev row ID 5860, 1,191 characters)
-------------------------------------------
    line 0: sentences 32 · 90 · 126 · 166  → chunks 250 · 166
    line 1: empty                          → kept aside, put back on join
    line 2: sentences 97 · 160 · 49        → chunks 97 · 210
    ...
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from src.preprocessing.noise import noise_reason

MAX_CHARS = 256
NOISE_RANGE = (0.6, 1.2)

# Sentence ends: . ! ? and the Arabic question mark (U+061F). The text is
# already cleaned (single spaces), so splitting at that one space and
# re-joining with one space gives the line back exactly.
_END = r"[.!?؟]"
# Closing quotes / brackets allowed between the punctuation and the space:
# " ' ” ’ » ) ]
_CLOSE = r"[\"'”’»)\]]"
_SENTENCE_PLAIN = re.compile(rf"(?<={_END}) ")
# Python look-behinds must have a fixed width, so the 0, 1 and 2 closer cases
# are three alternatives.
_SENTENCE_CLOSERS = re.compile(
    rf"(?<={_END}) |(?<={_END}{_CLOSE}) |(?<={_END}{_CLOSE}{_CLOSE}) "
)
# Clause ends: the Latin comma and the Arabic comma (U+060C).
_CLAUSE_END = re.compile(r"(?<=[,،]) ")

SPACE = " "
NO_SPACE = ""


@dataclass
class Chunk:
    """
    One model input.

    Attributes
    ----------
    line : int
        Index of the line it came from (counting empty lines too).
    text : str
        The Franco text, at most MAX_CHARS characters.
    sep : str
        What goes between this chunk and the NEXT chunk of the same line when
        joining: " " normally, "" when a single over-long word was cut in two.
        Ignored for the last chunk of a line.
    """

    line: int
    text: str
    sep: str = SPACE


@dataclass
class RowPlan:
    """
    How one row was cut, so it can be rebuilt.

    n_lines counts every line, empty ones included; lines that have no chunk
    are rebuilt as empty lines.
    """

    n_lines: int
    chunks: List[Chunk] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Splitting helpers
# ---------------------------------------------------------------------------

def split_sentences(line: str, closers: bool = True) -> List[str]:
    """
    Cut a cleaned line into sentences after . ! ? ؟ followed by a space
    (with closers=True, also when up to two closing quotes / brackets sit
    between the punctuation and the space).

    Examples
    --------
    >>> split_sentences("ana gay. enta fein? tamam")
    ['ana gay.', 'enta fein?', 'tamam']
    >>> split_sentences("3.5 kilo... w 7.2")       # no space after the dot → no cut
    ['3.5 kilo...', 'w 7.2']
    >>> split_sentences('kelma "madrasa?" "sa7, 7ot"')
    ['kelma "madrasa?"', '"sa7, 7ot"']
    >>> split_sentences('kelma "madrasa?" "sa7, 7ot"', closers=False)
    ['kelma "madrasa?" "sa7, 7ot"']
    """
    return (_SENTENCE_CLOSERS if closers else _SENTENCE_PLAIN).split(line)


def split_clauses(sentence: str) -> List[str]:
    """
    Cut a sentence after every comma (, or ،) followed by a space.

    >>> split_clauses("ana gay, bs mesh delwa2ty, ba3d shwaya")
    ['ana gay,', 'bs mesh delwa2ty,', 'ba3d shwaya']
    >>> split_clauses("أنا جاي، بس مش دلوقتي")
    ['أنا جاي،', 'بس مش دلوقتي']
    """
    return _CLAUSE_END.split(sentence)


def cut_words(text: str, max_chars: int = MAX_CHARS) -> List[Tuple[str, str]]:
    """
    Cut text into pieces of at most max_chars at word boundaries. A single
    word longer than max_chars is cut in the middle (sep "").

    Returns (piece, sep) pairs, where sep says how the piece joins the next one.

    Examples
    --------
    >>> cut_words("aa bb cc", max_chars=5)
    [('aa bb', ' '), ('cc', ' ')]
    >>> cut_words("abcdefgh ij", max_chars=3)
    [('abc', ''), ('def', ''), ('gh', ' '), ('ij', ' ')]
    """
    if len(text) <= max_chars:
        return [(text, SPACE)]
    pieces: List[Tuple[str, str]] = []
    current = ""
    for word in text.split(" "):
        while len(word) > max_chars:  # an over-long word: hard cut
            if current:
                pieces.append((current, SPACE))
                current = ""
            pieces.append((word[:max_chars], NO_SPACE))
            word = word[max_chars:]
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= max_chars:
            current += " " + word
        else:
            pieces.append((current, SPACE))
            current = word
    if current:
        pieces.append((current, SPACE))
    return pieces


def cut_long(text: str, max_chars: int = MAX_CHARS, comma_split: bool = True) -> List[Tuple[str, str]]:
    """
    Cut a sentence longer than max_chars into pieces of at most max_chars:
    at commas first (comma_split=True), and at word boundaries for clauses
    that are still too long.

    Examples
    --------
    >>> cut_long("aa, bbb ccc", max_chars=7)                     # cut at the comma
    [('aa,', ' '), ('bbb ccc', ' ')]
    >>> cut_long("aa, bbb ccc", max_chars=7, comma_split=False)  # cut between any words
    [('aa, bbb', ' '), ('ccc', ' ')]
    """
    if len(text) <= max_chars:
        return [(text, SPACE)]
    if comma_split:
        clauses = split_clauses(text)
        if len(clauses) > 1:
            pieces: List[Tuple[str, str]] = []
            for clause in clauses:
                pieces.extend(cut_words(clause, max_chars))
            return pack(pieces, max_chars)
    return cut_words(text, max_chars)


def pack(pieces: Sequence[Tuple[str, str]], max_chars: int = MAX_CHARS) -> List[Tuple[str, str]]:
    """
    Greedily merge consecutive pieces of ONE line while the result stays at
    most max_chars. Each piece's sep is used to glue it to the next one.

    Examples
    --------
    >>> [len(t) for t, _ in pack([("a" * 32, " "), ("b" * 90, " "), ("c" * 126, " "), ("d" * 166, " ")])]
    [250, 166]
    >>> [len(t) for t, _ in pack([("a" * 97, " "), ("b" * 160, " "), ("c" * 49, " ")])]
    [97, 210]
    """
    out: List[Tuple[str, str]] = []
    cur_text: Optional[str] = None
    cur_sep = SPACE
    for text, sep in pieces:
        if cur_text is None:
            cur_text, cur_sep = text, sep
        elif len(cur_text) + len(cur_sep) + len(text) <= max_chars:
            cur_text, cur_sep = cur_text + cur_sep + text, sep
        else:
            out.append((cur_text, cur_sep))
            cur_text, cur_sep = text, sep
    if cur_text is not None:
        out.append((cur_text, cur_sep))
    return out


# ---------------------------------------------------------------------------
# Job 1: Franco-side splitting
# ---------------------------------------------------------------------------

def split_line(
    line: str, max_chars: int = MAX_CHARS, closers: bool = True, comma_split: bool = True
) -> List[Tuple[str, str]]:
    """
    One non-empty line → packed (chunk, sep) pairs.

    >>> split_line("ana gay. enta fein? tamam", max_chars=20)
    [('ana gay. enta fein?', ' '), ('tamam', ' ')]
    """
    pieces: List[Tuple[str, str]] = []
    for sentence in split_sentences(line, closers):
        pieces.extend(cut_long(sentence, max_chars, comma_split))
    return pack(pieces, max_chars)


def split_row(
    franco_clean: str, max_chars: int = MAX_CHARS, closers: bool = True, comma_split: bool = True
) -> RowPlan:
    """
    Cut a cleaned Franco row into chunks (the same rule for training, dev,
    test and the demo).

    Examples
    --------
    >>> plan = split_row("ana gay. enta fein?\\n\\ntamam", max_chars=12)
    >>> plan.n_lines, [(c.line, c.text) for c in plan.chunks]
    (3, [(0, 'ana gay.'), (0, 'enta fein?'), (2, 'tamam')])
    >>> split_row("").chunks
    []
    """
    lines = franco_clean.split("\n")
    plan = RowPlan(n_lines=len(lines))
    for i, line in enumerate(lines):
        if not line:
            continue  # empty line: not sent to the model, rebuilt on join
        for text, sep in split_line(line, max_chars, closers, comma_split):
            plan.chunks.append(Chunk(line=i, text=text, sep=sep))
    return plan


# ---------------------------------------------------------------------------
# Job 3: joining predictions back
# ---------------------------------------------------------------------------

def join_row(plan: RowPlan, outputs: Sequence[str]) -> str:
    """
    Rebuild a full row from one output string per chunk of `plan`.

    Raises ValueError if the number of outputs does not match the chunks:
    better to stop than to shift every prediction by one.

    Examples
    --------
    >>> plan = split_row("ana gay. enta fein?\\n\\ntamam", max_chars=12)
    >>> join_row(plan, ["أنا جاي.", "أنت فين؟", "تمام"])
    'أنا جاي. أنت فين؟\\n\\nتمام'
    >>> join_row(plan, [c.text for c in plan.chunks])
    'ana gay. enta fein?\\n\\ntamam'
    """
    if len(outputs) != len(plan.chunks):
        raise ValueError(f"{len(outputs)} outputs for {len(plan.chunks)} chunks")
    lines = [""] * plan.n_lines
    for i, (chunk, out) in enumerate(zip(plan.chunks, outputs)):
        lines[chunk.line] += out
        last_of_line = i + 1 == len(plan.chunks) or plan.chunks[i + 1].line != chunk.line
        if not last_of_line:
            lines[chunk.line] += chunk.sep
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Job 2: training alignment
# ---------------------------------------------------------------------------

# Reasons a row or chunk is dropped, as they appear in chunk_report.json.
DROP_LINE_COUNT = "line counts differ"
DROP_TOO_LONG = "piece over max_chars"
DROP_NOISE = "length ratio outside noise range"
DROP_EMPTY_PIECE = "piece without letters on one side"


@dataclass
class AlignResult:
    """
    Output of align_row for one row.

    pairs        : (Franco chunk, Arabic chunk) pairs that passed every filter
    row_dropped  : True if the whole row could not be aligned
    dropped      : reason → number of chunks (or pieces) dropped
    dropped_chars: reason → Franco characters dropped
    sentence_lines / whole_lines : how many line pairs were paired by
                   sentence vs. kept whole (sentence counts differed)
    comma_pieces : over-long sentence pairs rescued by pairing their clauses
    """

    pairs: List[Tuple[str, str]] = field(default_factory=list)
    row_dropped: bool = False
    dropped: Dict[str, int] = field(default_factory=dict)
    dropped_chars: Dict[str, int] = field(default_factory=dict)
    sentence_lines: int = 0
    whole_lines: int = 0
    comma_pieces: int = 0

    def _drop(self, reason: str, n_chars: int) -> None:
        self.dropped[reason] = self.dropped.get(reason, 0) + 1
        self.dropped_chars[reason] = self.dropped_chars.get(reason, 0) + n_chars


def _pack_pairs(run: Sequence[Tuple[str, str]], max_chars: int) -> List[Tuple[str, str]]:
    """Pack consecutive (Franco, Arabic) pieces by the Franco length."""
    packed: List[Tuple[str, str]] = []
    cur_fr: Optional[str] = None
    cur_eg = ""
    for fr, eg in run:
        if cur_fr is None:
            cur_fr, cur_eg = fr, eg
        elif len(cur_fr) + 1 + len(fr) <= max_chars:
            cur_fr, cur_eg = cur_fr + " " + fr, cur_eg + " " + eg
        else:
            packed.append((cur_fr, cur_eg))
            cur_fr, cur_eg = fr, eg
    if cur_fr is not None:
        packed.append((cur_fr, cur_eg))
    return packed


def align_row(
    franco_clean: str,
    egyptian: str,
    max_chars: int = MAX_CHARS,
    noise_range: Tuple[float, float] = NOISE_RANGE,
    closers: bool = True,
    comma_split: bool = True,
    drop_noisy: bool = True,
) -> AlignResult:
    """
    Build aligned training chunks for one row.

    Steps: drop empty lines on both sides → require equal non-empty line
    counts → pair lines → pair sentences when both sides have the same number,
    otherwise keep the line whole → a piece whose Franco side is over
    max_chars is paired clause by clause if both sides have the same number of
    commas (comma_split), otherwise dropped → pack by Franco length (Arabic
    takes the same pieces) → drop chunks whose Arabic ÷ Franco length is
    outside noise_range.

    With drop_noisy, a piece that still holds a foreign word (Arabic script in
    Franco, Latin letters in Arabic) or a Franco number written as Arabic
    words is dropped too (noise.noise_reason, course notes 2, 3 and 6). Run
    noise.remove_copied_words on the row first, so copied words are removed
    instead of costing their whole sentence.

    Examples
    --------
    >>> r = align_row("ana gay. enta fein?\\n\\ntamam", "أنا جاي. أنت فين؟\\nتمام", max_chars=12)
    >>> r.pairs
    [('ana gay.', 'أنا جاي.'), ('enta fein?', 'أنت فين؟'), ('tamam', 'تمام')]

    Line counts differ → the whole row is skipped:

    >>> align_row("satr 1\\nsatr 2", "سطر واحد").row_dropped
    True
    """
    result = AlignResult()
    fr_lines = [l for l in franco_clean.split("\n") if l]
    eg_lines = [l for l in egyptian.split("\n") if l]
    if len(fr_lines) != len(eg_lines) or not fr_lines:
        result.row_dropped = True
        result._drop(DROP_LINE_COUNT, len(franco_clean))
        return result

    lo, hi = noise_range
    for fr_line, eg_line in zip(fr_lines, eg_lines):
        fr_sents = split_sentences(fr_line, closers)
        eg_sents = split_sentences(eg_line, closers)
        if len(fr_sents) == len(eg_sents):
            pieces = list(zip(fr_sents, eg_sents))
            result.sentence_lines += 1
        else:
            pieces = [(fr_line, eg_line)]
            result.whole_lines += 1

        # Runs of consecutive kept pieces. A dropped piece breaks the run, so
        # a chunk never joins text that was not adjacent in the row.
        runs: List[List[Tuple[str, str]]] = [[]]

        def keep(f: str, e: str) -> None:
            # A piece can be left with no letters on one side once rule P7
            # removed its copied words (a sentence that was only "في."): it
            # carries nothing to learn.
            if not any(ch.isalnum() for ch in f) or not any(ch.isalnum() for ch in e):
                result._drop(DROP_EMPTY_PIECE, len(f))
                runs.append([])
                return
            reason = noise_reason(f, e) if drop_noisy else None
            if reason:
                result._drop(reason, len(f))
                runs.append([])
            else:
                runs[-1].append((f, e))

        for fr, eg in pieces:
            if len(fr) <= max_chars:
                keep(fr, eg)
                continue
            fr_cl = split_clauses(fr) if comma_split else [fr]
            eg_cl = split_clauses(eg) if comma_split else [eg]
            if len(fr_cl) > 1 and len(fr_cl) == len(eg_cl):
                result.comma_pieces += 1
                for f, e in zip(fr_cl, eg_cl):
                    if len(f) <= max_chars:
                        keep(f, e)
                    else:
                        result._drop(DROP_TOO_LONG, len(f))
                        runs.append([])
            else:
                result._drop(DROP_TOO_LONG, len(fr))
                runs.append([])

        for run in runs:
            for fr, eg in _pack_pairs(run, max_chars):
                ratio = len(eg) / len(fr)
                if lo <= ratio <= hi:
                    result.pairs.append((fr, eg))
                else:
                    result._drop(DROP_NOISE, len(fr))
    return result
