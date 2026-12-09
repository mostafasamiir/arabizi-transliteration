"""
F1: character n-gram representation (Member 1).

Each Franco character n-gram (n = 1..4) is represented by the Arabic string it
most often stands for, learned from aligned word pairs:

    "3"  → "ع"      "7"  → "ح"      "sh" → "ش"      "kh" → "خ"
    "^a" → "أ"      ("^" marks the start of a word: initial a → hamza alef)

How the table is learned
------------------------
The dataset gives word pairs (e.g. "gam3a" ↔ "جامعة") but no letter-level
alignment, so we learn one with a small many-to-many aligner (hard EM):

1. Start: count (Franco segment, Arabic segment) pairs found at proportional
   positions in each word pair ("g" at the start ↔ "ج" at the start ...).
2. Align every word pair with dynamic programming: each step reads 1-2
   Franco characters and writes 0-2 Arabic characters, or writes one Arabic
   character for nothing (Arabizi often leaves out vowels that Arabic writes,
   e.g. "mt3'ba" ↔ "متابعة"). The best path maximizes the sum of the joint
   log P(Franco segment, Arabic segment).
3. Re-count the segments of the best paths; repeat steps 2-3.
4. Merge neighbouring aligned segments into n-grams of up to 4 Franco
   characters and keep, for each n-gram, its most frequent Arabic string.

    "gam3a" ↔ "جامعة":   g→ج  a→ا  m→م  3→ع  a→ة
    n-grams:  "g"→ج  "ga"→جا  "gam"→جام  "m3"→مع  "3a"→عة  "^g"→ج ...

transliterate(word) then reads the word left to right, longest known n-gram
first, and concatenates the Arabic strings. M1 uses it for words its
dictionary has never seen.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

START = "^"          # word-start marker added to the Franco side
EPS = ""             # the empty segment

# Punctuation that changes form in Arabic script; everything else is copied.
PUNCT_MAP = {"?": "؟", ",": "،", ";": "؛"}


class CharNgramMapper:
    """
    Learns and applies the Franco n-gram → Arabic table.

    Parameters
    ----------
    max_n : longest Franco n-gram kept in the final table (4).
    max_franco_seg, max_arabic_seg : segment sizes the aligner may use.
    iterations : hard-EM rounds after the initial count.
    min_count : n-grams seen fewer times are ignored when transliterating.
    insertion_penalty : log-score added when an Arabic letter is written for
        no Franco letter, so the aligner prefers real correspondences.

    Example
    -------
    >>> m = CharNgramMapper(min_count=1)
    >>> m.table = {"3": ("ع", 90, 100), "^a": ("أ", 80, 100), "a": ("ا", 70, 100)}
    >>> m.transliterate_viterbi("3a") == "عا"
    True

    Learning the table from real word pairs is tested in tests/test_baseline.py.
    """

    def __init__(
        self,
        max_n: int = 4,
        max_franco_seg: int = 2,
        max_arabic_seg: int = 2,
        iterations: int = 3,
        min_count: int = 3,
        insertion_penalty: float = -12.0,
    ):
        self.max_n = max_n
        self.max_franco_seg = max_franco_seg
        self.max_arabic_seg = max_arabic_seg
        self.iterations = iterations
        self.min_count = min_count
        self.insertion_penalty = insertion_penalty
        # n-gram → (most likely Arabic string, its count, total count)
        self.table: Dict[str, Tuple[str, int, int]] = {}
        self._scores: Dict[Tuple[str, str], float] = {}
        self._floor = -20.0

    # ------------------------------------------------------------------ fit

    def fit(self, word_pairs: Iterable[Tuple[str, str, int]]) -> None:
        """
        Learn the table from (franco_word, arabic_word, count) triples.
        Franco words are lowercased; both sides should be bare words (no
        punctuation). Pairs with implausible length ratios are skipped.
        """
        pairs = []
        for fr, ar, n in word_pairs:
            fr = fr.lower()
            if fr and ar and 0.3 * len(fr) <= len(ar) <= 1.6 * len(fr) + 1:
                pairs.append((fr, ar, n))

        self._set_scores(self._initial_counts(pairs))
        for _ in range(self.iterations):
            counts: Counter = Counter()
            for fr, ar, n in pairs:
                path = self.align(fr, ar)
                if path:
                    for seg in path:
                        counts[seg] += n
            self._set_scores(counts)

        ngrams: Dict[str, Counter] = defaultdict(Counter)
        for fr, ar, n in pairs:
            path = self.align(fr, ar)
            for start in range(len(path)):
                f_acc, a_acc = "", ""
                for f, a in path[start:]:
                    f_acc += f
                    a_acc += a
                    if len(f_acc) > self.max_n:
                        break
                    # An n-gram must start with a real Franco character, so a
                    # stand-alone insertion is never a table entry.
                    if f_acc and path[start][0]:
                        if start == 0:
                            # Word-initial n-grams are kept apart ("^a" → "أ"),
                            # so they do not pull plain "a" towards "أ".
                            if len(f_acc) < self.max_n:
                                ngrams[START + f_acc][a_acc] += n
                        else:
                            ngrams[f_acc][a_acc] += n
        self.table = {}
        for f, options in ngrams.items():
            best, count = options.most_common(1)[0]
            self.table[f] = (best, count, sum(options.values()))

    def _initial_counts(self, pairs) -> Counter:
        """Segment pairs found at proportional positions (the EM start)."""
        counts: Counter = Counter()
        for fr, ar, n in pairs:
            lf, la = len(fr), len(ar)
            for i in range(lf):
                for df in range(1, self.max_franco_seg + 1):
                    if i + df > lf:
                        break
                    j0 = round(i * la / lf)
                    for j in (j0 - 1, j0, j0 + 1):
                        for da in range(0, self.max_arabic_seg + 1):
                            if 0 <= j and j + da <= la:
                                counts[(fr[i:i + df], ar[j:j + da])] += n
        return counts

    def _set_scores(self, counts: Counter) -> None:
        """
        Joint log P(franco segment, arabic segment). Joint (not conditional)
        probabilities make large, rare segments expensive, so the aligner
        does not glue whole syllables together just to take fewer steps.
        """
        total = sum(counts.values()) or 1
        self._scores = {seg: math.log(c / total) for seg, c in counts.items()}
        self._floor = math.log(0.1 / total)

    def _score(self, f: str, a: str) -> float:
        if not f:  # an Arabic letter written for no Franco letter
            return self.insertion_penalty
        return self._scores.get((f, a), self._floor)

    def align(self, fr: str, ar: str) -> List[Tuple[str, str]]:
        """
        Best monotonic many-to-many alignment of one word pair, as a list of
        (Franco segment, Arabic segment). Empty list if no path exists.
        """
        lf, la = len(fr), len(ar)
        neg = -1e18
        best = [[neg] * (la + 1) for _ in range(lf + 1)]
        back: List[List[Optional[Tuple[int, int]]]] = [[None] * (la + 1) for _ in range(lf + 1)]
        best[0][0] = 0.0
        for i in range(lf + 1):
            row = best[i]
            for j in range(la + 1):
                if i == 0 and j == 0:
                    continue
                top, arg = neg, None
                # Franco segment of 1..max_franco_seg, Arabic of 0..max_arabic_seg
                for df in range(1, min(self.max_franco_seg, i) + 1):
                    f = fr[i - df:i]
                    prev_row = best[i - df]
                    for da in range(0, min(self.max_arabic_seg, j) + 1):
                        prev = prev_row[j - da]
                        if prev > neg:
                            s = prev + self._score(f, ar[j - da:j])
                            if s > top:
                                top, arg = s, (df, da)
                # insertion: one Arabic letter for no Franco letter
                if j >= 1 and row[j - 1] > neg:
                    s = row[j - 1] + self.insertion_penalty
                    if s > top:
                        top, arg = s, (0, 1)
                row[j] = top
                back[i][j] = arg
        if best[lf][la] <= neg:
            return []
        path = []
        i, j = lf, la
        while i or j:
            df, da = back[i][j]
            path.append((fr[i - df:i], ar[j - da:j]))
            i, j = i - df, j - da
        path.reverse()
        return path

    # ----------------------------------------------------------- transliterate

    def transliterate(self, word: str) -> str:
        """
        Turn one Franco word into Arabic script, longest known n-gram first.
        Unknown characters are copied (punctuation through PUNCT_MAP).

        >>> m = CharNgramMapper(min_count=1)
        >>> m.table = {"^a": ("أ", 9, 9), "n": ("ن", 9, 9), "a": ("ا", 9, 9), "sh": ("ش", 9, 9)}
        >>> m.transliterate("ana"), m.transliterate("sha?")
        ('أنا', 'شا؟')
        """
        text = START + word.lower()
        out = []
        i = 0
        # At the word start, try "^"-prefixed n-grams first; if none matches,
        # skip the marker and continue with plain n-grams.
        while i < len(text):
            for n in range(min(self.max_n, len(text) - i), 0, -1):
                gram = text[i:i + n]
                entry = self.table.get(gram)
                if entry and entry[1] >= self.min_count:
                    out.append(entry[0])
                    i += n
                    break
            else:
                ch = text[i]
                if ch != START:
                    out.append(PUNCT_MAP.get(ch, ch))
                i += 1
        return "".join(out)

    def transliterate_viterbi(self, word: str) -> str:
        """
        Like transliterate(), but chooses the segmentation of the word that
        maximizes the product of n-gram confidences (top count ÷ total
        count), instead of always taking the longest n-gram. A long n-gram
        that is rarely right then loses to two reliable short ones.

        >>> m = CharNgramMapper(min_count=1)
        >>> m.table = {"^m": ("م", 9, 10), "e": ("", 6, 10), "sh": ("ش", 9, 10),
        ...            "esh": ("ث", 2, 10), "m": ("م", 9, 10)}
        >>> m.transliterate("mesh"), m.transliterate_viterbi("mesh")
        ('مث', 'مش')
        """
        text = START + word.lower()
        n_chars = len(text)
        neg = -1e18
        best = [neg] * (n_chars + 1)
        back: List[Optional[Tuple[int, str]]] = [None] * (n_chars + 1)
        best[0] = 0.0
        for i in range(n_chars):
            if best[i] <= neg:
                continue
            moved = False
            for n in range(1, min(self.max_n, n_chars - i) + 1):
                entry = self.table.get(text[i:i + n])
                if entry and entry[1] >= self.min_count:
                    s = best[i] + math.log(entry[1] / entry[2])
                    if s > best[i + n]:
                        best[i + n], back[i + n] = s, (i, entry[0])
                    moved = True
            if not moved or text[i] == START:
                # Unknown character (or the bare start marker): copy it with
                # a fixed penalty so a path always exists.
                ch = text[i]
                out = "" if ch == START else PUNCT_MAP.get(ch, ch)
                s = best[i] + (0.0 if ch == START else -10.0)
                if s > best[i + 1]:
                    best[i + 1], back[i + 1] = s, (i, out)
        pieces = []
        j = n_chars
        while j > 0:
            i, out = back[j]
            pieces.append(out)
            j = i
        return "".join(reversed(pieces))

    # ------------------------------------------------------------- save / load

    def to_dict(self) -> dict:
        return {
            "max_n": self.max_n, "min_count": self.min_count,
            "table": {f: list(v) for f, v in self.table.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CharNgramMapper":
        m = cls(max_n=d["max_n"], min_count=d["min_count"])
        m.table = {f: tuple(v) for f, v in d["table"].items()}
        return m
