"""
Word bigram model over Egyptian Arabic, for M1's sentence-level spelling choice.

M1 picks each word's spelling from its dictionary. Many Franco words have more
than one common Arabic spelling (``ana`` -> انا / أنا); the bigram model scores
how well each spelling fits its neighbours, and NgramBaseline chooses the best
sequence with Viterbi (``word_lm`` in the model config).

Counts are stored as sorted 64-bit hashes of the words (blake2b), so the
table for 174M training words fits in a compressed ``word_lm.npz`` instead of
a multi-gigabyte JSON file. A hash collision only merges two counts.

Probability, with Dirichlet smoothing towards the unigram distribution:
    P(w | v) = (c(v, w) + beta * P(w)) / (c(v) + beta),
    P(w) = (c(w) + 1) / (N + V)

>>> lm = WordLM.build(["أنا عايز اروح", "أنا عايز انام", "انا رايح"], min_pair_count=1)
>>> lm.total, int(lm.count("أنا")), int(lm.pair_count("أنا", "عايز"))
(8, 2, 2)
>>> int(lm.logp(["أنا", "انا"], ["عايز"], 1.0).argmax())   # which "ana" fits before "3ayz"
0
"""

from __future__ import annotations

from hashlib import blake2b
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np

START = "<s>"           # line start, counted once per line
_SEP = "\x1f"


def word_hash(*words: str) -> int:
    """Stable unsigned 64-bit hash of one word or of a word pair."""
    return int.from_bytes(blake2b(_SEP.join(words).encode("utf-8"), digest_size=8).digest(), "little")


def _merge(keys: List[np.ndarray], counts: List[np.ndarray]):
    k = np.concatenate(keys)
    c = np.concatenate(counts)
    uniq, inv = np.unique(k, return_inverse=True)
    return uniq, np.bincount(inv, weights=c).astype(np.int64)


class _Counts:
    """Hash -> count table built in batches (bounded memory)."""

    def __init__(self, batch: int = 20_000_000):
        self.batch, self.buf = batch, []
        self.keys, self.counts = [], []

    def add(self, h: int) -> None:
        self.buf.append(h)
        if len(self.buf) >= self.batch:
            self._flush()

    def _flush(self) -> None:
        if self.buf:
            k, c = np.unique(np.array(self.buf, dtype=np.uint64), return_counts=True)
            self.keys.append(k)
            self.counts.append(c.astype(np.int64))
            self.buf = []
            if len(self.keys) >= 8:
                k, c = _merge(self.keys, self.counts)
                self.keys, self.counts = [k], [c]

    def result(self):
        self._flush()
        if not self.keys:
            return np.zeros(0, np.uint64), np.zeros(0, np.int64)
        return _merge(self.keys, self.counts)


class WordLM:
    def __init__(self, uni_keys, uni_counts, pair_keys, pair_counts, total: int):
        self.uni_keys = np.asarray(uni_keys, dtype=np.uint64)
        self.uni_counts = np.asarray(uni_counts, dtype=np.int64)
        self.pair_keys = np.asarray(pair_keys, dtype=np.uint64)
        self.pair_counts = np.asarray(pair_counts, dtype=np.int64)
        self.total = int(total)
        self.vocab = len(self.uni_keys)

    # ------------------------------------------------------------- build

    @classmethod
    def build(cls, lines: Iterable[Sequence[str] | str], min_pair_count: int = 2) -> "WordLM":
        """
        Count words and word pairs. Each item is one line: a string (split on
        whitespace) or a list of words already reduced to the model's keys.
        Pairs seen fewer than min_pair_count times are dropped (they fall back
        to the unigram part of the smoothing).
        """
        uni, pairs, total = _Counts(), _Counts(), 0
        for line in lines:
            words = line.split() if isinstance(line, str) else line
            prev = START
            uni.add(word_hash(START))
            for w in words:
                total += 1
                uni.add(word_hash(w))
                pairs.add(word_hash(prev, w))
                prev = w
        uk, uc = uni.result()
        pk, pc = pairs.result()
        keep = pc >= min_pair_count
        return cls(uk, uc, pk[keep], pc[keep], total)

    # ------------------------------------------------------------ lookup

    @staticmethod
    def _lookup(keys: np.ndarray, counts: np.ndarray, query: np.ndarray) -> np.ndarray:
        if len(keys) == 0:
            return np.zeros(len(query), np.int64)
        pos = np.searchsorted(keys, query)
        pos = np.minimum(pos, len(keys) - 1)
        return np.where(keys[pos] == query, counts[pos], 0)

    def count(self, word: str) -> int:
        q = np.array([word_hash(word)], dtype=np.uint64)
        return int(self._lookup(self.uni_keys, self.uni_counts, q)[0])

    def pair_count(self, prev: str, word: str) -> int:
        q = np.array([word_hash(prev, word)], dtype=np.uint64)
        return int(self._lookup(self.pair_keys, self.pair_counts, q)[0])

    def logp(self, prevs: Sequence[str], words: Sequence[str], smoothing: float) -> np.ndarray:
        """log P(word | prev) for every (prev, word): an array of shape (len(prevs), len(words))."""
        pq = np.array([word_hash(p) for p in prevs], dtype=np.uint64)
        wq = np.array([word_hash(w) for w in words], dtype=np.uint64)
        c_prev = self._lookup(self.uni_keys, self.uni_counts, pq).astype(np.float64)
        p_word = (self._lookup(self.uni_keys, self.uni_counts, wq) + 1.0) / (self.total + self.vocab)
        pairs = np.array([word_hash(p, w) for p in prevs for w in words], dtype=np.uint64)
        c_pair = self._lookup(self.pair_keys, self.pair_counts, pairs).reshape(len(prevs), len(words))
        return np.log((c_pair + smoothing * p_word[None, :]) / (c_prev[:, None] + smoothing))

    # -------------------------------------------------------- save / load

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, uni_keys=self.uni_keys, uni_counts=self.uni_counts.astype(np.uint32),
                            pair_keys=self.pair_keys, pair_counts=self.pair_counts.astype(np.uint32),
                            total=np.array([self.total], dtype=np.int64))

    @classmethod
    def load(cls, path: str | Path) -> "WordLM":
        with np.load(path) as z:
            return cls(z["uni_keys"], z["uni_counts"], z["pair_keys"], z["pair_counts"], int(z["total"][0]))
