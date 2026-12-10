"""F4: word-level features attached to every Franco character.

Owner: Member 3. Used by M3 (``src/models/seq2seq_attention.py``).

Why: the character models see one letter at a time, but many Franco spelling
choices depend on the *word* (``el`` → ``ال`` only as a prefix; a ``7`` in a
long word vs. a short one; ``w`` alone = ``و``). F4 gives each character a
summary of the word it sits in, so the encoder gets that context directly.

For every character of a chunk we produce

* ``word_id``   – index of its word in a word vocabulary built from the
  **train chunks only** (``min_freq`` 50, like the char vocab). IDs:
  0 ``<pad>``, 1 ``<unk>`` (rare/unseen word), 2 ``<space>`` (the character
  is whitespace, i.e. not inside any word);
* ``length_id`` – the word's length as a category: 0 pad, 1 not-in-word,
  2..13 for lengths 1..12, 14 for 13+;
* ``dense``     – :data:`DENSE_FEATURES` (17 floats in [0, 1]): position in
  the word, digit / vowel pattern of the word, clitic flags (``el`` /
  ``w`` / ``l`` / ``b`` from Member 2's tokenizer heuristic), and the word's
  position in the chunk.

Everything is computed from the Franco text alone, so it is identical at
training and test time (no target information). Chunks never cross a line
break (INTERFACES §3.4), so "position in the line" is measured inside the
chunk: a long line split into several chunks restarts the count.

Word keys are lower-cased and stripped of leading/trailing punctuation
(``"Ana,"`` → ``ana``). This only affects the feature lookup; the text the
model reads and the cleaning rules (P4: no lower-casing) are untouched.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

from src.preprocessing.tokenizer import tokenize_word_spans

WORD_SPECIALS = ("<pad>", "<unk>", "<space>")
WORD_PAD, WORD_UNK, WORD_SPACE = 0, 1, 2
WORD_VOCAB_VERSION = 1

MAX_LENGTH_BUCKET = 12
LENGTH_PAD, LENGTH_NONE = 0, 1
NUM_LENGTH_IDS = MAX_LENGTH_BUCKET + 3          # 0 pad, 1 none, 2..13 = 1..12, 14 = 13+

VOWELS = frozenset("aeiouAEIOU")
CLITICS = ("el", "w", "l", "b")

DENSE_FEATURES = (
    "in_word", "word_start", "word_end", "pos_in_word",
    "word_has_digit", "word_digit_ratio", "word_vowel_ratio",
    "char_is_digit", "char_is_vowel",
    "clitic_el", "clitic_w", "clitic_l", "clitic_b", "char_in_clitic",
    "first_word", "last_word", "word_pos_in_chunk",
)
NUM_DENSE = len(DENSE_FEATURES)

_STRIP_RE = re.compile(r"^[^\w]+|[^\w]+$", flags=re.UNICODE)


def word_key(word: str) -> str:
    """Lookup key of a whitespace word: lower-case, outer punctuation removed.

    >>> word_key("Ana,"), word_key("(el-bet)"), word_key("?!")
    ('ana', 'el-bet', '?!')
    """
    stripped = _STRIP_RE.sub("", word)
    return (stripped or word).lower()


class WordVocab:
    """Word → ID table built from training text only.

    >>> v = WordVocab.from_texts(["ana w enta", "ana"], min_freq=2)
    >>> v.encode("ana"), v.encode("Ana!"), v.encode("enta")
    (3, 3, 1)
    """

    def __init__(self, counts: dict[str, int], *, min_freq: int = 50,
                 words: Sequence[str] | None = None, metadata: dict | None = None) -> None:
        if min_freq < 1:
            raise ValueError("min_freq must be at least 1")
        self.counts = dict(counts)
        self.min_freq = int(min_freq)
        if words is None:
            kept = [w for w, c in self.counts.items() if c >= self.min_freq and w not in WORD_SPECIALS]
            kept.sort(key=lambda w: (-self.counts[w], w))   # deterministic: frequency, then spelling
            words = [*WORD_SPECIALS, *kept]
        if tuple(words[:len(WORD_SPECIALS)]) != WORD_SPECIALS:
            raise ValueError(f"word vocab must start with {WORD_SPECIALS}")
        self.words = list(words)
        self.word_to_id = {w: i for i, w in enumerate(self.words)}
        if len(self.word_to_id) != len(self.words):
            raise ValueError("duplicate words in vocabulary")
        self.metadata = dict(metadata or {})

    def __len__(self) -> int:
        return len(self.words)

    def encode(self, word: str) -> int:
        return self.word_to_id.get(word_key(word), WORD_UNK)

    @classmethod
    def from_texts(cls, texts: Iterable[str], *, min_freq: int = 50, **kwargs) -> "WordVocab":
        counts: Counter[str] = Counter()
        n = 0
        for text in texts:
            counts.update(word_key(w) for w in text.split())
            n += 1
        meta = {"texts": n, **kwargs.pop("metadata", {})}
        return cls(counts, min_freq=min_freq, metadata=meta, **kwargs)

    @classmethod
    def from_train_chunks(cls, data_dir: str | Path, *, min_freq: int = 50,
                          log=print) -> "WordVocab":
        """Stream ``processed/chunks_train.parquet`` (train split only) and count words."""
        import pyarrow.parquet as pq
        path = Path(data_dir) / "processed" / "chunks_train.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"training chunks not found: {path}")
        source = pq.ParquetFile(path)
        counts: Counter[str] = Counter()
        n = 0
        for g in range(source.num_row_groups):
            for text in source.read_row_group(g, columns=["Franco_clean"])["Franco_clean"].to_pylist():
                counts.update(word_key(w) for w in text.split())
                n += 1
            if log:
                log(f"[word vocab] row group {g + 1}/{source.num_row_groups}: {n:,} chunks, "
                    f"{len(counts):,} distinct words")
        return cls(counts, min_freq=min_freq,
                   metadata={"texts": n, "source": "processed/chunks_train.parquet (train split only)"})

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"version": WORD_VOCAB_VERSION, "min_freq": self.min_freq, "words": self.words,
                "kept_counts": {w: self.counts.get(w, 0) for w in self.words[len(WORD_SPECIALS):]},
                "distinct_words_seen": len(self.counts), "metadata": self.metadata}
        path.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "WordVocab":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("version") != WORD_VOCAB_VERSION:
            raise ValueError(f"unsupported word vocabulary version: {data.get('version')!r}")
        return cls(data.get("kept_counts", {}), min_freq=data["min_freq"], words=data["words"],
                   metadata=data.get("metadata", {}))


def _length_id(n: int) -> int:
    return 2 + min(n, MAX_LENGTH_BUCKET + 1) - 1


def _clitic_flags(word: str) -> tuple[dict[str, float], int]:
    """Clitic prefixes found by Member 2's heuristic and how many chars they cover."""
    pieces = tokenize_word_spans(word, split_clitics=True)
    flags = {c: 0.0 for c in CLITICS}
    covered = 0
    if len(pieces) > 1:
        for piece in pieces[:-1]:
            key = piece.text.lower()
            if key in flags:
                flags[key] = 1.0
                covered = piece.end
    return flags, covered


def word_features(text: str, vocab: WordVocab) -> tuple[list[int], list[int], list[list[float]]]:
    """F4 for one chunk: ``(word_ids, length_ids, dense)``, one entry per character.

    >>> v = WordVocab.from_texts(["w w bet"], min_freq=2)      # keeps only "w" (ID 3)
    >>> ids, lengths, dense = word_features("w 7aga", v)
    >>> ids, lengths
    ([3, 2, 1, 1, 1, 1], [2, 1, 5, 5, 5, 5])
    >>> [dense[2][DENSE_FEATURES.index(k)] for k in ("word_start", "char_is_digit", "last_word")]
    [1.0, 1.0, 1.0]
    """
    n = len(text)
    word_ids = [WORD_SPACE] * n
    length_ids = [LENGTH_NONE] * n
    dense = [[0.0] * NUM_DENSE for _ in range(n)]
    for i, ch in enumerate(text):           # character-only features also for spaces/punct
        dense[i][7] = 1.0 if ch.isdigit() else 0.0
        dense[i][8] = 1.0 if ch in VOWELS else 0.0
    words = tokenize_word_spans(text)
    n_words = len(words)
    for w_index, token in enumerate(words):
        word = token.text
        length = len(word)
        wid = vocab.encode(word)
        lid = _length_id(length)
        digits = sum(c.isdigit() for c in word)
        vowels = sum(c in VOWELS for c in word)
        flags, covered = _clitic_flags(word)
        word_part = [
            1.0 if digits else 0.0, digits / length, vowels / length,
        ]
        position = [
            1.0 if w_index == 0 else 0.0,
            1.0 if w_index == n_words - 1 else 0.0,
            w_index / (n_words - 1) if n_words > 1 else 0.0,
        ]
        for offset in range(length):
            i = token.start + offset
            word_ids[i] = wid
            length_ids[i] = lid
            row = dense[i]
            row[0] = 1.0
            row[1] = 1.0 if offset == 0 else 0.0
            row[2] = 1.0 if offset == length - 1 else 0.0
            row[3] = offset / (length - 1) if length > 1 else 0.0
            row[4:7] = word_part
            row[9] = flags["el"]
            row[10] = flags["w"]
            row[11] = flags["l"]
            row[12] = flags["b"]
            row[13] = 1.0 if offset < covered else 0.0
            row[14:17] = position
    return word_ids, length_ids, dense


def batch_word_features(texts: Sequence[str], vocab: WordVocab, *, width: int | None = None):
    """Padded tensors for a batch: ``word_ids [B,T]``, ``length_ids [B,T]``, ``dense [B,T,17]``.

    ``width`` defaults to the longest text; it must match the padded ``src``
    width of the character batch (one character ↔ one source position).
    """
    import torch

    width = max((len(t) for t in texts), default=0) if width is None else int(width)
    b = len(texts)
    word_ids = torch.full((b, width), WORD_PAD, dtype=torch.long)
    length_ids = torch.full((b, width), LENGTH_PAD, dtype=torch.long)
    dense = torch.zeros((b, width, NUM_DENSE), dtype=torch.float32)
    for row, text in enumerate(texts):
        if len(text) > width:
            raise ValueError(f"text of length {len(text)} does not fit width {width}")
        if not text:
            continue
        ids, lengths, feats = word_features(text, vocab)
        n = len(text)
        word_ids[row, :n] = torch.tensor(ids, dtype=torch.long)
        length_ids[row, :n] = torch.tensor(lengths, dtype=torch.long)
        dense[row, :n] = torch.tensor(feats, dtype=torch.float32)
    return word_ids, length_ids, dense
