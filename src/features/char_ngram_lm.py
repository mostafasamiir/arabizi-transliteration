"""Additive-smoothed character n-gram language model for Arabic CTC decoding."""

from __future__ import annotations

import gzip
import json
import math
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence


class CharNgramLM:
    """An n-gram model over target-vocabulary IDs, trained from target text only.

    Contexts reset at each input sequence (for this project, each aligned
    training chunk). Unseen contexts back off to shorter suffixes; additive
    smoothing gives every target label a finite probability.
    """

    FORMAT_VERSION = 1

    def __init__(self, vocab_tokens: Sequence[str], *, order: int,
                 alpha: float = 0.1, contexts: dict[tuple[int, ...], dict[int, int]] | None = None,
                 tokens_seen: int = 0, sequences_seen: int = 0) -> None:
        if order < 1 or alpha <= 0 or len(vocab_tokens) < 6:
            raise ValueError("order, alpha, or target vocabulary is invalid")
        self.vocab_tokens = tuple(vocab_tokens)
        self.vocab_size = len(self.vocab_tokens)
        self.allowed_ids = tuple(i for i, token in enumerate(self.vocab_tokens)
                                  if token not in {"<pad>", "<sos>", "<eos>", "<blank>"})
        self.order = int(order)
        self.alpha = float(alpha)
        self.bos_id = self.vocab_size
        self.contexts = contexts or {}
        self.tokens_seen = int(tokens_seen)
        self.sequences_seen = int(sequences_seen)

    @classmethod
    def train(cls, sequences: Iterable[Sequence[int]], vocab_tokens: Sequence[str], *,
              order: int = 4, alpha: float = 0.1, min_count: int = 1) -> "CharNgramLM":
        if min_count < 1:
            raise ValueError("min_count must be at least 1")
        counters: dict[tuple[int, ...], Counter[int]] = defaultdict(Counter)
        tokens_seen = sequences_seen = 0
        vocab_size = len(vocab_tokens)
        bos_id = vocab_size
        for sequence in sequences:
            tokens = [int(token) for token in sequence]
            if any(token < 0 or token >= vocab_size for token in tokens):
                raise ValueError("training sequence contains a target ID outside the vocabulary")
            sequences_seen += 1
            tokens_seen += len(tokens)
            history = [bos_id] * max(0, order - 1)
            for token in tokens:
                for width in range(order):
                    context = tuple(history[-width:]) if width else ()
                    counters[context][token] += 1
                history.append(token)
        contexts = {
            context: {token: count for token, count in counts.items() if count >= min_count}
            for context, counts in counters.items()
        }
        contexts = {context: counts for context, counts in contexts.items() if counts}
        return cls(vocab_tokens, order=order, alpha=alpha, contexts=contexts,
                   tokens_seen=tokens_seen, sequences_seen=sequences_seen)

    @lru_cache(maxsize=250_000)
    def score_next(self, prefix: tuple[int, ...], token: int) -> float:
        """Return log P(token | prefix), backing off when a context is unseen."""
        token = int(token)
        if token not in self.allowed_ids:
            return math.log(1e-12)
        history = [self.bos_id] * max(0, self.order - 1) + [int(x) for x in prefix]
        max_context = min(self.order - 1, len(history))
        for width in range(max_context, -1, -1):
            context = tuple(history[-width:]) if width else ()
            counts = self.contexts.get(context)
            if counts:
                total = sum(counts.values())
                numerator = counts.get(token, 0) + self.alpha
                denominator = total + self.alpha * len(self.allowed_ids)
                return math.log(numerator / denominator)
        return -math.log(len(self.allowed_ids))

    def to_dict(self) -> dict:
        return {
            "format": self.FORMAT_VERSION,
            "type": "arabic_target_character_ngram",
            "order": self.order,
            "alpha": self.alpha,
            "vocab_tokens": list(self.vocab_tokens),
            "tokens_seen": self.tokens_seen,
            "sequences_seen": self.sequences_seen,
            "contexts": {
                ",".join(map(str, context)): {str(token): count for token, count in counts.items()}
                for context, counts in self.contexts.items()
            },
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "wt", encoding="utf-8") as stream:
            json.dump(self.to_dict(), stream, ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def load(cls, path: str | Path, *, vocab_tokens: Sequence[str] | None = None) -> "CharNgramLM":
        path = Path(path)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as stream:
            data = json.load(stream)
        if data.get("format") != cls.FORMAT_VERSION or data.get("type") != "arabic_target_character_ngram":
            raise ValueError(f"unsupported character LM file: {path}")
        tokens = data["vocab_tokens"]
        if vocab_tokens is not None and tuple(vocab_tokens) != tuple(tokens):
            raise ValueError("character LM target vocabulary differs from the M2 checkpoint")
        contexts = {}
        for context, counts in data["contexts"].items():
            key = tuple(int(part) for part in context.split(",")) if context else ()
            contexts[key] = {int(token): int(count) for token, count in counts.items()}
        return cls(tokens, order=int(data["order"]), alpha=float(data["alpha"]),
                   contexts=contexts, tokens_seen=int(data["tokens_seen"]),
                   sequences_seen=int(data["sequences_seen"]))
