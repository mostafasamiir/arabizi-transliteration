"""Train-only character vocabularies shared by the sequence models.

The fixed special-token IDs are part of INTERFACES.md §5. Source and target
vocabularies are always separate, even where their character sets overlap.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping, Sequence


SPECIAL_TOKENS = ("<pad>", "<sos>", "<eos>", "<unk>", "<blank>")
SPECIAL_IDS = {name: i for i, name in enumerate(SPECIAL_TOKENS)}
VOCAB_VERSION = 1


class CharVocab:
    """A deterministic character vocabulary with fixed reserved IDs."""

    def __init__(
        self,
        counts: Mapping[str, int] | None = None,
        *,
        min_freq: int = 50,
        side: str = "unspecified",
        training_provenance: str = "official train chunks only",
        tokens: Sequence[str] | None = None,
        metadata: Mapping | None = None,
    ) -> None:
        if min_freq < 1:
            raise ValueError("min_freq must be at least 1")
        self.side = str(side)
        self.min_freq = int(min_freq)
        self.training_provenance = str(training_provenance)
        self.counts = {str(k): int(v) for k, v in (counts or {}).items()}
        self.metadata = dict(metadata or {})
        if tokens is None:
            counts_clean = {c: n for c, n in self.counts.items()
                            if len(c) == 1 and n >= self.min_freq and c not in SPECIAL_TOKENS}
            normal = sorted(counts_clean, key=lambda c: (-counts_clean[c], c))
            self.tokens = list(SPECIAL_TOKENS) + normal
        else:
            self.tokens = list(tokens)
        self._validate()
        self.token_to_id = {token: i for i, token in enumerate(self.tokens)}
        # Contract aliases are accepted alongside literal reserved token names.
        self._special_ids = dict(SPECIAL_IDS)

    @classmethod
    def from_texts(
        cls,
        texts: Iterable[str],
        *,
        min_freq: int = 50,
        side: str = "unspecified",
        training_provenance: str = "official train chunks only",
    ) -> "CharVocab":
        """Count code points incrementally; texts need not be materialized."""
        counts: Counter[str] = Counter()
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("vocabulary input must contain only strings")
            counts.update(text)
        return cls(counts, min_freq=min_freq, side=side,
                   training_provenance=training_provenance)

    @classmethod
    def from_counter(cls, counts: Mapping[str, int], **kwargs) -> "CharVocab":
        return cls(counts, **kwargs)

    def _validate(self) -> None:
        if len(self.tokens) < len(SPECIAL_TOKENS) or self.tokens[:5] != list(SPECIAL_TOKENS):
            raise ValueError(f"vocabulary must begin with fixed tokens {SPECIAL_TOKENS}")
        if any(not isinstance(t, str) or len(t) != 1 for t in self.tokens[5:]):
            raise ValueError("normal vocabulary entries must be single Unicode code points")
        if len(set(self.tokens)) != len(self.tokens):
            raise ValueError("vocabulary tokens must be unique")
        if any(not isinstance(n, int) or n < 0 for n in self.counts.values()):
            raise ValueError("character counts must be nonnegative integers")

    def __len__(self) -> int:
        return len(self.tokens)

    @property
    def pad_id(self) -> int:
        return SPECIAL_IDS["<pad>"]

    @property
    def sos_id(self) -> int:
        return SPECIAL_IDS["<sos>"]

    @property
    def eos_id(self) -> int:
        return SPECIAL_IDS["<eos>"]

    @property
    def unk_id(self) -> int:
        return SPECIAL_IDS["<unk>"]

    @property
    def blank_id(self) -> int:
        return SPECIAL_IDS["<blank>"]

    def special_id(self, name: str) -> int:
        """Get a reserved ID by token spelling or short name (e.g. ``pad``)."""
        key = name if name.startswith("<") else f"<{name}>"
        try:
            return SPECIAL_IDS[key]
        except KeyError as exc:
            raise KeyError(f"unknown special token {name!r}; expected one of {SPECIAL_TOKENS}") from exc

    def encode(self, text: str) -> list[int]:
        """Map each code point to its ID; unseen/rare characters become UNK."""
        if not isinstance(text, str):
            raise TypeError("text must be str")
        return [self.token_to_id.get(char, self.unk_id) for char in text]

    def decode(self, ids: Iterable[int]) -> str:
        """Decode IDs, dropping all special tokens including UNK per contract."""
        out = []
        for idx in ids:
            idx = int(idx)
            if idx < 0 or idx >= len(self.tokens):
                raise ValueError(f"token ID {idx} is outside vocabulary of size {len(self)}")
            if idx >= len(SPECIAL_TOKENS):
                out.append(self.tokens[idx])
        return "".join(out)

    def to_dict(self) -> dict:
        """Return a stable, JSON-serializable representation."""
        return {
            "version": VOCAB_VERSION,
            "side": self.side,
            "min_freq": self.min_freq,
            "training_provenance": self.training_provenance,
            "tokens": self.tokens,
            "token_counts": {k: self.counts[k] for k in sorted(self.counts)},
            "metadata": self.metadata,
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharVocab":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("version") != VOCAB_VERSION:
            raise ValueError(f"unsupported vocabulary version: {data.get('version')!r}")
        return cls(data.get("token_counts", {}), min_freq=data.get("min_freq", 50),
                   side=data.get("side", "unspecified"),
                   training_provenance=data.get("training_provenance", "unspecified"),
                   tokens=data.get("tokens"), metadata=data.get("metadata", {}))


Vocabulary = CharVocab
