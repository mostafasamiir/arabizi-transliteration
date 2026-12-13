"""F3: trainable character embeddings (Lecture 8, pp. 14–16)."""

from __future__ import annotations

import torch
from torch import nn


class CharEmbedding(nn.Embedding):
    """Embedding layer for source or target character IDs.

    The embedding is randomly initialized and trained with the downstream
    model; this is distinct from corpus-trained word2vec/FastText features.
    PyTorch initializes ``padding_idx`` to zero and excludes it from gradients.
    """

    def __init__(self, vocab_size: int, embedding_dim: int, pad_id: int = 0,
                 **kwargs) -> None:
        if vocab_size <= 0 or embedding_dim <= 0:
            raise ValueError("vocab_size and embedding_dim must be positive")
        if not 0 <= pad_id < vocab_size:
            raise ValueError("pad_id must be inside the vocabulary")
        super().__init__(vocab_size, embedding_dim, padding_idx=pad_id, **kwargs)
        self.vocab_size = int(vocab_size)
        self.embedding_dim = int(embedding_dim)
        self.pad_id = int(pad_id)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if ids.dtype != torch.long:
            raise TypeError(f"character IDs must be torch.long, got {ids.dtype}")
        if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= self.vocab_size):
            raise ValueError(f"IDs must be in [0, {self.vocab_size})")
        return super().forward(ids)


CharacterEmbedding = CharEmbedding
