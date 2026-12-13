"""F2: vectorized one-hot character features (Lecture 8, pp. 2–6)."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def one_hot(ids: torch.Tensor, vocab_size: int, *, pad_id: int = 0,
            dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Convert ``[B,T]`` integer IDs to ``[B,T,V]`` floats; PAD rows are zero."""
    if ids.ndim != 2:
        raise ValueError(f"ids must have shape [B,T], got {tuple(ids.shape)}")
    if ids.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise TypeError(f"ids must be an integer tensor, got {ids.dtype}")
    if vocab_size <= 0 or not 0 <= pad_id < vocab_size:
        raise ValueError("vocab_size must be positive and pad_id must be in range")
    if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= vocab_size):
        raise ValueError(f"IDs must be in [0, {vocab_size})")
    result = F.one_hot(ids.long(), num_classes=vocab_size).to(dtype=dtype)
    return result.masked_fill(ids.eq(pad_id).unsqueeze(-1), 0)


class OneHotCharacters(nn.Module):
    """Module wrapper for F2, with an explicit vocabulary and PAD ID."""

    def __init__(self, vocab_size: int, pad_id: int = 0) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.pad_id = int(pad_id)
        if self.vocab_size <= 0 or not 0 <= self.pad_id < self.vocab_size:
            raise ValueError("invalid vocabulary size or pad ID")

    @property
    def output_size(self) -> int:
        return self.vocab_size

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return one_hot(ids, self.vocab_size, pad_id=self.pad_id)


OneHotEncoder = OneHotCharacters
