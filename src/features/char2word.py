"""F5: character-to-word encoder (char-CNN → one vector per word).

Owner: Member 3 (stretch goal). Used by M3 when ``model.char2word: true``.

F4 looks a word up in a fixed word vocabulary, so a rare or misspelled word
(``3ayzaaa``, ``a7eeh``) gets the ``<unk>`` ID and loses its word context.
F5 instead *computes* a word vector from the word's own characters (Kim et
al. 2016 style char-CNN), so every spelling variant gets a vector and similar
spellings get similar vectors:

    word "7aga" ─ char embedding [L, e] ─ Conv1d (widths 2,3,4) ─ ReLU ─ max over L ─ Linear ─ [d]

The vector is then copied to every character of that word, so the encoder
still reads one position per Franco character (same as F3/F4); whitespace
positions get a zero vector. Words longer than ``max_word_len`` (32) are
read from their first 32 characters only (99.9% of words are shorter; the
long ones are URLs/noise).

It is trained jointly with M3 from random initialisation (no external data).
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn

from src.preprocessing.tokenizer import tokenize_word_spans


def word_index_map(texts: Sequence[str], width: int, *, max_word_len: int = 32):
    """Locate the words of each text.

    Returns ``(starts, lengths, positions)``:

    * ``starts``    – ``LongTensor[W, 2]``: (batch row, first char) of each word;
    * ``lengths``   – ``LongTensor[W]``: characters read by the CNN (≤ ``max_word_len``);
    * ``positions`` – ``LongTensor[B, width]``: word number + 1 for each character
      (0 = whitespace / padding), to scatter word vectors back to characters.

    >>> s, l, p = word_index_map(["ab  c"], 6)
    >>> s.tolist(), l.tolist(), p.tolist()
    ([[0, 0], [0, 4]], [2, 1], [[1, 1, 0, 0, 2, 0]])
    """
    starts, lengths = [], []
    positions = torch.zeros((len(texts), width), dtype=torch.long)
    for row, text in enumerate(texts):
        if len(text) > width:
            raise ValueError(f"text of length {len(text)} does not fit width {width}")
        for token in tokenize_word_spans(text):
            starts.append((row, token.start))
            lengths.append(min(token.end - token.start, max_word_len))
            positions[row, token.start:token.end] = len(starts)
    starts_t = torch.tensor(starts, dtype=torch.long).view(-1, 2)
    return starts_t, torch.tensor(lengths, dtype=torch.long), positions


class Char2WordEncoder(nn.Module):
    """Char-CNN that maps each word's characters to one ``output_dim`` vector (F5)."""

    def __init__(self, vocab_size: int, *, char_dim: int = 32, filters: int = 64,
                 widths: Sequence[int] = (2, 3, 4), output_dim: int = 64, pad_id: int = 0,
                 max_word_len: int = 32) -> None:
        super().__init__()
        if min(vocab_size, char_dim, filters, output_dim, max_word_len) <= 0 or not widths:
            raise ValueError("invalid char2word dimensions")
        self.pad_id = int(pad_id)
        self.max_word_len = int(max_word_len)
        self.output_dim = int(output_dim)
        self.embedding = nn.Embedding(vocab_size, char_dim, padding_idx=pad_id)
        # padding=w-1 lets a 1-character word still fill every filter width.
        self.convs = nn.ModuleList(nn.Conv1d(char_dim, filters, w, padding=w - 1) for w in widths)
        self.project = nn.Linear(filters * len(widths), output_dim)

    def encode_words(self, word_chars: torch.Tensor, word_lengths: torch.Tensor) -> torch.Tensor:
        """``word_chars [W, L]`` (padded char IDs) → ``[W, output_dim]``."""
        x = self.embedding(word_chars).transpose(1, 2)                 # [W, e, L]
        pooled = []
        for conv in self.convs:
            h = torch.relu(conv(x))                                    # [W, f, L + w - 1]
            # Ignore positions that only saw padding: valid outputs are the first len + w - 1.
            width = conv.kernel_size[0]
            valid = torch.arange(h.shape[-1], device=h.device).unsqueeze(0) < (word_lengths + width - 1).unsqueeze(1)
            h = h.masked_fill(~valid.unsqueeze(1), 0.0)                # ReLU output ≥ 0, so 0 is neutral for max
            pooled.append(h.max(dim=-1).values)
        return torch.tanh(self.project(torch.cat(pooled, dim=-1)))

    def forward(self, src: torch.Tensor, texts: Sequence[str]) -> torch.Tensor:
        """Per-character word vectors ``[B, T, output_dim]`` for a padded char batch ``src [B, T]``."""
        b, t = src.shape
        starts, lengths, positions = word_index_map(texts, t, max_word_len=self.max_word_len)
        out = src.new_zeros((b, t, self.output_dim), dtype=self.project.weight.dtype)
        if len(lengths) == 0:
            return out
        starts, lengths, positions = starts.to(src.device), lengths.to(src.device), positions.to(src.device)
        offsets = torch.arange(int(lengths.max()), device=src.device)
        cols = starts[:, 1:2] + offsets.unsqueeze(0)                   # [W, L]
        inside = offsets.unsqueeze(0) < lengths.unsqueeze(1)
        cols = torch.where(inside, cols, torch.zeros_like(cols))
        word_chars = src[starts[:, 0:1].expand_as(cols), cols]
        word_chars = torch.where(inside, word_chars, torch.full_like(word_chars, self.pad_id))
        vectors = self.encode_words(word_chars, lengths)               # [W, d]
        table = torch.cat([vectors.new_zeros((1, self.output_dim)), vectors], dim=0)
        return table[positions]                                        # [B, T, d]
