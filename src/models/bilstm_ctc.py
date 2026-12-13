"""M2: stacked character BiLSTM with CTC sequence alignment.

The recurrent sequence encoder is grounded in Lecture 4 (pp. 3–18) and
sequence labeling in Lecture 10 (p. 11). Bidirectionality, CTC dynamic
programming, and greedy collapse are project-specific extensions. CTC is
used here because input and output lengths differ and no character alignment
is supplied.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.features.char_embeddings import CharEmbedding
from src.features.one_hot import OneHotCharacters
from src.features.vocab import CharVocab

LOGGER = logging.getLogger(__name__)


def repeat_each_timestep(features: torch.Tensor, factor: int = 2) -> torch.Tensor:
    """Repeat each time step in place (``a,b`` -> ``a,a,b,b``)."""
    if features.ndim != 3:
        raise ValueError("features must have shape [batch, time, feature]")
    if factor < 1:
        raise ValueError("repeat factor must be at least one")
    return features.repeat_interleave(factor, dim=1)


def ctc_minimum_frames(target: Sequence[int]) -> int:
    """Minimum CTC frames, including mandatory blanks between equal labels."""
    return len(target) + sum(a == b for a, b in zip(target, target[1:]))


def ctc_is_feasible(source_length: int, target: Sequence[int], repeat_factor: int = 2) -> bool:
    return repeat_factor * source_length >= ctc_minimum_frames(target)


def collapse_ctc_path(path: Sequence[int], blank_id: int,
                      suppressed_ids: Sequence[int] = ()) -> list[int]:
    """Collapse repeated frames before removing blanks, as CTC requires."""
    out: list[int] = []
    previous = None
    suppressed = set(suppressed_ids)
    for raw in path:
        token = int(raw)
        if token != previous and token != blank_id and token not in suppressed:
            out.append(token)
        previous = token
    return out


def greedy_ctc_decode(log_probs: torch.Tensor, output_lengths: torch.Tensor,
                      blank_id: int, *, suppressed_ids: Sequence[int] = (0, 1, 2)) -> list[list[int]]:
    """Decode ``[time,batch,classes]`` logits using each item's true length."""
    if log_probs.ndim != 3:
        raise ValueError("log_probs must have shape [time,batch,classes]")
    if len(output_lengths) != log_probs.shape[1]:
        raise ValueError("one output length is required for each batch item")
    paths = log_probs.argmax(dim=-1).transpose(0, 1)
    results = []
    for path, length in zip(paths, output_lengths):
        n = int(length)
        if n < 0 or n > log_probs.shape[0]:
            raise ValueError(f"invalid CTC output length {n}")
        results.append(collapse_ctc_path(path[:n].tolist(), blank_id, suppressed_ids))
    return results


class BiLSTMCTC(nn.Module):
    """Character sequence transducer supporting F2 one-hot and F3 embeddings."""

    def __init__(self, franco_vocab: CharVocab, arabic_vocab: CharVocab,
                 config: dict | None = None) -> None:
        super().__init__()
        self.config = dict(config or {})
        model_cfg = self.config.get("model", self.config)
        self.feature_mode = model_cfg.get("feature", model_cfg.get("feature_mode", "embedding"))
        if self.feature_mode not in {"one_hot", "embedding"}:
            raise ValueError("feature must be 'one_hot' or 'embedding'")
        self.franco_vocab = franco_vocab
        self.arabic_vocab = arabic_vocab
        self.repeat_factor = int(model_cfg.get("repeat_factor", 2))
        if self.repeat_factor != 2:
            raise ValueError("INTERFACES.md requires repeat_factor=2")
        embedding_dim = int(model_cfg.get("embedding_dim", 128))
        hidden_size = int(model_cfg.get("hidden_size", 256))
        num_layers = int(model_cfg.get("num_layers", 2))
        dropout = float(model_cfg.get("dropout", 0.2))
        if min(embedding_dim, hidden_size, num_layers) <= 0 or not 0 <= dropout < 1:
            raise ValueError("invalid BiLSTM dimensions or dropout")
        if self.feature_mode == "one_hot":
            self.feature = OneHotCharacters(len(franco_vocab), franco_vocab.pad_id)
            input_size = len(franco_vocab)
        else:
            self.feature = CharEmbedding(len(franco_vocab), embedding_dim, franco_vocab.pad_id)
            input_size = embedding_dim
        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.projection = nn.Linear(hidden_size * 2, len(arabic_vocab))
        self.blank_id = arabic_vocab.blank_id
        self.loss_fn = nn.CTCLoss(blank=self.blank_id, reduction="mean", zero_infinity=False)
        self.infeasible_policy = model_cfg.get("infeasible_policy", "error")
        if self.infeasible_policy not in {"error", "filter"}:
            raise ValueError("infeasible_policy must be 'error' or 'filter'")

    def forward(self, src: torch.Tensor, src_len: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return log probabilities ``[2T,B,V_tgt]`` and true frame lengths."""
        if src.ndim != 2 or src_len.ndim != 1 or src.shape[0] != len(src_len):
            raise ValueError("src must be [B,T] and src_len must be [B]")
        if src.dtype != torch.long:
            raise TypeError("src IDs must be torch.long")
        lengths = src_len.to(dtype=torch.long)
        if bool((lengths <= 0).any()) or bool((lengths > src.shape[1]).any()):
            raise ValueError("src_len must be positive and no greater than padded source width")
        features = self.feature(src)
        # Repeat INPUT features before the recurrent stack so adjacent frames
        # can acquire different context-dependent outputs.
        features = repeat_each_timestep(features, self.repeat_factor)
        frame_lengths = lengths * self.repeat_factor
        packed = pack_padded_sequence(features, frame_lengths.detach().cpu(),
                                      batch_first=True, enforce_sorted=False)
        encoded, _ = self.encoder(packed)
        encoded, _ = pad_packed_sequence(encoded, batch_first=True,
                                         total_length=features.shape[1])
        logits = self.projection(encoded).float()
        # PAD/SOS/EOS are control tokens, never CTC output labels. BLANK and
        # UNK remain available; UNK is dropped only by contract decoding.
        logits[..., [self.arabic_vocab.pad_id, self.arabic_vocab.sos_id,
                     self.arabic_vocab.eos_id]] = torch.finfo(logits.dtype).min
        log_probs = F.log_softmax(logits, dim=-1).transpose(0, 1).contiguous()
        return log_probs, frame_lengths

    def training_step(self, batch: dict) -> torch.Tensor:
        """Compute float32 CTC loss; invalid alignments fail or are logged/filtered."""
        src, src_len = batch["src"], batch["src_len"]
        tgt, tgt_len = batch["tgt"], batch["tgt_len"]
        if src.device != next(self.parameters()).device:
            src = src.to(next(self.parameters()).device)
            tgt = tgt.to(src.device)
            src_len = src_len.to(src.device)
            tgt_len = tgt_len.to(src.device)
        if tgt.ndim != 2 or len(tgt_len) != tgt.shape[0]:
            raise ValueError("CTC targets must be padded [B,U] with one true length per row")
        feasible: list[bool] = []
        invalid = []
        for i, (source_n, target_n) in enumerate(zip(src_len.tolist(), tgt_len.tolist())):
            target = tgt[i, :target_n].tolist()
            if any(token in {self.arabic_vocab.pad_id, self.arabic_vocab.sos_id,
                             self.arabic_vocab.eos_id, self.blank_id} for token in target):
                raise ValueError(f"CTC target {batch['ids'][i]} contains a control token")
            ok = ctc_is_feasible(source_n, target, self.repeat_factor)
            feasible.append(ok)
            if not ok:
                invalid.append((batch["ids"][i], source_n, len(target), ctc_minimum_frames(target)))
        if invalid and self.infeasible_policy == "error":
            details = ", ".join(f"{cid}: input={n}, target={t}, minimum_frames={need}"
                                 for cid, n, t, need in invalid[:8])
            raise ValueError(f"CTC-infeasible batch samples ({len(invalid)}): {details}")
        if invalid:
            LOGGER.warning("Filtering %d CTC-infeasible samples: %s", len(invalid), invalid[:8])
        selected = [i for i, ok in enumerate(feasible) if ok]
        if not selected:
            raise ValueError("all samples in batch are CTC-infeasible")
        log_probs, frame_lengths = self(src, src_len)
        select_tensor = torch.tensor(selected, dtype=torch.long, device=src.device)
        log_probs = log_probs.index_select(1, select_tensor).float()
        input_lengths = frame_lengths.index_select(0, select_tensor).detach().cpu()
        target_lengths = tgt_len.index_select(0, select_tensor).detach().cpu()
        flat_targets = torch.cat([tgt[i, :int(tgt_len[i])] for i in selected]).to(src.device)
        loss = self.loss_fn(log_probs, flat_targets, input_lengths, target_lengths)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("non-finite CTC loss")
        return loss

    @torch.inference_mode()
    def predict_ids(self, src: torch.Tensor, src_len: torch.Tensor) -> list[list[int]]:
        was_training = self.training
        self.eval()
        try:
            log_probs, frame_lengths = self(src, src_len)
            decoded = greedy_ctc_decode(log_probs, frame_lengths, self.blank_id)
            capped = []
            for row, source_n in zip(decoded, src_len.tolist()):
                limit = math.floor(1.3 * source_n + 10)
                if len(row) > limit:
                    LOGGER.warning("CTC output exceeded maximum length (%d > %d); truncating decoded output",
                                   len(row), limit)
                    row = row[:limit]
                capped.append(row)
            return capped
        finally:
            self.train(was_training)

    @torch.inference_mode()
    def predict(self, raw_rows: Sequence[str], *, batch_size: int = 64) -> list[str]:
        """Clean, predict, rejoin rows, and format Arabic digits per P6."""
        from src.preprocessing.cleaner import clean_franco, to_arabic_digits
        from src.preprocessing.chunker import join_row, split_row
        from src.preprocessing.normalizer import lowercase

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        lowercase_franco = bool((self.config.get("ablation") or {}).get("lowercase", False))
        cleaned_rows = [clean_franco(row) for row in raw_rows]
        if lowercase_franco:
            cleaned_rows = [lowercase(row) for row in cleaned_rows]
        plans = [split_row(row) for row in cleaned_rows]
        flat_chunks = [(row_i, chunk_i, chunk.text)
                       for row_i, plan in enumerate(plans)
                       for chunk_i, chunk in enumerate(plan.chunks)]
        outputs: list[list[str]] = [[] for _ in plans]
        device = next(self.parameters()).device
        was_training = self.training
        self.eval()
        try:
            for start in range(0, len(flat_chunks), batch_size):
                items = flat_chunks[start:start + batch_size]
                encoded = [self.franco_vocab.encode(text) for _, _, text in items]
                if any(not x for x in encoded):
                    raise ValueError("chunker returned an empty model input")
                lengths = torch.tensor([len(x) for x in encoded], dtype=torch.long)
                src = torch.full((len(encoded), int(lengths.max())), self.franco_vocab.pad_id,
                                 dtype=torch.long)
                for i, seq in enumerate(encoded):
                    src[i, :len(seq)] = torch.tensor(seq)
                decoded = self.predict_ids(src.to(device), lengths.to(device))
                for (row_i, chunk_i, _), token_ids in zip(items, decoded):
                    outputs[row_i].append(self.arabic_vocab.decode(token_ids))
            return [to_arabic_digits(join_row(plan, row_outputs))
                    for plan, row_outputs in zip(plans, outputs)]
        finally:
            self.train(was_training)

    def save(self, folder: str | Path) -> None:
        """Save model weights, config, and both vocabularies in one folder."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), folder / "weights.pt")
        try:
            import yaml
            (folder / "config.yaml").write_text(yaml.safe_dump(self.config, sort_keys=True), encoding="utf-8")
        except ImportError as exc:
            raise RuntimeError("saving checkpoint config requires PyYAML") from exc
        self.franco_vocab.save(folder / "vocab_franco.json")
        self.arabic_vocab.save(folder / "vocab_arabic.json")

    @classmethod
    def load(cls, folder: str | Path, *, map_location: str | torch.device = "cpu") -> "BiLSTMCTC":
        """Load a self-contained checkpoint folder."""
        folder = Path(folder)
        import yaml
        config = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8")) or {}
        franco = CharVocab.load(folder / "vocab_franco.json")
        arabic = CharVocab.load(folder / "vocab_arabic.json")
        model = cls(franco, arabic, config)
        try:
            weights = torch.load(folder / "weights.pt", map_location=map_location, weights_only=True)
        except TypeError:  # PyTorch versions before weights_only
            weights = torch.load(folder / "weights.pt", map_location=map_location)
        model.load_state_dict(weights)
        model.to(map_location)
        return model


BiLSTMCTCModel = BiLSTMCTC
