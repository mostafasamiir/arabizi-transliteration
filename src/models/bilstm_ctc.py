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
import re
from pathlib import Path
import time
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


def _logaddexp(left: float, right: float) -> float:
    """Stable log(exp(left) + exp(right)) for Python float beam scores."""
    if left == -math.inf:
        return right
    if right == -math.inf:
        return left
    high, low = (left, right) if left >= right else (right, left)
    return high + math.log1p(math.exp(low - high))


def ctc_prefix_beam_search(log_probs: torch.Tensor, output_length: int, blank_id: int,
                           *, beam_width: int = 4, suppressed_ids: Sequence[int] = (0, 1, 2),
                           token_top_k: int | None = None, lm=None,
                           lm_weight: float = 0.0) -> list[int]:
    """Decode one ``[time, classes]`` CTC sequence by prefix beam search.

    Each prefix tracks separate blank-ending and nonblank-ending log mass.
    ``token_top_k`` optionally limits each frame to its highest-scoring
    nonblank labels; blank is always retained. ``None`` searches every label.
    """
    if log_probs.ndim != 2:
        raise ValueError("one CTC sequence must have shape [time, classes]")
    if output_length < 0 or output_length > log_probs.shape[0]:
        raise ValueError(f"invalid CTC output length {output_length}")
    if beam_width < 1:
        raise ValueError("beam_width must be positive")
    if token_top_k is not None and token_top_k < 1:
        raise ValueError("token_top_k must be positive or None")
    if lm_weight < 0 or (lm is None and lm_weight != 0):
        raise ValueError("lm_weight must be nonnegative and requires an LM when nonzero")
    classes = int(log_probs.shape[1])
    if not 0 <= blank_id < classes:
        raise ValueError("blank_id is outside the CTC class dimension")

    suppressed = {int(token) for token in suppressed_ids}
    suppressed.discard(blank_id)
    frames = log_probs[:output_length].detach().float().cpu().tolist()
    if token_top_k is None:
        candidates = [tuple(token for token in range(classes)
                            if token != blank_id and token not in suppressed)
                      for _ in range(output_length)]
    else:
        candidate_scores = log_probs[:output_length].detach().float().clone()
        candidate_scores[:, blank_id] = -torch.inf
        for token in suppressed:
            if 0 <= token < classes:
                candidate_scores[:, token] = -torch.inf
        k = min(token_top_k, max(0, classes - len(suppressed) - 1))
        if k:
            top_ids = torch.topk(candidate_scores, k=k, dim=-1).indices.cpu().tolist()
            candidates = [tuple(sorted(set(row))) for row in top_ids]
        else:
            candidates = [() for _ in range(output_length)]

    neg_inf = -math.inf
    # prefix -> (probability ending in blank, probability ending nonblank)
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, neg_inf)}
    for frame, frame_candidates in zip(frames, candidates):
        next_beams: dict[tuple[int, ...], list[float]] = {}

        def add(prefix: tuple[int, ...], *, blank: float = neg_inf,
                nonblank: float = neg_inf) -> None:
            scores = next_beams.setdefault(prefix, [neg_inf, neg_inf])
            scores[0] = _logaddexp(scores[0], blank)
            scores[1] = _logaddexp(scores[1], nonblank)

        for prefix, (p_blank, p_nonblank) in beams.items():
            total = _logaddexp(p_blank, p_nonblank)
            add(prefix, blank=total + frame[blank_id])
            for token in frame_candidates:
                token_score = frame[token]
                if prefix and token == prefix[-1]:
                    # Repeating a label without an intervening blank keeps the prefix.
                    add(prefix, nonblank=p_nonblank + token_score)
                    # A second copy is possible only from a blank-ending path.
                    extended = prefix + (token,)
                    lm_score = lm.score_next(prefix, token) if lm is not None and lm_weight else 0.0
                    add(extended, nonblank=p_blank + token_score + lm_weight * lm_score)
                else:
                    extended = prefix + (token,)
                    lm_score = lm.score_next(prefix, token) if lm is not None and lm_weight else 0.0
                    add(extended, nonblank=total + token_score + lm_weight * lm_score)

        ranked = sorted(next_beams.items(),
                        key=lambda item: (-_logaddexp(*item[1]), item[0]))
        beams = {prefix: (scores[0], scores[1])
                 for prefix, scores in ranked[:beam_width]}

    if not beams:
        return []
    return list(max(beams.items(), key=lambda item: (_logaddexp(*item[1]),
                                                      tuple(-x for x in item[0])))[0])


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
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.frame_position_embeddings = bool(model_cfg.get("frame_position_embeddings", False))
        self.frame_position_embedding = None
        if self.frame_position_embeddings:
            self.frame_position_embedding = nn.Embedding(self.repeat_factor, input_size)
            # Start as the original repeated-input model; fine-tuning can learn
            # distinct representations for the two CTC frames per character.
            nn.init.zeros_(self.frame_position_embedding.weight)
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
        if self.frame_position_embedding is not None:
            phase = torch.arange(features.shape[1], device=features.device) % self.repeat_factor
            features = features + self.frame_position_embedding(phase).unsqueeze(0)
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
    def predict_ids(self, src: torch.Tensor, src_len: torch.Tensor, *, decode: str = "greedy",
                    beam_width: int = 4, token_top_k: int | None = None,
                    lm=None, lm_weight: float = 0.0) -> list[list[int]]:
        was_training = self.training
        self.eval()
        try:
            log_probs, frame_lengths = self(src, src_len)
            if decode == "greedy":
                decoded = greedy_ctc_decode(log_probs, frame_lengths, self.blank_id)
            elif decode == "prefix_beam":
                decoded = [ctc_prefix_beam_search(
                    log_probs[:, i, :], int(length), self.blank_id,
                    beam_width=beam_width, token_top_k=token_top_k, lm=lm, lm_weight=lm_weight)
                    for i, length in enumerate(frame_lengths.tolist())]
            else:
                raise ValueError("decode must be 'greedy' or 'prefix_beam'")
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
    def predict(self, raw_rows: Sequence[str], *, batch_size: int = 64,
                decode: str = "greedy", beam_width: int = 4,
                token_top_k: int | None = None, lm=None,
                lm_weight: float = 0.0) -> list[str]:
        """Clean, predict, rejoin rows, and format Arabic digits per P6."""
        from src.preprocessing.cleaner import clean_franco, to_arabic_digits
        from src.preprocessing.chunker import join_row, split_row

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        plans = [split_row(clean_franco(row)) for row in raw_rows]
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
                if decode == "greedy":
                    decoded = self.predict_ids(src.to(device), lengths.to(device))
                elif decode == "prefix_beam":
                    decoded = self.predict_ids(src.to(device), lengths.to(device),
                                               decode=decode, beam_width=beam_width,
                                               token_top_k=token_top_k, lm=lm, lm_weight=lm_weight)
                else:
                    raise ValueError("decode must be 'greedy' or 'prefix_beam'")
                for (row_i, _, _), token_ids in zip(items, decoded):
                    outputs[row_i].append(self.arabic_vocab.decode(token_ids))
            return [to_arabic_digits(join_row(plan, row_outputs))
                    for plan, row_outputs in zip(plans, outputs)]
        finally:
            self.train(was_training)

    @torch.inference_mode()
    def predict_many(self, raw_rows: Sequence[str], *, batch_size: int = 64,
                     decoders: dict[str, tuple]) -> tuple[dict[str, list[str]], dict[str, float]]:
        """Decode the same model frame probabilities with several CTC decoders.

        Each decoder value is ``(method, beam_width, token_top_k)``. The
        returned times include model forward, decoding, and row reconstruction;
        model loading and reference scoring are excluded.
        """
        from src.preprocessing.cleaner import clean_franco, to_arabic_digits
        from src.preprocessing.chunker import join_row, split_row

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if not decoders:
            raise ValueError("at least one decoder is required")
        normalized = {}
        for name, spec in decoders.items():
            if len(spec) == 3:
                method, width, top_k = spec
                lm, lm_weight = None, 0.0
            elif len(spec) == 5:
                method, width, top_k, lm, lm_weight = spec
            else:
                raise ValueError("decoder specs must contain 3 values or 5 with LM and weight")
            if not name or method not in {"greedy", "prefix_beam"}:
                raise ValueError("decoder names must be nonempty and methods greedy or prefix_beam")
            if width < 1 or (top_k is not None and top_k < 1) or lm_weight < 0:
                raise ValueError("beam width and optional token_top_k must be positive")
            if lm is None and lm_weight != 0:
                raise ValueError("a nonzero LM weight requires an LM")
            if lm is not None and method != "prefix_beam":
                raise ValueError("an LM can only be used with prefix_beam decoding")
            normalized[name] = (method, width, top_k, lm, lm_weight)
        plans = [split_row(clean_franco(row)) for row in raw_rows]
        flat_chunks = [(row_i, chunk_i, chunk.text)
                       for row_i, plan in enumerate(plans)
                       for chunk_i, chunk in enumerate(plan.chunks)]
        outputs = {name: [[] for _ in plans] for name in normalized}
        timings = {name: 0.0 for name in normalized}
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
                forward_start = time.perf_counter()
                log_probs, frame_lengths = self(src.to(device), lengths.to(device))
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                forward_elapsed = time.perf_counter() - forward_start
                for name, (method, width, top_k, lm, lm_weight) in normalized.items():
                    decode_start = time.perf_counter()
                    if method == "greedy":
                        decoded = greedy_ctc_decode(log_probs, frame_lengths, self.blank_id)
                    else:
                        decoded = [ctc_prefix_beam_search(
                            log_probs[:, i, :], int(length), self.blank_id,
                            beam_width=width, token_top_k=top_k, lm=lm, lm_weight=lm_weight)
                            for i, length in enumerate(frame_lengths.tolist())]
                    for (row_i, _, _), token_ids, source_n in zip(items, decoded, lengths.tolist()):
                        limit = math.floor(1.3 * source_n + 10)
                        if len(token_ids) > limit:
                            LOGGER.warning("CTC output exceeded maximum length (%d > %d); truncating decoded output",
                                           len(token_ids), limit)
                            token_ids = token_ids[:limit]
                        outputs[name][row_i].append(self.arabic_vocab.decode(token_ids))
                    timings[name] += forward_elapsed + time.perf_counter() - decode_start
            predictions = {
                name: [to_arabic_digits(join_row(plan, row_outputs))
                       for plan, row_outputs in zip(plans, decoder_outputs)]
                for name, decoder_outputs in outputs.items()
            }
            return predictions, timings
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


def warm_start_m2(model: BiLSTMCTC, checkpoint_dir: str | Path) -> dict:
    """Initialize an F3 M2 model from saved weights, with a fresh optimizer.

    Exact architecture matches load exactly. A larger hidden size receives
    each old LSTM gate/direction in the corresponding leading slices, while
    newly added hidden units/layers and optional frame-position embeddings
    retain their normal initialization. Vocabulary and embedding dimensions
    must match; shrinking or changing feature families is rejected.
    """
    import yaml

    folder = Path(checkpoint_dir)
    required = ("config.yaml", "weights.pt", "vocab_franco.json", "vocab_arabic.json")
    missing = [name for name in required if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(f"M2 initialization checkpoint {folder} is missing {missing}")
    source_config = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8")) or {}
    source_model = source_config.get("model", {})
    if source_model.get("name") != "bilstm_ctc" or model.feature_mode != "embedding":
        raise ValueError("M2 warm start currently requires an F3 bilstm_ctc source and target")
    if source_model.get("feature", source_model.get("feature_mode", "embedding")) != "embedding":
        raise ValueError("M2 warm start source must use F3 character embeddings")

    source_franco = CharVocab.load(folder / "vocab_franco.json")
    source_arabic = CharVocab.load(folder / "vocab_arabic.json")
    if source_franco.tokens != model.franco_vocab.tokens or source_arabic.tokens != model.arabic_vocab.tokens:
        raise ValueError("warm-start checkpoint vocabularies differ from the target model")
    if int(source_model.get("embedding_dim", 128)) != model.feature.embedding_dim:
        raise ValueError("warm-start checkpoint and target embedding dimensions differ")
    source_hidden = int(source_model.get("hidden_size", 256))
    source_layers = int(source_model.get("num_layers", 2))
    if source_hidden > model.hidden_size or source_layers > model.num_layers:
        raise ValueError("warm start only supports unchanged or expanded hidden size/layer count")
    if int(source_model.get("repeat_factor", 2)) != model.repeat_factor:
        raise ValueError("warm-start checkpoint and target repeat factors differ")

    try:
        source_state = torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
    except TypeError:  # PyTorch versions before weights_only
        source_state = torch.load(folder / "weights.pt", map_location="cpu")
    target_state = model.state_dict()
    source_keys = set(source_state)
    target_keys = set(target_state)
    unexpected = sorted(source_keys - target_keys)
    if unexpected:
        raise ValueError(f"warm-start checkpoint has unexpected model weights: {unexpected[:8]}")

    lstm_key = re.compile(r"^encoder\.(weight_ih|weight_hh|bias_ih|bias_hh)_l(\d+)(_reverse)?$")
    transferred, fresh = [], []
    for key, target_tensor in target_state.items():
        if key not in source_state:
            match = lstm_key.match(key)
            if key == "frame_position_embedding.weight" or (match and int(match.group(2)) >= source_layers):
                fresh.append(key)
                continue
            raise ValueError(f"warm-start checkpoint is missing required weight {key}")
        source_tensor = source_state[key]
        if source_tensor.shape == target_tensor.shape:
            target_state[key] = source_tensor.to(dtype=target_tensor.dtype)
            transferred.append(key)
            continue

        match = lstm_key.match(key)
        if match:
            kind, layer_text, _direction = match.groups()
            layer = int(layer_text)
            old_h, new_h = source_hidden, model.hidden_size
            if layer >= source_layers or new_h <= old_h:
                raise ValueError(f"unsupported LSTM shape change for {key}: "
                                 f"{tuple(source_tensor.shape)} -> {tuple(target_tensor.shape)}")
            expanded = target_tensor.clone()
            for gate in range(4):
                old_rows = slice(gate * old_h, (gate + 1) * old_h)
                new_rows = slice(gate * new_h, gate * new_h + old_h)
                if kind.startswith("bias"):
                    expanded[new_rows] = source_tensor[old_rows].to(dtype=expanded.dtype)
                else:
                    old_cols, new_cols = source_tensor.shape[1], target_tensor.shape[1]
                    if old_cols == new_cols:
                        expanded[new_rows, :] = source_tensor[old_rows, :].to(dtype=expanded.dtype)
                    elif kind == "weight_hh" and old_cols == old_h and new_cols == new_h:
                        expanded[new_rows, :old_h] = source_tensor[old_rows, :].to(dtype=expanded.dtype)
                    elif (kind == "weight_ih" and layer > 0 and old_cols == 2 * old_h
                          and new_cols == 2 * new_h):
                        expanded[new_rows, :old_h] = source_tensor[old_rows, :old_h].to(dtype=expanded.dtype)
                        expanded[new_rows, new_h:new_h + old_h] = source_tensor[
                            old_rows, old_h:2 * old_h].to(dtype=expanded.dtype)
                    else:
                        raise ValueError(f"unsupported LSTM input shape change for {key}: "
                                         f"{tuple(source_tensor.shape)} -> {tuple(target_tensor.shape)}")
            target_state[key] = expanded
            transferred.append(key)
            continue

        if key == "projection.weight" and source_tensor.shape[0] == target_tensor.shape[0]:
            old_h, new_h = source_hidden, model.hidden_size
            if source_tensor.shape[1] != 2 * old_h or target_tensor.shape[1] != 2 * new_h:
                raise ValueError("unsupported output projection shape change")
            expanded = target_tensor.clone()
            expanded[:, :old_h] = source_tensor[:, :old_h].to(dtype=expanded.dtype)
            expanded[:, new_h:new_h + old_h] = source_tensor[:, old_h:2 * old_h].to(dtype=expanded.dtype)
            target_state[key] = expanded
            transferred.append(key)
            continue
        raise ValueError(f"unsupported warm-start shape change for {key}: "
                         f"{tuple(source_tensor.shape)} -> {tuple(target_tensor.shape)}")

    model.load_state_dict(target_state, strict=True)
    return {
        "source": str(folder),
        "source_hidden_size": source_hidden,
        "target_hidden_size": model.hidden_size,
        "source_layers": source_layers,
        "target_layers": model.num_layers,
        "transferred_tensors": len(transferred),
        "newly_initialized_tensors": fresh,
    }


BiLSTMCTCModel = BiLSTMCTC
