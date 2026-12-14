"""M3: character encoder–decoder LSTM with attention, plus F4 word features.

Owner: Member 3. Features: **F3** (trainable character embeddings, Member 2's
``CharEmbedding``) and **F4** (``src/features/word_features.py``: for every
character, the ID, length, digit/vowel pattern, clitic flags and position
of its word). Optional **F5** (``model.char2word: true``,
``src/features/char2word.py``): a char-CNN word vector for every character.

Architecture (Luong et al. 2015, "general" attention)::

    Franco chars ─ F3 embedding ┐
    F4 word id / length / dense ┴ concat ─ BiLSTM encoder (2 layers) ─ H_enc [B,T,2h]
                                                         │ final states ─ bridge ─ decoder init
    <sos> y1 … yn ─ target embedding ─ LSTM decoder ─ s_t ─ attention over H_enc ─ c_t
                                                    tanh(W [s_t ; c_t]) ─ softmax over Arabic chars

* **Training** uses full teacher forcing: the gold previous character is fed
  at every step, so the decoder LSTM runs over the whole target in one cuDNN
  call and attention is computed for all steps at once. (Luong's "input
  feeding" would force a Python loop over ~250 steps per batch; transliteration
  is almost monotonic, so we keep the fast version.)
* **Decoding** goes through ``src/inference/decoding.py``: greedy during
  training (dev_small), beam 5 + length penalty 0.6 for final results, at most
  ``1.3 × chunk + 10`` characters per chunk (INTERFACES §7.1).
* ``evaluation.beam_stop`` (``k_finished`` default, or ``bounded``) picks
  when beam search ends an item (see ``decoding.beam_search``).
* ``model.word_dropout`` (default 0): during training only, that share of
  known words get the unknown word ID (one draw per word, shared by all its
  characters), so the model also learns to read words F4 does not know.
  Character, length and dense features are kept.
* :meth:`attention_map` returns the attention matrix of one chunk for the
  plots in ``notebooks/04_model_comparison.ipynb``.

The public API is the model contract (INTERFACES §7): ``training_step``,
``predict`` (raw rows in, finished Arabic rows out), ``save`` / ``load``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.features.char2word import Char2WordEncoder
from src.features.char_embeddings import CharEmbedding
from src.features.vocab import CharVocab
from src.features.word_features import (NUM_DENSE, NUM_LENGTH_IDS, WORD_PAD, WORD_SPACE, WORD_UNK,
                                        WordVocab, batch_word_features)
from src.inference.decoding import STOP_MODES, beam_search, greedy_decode, max_output_length


class Seq2SeqAttention(nn.Module):
    """Attention encoder–decoder over characters (M3)."""

    def __init__(self, franco_vocab: CharVocab, arabic_vocab: CharVocab, config: dict | None = None,
                 *, word_vocab: WordVocab | None = None) -> None:
        super().__init__()
        self.config = dict(config or {})
        cfg = self.config.get("model", self.config)
        ev = self.config.get("evaluation") or {}
        self.franco_vocab = franco_vocab
        self.arabic_vocab = arabic_vocab
        self.use_word_features = bool(cfg.get("word_features", True))
        if self.use_word_features and word_vocab is None:
            raise ValueError("model.word_features is on (F4) but no word vocabulary was given")
        self.word_vocab = word_vocab if self.use_word_features else None

        emb = int(cfg.get("embedding_dim", 128))
        hidden = int(cfg.get("hidden_size", 256))
        layers = int(cfg.get("num_layers", 2))
        dec_hidden = int(cfg.get("decoder_hidden_size", 512))
        dec_layers = int(cfg.get("decoder_layers", 1))
        tgt_emb = int(cfg.get("target_embedding_dim", 128))
        dropout = float(cfg.get("dropout", 0.2))
        self.label_smoothing = float(cfg.get("label_smoothing", 0.0))
        if min(emb, hidden, layers, dec_hidden, dec_layers, tgt_emb) <= 0 or not 0 <= dropout < 1:
            raise ValueError("invalid seq2seq dimensions or dropout")
        self.decode_mode = ev.get("decode", "beam")
        self.beam_size = int(ev.get("beam_size", 5))
        self.length_penalty = float(ev.get("length_penalty", 0.6))
        self.beam_stop = ev.get("beam_stop", "k_finished")
        if self.decode_mode not in {"beam", "greedy"}:
            raise ValueError("evaluation.decode must be 'beam' or 'greedy'")
        if self.beam_stop not in STOP_MODES:
            raise ValueError(f"evaluation.beam_stop must be one of {STOP_MODES}")
        self.word_dropout = float(cfg.get("word_dropout", 0.0))
        if not 0 <= self.word_dropout < 1:
            raise ValueError("model.word_dropout must be in [0, 1)")

        # ---- encoder -------------------------------------------------------
        self.src_embedding = CharEmbedding(len(franco_vocab), emb, franco_vocab.pad_id)
        enc_in = emb
        if self.use_word_features:
            w_dim = int(cfg.get("word_embedding_dim", 64))
            l_dim = int(cfg.get("length_embedding_dim", 8))
            self.word_embedding = nn.Embedding(len(self.word_vocab), w_dim, padding_idx=WORD_PAD)
            self.length_embedding = nn.Embedding(NUM_LENGTH_IDS, l_dim, padding_idx=0)
            enc_in += w_dim + l_dim + NUM_DENSE
        self.use_char2word = bool(cfg.get("char2word", False))
        if self.use_char2word:                                         # F5 (stretch goal)
            self.char2word = Char2WordEncoder(len(franco_vocab), char_dim=int(cfg.get("char2word_char_dim", 32)),
                                              filters=int(cfg.get("char2word_filters", 64)),
                                              output_dim=int(cfg.get("char2word_dim", 64)),
                                              pad_id=franco_vocab.pad_id)
            enc_in += self.char2word.output_dim
        self.input_dropout = nn.Dropout(dropout)
        self.encoder = nn.LSTM(enc_in, hidden, num_layers=layers, batch_first=True, bidirectional=True,
                               dropout=dropout if layers > 1 else 0.0)
        self.dec_layers = dec_layers
        self.bridge_h = nn.Linear(2 * hidden, dec_hidden * dec_layers)
        self.bridge_c = nn.Linear(2 * hidden, dec_hidden * dec_layers)

        # ---- decoder -------------------------------------------------------
        self.tgt_embedding = nn.Embedding(len(arabic_vocab), tgt_emb, padding_idx=arabic_vocab.pad_id)
        self.decoder = nn.LSTM(tgt_emb, dec_hidden, num_layers=dec_layers, batch_first=True,
                               dropout=dropout if dec_layers > 1 else 0.0)
        self.attn_key = nn.Linear(2 * hidden, dec_hidden, bias=False)      # Luong "general"
        self.combine = nn.Linear(dec_hidden + 2 * hidden, dec_hidden)
        self.output_dropout = nn.Dropout(dropout)
        self.output = nn.Linear(dec_hidden, len(arabic_vocab))
        # Control tokens are never real output characters.
        self.banned_ids = (arabic_vocab.pad_id, arabic_vocab.sos_id, arabic_vocab.blank_id)

    # ------------------------------------------------------------------
    # encoder / attention
    # ------------------------------------------------------------------
    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def encode(self, src: torch.Tensor, src_len: torch.Tensor, texts: Sequence[str]):
        """Return ``(memory [B,T,2h], keys [B,T,d], mask [B,T], (h0, c0))``."""
        if src.ndim != 2 or src_len.ndim != 1 or src.shape[0] != len(src_len):
            raise ValueError("src must be [B,T] and src_len [B]")
        if bool((src_len <= 0).any()) or bool((src_len > src.shape[1]).any()):
            raise ValueError("src_len must be positive and no greater than the padded width")
        if len(texts) != src.shape[0]:
            raise ValueError("one Franco text per batch row is needed for F4")
        x = self.src_embedding(src)
        if self.use_word_features:
            word_ids, length_ids, dense = batch_word_features(texts, self.word_vocab, width=src.shape[1])
            if self.training and self.word_dropout > 0:
                word_ids = drop_words(word_ids, self.word_dropout)
            word_ids, length_ids, dense = (t.to(src.device) for t in (word_ids, length_ids, dense))
            x = torch.cat([x, self.word_embedding(word_ids), self.length_embedding(length_ids),
                           dense.to(x.dtype)], dim=-1)
        if self.use_char2word:
            x = torch.cat([x, self.char2word(src, texts).to(x.dtype)], dim=-1)
        x = self.input_dropout(x)
        packed = pack_padded_sequence(x, src_len.detach().cpu(), batch_first=True, enforce_sorted=False)
        out, (h_n, _c_n) = self.encoder(packed)
        memory, _ = pad_packed_sequence(out, batch_first=True, total_length=src.shape[1])
        final = torch.cat([h_n[-2], h_n[-1]], dim=-1)                     # last layer, fwd + bwd
        b = src.shape[0]
        h0 = torch.tanh(self.bridge_h(final)).view(b, self.dec_layers, -1).transpose(0, 1).contiguous()
        c0 = torch.tanh(self.bridge_c(final)).view(b, self.dec_layers, -1).transpose(0, 1).contiguous()
        mask = torch.arange(src.shape[1], device=src.device).unsqueeze(0) < src_len.to(src.device).unsqueeze(1)
        return memory, self.attn_key(memory), mask, (h0, c0)

    def attend(self, queries: torch.Tensor, memory: torch.Tensor, keys: torch.Tensor,
               mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``queries [B,U,d]`` → logits ``[B,U,V]`` and attention weights ``[B,U,T]``."""
        scores = torch.bmm(queries, keys.transpose(1, 2)).float()
        scores = scores.masked_fill(~mask.unsqueeze(1), float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(weights.to(memory.dtype), memory)
        combined = torch.tanh(self.combine(torch.cat([queries, context], dim=-1)))
        return self.output(self.output_dropout(combined)), weights

    # ------------------------------------------------------------------
    # training
    # ------------------------------------------------------------------
    def forward(self, src: torch.Tensor, src_len: torch.Tensor, tgt_in: torch.Tensor,
                texts: Sequence[str]) -> torch.Tensor:
        """Teacher-forced logits ``[B,U,V]`` for decoder inputs ``tgt_in`` (``<sos> y1 … yn``)."""
        memory, keys, mask, state = self.encode(src, src_len, texts)
        queries, _ = self.decoder(self.output_dropout(self.tgt_embedding(tgt_in)), state)
        logits, _ = self.attend(queries, memory, keys, mask)
        return logits

    def training_step(self, batch: dict) -> torch.Tensor:
        """Cross-entropy of the next character, ignoring padding (INTERFACES §6 batch)."""
        device = self.device
        src = batch["src"].to(device)
        src_len = batch["src_len"].to(device)
        tgt = batch["tgt"].to(device)
        if tgt.shape[1] < 2:
            raise ValueError("seq2seq targets must hold <sos> … <eos> (collate with ctc=False)")
        if bool((tgt[:, 0] != self.arabic_vocab.sos_id).any()):
            raise ValueError("seq2seq targets must start with <sos> (collate with ctc=False)")
        logits = self(src, src_len, tgt[:, :-1], batch["raw_franco"])
        gold = tgt[:, 1:]
        return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), gold.reshape(-1),
                               ignore_index=self.arabic_vocab.pad_id, label_smoothing=self.label_smoothing)

    # ------------------------------------------------------------------
    # decoding
    # ------------------------------------------------------------------
    def _step(self, tokens: torch.Tensor, state):
        h, c, memory, keys, mask = state
        out, (h, c) = self.decoder(self.tgt_embedding(tokens).unsqueeze(1), (h, c))
        logits, _ = self.attend(out, memory, keys, mask)
        return F.log_softmax(logits[:, 0].float(), dim=-1), (h, c, memory, keys, mask)

    @staticmethod
    def _reorder(state, index: torch.Tensor):
        h, c, memory, keys, mask = state
        return (h.index_select(1, index), c.index_select(1, index), memory.index_select(0, index),
                keys.index_select(0, index), mask.index_select(0, index))

    def _batch(self, texts: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = [self.franco_vocab.encode(t) for t in texts]
        if any(not seq for seq in encoded):
            raise ValueError("cannot decode an empty chunk")
        lengths = torch.tensor([len(seq) for seq in encoded], dtype=torch.long)
        src = torch.full((len(encoded), int(lengths.max())), self.franco_vocab.pad_id, dtype=torch.long)
        for i, seq in enumerate(encoded):
            src[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        return src.to(self.device), lengths.to(self.device)

    @torch.inference_mode()
    def decode_chunks(self, texts: Sequence[str], *, decode: str | None = None, stats: list | None = None,
                      n_best: int | None = None) -> list:
        """Transliterate already-cleaned chunks (≤256 chars each) in one batch.

        ``stats``: a list that gets one beam-search record per chunk
        (``decoding.beam_search``); greedy records only ``reason`` and length.
        ``n_best``: beam only; return per chunk up to ``n_best`` candidate
        dicts (``text``, ``log_prob``, ``score``, ``status``), best first.
        """
        decode = decode or self.decode_mode
        if decode not in {"beam", "greedy"}:
            raise ValueError("decode must be 'beam' or 'greedy'")
        was_training = self.training
        self.eval()
        try:
            src, src_len = self._batch(texts)
            memory, keys, mask, (h, c) = self.encode(src, src_len, texts)
            state = (h, c, memory, keys, mask)
            caps = [max_output_length(len(t)) for t in texts]
            common = dict(max_lengths=caps, sos_id=self.arabic_vocab.sos_id, eos_id=self.arabic_vocab.eos_id,
                          device=self.device, banned_ids=self.banned_ids)
            if decode == "greedy":
                if n_best is not None:
                    raise ValueError("n_best candidates need beam search")
                ids = greedy_decode(self._step, state, **common)
                if stats is not None:
                    stats.extend({"reason": "cap" if len(seq) >= cap else "eos", "steps": len(seq),
                                  "best_length": len(seq)} for seq, cap in zip(ids, caps))
                return [self.arabic_vocab.decode(seq) for seq in ids]
            ids = beam_search(self._step, state, self._reorder, beam_size=self.beam_size,
                              alpha=self.length_penalty, stop=self.beam_stop, stats=stats, n_best=n_best,
                              **common)
            if n_best is None:
                return [self.arabic_vocab.decode(seq) for seq in ids]
            return [[{"text": self.arabic_vocab.decode(c["ids"]), "log_prob": c["log_prob"],
                      "score": c["score"], "status": c["status"]} for c in item] for item in ids]
        finally:
            self.train(was_training)

    @torch.inference_mode()
    def predict_chunks(self, raw_rows: Sequence[str], *, batch_size: int = 64, decode: str | None = None,
                       with_stats: bool = False, n_best: int | None = None) -> dict:
        """The steps of :meth:`predict` before joining, kept per chunk (for decoding studies).

        Returns ``{"plans", "outputs"}`` (``outputs[r][k]``: text of chunk ``k``
        of row ``r``), plus ``"stats"`` (same shape) when ``with_stats`` and
        ``"candidates"`` (same shape, lists of dicts) when ``n_best``. With
        ``n_best`` the outputs are the top candidates, so they equal a plain run.
        """
        from src.preprocessing.chunker import split_row
        from src.preprocessing.cleaner import clean_franco

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        plans = [split_row(clean_franco(row)) for row in raw_rows]
        flat = [(r, k, chunk.text) for r, plan in enumerate(plans) for k, chunk in enumerate(plan.chunks)]
        # Longest first: similar lengths share a batch, so little padding is decoded.
        order = sorted(range(len(flat)), key=lambda i: -len(flat[i][2]))
        outputs: list[list[str]] = [[""] * len(plan.chunks) for plan in plans]
        stats = [[None] * len(plan.chunks) for plan in plans] if with_stats else None
        cands = [[None] * len(plan.chunks) for plan in plans] if n_best else None
        for start in range(0, len(order), batch_size):
            part = [flat[i] for i in order[start:start + batch_size]]
            part_stats: list | None = [] if with_stats else None
            decoded = self.decode_chunks([p[2] for p in part], decode=decode, stats=part_stats, n_best=n_best)
            for j, (r, k, _) in enumerate(part):
                if n_best:
                    cands[r][k] = decoded[j]
                    outputs[r][k] = decoded[j][0]["text"] if decoded[j] else ""
                else:
                    outputs[r][k] = decoded[j]
                if with_stats:
                    stats[r][k] = part_stats[j]
        result = {"plans": plans, "outputs": outputs}
        if with_stats:
            result["stats"] = stats
        if n_best:
            result["candidates"] = cands
        return result

    @torch.inference_mode()
    def predict(self, raw_rows: Sequence[str], *, batch_size: int = 64, decode: str | None = None) -> list[str]:
        """Raw Franco rows → finished Arabic rows (clean, chunk, decode, join, P6 digits)."""
        from src.preprocessing.chunker import join_row
        from src.preprocessing.cleaner import to_arabic_digits

        done = self.predict_chunks(raw_rows, batch_size=batch_size, decode=decode)
        return [to_arabic_digits(join_row(plan, row)) for plan, row in zip(done["plans"], done["outputs"])]

    @torch.inference_mode()
    def attention_map(self, chunk: str) -> tuple[str, list[list[float]]]:
        """Greedy-decode one cleaned chunk; return ``(output, weights[U][T])`` for plotting."""
        was_training = self.training
        self.eval()
        try:
            src, src_len = self._batch([chunk])
            memory, keys, mask, (h, c) = self.encode(src, src_len, [chunk])
            token = torch.tensor([self.arabic_vocab.sos_id], device=self.device)
            out_ids, rows = [], []
            for _ in range(max_output_length(len(chunk))):
                o, (h, c) = self.decoder(self.tgt_embedding(token).unsqueeze(1), (h, c))
                logits, weights = self.attend(o, memory, keys, mask)
                logp = logits[0, 0].float()
                logp[list(self.banned_ids)] = float("-inf")
                token = logp.argmax().view(1)
                if int(token) == self.arabic_vocab.eos_id:
                    break
                out_ids.append(int(token))
                rows.append(weights[0, 0].tolist())
            return "".join(self.arabic_vocab.tokens[i] for i in out_ids), rows
        finally:
            self.train(was_training)

    # ------------------------------------------------------------------
    # checkpoint folder (INTERFACES §7.2)
    # ------------------------------------------------------------------
    def save(self, folder: str | Path) -> None:
        import yaml
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), folder / "weights.pt")
        (folder / "config.yaml").write_text(yaml.safe_dump(self.config, sort_keys=True, allow_unicode=True),
                                            encoding="utf-8")
        self.franco_vocab.save(folder / "vocab_franco.json")
        self.arabic_vocab.save(folder / "vocab_arabic.json")
        if self.word_vocab is not None:
            self.word_vocab.save(folder / "vocab_words.json")

    @classmethod
    def load(cls, folder: str | Path, *, map_location: str | torch.device = "cpu") -> "Seq2SeqAttention":
        import yaml
        folder = Path(folder)
        config = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8")) or {}
        words = folder / "vocab_words.json"
        model = cls(CharVocab.load(folder / "vocab_franco.json"), CharVocab.load(folder / "vocab_arabic.json"),
                    config, word_vocab=WordVocab.load(words) if words.is_file() else None)
        try:
            weights = torch.load(folder / "weights.pt", map_location=map_location, weights_only=True)
        except TypeError:
            weights = torch.load(folder / "weights.pt", map_location=map_location)
        model.load_state_dict(weights)
        return model.to(map_location)


def drop_words(word_ids: torch.Tensor, p: float, generator: torch.Generator | None = None) -> torch.Tensor:
    """Word-ID dropout: replace a share ``p`` of known words by ``WORD_UNK``.

    One random draw per **word**, shared by all of its characters (a word is
    a run of equal known IDs; spaces, padding and unknown words are never
    changed), so the model sees whole unknown words, as at test time.

    >>> ids = torch.tensor([[5, 5, 5, 2, 7, 7, 2, 1, 1, 0]])
    >>> drop_words(ids, 0.0).tolist() == ids.tolist()
    True
    >>> out = drop_words(ids, 0.999999)
    >>> out.tolist()
    [[1, 1, 1, 2, 1, 1, 2, 1, 1, 0]]
    """
    if p <= 0:
        return word_ids
    known = word_ids > WORD_SPACE
    prev = torch.nn.functional.pad(word_ids[:, :-1], (1, 0), value=WORD_PAD)
    prev_known = torch.nn.functional.pad(known[:, :-1], (1, 0), value=False)
    starts = known & ~(prev_known & (prev == word_ids))
    draws = torch.rand(word_ids.shape, generator=generator, device=word_ids.device) < p
    segment = torch.cumsum(starts.long(), dim=1)                        # word number of each char
    per_word = torch.zeros((word_ids.shape[0], word_ids.shape[1] + 1), device=word_ids.device)
    per_word.scatter_add_(1, segment, (draws & starts).float())
    drop = known & (per_word.gather(1, segment) > 0)
    return word_ids.masked_fill(drop, WORD_UNK)
