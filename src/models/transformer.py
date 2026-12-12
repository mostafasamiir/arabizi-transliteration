"""M4: character-level Transformer encoder-decoder.

Owner: Member 4. Feature: F3 (trainable character embeddings, Member 2's
CharEmbedding) + learned position embeddings.

How it works (Vaswani et al. 2017, "Attention Is All You Need"):

    Franco chars -> char embedding + position embedding -> ENCODER (self-attention)
                                                               |
                                                            memory
                                                               |
    <sos> y1 y2 ... -> char embedding + position embedding -> DECODER -> next Arabic char

* The encoder lets every Franco character look at the whole chunk at once
  (unlike an LSTM, which reads left to right).
* The decoder writes the Arabic text one character at a time. A "causal
  mask" stops it from peeking at characters it has not written yet.
* We use PyTorch's ready-made nn.Transformer, so this file only adds the
  embeddings, the masks, the output layer and the model contract.

Model contract (INTERFACES.md §7), the same as M2 and M3:
    training_step(batch) -> loss
    predict(raw_rows)    -> finished Arabic rows
    save(folder) / load(folder)
"""

from pathlib import Path

import torch
import yaml
from torch import nn
from torch.nn import functional as F

from src.features.char_embeddings import CharEmbedding
from src.features.vocab import CharVocab
from src.inference.decoding import beam_search, greedy_decode, max_output_length

# Longest sequence the position embedding supports. Chunks are at most 256
# characters and outputs at most 1.3 * 256 + 10 = 342, so 512 is enough.
MAX_POSITIONS = 512


class CharTransformer(nn.Module):
    """Character-level Transformer encoder-decoder (M4)."""

    def __init__(self, franco_vocab, arabic_vocab, config=None):
        super().__init__()
        self.config = dict(config or {})
        model_cfg = self.config.get("model", {})
        eval_cfg = self.config.get("evaluation", {})

        self.franco_vocab = franco_vocab
        self.arabic_vocab = arabic_vocab

        # ---- settings from configs/transformer.yaml -----------------------
        d_model = model_cfg.get("d_model", 256)          # size of every character vector
        n_heads = model_cfg.get("n_heads", 4)            # attention heads
        enc_layers = model_cfg.get("encoder_layers", 3)
        dec_layers = model_cfg.get("decoder_layers", 3)
        ff_size = model_cfg.get("feedforward_size", 1024)
        dropout = model_cfg.get("dropout", 0.1)
        self.label_smoothing = model_cfg.get("label_smoothing", 0.0)

        self.decode_mode = eval_cfg.get("decode", "beam")   # "beam" or "greedy"
        self.beam_size = eval_cfg.get("beam_size", 5)
        self.length_penalty = eval_cfg.get("length_penalty", 0.6)

        # ---- layers ------------------------------------------------------------
        # F3: trainable character embeddings (Member 2's layer).
        self.src_embedding = CharEmbedding(len(franco_vocab), d_model, franco_vocab.pad_id)
        self.tgt_embedding = CharEmbedding(len(arabic_vocab), d_model, arabic_vocab.pad_id)

        # A Transformer has no idea of order by itself, so each position
        # (0, 1, 2, ...) gets its own learned vector that is added on.
        self.src_position = nn.Embedding(MAX_POSITIONS, d_model)
        self.tgt_position = nn.Embedding(MAX_POSITIONS, d_model)
        self.dropout = nn.Dropout(dropout)

        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=n_heads,
            num_encoder_layers=enc_layers,
            num_decoder_layers=dec_layers,
            dim_feedforward=ff_size,
            dropout=dropout,
            batch_first=True,      # INTERFACES §6: batch dimension first
        )
        # Turn off a PyTorch speed trick that only prints a warning for us.
        self.transformer.encoder.enable_nested_tensor = False
        self.transformer.encoder.use_nested_tensor = False

        # Turns each decoder vector into a score for every Arabic character.
        self.output = nn.Linear(d_model, len(arabic_vocab))

        # Tokens the model must never write as output.
        self.banned_ids = (arabic_vocab.pad_id, arabic_vocab.sos_id, arabic_vocab.blank_id)

    @property
    def device(self):
        return next(self.parameters()).device

    # ------------------------------------------------------------------
    # building blocks
    # ------------------------------------------------------------------
    def embed(self, ids, embedding, position):
        """Character IDs [B, T] -> vectors [B, T, d_model] (char + position)."""
        length = ids.shape[1]
        positions = torch.arange(length, device=ids.device).unsqueeze(0)   # [1, T]
        return self.dropout(embedding(ids) + position(positions))

    def causal_mask(self, length):
        """[T, T] mask: True where the decoder may NOT look (future characters)."""
        return torch.triu(torch.ones(length, length, dtype=torch.bool, device=self.device), diagonal=1)

    def encode(self, src):
        """Franco IDs [B, S] -> (memory [B, S, d_model], padding mask [B, S])."""
        src_pad = src == self.franco_vocab.pad_id          # True on padding
        x = self.embed(src, self.src_embedding, self.src_position)
        memory = self.transformer.encoder(x, src_key_padding_mask=src_pad)
        return memory, src_pad

    def decode(self, tgt_in, memory, src_pad):
        """Arabic IDs so far [B, U] -> scores for the next character [B, U, vocab]."""
        tgt_pad = tgt_in == self.arabic_vocab.pad_id
        y = self.embed(tgt_in, self.tgt_embedding, self.tgt_position)
        out = self.transformer.decoder(
            y,
            memory,
            tgt_mask=self.causal_mask(tgt_in.shape[1]),
            tgt_key_padding_mask=tgt_pad,
            memory_key_padding_mask=src_pad,
        )
        return self.output(out)

    # ------------------------------------------------------------------
    # training
    # ------------------------------------------------------------------
    def forward(self, src, tgt_in):
        memory, src_pad = self.encode(src)
        return self.decode(tgt_in, memory, src_pad)

    def training_step(self, batch):
        """One batch (INTERFACES §6) -> cross-entropy loss.

        "Teacher forcing": the decoder gets the correct Arabic text shifted by
        one (<sos> y1 y2 ...) and must predict the next character (y1 y2 ... <eos>).
        """
        src = batch["src"].to(self.device)
        tgt = batch["tgt"].to(self.device)          # <sos> y1 ... yn <eos> <pad> ...

        tgt_in = tgt[:, :-1]                         # <sos> y1 ... yn
        gold = tgt[:, 1:]                            # y1 ... yn <eos>

        logits = self(src, tgt_in)
        return F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            gold.reshape(-1),
            ignore_index=self.arabic_vocab.pad_id,   # padding does not count
            label_smoothing=self.label_smoothing,
        )

    # ------------------------------------------------------------------
    # decoding: plugs into Member 3's greedy_decode / beam_search
    # ------------------------------------------------------------------
    # The decoding functions call step(tokens, state) once per output
    # character. Running the whole decoder again on everything written so far
    # at every step would be very slow (step 300 would redo 300 positions).
    #
    # Speed trick ("caching"): the causal mask means old positions never
    # change, so each step only computes the NEWEST position. For every decoder
    # layer we keep `cache` = that layer's inputs for all positions so far; the
    # new position's self-attention looks at that cache. The result is exactly
    # the same as running the full decoder (checked in tests/test_models.py).
    #
    # state = (memory, src_pad, caches), caches = one tensor [N, t, d] per layer.

    def _step(self, tokens, state):
        memory, src_pad, caches = state
        t = caches[0].shape[1]                                   # how many tokens written so far
        position = torch.full_like(tokens, t)
        x = self.tgt_embedding(tokens) + self.tgt_position(position)
        x = x.unsqueeze(1)                                       # [N, 1, d]: the newest position only

        new_caches = []
        for layer, cache in zip(self.transformer.decoder.layers, caches):
            cache = torch.cat([cache, x], dim=1)                 # this layer's inputs so far
            new_caches.append(cache)
            # The same three blocks as nn.TransformerDecoderLayer (post-norm), for one position:
            attn = layer.self_attn(x, cache, cache, need_weights=False)[0]
            x = layer.norm1(x + attn)                            # 1. look at earlier Arabic letters
            attn = layer.multihead_attn(x, memory, memory, key_padding_mask=src_pad, need_weights=False)[0]
            x = layer.norm2(x + attn)                            # 2. look at the Franco chunk
            ff = layer.linear2(layer.activation(layer.linear1(x)))
            x = layer.norm3(x + ff)                              # 3. feed-forward
        if self.transformer.decoder.norm is not None:
            x = self.transformer.decoder.norm(x)

        log_probs = F.log_softmax(self.output(x[:, 0]).float(), dim=-1)
        return log_probs, (memory, src_pad, new_caches)

    @staticmethod
    def _reorder(state, index):
        """Beam search keeps / copies hypotheses: pick rows `index` of every tensor."""
        memory, src_pad, caches = state
        return memory[index], src_pad[index], [cache[index] for cache in caches]

    def _to_batch(self, texts):
        """List of Franco chunks -> padded ID tensor [B, S]."""
        encoded = [self.franco_vocab.encode(t) for t in texts]
        longest = max(len(ids) for ids in encoded)
        src = torch.full((len(texts), longest), self.franco_vocab.pad_id, dtype=torch.long)
        for i, ids in enumerate(encoded):
            src[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        return src.to(self.device)

    @torch.inference_mode()
    def decode_chunks(self, texts, decode=None):
        """Transliterate a list of cleaned chunks (each at most 256 characters)."""
        decode = decode or self.decode_mode
        was_training = self.training
        self.eval()

        src = self._to_batch(texts)
        memory, src_pad = self.encode(src)
        d_model = memory.shape[-1]
        n_layers = len(self.transformer.decoder.layers)
        caches = [memory.new_zeros((len(texts), 0, d_model)) for _ in range(n_layers)]
        state = (memory, src_pad, caches)

        settings = dict(
            max_lengths=[max_output_length(len(t)) for t in texts],
            sos_id=self.arabic_vocab.sos_id,
            eos_id=self.arabic_vocab.eos_id,
            device=self.device,
            banned_ids=self.banned_ids,
        )
        if decode == "greedy":
            ids = greedy_decode(self._step, state, **settings)
        else:
            ids = beam_search(self._step, state, self._reorder, beam_size=self.beam_size,
                              alpha=self.length_penalty, **settings)

        self.train(was_training)
        return [self.arabic_vocab.decode(seq) for seq in ids]

    @torch.inference_mode()
    def predict(self, raw_rows, batch_size=64, decode=None):
        """Raw Franco rows -> finished Arabic rows (INTERFACES §7).

        clean -> cut into chunks -> decode chunks in batches -> join back -> Arabic digits
        """
        from src.preprocessing.chunker import join_row, split_row
        from src.preprocessing.cleaner import clean_franco, to_arabic_digits

        # 1. Clean every row and cut it into chunks (Member 1's code).
        plans = [split_row(clean_franco(row)) for row in raw_rows]

        # 2. Make one flat list of (row number, chunk number, chunk text).
        all_chunks = []
        for r, plan in enumerate(plans):
            for k, chunk in enumerate(plan.chunks):
                all_chunks.append((r, k, chunk.text))

        # Sort longest first, so chunks in one batch have similar lengths (less padding).
        all_chunks.sort(key=lambda item: -len(item[2]))

        # 3. Decode the chunks batch by batch and put each output in its place.
        outputs = [[""] * len(plan.chunks) for plan in plans]
        for start in range(0, len(all_chunks), batch_size):
            batch = all_chunks[start:start + batch_size]
            texts = [text for (_, _, text) in batch]
            results = self.decode_chunks(texts, decode=decode)
            for (r, k, _), arabic in zip(batch, results):
                outputs[r][k] = arabic

        # 4. Join each row's chunks back together (keeps line breaks), digits -> ٠-٩.
        return [to_arabic_digits(join_row(plan, row_out)) for plan, row_out in zip(plans, outputs)]

    # ------------------------------------------------------------------
    # checkpoint folder (INTERFACES §7.2)
    # ------------------------------------------------------------------
    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), folder / "weights.pt")
        config_text = yaml.safe_dump(self.config, sort_keys=True, allow_unicode=True)
        (folder / "config.yaml").write_text(config_text, encoding="utf-8")
        self.franco_vocab.save(folder / "vocab_franco.json")
        self.arabic_vocab.save(folder / "vocab_arabic.json")

    @classmethod
    def load(cls, folder, map_location="cpu"):
        folder = Path(folder)
        config = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8")) or {}
        franco_vocab = CharVocab.load(folder / "vocab_franco.json")
        arabic_vocab = CharVocab.load(folder / "vocab_arabic.json")
        model = cls(franco_vocab, arabic_vocab, config)
        weights = torch.load(folder / "weights.pt", map_location=map_location, weights_only=True)
        model.load_state_dict(weights)
        return model.to(map_location)
