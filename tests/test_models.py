"""Smoke tests for M4 (Member 4): the model trains, predicts, saves and loads.

Uses the tiny fake dataset from tests/conftest.py, so it runs in seconds on a laptop.
"""

import pytest

torch = pytest.importorskip("torch")

from src.features.vocab import CharVocab
from src.models.transformer import CharTransformer

SMALL = {"model": {"d_model": 32, "n_heads": 2, "encoder_layers": 1, "decoder_layers": 1,
                   "feedforward_size": 64, "dropout": 0.0},
         "evaluation": {"decode": "greedy", "beam_size": 3}}


def make_model(data_dir):
    franco = CharVocab.load(data_dir / "processed" / "vocab_franco.json")
    arabic = CharVocab.load(data_dir / "processed" / "vocab_arabic.json")
    return CharTransformer(franco, arabic, SMALL)


def make_batch(model, pairs):
    """Build a §6-style batch by hand from (franco, arabic) pairs."""
    fv, av = model.franco_vocab, model.arabic_vocab
    src_ids = [fv.encode(f) for f, _ in pairs]
    tgt_ids = [[av.sos_id] + av.encode(a) + [av.eos_id] for _, a in pairs]
    src = torch.full((len(pairs), max(map(len, src_ids))), fv.pad_id)
    tgt = torch.full((len(pairs), max(map(len, tgt_ids))), av.pad_id)
    for i, (s, t) in enumerate(zip(src_ids, tgt_ids)):
        src[i, :len(s)] = torch.tensor(s)
        tgt[i, :len(t)] = torch.tensor(t)
    return {"src": src, "tgt": tgt}


def test_loss_goes_down(data_dir):
    torch.manual_seed(0)
    model = make_model(data_dir)
    batch = make_batch(model, [("ana bet", "انا بيت"), ("w da", "و دا")])
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = None
    for _ in range(60):
        loss = model.training_step(batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        first = first if first is not None else loss.item()
    assert loss.item() < first / 2


def test_predict_gives_one_string_per_row(data_dir):
    model = make_model(data_dir)
    rows = ["ana bet\n\nenta kbir", "w da", ""]
    for mode in ("greedy", "beam"):
        out = model.predict(rows, batch_size=2, decode=mode)
        assert len(out) == 3
        assert all(isinstance(text, str) for text in out)
        assert out[0].count("\n") == 2           # line breaks (and the empty line) kept


def test_save_and_load_give_same_output(data_dir, tmp_path):
    torch.manual_seed(0)
    model = make_model(data_dir)
    model.save(tmp_path / "ckpt")
    loaded = CharTransformer.load(tmp_path / "ckpt")
    rows = ["ana bet", "enta kbir"]
    assert model.predict(rows, decode="greedy") == loaded.predict(rows, decode="greedy")
