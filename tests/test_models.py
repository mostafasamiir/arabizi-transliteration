"""Smoke tests for M4 (Member 4): the model trains, predicts, saves and loads.

Uses the tiny fake dataset from tests/conftest.py, so it runs in seconds on a laptop.
"""

import pytest

torch = pytest.importorskip("torch")

from src.features.vocab import CharVocab
from src.models.transformer import CharTransformer

SMALL = {"model": {"name": "transformer", "d_model": 32, "n_heads": 2, "encoder_layers": 1, "decoder_layers": 1,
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


def test_fast_decoding_matches_full_decoder(data_dir):
    """The cached one-position step must give the same scores as the full decoder."""
    torch.manual_seed(0)
    model = make_model(data_dir).eval()
    src = model._to_batch(["ana bet", "w da"])
    memory, src_pad = model.encode(src)
    caches = [memory.new_zeros((2, 0, memory.shape[-1])) for _ in model.transformer.decoder.layers]
    state = (memory, src_pad, caches)
    written = torch.full((2, 1), model.arabic_vocab.sos_id)
    for _ in range(5):
        fast, state = model._step(written[:, -1], state)
        full = torch.log_softmax(model.decode(written, memory, src_pad)[:, -1].float(), dim=-1)
        assert torch.allclose(fast, full, atol=1e-5)
        written = torch.cat([written, fast.argmax(-1, keepdim=True)], dim=1)


# ---------------------------------------------------------------- predictor + predict.py
def test_predictor_loads_and_predicts(data_dir, tmp_path):
    from src.inference.predictor import Predictor, model_type
    make_model(data_dir).save(tmp_path / "m4")
    assert model_type(tmp_path / "m4") == "transformer"
    predictor = Predictor.load(tmp_path / "m4", device="cpu", decode="greedy")
    out = predictor.predict(["ana bet 2024\nenta kbir", None])
    assert len(out) == 2 and out[0].count("\n") == 1
    assert not any(c in "0123456789" for text in out for c in text)    # P6 digits


def test_predict_script_writes_a_checked_submission(data_dir, tmp_path):
    import csv
    import subprocess
    import sys
    from pathlib import Path
    make_model(data_dir).save(tmp_path / "m4")
    test_csv = tmp_path / "test.csv"
    # Even legacy multiline inputs must produce one physical row per ID.
    test_csv.write_text('﻿ID,Franco\n1,"ana bet\nenta kbir"\n2,w da\n', encoding="utf-8")
    out = tmp_path / "sub.csv"
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, str(root / "scripts" / "predict.py"), "--checkpoint",
                             str(tmp_path / "m4"), "--input", str(test_csv), "--output", str(out),
                             "--greedy", "--device", "cpu"], capture_output=True, text=True)
    assert "[PASS] same IDs in the same order" in result.stdout, result.stdout + result.stderr
    assert "[PASS] single-line predictions" in result.stdout
    assert len(out.read_text(encoding="utf-8").splitlines()) == 3
    rows = list(csv.reader(open(out, encoding="utf-8", newline="")))
    assert rows[0] == ["ID", "Egyptian"] and [r[0] for r in rows[1:]] == ["1", "2"]


# ---------------------------------------------------------------- error analysis
def test_error_analysis_counts_the_right_categories():
    from src.evaluation.error_analysis import analyze
    refs = ["أنا عايزة", "إيه ده"]
    preds = ["انا عايزه", "إيه ده"]
    report = analyze(refs, preds, franco=["ana 3ayza", "eh dah"], train_words={"عايزة"})
    by_name = {row["category"]: row for row in report["categories"]}
    assert by_name["hamza forms ء أ إ آ ؤ ئ  (Arabizi 2)"]["errors"] == 1     # أ -> ا
    assert by_name["taa marbuta / haa  ة ه"]["errors"] == 1                  # ة -> ه
    assert by_name["ع  (Arabizi 3)"]["errors"] == 0
    assert {"reference": "أ", "predicted": "ا", "count": 1} in report["top_confusions"]
    assert report["cer_spelling_normalized"] < report["cer"]                 # أ/ا no longer counts
    seen = {row["words"]: row for row in report["seen_vs_unseen"]}
    assert seen["seen in training"]["errors"] == 1                           # عايزة -> عايزه


# ---------------------------------------------------------------- F6
def test_word_embeddings_train_on_our_text():
    pytest.importorskip("gensim")
    from src.features.word_embeddings import train_embeddings, words_of
    assert words_of("w el bet kbir, 3'aly?") == ["w", "el", "bet", "kbir", "3'aly"]
    sentences = [words_of("ana 3ayz aroo7 el bet"), words_of("enta 3ayez tegy el bet")] * 50
    vectors = train_embeddings(sentences, kind="fasttext", size=16, min_count=1, epochs=2)
    assert vectors["3ayz"].shape == (16,)
    assert vectors["3ayyz"].shape == (16,)       # FastText: an unseen spelling still gets a vector


# ---------------------------------------------------------------- M4.2 decoding script
def test_join_positions_mark_where_chunks_meet():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from m4_decoding import join_positions, metric_text
    from src.preprocessing.chunker import join_row, split_row
    plan = split_row("ana gay. enta fein?\n\ntamam", max_chars=12)
    outputs = ["أنا جاي.", "أنت فين؟", "تمام"]
    text = metric_text(join_row(plan, outputs))
    assert join_positions(plan, outputs) == [8]           # between "جاي." and " أنت"
    assert text[8:10] == " أ"
