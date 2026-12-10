"""Tests for decoding (greedy / beam) and M3 Seq2SeqAttention (Member 3). CPU only, fake data."""

from __future__ import annotations

import json
import math
from functools import partial

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pyarrow")

from src.features.vocab import CharVocab
from src.features.word_features import WordVocab
from src.inference.decoding import beam_search, greedy_decode, length_penalty, max_output_length
from src.models.seq2seq_attention import Seq2SeqAttention
from src.training.dataset import ChunkDataset, collate_chunks
from src.training.trainer import Trainer, TrainerSettings, set_seed
from tests.test_training import make_dataset

PAD, SOS, EOS = 0, 1, 2


# ---------------------------------------------------------------------------
# decoding on a hand-made "model"
# ---------------------------------------------------------------------------

def table_step(table: dict[int, dict[int, float]], vocab: int = 6):
    """step() whose next-token distribution depends only on the previous token."""
    def step(tokens, state):
        rows = []
        for t in tokens.tolist():
            probs = torch.full((vocab,), 1e-9)
            for tok, p in table.get(t, {}).items():
                probs[tok] = p
            rows.append(torch.log(probs / probs.sum()))
        return torch.stack(rows), state
    return step


def reorder(state, index):
    return state.index_select(0, index)


# From <sos>: 3 (0.5) or 4 (0.4). After 3: eos/3/5 almost equal. After 4: eos 0.99.
TRAP = {SOS: {3: 0.5, 4: 0.4, 5: 0.1}, 3: {EOS: 0.34, 3: 0.33, 5: 0.33}, 4: {EOS: 0.99, 3: 0.01},
        5: {EOS: 1.0}}


def test_max_length_rule_and_length_penalty():
    assert max_output_length(256) == 342 and max_output_length(1) == 11
    assert length_penalty(1) == pytest.approx(1.0) and length_penalty(10, 0.6) == pytest.approx(2.5 ** 0.6)


def test_greedy_is_myopic_and_beam_finds_the_more_likely_output():
    state = torch.zeros(1)
    greedy = greedy_decode(table_step(TRAP), state, max_lengths=[10], sos_id=SOS, eos_id=EOS)
    beam = beam_search(table_step(TRAP), state, reorder, max_lengths=[10], sos_id=SOS, eos_id=EOS,
                       beam_size=5, alpha=0.6)
    assert greedy == [[3]]           # P = 0.5 * 0.34 = 0.17
    assert beam == [[4]]             # P = 0.4 * 0.99 = 0.40


def test_beam_size_one_equals_greedy_and_batches_are_independent():
    state = torch.zeros(3)
    caps = [10, 10, 10]
    g = greedy_decode(table_step(TRAP), state, max_lengths=caps, sos_id=SOS, eos_id=EOS)
    b = beam_search(table_step(TRAP), state, reorder, max_lengths=caps, sos_id=SOS, eos_id=EOS, beam_size=1)
    assert g == b == [[3], [3], [3]]


def test_decoding_always_stops_at_the_length_cap_and_respects_bans():
    never_ends = {SOS: {3: 0.9, EOS: 0.1}, 3: {3: 0.9, EOS: 0.1}}
    state = torch.zeros(2)
    g = greedy_decode(table_step(never_ends), state, max_lengths=[4, 7], sos_id=SOS, eos_id=EOS)
    assert [len(x) for x in g] == [4, 7]
    b = beam_search(table_step(never_ends), state, reorder, max_lengths=[4, 7], sos_id=SOS, eos_id=EOS)
    assert all(len(x) <= cap for x, cap in zip(b, [4, 7]))
    banned = greedy_decode(table_step(never_ends), torch.zeros(1), max_lengths=[3], sos_id=SOS, eos_id=EOS,
                           banned_ids=(3,))
    assert banned == [[]] or 3 not in banned[0]


def test_length_penalty_changes_the_choice_between_short_and_long_outputs():
    # empty output: P = 0.5 (L = 1);  [3, 4]: P = 0.5 * 1.0 * 0.8 = 0.4 (L = 3)
    table = {SOS: {EOS: 0.5, 3: 0.5}, 3: {4: 1.0}, 4: {EOS: 0.8, 3: 0.2}}
    run = partial(beam_search, table_step(table), torch.zeros(1), reorder, max_lengths=[10],
                  sos_id=SOS, eos_id=EOS)
    assert run(alpha=0.0) == [[]]          # raw log-probability: the empty output wins
    assert run(alpha=2.0) == [[3, 4]]      # a strong length normaliser prefers the longer one


# ---------------------------------------------------------------------------
# M3 model
# ---------------------------------------------------------------------------

M3_MODEL = {"name": "seq2seq_attention", "feature": "embedding", "word_features": True,
            "embedding_dim": 16, "word_embedding_dim": 8, "length_embedding_dim": 4, "hidden_size": 24,
            "num_layers": 1, "decoder_hidden_size": 32, "decoder_layers": 1, "target_embedding_dim": 16,
            "dropout": 0.1}


@pytest.fixture()
def data_dir(tmp_path):
    return make_dataset(tmp_path / "data")


def vocabs(data_dir):
    franco = CharVocab.load(data_dir / "processed" / "vocab_franco.json")
    arabic = CharVocab.load(data_dir / "processed" / "vocab_arabic.json")
    words = WordVocab.from_train_chunks(data_dir, min_freq=1, log=None)
    return franco, arabic, words


def test_m3_forward_shapes_loss_and_target_checks(data_dir):
    franco, arabic, words = vocabs(data_dir)
    model = Seq2SeqAttention(franco, arabic, {"model": M3_MODEL}, word_vocab=words)
    ds = ChunkDataset(data_dir, "train", franco, arabic, ctc=False)
    batch = collate_chunks([ds[i] for i in range(4)], franco, arabic, ctc=False)
    logits = model(batch["src"], batch["src_len"], batch["tgt"][:, :-1], batch["raw_franco"])
    assert logits.shape == (4, batch["tgt"].shape[1] - 1, len(arabic))
    loss = model.training_step(batch)
    assert torch.isfinite(loss) and loss.item() == pytest.approx(math.log(len(arabic)), rel=0.3)
    loss.backward()
    assert model.word_embedding.weight.grad is not None                 # F4 is really used
    ctc_batch = collate_chunks([ds[i] for i in range(4)], franco, arabic, ctc=True)
    with pytest.raises(ValueError, match="sos"):
        model.training_step(ctc_batch)
    with pytest.raises(ValueError, match="word vocabulary"):
        Seq2SeqAttention(franco, arabic, {"model": M3_MODEL})
    no_f4 = Seq2SeqAttention(franco, arabic, {"model": {**M3_MODEL, "word_features": False}})
    assert torch.isfinite(no_f4.training_step(batch))


def train_m3(data_dir, run_dir, steps=150, evaluator=None):
    set_seed(42)
    franco, arabic, words = vocabs(data_dir)
    config = {"model": dict(M3_MODEL), "evaluation": {"decode": "beam", "beam_size": 5, "length_penalty": 0.6},
              "training": {"batch_size": 8, "learning_rate": 0.01, "warmup_steps": 0, "max_steps": steps,
                           "log_every": 10, "eval_every": 50}}
    model = Seq2SeqAttention(franco, arabic, config, word_vocab=words)
    ds = ChunkDataset(data_dir, "train", franco, arabic, ctc=False)
    collate = partial(collate_chunks, franco_vocab=franco, arabic_vocab=arabic, ctc=False)
    trainer = Trainer(model, ds, collate, TrainerSettings.from_config(config), run_dir, config=config,
                      evaluator=evaluator, device="cpu", log=lambda _m: None)
    return trainer, trainer.train()


def test_m3_learns_the_toy_task_and_save_load_roundtrip(data_dir, tmp_path):
    from src.training.callbacks import DevSmallEvaluator

    evaluator = DevSmallEvaluator(data_dir / "processed" / "rows_dev_small.parquet")
    trainer, info = train_m3(data_dir, tmp_path / "m3", evaluator=evaluator)
    model = trainer.model
    assert info["best"]["cer"] < 0.2, info["eval_history"]
    rows = ["ana bet\nenta kbir", "W da"]
    greedy = model.predict(rows, decode="greedy")
    beam = model.predict(rows)                                          # config: beam 5
    assert len(beam) == 2 and beam[0].count("\n") == 1                 # one output line per input line
    assert model.decode_chunks(["ana bet"], decode="greedy") == [greedy[0].split("\n")[0]]
    model.beam_size = 1
    assert model.predict(rows) == greedy                                # beam 1 == greedy
    restored = Seq2SeqAttention.load(tmp_path / "m3")                   # best checkpoint folder
    assert (tmp_path / "m3" / "vocab_words.json").is_file()
    assert restored.predict(rows, decode="greedy") == Seq2SeqAttention.load(tmp_path / "m3").predict(
        rows, decode="greedy")
    out, weights = restored.attention_map("ana bet")
    assert len(weights) == len(out) and all(len(r) == len("ana bet") for r in weights)
    assert all(sum(r) == pytest.approx(1.0, abs=1e-4) for r in weights)


def test_m3_predict_handles_empty_lines_digits_and_long_rows(data_dir):
    franco, arabic, words = vocabs(data_dir)
    model = Seq2SeqAttention(franco, arabic, {"model": M3_MODEL}, word_vocab=words)
    rows = ["ana\n\nbet", "", "da " * 200]
    out = model.predict(rows, batch_size=2, decode="greedy")
    assert len(out) == 3 and out[0].count("\n") == 2 and out[1] == ""
    assert not any(ch in "0123456789" for ch in "".join(out))           # P6: Arabic-Indic digits only


def test_train_script_and_evaluate_route_for_m3(data_dir, tmp_path):
    import yaml
    from scripts.evaluate import _predict
    from scripts.train import main

    cfg = tmp_path / "m3_tiny.yaml"
    cfg.write_text(yaml.safe_dump({"model": dict(M3_MODEL), "vocabulary": {"word_min_freq": 1},
                                   "training": {"batch_size": 4, "warmup_steps": 2, "learning_rate": 0.01},
                                   "evaluation": {"decode": "beam", "beam_size": 2}}), encoding="utf-8")
    out = tmp_path / "ck"
    run = "m3_f3f4_2026-12-10_test"
    common = ["--run-name", run, "--data-dir", str(data_dir), "--output-dir", str(out), "--device", "cpu"]
    assert main(["--config", str(cfg), "--train-data", "tune", "--max-steps", "4", "--eval-every", "2",
                 "--checkpoint-every", "2", *common]) == 0
    run_dir = out / run
    assert (run_dir / "vocab_words.json").is_file() and (run_dir / "last" / "vocab_words.json").is_file()
    assert main(["--resume", "--max-steps", "6", *common]) == 0
    info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
    assert info["step"] == 6 and info["sessions"] == 2
    preds = _predict("M3", run_dir, {}, ["ana bet", "w da"], 8)
    assert len(preds) == 2 and all(isinstance(p, str) for p in preds)


def test_m3_with_f5_char2word_trains_and_roundtrips(data_dir, tmp_path):
    franco, arabic, words = vocabs(data_dir)
    config = {"model": {**M3_MODEL, "char2word": True, "char2word_dim": 8, "char2word_filters": 8}}
    model = Seq2SeqAttention(franco, arabic, config, word_vocab=words)
    ds = ChunkDataset(data_dir, "train", franco, arabic, ctc=False)
    batch = collate_chunks([ds[i] for i in range(4)], franco, arabic, ctc=False)
    loss = model.training_step(batch)
    loss.backward()
    assert model.char2word.project.weight.grad is not None
    model.save(tmp_path / "f5")
    restored = Seq2SeqAttention.load(tmp_path / "f5")
    assert restored.use_char2word
    assert restored.predict(["ana bet"], decode="greedy") == model.predict(["ana bet"], decode="greedy")
