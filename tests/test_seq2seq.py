"""Tests for decoding (greedy / beam) and M3 Seq2SeqAttention (Member 3). CPU only, fake data."""

from __future__ import annotations

import json
import math
from functools import partial
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pyarrow")

from src.features.vocab import CharVocab
from src.features.word_features import WordVocab
from src.inference.decoding import beam_search, greedy_decode, length_penalty, max_output_length
from src.models.seq2seq_attention import Seq2SeqAttention
from src.training.dataset import ChunkDataset, collate_chunks
from src.training.trainer import Trainer, TrainerSettings, set_seed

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


# ---------------------------------------------------------------------------
# beam stopping: "k_finished" (team default) vs "bounded" (M3.1 study)
# ---------------------------------------------------------------------------

A, B = 3, 4


def history_step(logp: dict, vocab: int = 5, default=None):
    """step() whose scores depend on the WHOLE prefix; the state is the prefix tensor [N, t]."""
    default = default or {EOS: -0.01}

    def step(tokens, state):
        prefix = torch.cat([state, tokens.unsqueeze(1)], dim=1)
        rows = []
        for p in prefix.tolist():
            key = tuple(t for t in p if t != SOS)
            row = torch.full((vocab,), -20.0)
            for tok, lp in logp.get(key, default).items():
                row[tok] = lp
            row[SOS] = -math.inf
            rows.append(row)
        return torch.stack(rows), prefix
    return step


def prefix_reorder(state, index):
    return state.index_select(0, index)


# Two weak paths end early ("a"+eos, "b"+eos, plus eos at once); "aa"+eos stays alive and is far better.
EARLY = {(): {A: -0.1, B: -0.2, EOS: -3.0},
         (A,): {A: -0.05, EOS: -2.0, B: -5.0},
         (B,): {EOS: -2.0, A: -3.0, B: -3.0},
         (A, A): {EOS: -0.05, A: -6.0}}


def run_early(stop, k=2, stats=None, n_best=None):
    return beam_search(history_step(EARLY), torch.zeros((1, 0), dtype=torch.long), prefix_reorder,
                       max_lengths=[6], sos_id=SOS, eos_id=EOS, beam_size=k, alpha=0.6, stop=stop,
                       stats=stats, n_best=n_best)


def test_k_finished_stops_early_and_bounded_finds_the_stronger_live_path():
    stats_k, stats_b = [], []
    assert run_early("k_finished", stats=stats_k) == [[A]]
    assert stats_k[0]["reason"] == "k_finished" and stats_k[0]["could_improve"] is True
    assert run_early("bounded", stats=stats_b) == [[A, A]]
    assert stats_b[0]["reason"] == "bounded" and stats_b[0]["could_improve"] is False
    assert stats_b[0]["steps"] > stats_k[0]["steps"]
    with pytest.raises(ValueError, match="stop"):
        run_early("whenever")
    with pytest.raises(ValueError, match="alpha"):
        beam_search(history_step(EARLY), torch.zeros((1, 0), dtype=torch.long), prefix_reorder,
                    max_lengths=[6], sos_id=SOS, eos_id=EOS, alpha=-0.5, stop="bounded")


def test_n_best_returns_distinct_ranked_candidates_without_changing_the_search():
    best = run_early("bounded")[0]
    cands = run_early("bounded", n_best=3)[0]
    assert cands[0]["ids"] == best and len(cands) == 3
    assert len({tuple(c["ids"]) for c in cands}) == 3
    assert [c["score"] for c in cands] == sorted((c["score"] for c in cands), reverse=True)
    assert all(c["status"] == "eos" and c["log_prob"] <= 0 for c in cands)


def exhaustive(logp_fn, cap, alpha, vocab_tokens):
    """Best normalised score over every output up to the cap (same conventions as beam_search)."""
    best = (-math.inf, None)
    frontier = [((), 0.0)]
    for t in range(cap + 1):
        nxt = []
        for prefix, s in frontier:
            if t == cap:                                  # cap: finished as it is, length t
                best = max(best, (s / length_penalty(t, alpha), prefix))
                continue
            row = logp_fn(prefix)
            best = max(best, ((s + row[EOS]) / length_penalty(t + 1, alpha), prefix))
            nxt.extend((prefix + (tok,), s + row[tok]) for tok in vocab_tokens)
        frontier = nxt
    return list(best[1])


@pytest.mark.parametrize("seed", range(6))
def test_bounded_unpruned_beam_equals_exhaustive_search(seed):
    gen = torch.Generator().manual_seed(seed)
    tokens = [EOS, A, B]
    cap, alpha = 4, 0.6
    table = {}

    def logp_fn(prefix):
        if prefix not in table:
            raw = torch.randn(len(tokens), generator=gen) * 2
            table[prefix] = dict(zip(tokens, torch.log_softmax(raw, 0).tolist()))
        return table[prefix]

    # Precompute every prefix so the step function is a fixed table.
    exact = exhaustive(logp_fn, cap, alpha, [A, B])
    step = history_step({p: dict(v) for p, v in table.items()})
    found = beam_search(step, torch.zeros((1, 0), dtype=torch.long), prefix_reorder, max_lengths=[cap],
                        sos_id=SOS, eos_id=EOS, beam_size=2 ** cap, alpha=alpha, stop="bounded")
    assert found == [exact]


def test_same_item_alone_or_in_a_mixed_batch_gives_the_same_output():
    step = history_step(EARLY)
    for stop in ("k_finished", "bounded"):
        alone = beam_search(step, torch.zeros((1, 0), dtype=torch.long), prefix_reorder, max_lengths=[6],
                            sos_id=SOS, eos_id=EOS, beam_size=2, stop=stop)
        mixed = beam_search(step, torch.zeros((3, 0), dtype=torch.long), prefix_reorder,
                            max_lengths=[2, 6, 1], sos_id=SOS, eos_id=EOS, beam_size=2, stop=stop)
        assert mixed[1] == alone[0]
        assert len(mixed[0]) <= 2 and len(mixed[2]) <= 1


def test_m3_bounded_beam_runs_and_is_batch_independent(data_dir):
    franco, arabic, words = vocabs(data_dir)
    torch.manual_seed(0)
    config = {"model": M3_MODEL, "evaluation": {"beam_size": 3, "beam_stop": "bounded"}}
    model = Seq2SeqAttention(franco, arabic, config, word_vocab=words)
    assert model.beam_stop == "bounded"
    alone = model.decode_chunks(["ana bet"])
    stats = []
    batch = model.decode_chunks(["enta kbir w da", "ana bet", "w"], stats=stats)
    assert batch[1] == alone[0] and len(stats) == 3 and all(s["reason"] for s in stats)
    cands = model.decode_chunks(["ana bet"], n_best=3)[0]
    assert cands and cands[0]["text"] == alone[0]
    done = model.predict_chunks(["ana bet\n\nw da"], with_stats=True, n_best=2)
    assert len(done["outputs"][0]) == len(done["plans"][0].chunks) == len(done["stats"][0])
    with pytest.raises(ValueError, match="beam_stop"):
        Seq2SeqAttention(franco, arabic, {"model": M3_MODEL, "evaluation": {"beam_stop": "x"}}, word_vocab=words)


def test_word_dropout_shares_one_draw_per_word_and_only_in_training(data_dir):
    from src.features.word_features import WORD_UNK
    from src.models.seq2seq_attention import drop_words

    ids = torch.tensor([[5, 5, 5, 2, 7, 7, 2, 5, 5, 0, 0]])
    gen = torch.Generator().manual_seed(1)
    seen = set()
    for _ in range(200):
        out = drop_words(ids, 0.5, generator=gen)[0].tolist()
        words = [tuple(out[0:3]), tuple(out[4:6]), tuple(out[7:9])]
        assert all(len(set(w)) == 1 for w in words)                     # a word is dropped as a whole
        assert out[3] == out[6] == 2 and out[9:] == [0, 0]                # spaces and padding kept
        seen.add(tuple(w[0] == WORD_UNK for w in words))
    assert len(seen) > 4                                                 # the two "5" words are independent

    franco, arabic, words_vocab = vocabs(data_dir)
    model = Seq2SeqAttention(franco, arabic, {"model": {**M3_MODEL, "word_dropout": 0.5}}, word_vocab=words_vocab)
    ds = ChunkDataset(data_dir, "train", franco, arabic, ctc=False)
    batch = collate_chunks([ds[i] for i in range(4)], franco, arabic, ctc=False)
    assert torch.isfinite(model.training_step(batch))
    model.eval()
    assert model.predict(["ana bet"], decode="greedy") == model.predict(["ana bet"], decode="greedy")
    with pytest.raises(ValueError, match="word_dropout"):
        Seq2SeqAttention(franco, arabic, {"model": {**M3_MODEL, "word_dropout": 1.0}}, word_vocab=words_vocab)


# ---------------------------------------------------------------------------
# evaluation paths, decoding study and probes (CER plan, December 14)
# ---------------------------------------------------------------------------

def saved_m3(data_dir, folder, evaluation=None):
    franco, arabic, words = vocabs(data_dir)
    torch.manual_seed(0)
    config = {"model": dict(M3_MODEL), "evaluation": evaluation or {"decode": "beam", "beam_size": 3}}
    model = Seq2SeqAttention(franco, arabic, config, word_vocab=words)
    model.save(folder)
    return folder


def test_evaluate_and_submission_paths_give_identical_outputs(data_dir, tmp_path):
    from scripts.evaluate import _predict, assemble_results
    from src.inference.predictor import Predictor

    folder = saved_m3(data_dir, tmp_path / "m3")
    rows = ["ana bet\n\nenta kbir", "W da 3", "bet  kbir?"]
    used = {}
    via_evaluate = _predict("M3", folder, {}, rows, 2, used=used)
    via_predictor = Predictor.load(folder, device="cpu").predict(rows, batch_size=2)
    assert via_evaluate == via_predictor
    assert used == {"method": "beam", "beam_size": 3, "length_penalty": 0.6, "beam_stop": "k_finished"}
    _, table = assemble_results([1, 2, 3], rows, ["x", "y", "z"], via_evaluate)
    assert table["Predicted"] == via_predictor                         # P6 formatting is idempotent


def test_evaluate_decoder_flags_are_applied_and_recorded(data_dir, tmp_path, monkeypatch):
    import pyarrow.parquet as pq
    import scripts.evaluate as ev

    folder = saved_m3(data_dir, tmp_path / "m3")
    (data_dir / "splits" / "dev_small_ids.txt").write_text("101\n102\n103\n", encoding="utf-8")
    monkeypatch.setattr(ev, "ROOT", tmp_path)                           # results go to tmp_path/experiments
    monkeypatch.setattr(ev, "_cuda_available", lambda: False)           # same result on a GPU machine (Kaggle)
    common = ["--config", str(folder / "config.yaml"), "--checkpoint", str(folder), "--data-dir", str(data_dir),
              "--split", "dev_small", "--owner", "Member 3", "--model", "M3", "--features", "f3f4",
              "--train-data", "tune", "--train-steps", "0", "--train-time-min", "0"]
    assert ev.main([*common, "--run-name", "m3_f3f4_2026-12-14_bounded", "--beam-size", "2",
                    "--length-penalty", "0.8", "--beam-stop", "bounded"]) == 0
    out = tmp_path / "experiments" / "results" / "dev_small"
    meta = json.loads((out / "m3_f3f4_2026-12-14_bounded.json").read_text(encoding="utf-8"))
    assert meta["decoding"] == {"method": "beam", "beam_size": 2, "length_penalty": 0.8, "beam_stop": "bounded"}
    assert meta["dev_input"] == "Franco_clean" and meta["inference_device"] == "cpu"
    assert meta["char_errors"] / meta["reference_characters"] == pytest.approx(meta["dev_cer"])
    assert meta["inference_seconds"] >= 0 and meta["peak_gpu_mb"] is None
    assert ev.main([*common, "--run-name", "m3_f3f4_2026-12-14_greedy", "--decode", "greedy"]) == 0
    meta = json.loads((out / "m3_f3f4_2026-12-14_greedy.json").read_text(encoding="utf-8"))
    assert meta["decoding"] == {"method": "greedy"}
    assert pq.read_table(out / "m3_f3f4_2026-12-14_greedy_predictions.parquet").num_rows == 3
    assert yaml_unchanged(folder)
    for wrong in (["--decode", "prefix_beam"], ["--beam-width", "4"], ["--beam-top-k", "16"]):
        with pytest.raises(ValueError, match="only available for M2"):       # M2 CTC flags refused for M3
            ev.main([*common, "--run-name", "m3_f3f4_2026-12-14_wrong", *wrong])
    with pytest.raises(ValueError, match="must be positive"):
        ev.main([*common, "--run-name", "m3_f3f4_2026-12-14_wrong", "--beam-size", "0"])


def test_evaluate_refuses_seq2seq_flags_for_m2():
    from scripts.evaluate import _predict
    for decoder in ({"decode": "beam"}, {"beam_size": 5}, {"length_penalty": 0.6}, {"beam_stop": "bounded"}):
        with pytest.raises(ValueError, match="M2 decodes with CTC"):        # raised before any loading
            _predict("M2", Path("unused"), {}, ["x"], 1, decoder)


def yaml_unchanged(folder):
    import yaml
    cfg = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
    return cfg["evaluation"] == {"decode": "beam", "beam_size": 3}      # flags never edit the checkpoint


def test_decode_study_runs_on_a_tiny_split(data_dir, tmp_path):
    from scripts.m3_decode_study import main, mbr_pick, parse_setting

    folder = saved_m3(data_dir, tmp_path / "m3")
    out = tmp_path / "study"
    assert main(["--checkpoint", str(folder), "--data-dir", str(data_dir), "--split", "dev_small",
                 "--settings", "greedy", "beam:2:0.6:bounded", "--candidates", "3", "--bootstrap", "50",
                 "--device", "cpu", "--out-dir", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    names = [s["setting"] for s in summary["settings"]]
    assert names[0] == "beam5_a0.6_k_finished"                          # control added and run first
    assert set(names) == {"beam5_a0.6_k_finished", "greedy", "beam2_a0.6_bounded", "mbr_rerank"}
    control = summary["settings"][0]
    assert control["insertions"] + control["deletions"] + control["substitutions"] == control["char_errors"]
    assert summary["candidates"]["oracle_cer"] <= control["cer"] + 1e-12
    assert summary["joins"]["rows"] + summary["joins"]["skipped"] == 3
    assert (out / "candidates.parquet").is_file() and (out / "summary.md").is_file()
    assert all("vs_control" in s for s in summary["settings"][1:])
    with pytest.raises(ValueError):
        parse_setting("beam:5:0.6")
    assert mbr_pick([]) == ""


def test_probe_checks_are_rule_based():
    from scripts.probe_cases import check

    ok = check("el se3r 1,250,000\n\nw 50%", "السعر ١،٢٥٠،٠٠٠\n\nو ٥٠٪", "numbers", ("٥٠٪",))
    assert all(v is True for v in ok.values())
    bad = check("el se3r 1,250,000\n\nw 50%", "السعر 1250\nو", "numbers", ("٥٠٪",))
    assert not bad["same_line_count"] and not bad["no_ascii_digits"] and not bad["number_values_kept"]
    assert bad["contains ٥٠٪"] is False
