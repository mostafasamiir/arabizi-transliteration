"""Tests for the shared trainer, callbacks and scripts/train.py (Member 3).

Everything runs on CPU on a tiny fake dataset written to ``tmp_path``; the
real data is never touched. The fake chunks map a handful of Franco words to
Arabic so a 1-layer BiLSTM-CTC (M2) can learn them in a few dozen steps.
"""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from src.features.vocab import CharVocab
from src.models.bilstm_ctc import BiLSTMCTC
from src.training.callbacks import BestTracker, DevSmallEvaluator, WarmupPlateauScheduler
from src.training.dataset import ChunkDataset, collate_chunks
from src.training.trainer import Trainer, TrainerSettings, set_seed

WORDS = [("ana", "انا"), ("enta", "انت"), ("bet", "بيت"), ("kbir", "كبير"), ("w", "و"), ("da", "دا")]


def _pairs(n_rows: int = 12, chunks_per_row: int = 4) -> list[tuple]:
    rows = []
    for row_id in range(1, n_rows + 1):
        for k in range(chunks_per_row):
            a = WORDS[(row_id + k) % len(WORDS)]
            b = WORDS[(row_id * 3 + k) % len(WORDS)]
            rows.append((f"{row_id}_{k}", row_id, k, f"{a[0]} {b[0]}", f"{a[1]} {b[1]}"))
    return rows


def make_dataset(root: Path) -> Path:
    """48 train chunks in 3 row groups, a 24-chunk train_tune list, 3 dev_small rows, vocabs."""
    processed, splits = root / "processed", root / "splits"
    processed.mkdir(parents=True)
    splits.mkdir(parents=True)
    rows = _pairs()
    schema = pa.schema([("chunk_id", pa.string()), ("ID", pa.int64()), ("k", pa.int32()),
                        ("Franco_clean", pa.string()), ("Egyptian", pa.string())])
    table = pa.Table.from_pydict({name: [r[i] for r in rows] for i, name in enumerate(schema.names)},
                                 schema=schema)
    pq.write_table(table, processed / "chunks_train.parquet", row_group_size=16)
    (splits / "train_ids.txt").write_text("\n".join(str(i) for i in range(1, 13)) + "\n", encoding="utf-8")
    (splits / "train_tune_chunk_ids.txt").write_text("\n".join(r[0] for r in rows[::2]) + "\n",
                                                     encoding="utf-8")
    dev = {"ID": [101, 102, 103],
           "Franco": ["ana bet\nenta kbir", "w da", "bet kbir"],
           "Franco_clean": ["ana bet\nenta kbir", "w da", "bet kbir"],
           "Egyptian": ["انا بيت\nانت كبير", "و دا", "بيت كبير"]}
    dev_schema = pa.schema([("ID", pa.int64()), ("Franco", pa.string()),
                            ("Franco_clean", pa.string()), ("Egyptian", pa.string())])
    pq.write_table(pa.Table.from_pydict(dev, schema=dev_schema), processed / "rows_dev_small.parquet")
    CharVocab.from_texts([r[3] for r in rows], min_freq=1, side="franco").save(processed / "vocab_franco.json")
    CharVocab.from_texts([r[4] for r in rows], min_freq=1, side="arabic").save(processed / "vocab_arabic.json")
    return root


MODEL_CFG = {"name": "bilstm_ctc", "feature": "embedding", "embedding_dim": 16, "hidden_size": 16,
             "num_layers": 2, "dropout": 0.3, "repeat_factor": 2}


def build(data_dir: Path, run_dir: Path, *, evaluator=None, split="train", **training):
    """Seeded model + dataset + Trainer, as scripts/train.py would build them."""
    set_seed(42)
    franco = CharVocab.load(data_dir / "processed" / "vocab_franco.json")
    arabic = CharVocab.load(data_dir / "processed" / "vocab_arabic.json")
    config = {"model": dict(MODEL_CFG), "training": {"batch_size": 4, "warmup_steps": 0,
                                                     "learning_rate": 0.01, "log_every": 5, **training}}
    model = BiLSTMCTC(franco, arabic, config)
    dataset = ChunkDataset(data_dir, split, franco, arabic, ctc=True)
    collate = partial(collate_chunks, franco_vocab=franco, arabic_vocab=arabic, ctc=True)
    settings = TrainerSettings.from_config(config)
    return Trainer(model, dataset, collate, settings, run_dir, config=config, evaluator=evaluator,
                   device="cpu", log=lambda _msg: None)


@pytest.fixture()
def data_dir(tmp_path):
    return make_dataset(tmp_path / "data")


# ---------------------------------------------------------------------------
# settings and callbacks
# ---------------------------------------------------------------------------

def test_settings_use_contract_defaults_and_reject_unknown_keys():
    s = TrainerSettings.from_config({"seed": 7, "training": {"batch_size": 8}})
    assert (s.gradient_clip_norm, s.checkpoint_every, s.eval_every, s.early_stopping_patience) == (1.0, 1000, 5000, 4)
    assert s.seed == 7 and s.batch_size == 8
    with pytest.raises(ValueError, match="unknown training settings"):
        TrainerSettings.from_config({"training": {"eval_evry": 10}})
    with pytest.raises(ValueError, match="optimizer"):
        TrainerSettings.from_config({"training": {"optimizer": "sgd"}})


def test_scheduler_warmup_plateau_halving_and_state_roundtrip():
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.Adam([p], lr=1.0)
    s = WarmupPlateauScheduler(opt, base_lr=1e-3, warmup_steps=10, plateau_patience=2, plateau_factor=0.5)
    assert s.step(0) == pytest.approx(1e-4)          # first update never uses lr=0
    assert s.step(5) == pytest.approx(5e-4)
    assert s.step(50) == pytest.approx(1e-3)
    assert s.on_eval(False) is False and s.on_eval(False) is True   # 2 bad evals -> halve
    assert s.current_lr == pytest.approx(5e-4)
    assert s.on_eval(True) is False and s.bad_evals == 0
    state = s.state_dict()
    opt2 = torch.optim.Adam([p], lr=1.0)
    s2 = WarmupPlateauScheduler(opt2, base_lr=1e-3, warmup_steps=10)
    s2.load_state_dict(state)
    assert s2.current_lr == pytest.approx(5e-4)


def test_best_tracker_counts_evals_without_improvement():
    t = BestTracker(patience=2)
    assert t.update(0.5, step=1) and not t.update(0.5, step=2)   # equal is not better
    assert not t.should_stop and not t.update(0.6, step=3) and t.should_stop
    assert t.best_step == 1


def test_dev_small_evaluator_scores_full_rows_with_official_metrics(data_dir):
    class Echo:
        """Fake model that returns the reference rows, but with Latin digits."""
        def predict(self, rows, *, batch_size=64, decode="beam"):
            assert decode == "greedy"               # M3/M4 must decode greedily during training
            return ["انا بيت\nانت كبير", "و دا", "بيت كبير 1"]

    metrics = DevSmallEvaluator(data_dir / "processed" / "rows_dev_small.parquet")(Echo())
    assert metrics["exact_match"] == pytest.approx(2 / 3)
    assert 0 < metrics["cer"] < 0.2                 # only " ١" is extra (P6 converts the digit)


# ---------------------------------------------------------------------------
# trainer
# ---------------------------------------------------------------------------

def _logged_losses(run_dir: Path) -> list[float]:
    lines = (run_dir / "train_log.jsonl").read_text(encoding="utf-8").splitlines()
    return [e["loss"] for e in map(json.loads, lines) if e["event"] == "train"]


def test_loss_goes_down_and_last_checkpoint_is_written(data_dir, tmp_path):
    run = tmp_path / "ckpt" / "m2_f3_2026-12-10_t"
    trainer = build(data_dir, run, max_steps=60, checkpoint_every=20, num_workers=0)
    info = trainer.train()
    losses = _logged_losses(run)
    assert len(losses) == 12 and losses[-1] < 0.5 * losses[0]
    assert info["status"] == "finished" and info["stop_reason"] == "max_steps" and info["step"] == 60
    state = torch.load(run / "last" / "trainer_state.pt", weights_only=False)
    assert state["step"] == 60 and {"model", "optimizer", "scheduler", "rng", "epoch", "batch_in_epoch"} <= set(state)
    assert (run / "last" / "config.yaml").is_file() and (run / "last" / "vocab_arabic.json").is_file()
    assert (run / "weights.pt").is_file()          # no evaluator -> final weights are the run's model
    assert not (run / "last.tmp").exists() and not (run / "last.old").exists()


def test_stop_and_resume_equals_uninterrupted_run(data_dir, tmp_path):
    # 48 chunks / batch 4 = 12 batches per epoch; 30 steps cross two epoch boundaries.
    straight = build(data_dir, tmp_path / "a", max_steps=30)
    straight.train()

    first = build(data_dir, tmp_path / "b", max_steps=7)
    first.train()
    assert (first.epoch, first.batch_in_epoch) == (0, 7)
    second = build(data_dir, tmp_path / "b", max_steps=30)      # fresh process: new model, new seed
    second.resume(tmp_path / "b" / "last")
    info = second.train()
    assert info["step"] == 30 and info["sessions"] == 2
    a, b = straight.model.state_dict(), second.model.state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert second.optimizer.state_dict()["state"].keys() == straight.optimizer.state_dict()["state"].keys()


def test_resume_refuses_a_different_data_position_meaning(data_dir, tmp_path):
    t = build(data_dir, tmp_path / "r", max_steps=3)
    t.train()
    other = build(data_dir, tmp_path / "r2", max_steps=6, batch_size=8)
    with pytest.raises(ValueError, match="same batch_size"):
        other.resume(tmp_path / "r" / "last")
    tune = build(data_dir, tmp_path / "r3", max_steps=6, split="train_tune")
    with pytest.raises(ValueError, match="chunks"):
        tune.resume(tmp_path / "r" / "last")


def test_best_checkpoint_lr_halving_and_early_stopping(data_dir, tmp_path):
    cers = iter([0.9, 0.8, 0.85, 0.85, 0.85, 0.85, 0.1])

    def fake_eval(_model):
        cer = next(cers)
        return {"cer": cer, "wer": cer, "exact_match": 0.0}

    run = tmp_path / "es"
    t = build(data_dir, run, evaluator=fake_eval, max_steps=100, eval_every=2, checkpoint_every=50)
    info = t.train()
    # evals at steps 2,4,6,8,10,12: best at 4, then 4 evals without improvement -> stop at 12
    assert info["stop_reason"] == "early_stopping" and info["step"] == 12
    assert json.loads((run / "best.json").read_text(encoding="utf-8"))["step"] == 4
    assert info["best"]["cer"] == 0.8 and len(info["eval_history"]) == 6
    assert (run / "weights.pt").is_file() and (run / "config.yaml").is_file()
    assert t.scheduler.scale == 0.25           # halved after evals 6+8, again after 10+12
    reloaded = BiLSTMCTC.load(run)
    assert len(reloaded.predict(["ana bet"])) == 1
    assert (run / "last" / "trainer_state.pt").is_file()   # saved at stop although step 12 % 50 != 0


def test_time_limit_pauses_and_keyboard_interrupt_saves_last(data_dir, tmp_path):
    t = build(data_dir, tmp_path / "time", max_steps=100, max_time_min=1e-9)
    info = t.train()
    assert info["status"] == "paused" and info["stop_reason"] == "time_limit" and info["step"] == 1

    t2 = build(data_dir, tmp_path / "kbd", max_steps=100)
    original = t2.model.training_step
    calls = {"n": 0}

    def interrupt_on_fifth(batch):
        calls["n"] += 1
        if calls["n"] == 5:
            raise KeyboardInterrupt
        return original(batch)

    t2.model.training_step = interrupt_on_fifth
    info = t2.train()
    assert info["status"] == "interrupted" and info["step"] == 4
    state = torch.load(tmp_path / "kbd" / "last" / "trainer_state.pt", weights_only=False)
    assert state["step"] == 4 and state["batch_in_epoch"] == 4


# ---------------------------------------------------------------------------
# scripts/train.py end to end
# ---------------------------------------------------------------------------

def test_train_script_new_run_resume_and_resume_from(data_dir, tmp_path, capsys):
    import yaml
    from scripts.train import main

    config_path = tmp_path / "m2_tiny.yaml"
    config_path.write_text(yaml.safe_dump({
        "model": dict(MODEL_CFG),
        "training": {"batch_size": 4, "learning_rate": 0.01, "warmup_steps": 2},
        "evaluation": {"batch_size": 8},
    }), encoding="utf-8")
    out = tmp_path / "checkpoints"
    run = "m2_f3_2026-12-10_test"
    common = ["--run-name", run, "--data-dir", str(data_dir), "--output-dir", str(out), "--device", "cpu"]

    assert main(["--config", str(config_path), "--train-data", "tune", "--max-steps", "6",
                 "--eval-every", "3", "--checkpoint-every", "2", "--log-every", "2", *common]) == 0
    run_dir = out / run
    info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
    assert info["step"] == 6 and info["status"] == "finished" and len(info["eval_history"]) == 2
    saved = yaml.safe_load((run_dir / "last" / "config.yaml").read_text(encoding="utf-8"))
    assert saved["run"]["train_data"] == "tune" and saved["training"]["eval_every"] == 3
    assert saved["seed"] == 42 and saved["chunking"]["max_chars"] == 256   # base.yaml was merged in
    model = BiLSTMCTC.load(run_dir)                                        # what evaluate.py loads
    assert len(model.predict(["ana bet", "w da"])) == 2
    assert "scripts/evaluate.py" in capsys.readouterr().out

    with pytest.raises(FileExistsError, match="--resume"):                 # never overwrite a run silently
        main(["--config", str(config_path), "--train-data", "tune", *common])

    assert main(["--resume", "--max-steps", "9", *common]) == 0
    info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
    assert info["step"] == 9 and info["sessions"] == 2 and len(info["eval_history"]) == 3

    elsewhere = tmp_path / "kaggle_working"                                 # Kaggle: previous output is read-only
    assert main(["--resume-from", str(run_dir), "--max-steps", "12", "--run-name", run,
                 "--data-dir", str(data_dir), "--output-dir", str(elsewhere), "--device", "cpu"]) == 0
    info = json.loads((elsewhere / run / "run_info.json").read_text(encoding="utf-8"))
    assert info["step"] == 12 and info["sessions"] == 3

    with pytest.raises(ValueError, match="run name"):
        main(["--config", str(config_path), "--train-data", "tune", "--run-name", "Bad Name"])


# ---------------------------------------------------------------------------
# scripts/evaluate.py dev reader (rows dropped by cleaning)
# ---------------------------------------------------------------------------

def test_evaluate_reader_accepts_frozen_ids_dropped_by_cleaning(data_dir):
    from scripts.evaluate import _read_dev

    ids_file = data_dir / "splits" / "dev_small_ids.txt"
    ids_file.write_text("101\n999\n102\n103\n", encoding="utf-8")     # 999 was dropped by cleaning
    ids, franco, refs = _read_dev(data_dir, "dev_small")
    assert ids == [101, 102, 103] and len(franco) == len(refs) == 3
    ids_file.write_text("102\n101\n103\n", encoding="utf-8")          # order differs -> refuse
    with pytest.raises(ValueError, match="differ from frozen"):
        _read_dev(data_dir, "dev_small")
    ids_file.write_text("101\n102\n", encoding="utf-8")               # 103 is not frozen -> refuse
    with pytest.raises(ValueError, match="differ from frozen"):
        _read_dev(data_dir, "dev_small")
