"""Shared training loop for every neural model (M2, M3, M4).

Owner: Member 3. Rules from INTERFACES.md §7.1:

* gradient clipping at max norm **1.0**; mixed precision (fp16) on GPU;
* training is counted in **optimizer steps** (``max_steps``), optionally
  capped at ``max_epochs`` ("full" training = up to 1 epoch) and at a wall
  clock budget (``max_time_min``) so a Kaggle session ends cleanly;
* every **1,000 steps** a "last" checkpoint is written with weights +
  optimizer + scheduler + step + **data position**, so a run cut off by
  Kaggle continues exactly where it stopped (``Trainer.resume``);
* every **5,000 steps** the model is scored on full ``dev_small`` rows and the
  checkpoint with the lowest CER is kept; 4 evaluations without improvement
  stop the run (:mod:`src.training.callbacks`).

The trainer knows nothing about a particular architecture. It only uses the
model contract (INTERFACES.md §7):

    loss = model.training_step(batch)        # batch = §6 dict
    rows = model.predict(raw_rows, batch_size=...)
    model.save(folder)

Folder layout written for a run (``run_dir = checkpoints/<run_name>``)::

    checkpoints/<run_name>/
    ├── weights.pt, config.yaml,          ← BEST model (lowest dev_small CER),
    │   vocab_franco.json, vocab_arabic.json   written by model.save(); this
    │                                          is what evaluate.py / predict.py load
    ├── best.json                         ← step and metrics of that best model
    ├── run_info.json                     ← status, stop reason, steps, minutes, eval history
    ├── train_log.jsonl                   ← one JSON line per log / eval event
    └── last/                             ← resume state (not a model folder)
        ├── trainer_state.pt              ← model + optimizer + scaler + scheduler +
        │                                    tracker + step + epoch + batch position + RNG
        ├── config.yaml                   ← exact config of the run
        └── vocab_franco.json, vocab_arabic.json (+ vocab_words.json for F4)

Data position and determinism
-----------------------------
Batches come from ``ChunkDataset.length_batches(batch_size, seed, epoch)``,
which is deterministic for a given ``(seed, epoch)``. The trainer stores
``(epoch, batches_done_in_epoch)``; on resume it rebuilds the same batch
order and skips the batches already used. Together with the saved RNG states
a stopped-and-resumed run produces the same weights as an uninterrupted run
(checked in ``tests/test_training.py`` on CPU; GPU kernels are not bit-exact,
so on Kaggle it is "the same run", not bit-identical).
"""

from __future__ import annotations

import itertools
import json
import math
import random
import shutil
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Callable

import torch
from torch.utils.data import DataLoader, Sampler

from src.training.callbacks import BestTracker, WarmupPlateauScheduler, format_metrics

STATE_FILE = "trainer_state.pt"


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

@dataclass
class TrainerSettings:
    """Values read from the ``training:`` section of a model config.

    Defaults are the INTERFACES.md §7.1 values (clip 1.0, last checkpoint
    every 1,000 steps, eval every 5,000, early stop after 4) plus the agreed
    schedule (warm-up 1,000 steps, halve LR after 2 bad evals).
    """

    batch_size: int = 64
    learning_rate: float = 1e-3
    optimizer: str = "adam"            # adam | adamw
    weight_decay: float = 0.0
    gradient_clip_norm: float = 1.0
    max_steps: int = 120_000
    max_epochs: float | None = None    # None = no epoch cap; "full" runs use 1
    max_time_min: float | None = None  # stop cleanly (and save "last") after this many minutes
    amp: bool = True                   # mixed precision; only used on CUDA
    checkpoint_every: int = 1_000
    eval_every: int = 5_000
    log_every: int = 100
    warmup_steps: int = 1_000
    plateau_patience: int = 2
    plateau_factor: float = 0.5
    min_lr: float = 1e-6
    early_stopping_patience: int = 4
    num_workers: int = 0
    seed: int = 42

    @classmethod
    def from_config(cls, config: dict) -> "TrainerSettings":
        """Pick the known keys from ``config["training"]``; unknown keys are an error."""
        training = dict(config.get("training") or {})
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(training) - known)
        if unknown:
            raise ValueError(f"unknown training settings in config: {unknown}")
        if "seed" not in training and "seed" in config:
            training["seed"] = config["seed"]
        settings = cls(**training)
        settings.validate()
        return settings

    def validate(self) -> None:
        positive = ("batch_size", "max_steps", "checkpoint_every", "eval_every", "log_every",
                    "early_stopping_patience", "plateau_patience")
        for name in positive:
            if int(getattr(self, name)) < 1:
                raise ValueError(f"training.{name} must be at least 1")
        if self.learning_rate <= 0 or self.gradient_clip_norm <= 0:
            raise ValueError("learning_rate and gradient_clip_norm must be positive")
        if self.optimizer not in {"adam", "adamw"}:
            raise ValueError("training.optimizer must be 'adam' or 'adamw'")
        if self.max_epochs is not None and self.max_epochs <= 0:
            raise ValueError("training.max_epochs must be positive or null")
        if self.max_time_min is not None and self.max_time_min <= 0:
            raise ValueError("training.max_time_min must be positive or null")
        if self.num_workers < 0 or self.warmup_steps < 0:
            raise ValueError("num_workers and warmup_steps must be >= 0")


# ---------------------------------------------------------------------------
# Resumable batch order
# ---------------------------------------------------------------------------

class ResumableBatchSampler(Sampler[list[int]]):
    """Batches of one epoch from ``dataset.length_batches``, skipping the first ``skip``.

    Skipping only drops index lists; no text is read for skipped batches.
    """

    def __init__(self, dataset, batch_size: int, *, seed: int, epoch: int, skip: int = 0) -> None:
        if not hasattr(dataset, "length_batches"):
            raise TypeError("training dataset must provide length_batches() (ChunkDataset)")
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.skip = int(skip)

    def __iter__(self):
        batches = self.dataset.length_batches(self.batch_size, seed=self.seed,
                                              epoch=self.epoch, shuffle=True)
        return itertools.islice(batches, self.skip, None)

    def __len__(self) -> int:
        return max(0, batches_per_epoch(self.dataset, self.batch_size) - self.skip)


def batches_per_epoch(dataset, batch_size: int) -> int:
    """Number of batches ``length_batches`` yields (partial batches per row group included)."""
    groups = getattr(dataset, "group_indices", None)
    if groups is None:
        return math.ceil(len(dataset) / batch_size)
    return sum((len(g) + batch_size - 1) // batch_size for g in groups)


# ---------------------------------------------------------------------------
# RNG helpers
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """Seed Python, NumPy (if present) and PyTorch (CPU + CUDA)."""
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed % (2 ** 32))
    except ImportError:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rng_state() -> dict:
    state = {"python": random.getstate(), "torch": torch.get_rng_state()}
    try:
        import numpy as np
        state["numpy"] = np.random.get_state()
    except ImportError:
        pass
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    # RNG states must be CPU ByteTensors, even when the model runs on a GPU.
    torch.set_rng_state(state["torch"].cpu().to(torch.uint8))
    if "numpy" in state:
        import numpy as np
        np.random.set_state(state["numpy"])
    if "cuda" in state and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all([s.cpu().to(torch.uint8) for s in state["cuda"]])
        except RuntimeError:  # different GPU count than the saved run
            pass


def _make_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # older PyTorch
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _torch_load(path: Path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # PyTorch without weights_only
        return torch.load(path, map_location=map_location)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    """Train one model on one ``ChunkDataset`` and manage its checkpoint folder.

    Parameters
    ----------
    model:
        Any ``nn.Module`` following the model contract (``training_step``,
        ``predict``, ``save``).
    dataset:
        A :class:`~src.training.dataset.ChunkDataset` (``train`` or ``train_tune``).
    collate_fn:
        ``functools.partial(collate_chunks, franco_vocab=..., arabic_vocab=..., ctc=...)``.
    settings:
        :class:`TrainerSettings`.
    run_dir:
        ``checkpoints/<run_name>``; created if missing.
    config:
        The full merged config; written to ``last/config.yaml``.
    evaluator:
        ``callable(model) -> metrics dict`` with at least ``"cer"``
        (normally :class:`~src.training.callbacks.DevSmallEvaluator`).
        ``None`` disables evaluation (tests only): the final weights are then
        saved as the run's model.
    """

    def __init__(self, model: torch.nn.Module, dataset, collate_fn: Callable, settings: TrainerSettings,
                 run_dir: str | Path, *, config: dict | None = None,
                 evaluator: Callable[[torch.nn.Module], dict] | None = None,
                 device: str | torch.device | None = None, log: Callable[[str], None] | None = None) -> None:
        settings.validate()
        self.settings = settings
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device)
        self.dataset = dataset
        self.collate_fn = collate_fn
        self.run_dir = Path(run_dir)
        self.config = dict(config or {})
        self.evaluator = evaluator
        self._print = log or (lambda msg: print(msg, flush=True))

        params = [p for p in self.model.parameters() if p.requires_grad]
        opt_cls = torch.optim.AdamW if settings.optimizer == "adamw" else torch.optim.Adam
        self.optimizer = opt_cls(params, lr=settings.learning_rate, weight_decay=settings.weight_decay)
        self.scheduler = WarmupPlateauScheduler(
            self.optimizer, base_lr=settings.learning_rate, warmup_steps=settings.warmup_steps,
            plateau_patience=settings.plateau_patience, plateau_factor=settings.plateau_factor,
            min_lr=settings.min_lr)
        self.tracker = BestTracker(patience=settings.early_stopping_patience)
        self.use_amp = bool(settings.amp and self.device.type == "cuda")
        self.scaler = _make_scaler(self.use_amp)

        # Progress (all saved in the "last" checkpoint).
        self.step = 0
        self.epoch = 0
        self.batch_in_epoch = 0
        self.train_time_sec = 0.0
        self.eval_history: list[dict] = []
        self.sessions = 0
        self.batches_per_epoch = batches_per_epoch(dataset, settings.batch_size)
        if self.batches_per_epoch < 1:
            raise ValueError("training dataset yields no batches")

    # -- paths ---------------------------------------------------------------
    @property
    def last_dir(self) -> Path:
        return self.run_dir / "last"

    # -- checkpoint I/O --------------------------------------------------------
    def _trainer_state(self) -> dict:
        return {
            "format": 1,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "tracker": self.tracker.state_dict(),
            "step": self.step,
            "epoch": self.epoch,
            "batch_in_epoch": self.batch_in_epoch,
            "batch_size": self.settings.batch_size,
            "seed": self.settings.seed,
            "dataset_len": len(self.dataset),
            "train_time_sec": self.train_time_sec,
            "eval_history": self.eval_history,
            "sessions": self.sessions,
            "rng": _rng_state(),
        }

    def save_last(self) -> Path:
        """Write ``last/`` atomically: ``last.tmp`` → rename; a crash never leaves a half folder."""
        import yaml
        tmp = self.run_dir / "last.tmp"
        old = self.run_dir / "last.old"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        torch.save(self._trainer_state(), tmp / STATE_FILE)
        (tmp / "config.yaml").write_text(yaml.safe_dump(self.config, sort_keys=True, allow_unicode=True),
                                         encoding="utf-8")
        for attr, name in (("franco_vocab", "vocab_franco.json"), ("arabic_vocab", "vocab_arabic.json"),
                           ("word_vocab", "vocab_words.json")):           # word vocab: M3 with F4
            vocab = getattr(self.model, attr, None)
            if vocab is not None:
                vocab.save(tmp / name)
        if old.exists():
            shutil.rmtree(old)
        if self.last_dir.exists():
            self.last_dir.rename(old)
        tmp.rename(self.last_dir)
        if old.exists():
            shutil.rmtree(old)
        return self.last_dir

    @staticmethod
    def find_last(run_dir: str | Path) -> Path | None:
        """Return the resume folder of a run (``last/``, or ``last.old`` after a crash mid-save)."""
        run_dir = Path(run_dir)
        for name in ("last", "last.old"):
            if (run_dir / name / STATE_FILE).is_file():
                return run_dir / name
        if (run_dir / STATE_FILE).is_file():  # a "last" folder was given directly
            return run_dir
        return None

    def resume(self, last_dir: str | Path) -> None:
        """Restore everything saved by :meth:`save_last`."""
        # Load on the CPU: load_state_dict() then copies weights and optimizer state
        # to the model's device, while the RNG states stay CPU tensors as PyTorch requires.
        state = _torch_load(Path(last_dir) / STATE_FILE, map_location="cpu")
        if state.get("format") != 1:
            raise ValueError(f"unknown trainer_state format in {last_dir}")
        if state["batch_size"] != self.settings.batch_size or state["seed"] != self.settings.seed:
            raise ValueError("resume needs the same batch_size and seed as the original run "
                             "(otherwise the saved data position means nothing)")
        if state["dataset_len"] != len(self.dataset):
            raise ValueError(f"resume dataset has {len(self.dataset)} chunks, the run used "
                             f"{state['dataset_len']} (different --train-data or data version?)")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])
        self.tracker.load_state_dict(state["tracker"])
        self.step = int(state["step"])
        self.epoch = int(state["epoch"])
        self.batch_in_epoch = int(state["batch_in_epoch"])
        self.train_time_sec = float(state["train_time_sec"])
        self.eval_history = list(state["eval_history"])
        self.sessions = int(state.get("sessions", 0))
        self.scheduler.load_state_dict(state["scheduler"])
        _set_rng_state(state["rng"])
        self._print(f"[resume] from {last_dir}: step {self.step}, epoch {self.epoch}, "
                    f"batch {self.batch_in_epoch}/{self.batches_per_epoch}, "
                    f"best dev_small CER {self.tracker.best_cer:.4f}"
                    if math.isfinite(self.tracker.best_cer) else
                    f"[resume] from {last_dir}: step {self.step}, epoch {self.epoch}, "
                    f"batch {self.batch_in_epoch}/{self.batches_per_epoch}, no evaluation yet")

    # -- logging -------------------------------------------------------------
    def _log_event(self, event: dict) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with (self.run_dir / "train_log.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")

    def _write_run_info(self, status: str, reason: str | None) -> None:
        info = {
            "status": status,
            "stop_reason": reason,
            "step": self.step,
            "epoch": self.epoch,
            "batch_in_epoch": self.batch_in_epoch,
            "batches_per_epoch": self.batches_per_epoch,
            "epochs_done": round(self.epoch + self.batch_in_epoch / self.batches_per_epoch, 4),
            "train_time_min": round(self.train_time_sec / 60, 2),
            "sessions": self.sessions,
            "device": str(self.device),
            "amp": self.use_amp,
            "settings": asdict(self.settings),
            "best": {"step": self.tracker.best_step, **(self.tracker.best_metrics or {})},
            "eval_history": self.eval_history,
        }
        (self.run_dir / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n",
                                                    encoding="utf-8")

    # -- evaluation ----------------------------------------------------------
    def evaluate(self) -> dict:
        """Score on dev_small; save the model to ``run_dir`` if it is the best so far."""
        start = time.perf_counter()
        metrics = self.evaluator(self.model)
        seconds = time.perf_counter() - start
        self.model.train()
        improved = self.tracker.update(metrics["cer"], step=self.step, metrics=metrics)
        lr_reduced = self.scheduler.on_eval(improved)
        record = {"event": "eval", "step": self.step, "seconds": round(seconds, 1),
                  "improved": improved, "lr_reduced": lr_reduced,
                  "lr": self.scheduler.current_lr, **metrics}
        self.eval_history.append({k: record[k] for k in ("step", "cer", "wer", "exact_match", "improved")
                                  if k in record})
        self._log_event(record)
        if improved:
            self.model.save(self.run_dir)
            (self.run_dir / "best.json").write_text(
                json.dumps({"step": self.step, **metrics}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8")
        flag = "NEW BEST, saved" if improved else (
            f"no improvement ({self.tracker.evals_without_improvement}/{self.tracker.patience})")
        extra = f", lr reduced to {self.scheduler.current_lr:.2e}" if lr_reduced else ""
        self._print(f"[eval] step {self.step}: dev_small {format_metrics(metrics)} "
                    f"({seconds:.0f}s) -> {flag}{extra}")
        return metrics

    # -- main loop -----------------------------------------------------------
    def _move(self, batch: dict) -> dict:
        moved = dict(batch)
        for key in ("src", "src_len", "tgt", "tgt_len"):
            if key in moved and torch.is_tensor(moved[key]):
                moved[key] = moved[key].to(self.device, non_blocking=True)
        return moved

    def _epoch_loader(self) -> DataLoader:
        sampler = ResumableBatchSampler(self.dataset, self.settings.batch_size, seed=self.settings.seed,
                                        epoch=self.epoch, skip=self.batch_in_epoch)
        # A DataLoader draws its worker base seed from the *global* RNG each
        # time it is iterated; a private generator keeps that draw from
        # shifting dropout masks between a resumed and an uninterrupted run.
        generator = torch.Generator().manual_seed(self.settings.seed + self.epoch)
        return DataLoader(self.dataset, batch_sampler=sampler, collate_fn=self.collate_fn,
                          num_workers=self.settings.num_workers,
                          pin_memory=self.device.type == "cuda",
                          persistent_workers=False, generator=generator)

    def _epoch_limit_reached(self) -> bool:
        if self.settings.max_epochs is None:
            return False
        done = self.epoch + self.batch_in_epoch / self.batches_per_epoch
        return done >= self.settings.max_epochs - 1e-12

    def train(self) -> dict:
        """Run until max_steps / max_epochs / time budget / early stopping.

        Returns the ``run_info`` dict. ``KeyboardInterrupt`` (Kaggle
        "interrupt kernel") saves ``last/`` before returning with status
        ``"interrupted"``.
        """
        s = self.settings
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.sessions += 1
        self.model.train()
        session_start = time.perf_counter()
        time_base = self.train_time_sec
        reason: str | None = None
        status = "finished"
        loss_sum, loss_n, last_log = 0.0, 0, time.perf_counter()
        last_saved_step = self.step
        self._print(f"[train] {self.run_dir.name}: device={self.device} amp={self.use_amp} "
                    f"chunks={len(self.dataset):,} batches/epoch={self.batches_per_epoch:,} "
                    f"start step={self.step} max_steps={s.max_steps} max_epochs={s.max_epochs} "
                    f"max_time_min={s.max_time_min}")
        self._log_event({"event": "session_start", "step": self.step, "session": self.sessions,
                         "device": str(self.device)})

        def elapsed_min() -> float:
            return (time.perf_counter() - session_start) / 60

        try:
            if self.step >= s.max_steps:
                reason = "max_steps"
            elif self._epoch_limit_reached():
                reason = "max_epochs"
            elif self.tracker.should_stop:
                reason = "early_stopping"
            while reason is None:
                if self.batch_in_epoch >= self.batches_per_epoch:
                    self.epoch += 1
                    self.batch_in_epoch = 0
                    if self._epoch_limit_reached():
                        reason = "max_epochs"
                        break
                for batch in self._epoch_loader():
                    batch = self._move(batch)
                    self.scheduler.step(self.step)
                    self.optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=self.device.type, dtype=torch.float16,
                                        enabled=self.use_amp):
                        loss = self.model.training_step(batch)
                    if not bool(torch.isfinite(loss.detach())):
                        raise FloatingPointError(f"non-finite loss at step {self.step + 1}: {loss.item()}")
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), s.gradient_clip_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.step += 1
                    self.batch_in_epoch += 1
                    self.train_time_sec = time_base + (time.perf_counter() - session_start)
                    loss_sum += float(loss.detach())
                    loss_n += 1

                    if self.step % s.log_every == 0:
                        now = time.perf_counter()
                        avg = loss_sum / max(loss_n, 1)
                        rate = loss_n / max(now - last_log, 1e-9)
                        self._print(f"[train] step {self.step}/{s.max_steps} epoch "
                                    f"{self.epoch + self.batch_in_epoch / self.batches_per_epoch:.3f} "
                                    f"loss {avg:.4f} lr {self.scheduler.current_lr:.2e} "
                                    f"{rate:.1f} steps/s elapsed {elapsed_min():.1f} min")
                        self._log_event({"event": "train", "step": self.step, "loss": round(avg, 5),
                                         "lr": self.scheduler.current_lr, "steps_per_sec": round(rate, 2)})
                        loss_sum, loss_n, last_log = 0.0, 0, now

                    if self.evaluator is not None and self.step % s.eval_every == 0:
                        self.evaluate()
                        if self.tracker.should_stop:
                            reason = "early_stopping"
                    if self.step % s.checkpoint_every == 0:
                        self.save_last()
                        last_saved_step = self.step
                        self._write_run_info("running", None)

                    if reason is None and self.step >= s.max_steps:
                        reason = "max_steps"
                    if reason is None and self._epoch_limit_reached():
                        reason = "max_epochs"
                    if reason is None and s.max_time_min is not None and elapsed_min() >= s.max_time_min:
                        reason = "time_limit"
                    if reason is not None:
                        break

            # Final evaluation so the kept model reflects the last weights too
            # (skipped on a time stop: the next session continues training).
            if (self.evaluator is not None and reason in {"max_steps", "max_epochs"}
                    and (not self.eval_history or self.eval_history[-1]["step"] != self.step)):
                self.evaluate()
        except KeyboardInterrupt:
            status, reason = "interrupted", "keyboard_interrupt"
            self._print(f"[train] interrupted at step {self.step}; saving last checkpoint")
        finally:
            self.train_time_sec = time_base + (time.perf_counter() - session_start)

        if self.evaluator is None and status == "finished":
            self.model.save(self.run_dir)
        if self.step != last_saved_step or not (self.last_dir / STATE_FILE).is_file():
            self.save_last()
        if status == "finished" and reason == "time_limit":
            status = "paused"
        self._write_run_info(status, reason)
        self._log_event({"event": "session_end", "step": self.step, "status": status, "reason": reason})
        best = (f"best dev_small CER {self.tracker.best_cer:.4f} at step {self.tracker.best_step}"
                if math.isfinite(self.tracker.best_cer) else "no dev_small evaluation yet")
        self._print(f"[train] {status} ({reason}) at step {self.step}, "
                    f"total {self.train_time_sec / 60:.1f} min; {best}")
        return json.loads((self.run_dir / "run_info.json").read_text(encoding="utf-8"))


def copy_run_for_resume(source_run_dir: str | Path, target_run_dir: str | Path) -> None:
    """Copy a previous session's run folder (e.g. a read-only Kaggle input) to a writable place."""
    source, target = Path(source_run_dir), Path(target_run_dir)
    if source.resolve() == target.resolve():
        return
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"refusing to overwrite existing run folder {target}")
    shutil.copytree(source, target, dirs_exist_ok=True)
