"""Training callbacks: learning-rate schedule, dev_small evaluation, best/early stop.

Owner: Member 3. Used by :mod:`src.training.trainer` for every neural model
(M2, M3, M4). The rules come from INTERFACES.md §7.1:

* evaluate on ``dev_small`` every 5,000 steps with the **official** metrics
  (``src/evaluation/metrics.py``) on **full rows**, never on chunks;
* keep the checkpoint with the **lowest dev_small CER**;
* stop after **4** evaluations in a row without improvement.

The learning-rate schedule is not fixed by the contract; the team agreed
(2026-12-10) on a linear warm-up followed by "halve on plateau":

    lr(step) = base_lr * min(1, step / warmup_steps) * scale

``scale`` starts at 1 and is multiplied by ``plateau_factor`` (0.5) each time
``plateau_patience`` (2) evaluations in a row fail to improve the dev_small
CER, never going below ``min_lr``. With the defaults a run that stalls halves
its learning rate after 2 bad evaluations and stops after 4.

Everything here has ``state_dict`` / ``load_state_dict`` so a run resumed
after Kaggle's 12-hour limit continues with exactly the same schedule.
"""

from __future__ import annotations

import inspect
import math
from pathlib import Path
from typing import Callable, Sequence


# ---------------------------------------------------------------------------
# Learning-rate schedule
# ---------------------------------------------------------------------------

class WarmupPlateauScheduler:
    """Linear warm-up, then multiply the LR by ``factor`` on dev_small plateaus.

    Call :meth:`step` once after every optimizer step and :meth:`on_eval`
    after every dev_small evaluation (with ``improved=True/False``).

    Examples
    --------
    >>> import torch
    >>> p = torch.nn.Parameter(torch.zeros(1))
    >>> opt = torch.optim.SGD([p], lr=1.0)
    >>> s = WarmupPlateauScheduler(opt, base_lr=1.0, warmup_steps=4)
    >>> [round(s.lr_at(k), 2) for k in (0, 1, 2, 4, 100)]
    [0.25, 0.25, 0.5, 1.0, 1.0]
    """

    def __init__(self, optimizer, *, base_lr: float, warmup_steps: int = 1000,
                 plateau_patience: int = 2, plateau_factor: float = 0.5,
                 min_lr: float = 1e-6) -> None:
        if base_lr <= 0 or warmup_steps < 0 or plateau_patience < 1:
            raise ValueError("base_lr must be > 0, warmup_steps >= 0, plateau_patience >= 1")
        if not 0 < plateau_factor <= 1 or min_lr < 0:
            raise ValueError("plateau_factor must be in (0, 1] and min_lr >= 0")
        self.optimizer = optimizer
        self.base_lr = float(base_lr)
        self.warmup_steps = int(warmup_steps)
        self.plateau_patience = int(plateau_patience)
        self.plateau_factor = float(plateau_factor)
        self.min_lr = float(min_lr)
        self.scale = 1.0
        self.bad_evals = 0
        self.last_step = 0
        self._apply(self.lr_at(0))

    def lr_at(self, step: int) -> float:
        """LR used for the optimizer step that comes *after* ``step`` steps."""
        if self.warmup_steps > 0:
            # step 0 must not use lr = 0 (that update would be wasted).
            warm = min(1.0, max(step, 1) / self.warmup_steps)
        else:
            warm = 1.0
        return max(self.base_lr * warm * self.scale, self.min_lr)

    def _apply(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def step(self, step: int) -> float:
        """Set the LR for the next update; ``step`` = optimizer steps done so far."""
        self.last_step = int(step)
        lr = self.lr_at(self.last_step)
        self._apply(lr)
        return lr

    def on_eval(self, improved: bool) -> bool:
        """Record one evaluation. Returns True if the LR was just reduced."""
        if improved:
            self.bad_evals = 0
            return False
        self.bad_evals += 1
        if self.bad_evals >= self.plateau_patience:
            self.bad_evals = 0
            new_scale = self.scale * self.plateau_factor
            if self.base_lr * new_scale >= self.min_lr:
                self.scale = new_scale
            self._apply(self.lr_at(self.last_step))
            return True
        return False

    @property
    def current_lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def state_dict(self) -> dict:
        return {"scale": self.scale, "bad_evals": self.bad_evals, "last_step": self.last_step,
                "base_lr": self.base_lr, "warmup_steps": self.warmup_steps}

    def load_state_dict(self, state: dict) -> None:
        self.scale = float(state["scale"])
        self.bad_evals = int(state["bad_evals"])
        self.last_step = int(state["last_step"])
        self._apply(self.lr_at(self.last_step))


# ---------------------------------------------------------------------------
# Best checkpoint + early stopping
# ---------------------------------------------------------------------------

class BestTracker:
    """Remember the lowest dev_small CER and count evaluations without improvement.

    Examples
    --------
    >>> t = BestTracker(patience=2)
    >>> t.update(0.5, step=10), t.update(0.6, step=20), t.should_stop
    (True, False, False)
    >>> t.update(0.7, step=30), t.should_stop
    (False, True)
    """

    def __init__(self, patience: int = 4) -> None:
        if patience < 1:
            raise ValueError("early-stopping patience must be at least 1")
        self.patience = int(patience)
        self.best_cer = math.inf
        self.best_step: int | None = None
        self.best_metrics: dict | None = None
        self.evals_without_improvement = 0

    def update(self, cer: float, *, step: int, metrics: dict | None = None) -> bool:
        """Record an evaluation; return True when it is a new best (strictly lower CER)."""
        if cer < self.best_cer:
            self.best_cer = float(cer)
            self.best_step = int(step)
            self.best_metrics = dict(metrics or {"cer": cer})
            self.evals_without_improvement = 0
            return True
        self.evals_without_improvement += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.evals_without_improvement >= self.patience

    def state_dict(self) -> dict:
        return {"patience": self.patience, "best_cer": self.best_cer, "best_step": self.best_step,
                "best_metrics": self.best_metrics,
                "evals_without_improvement": self.evals_without_improvement}

    def load_state_dict(self, state: dict) -> None:
        self.best_cer = float(state["best_cer"])
        self.best_step = state["best_step"]
        self.best_metrics = state["best_metrics"]
        self.evals_without_improvement = int(state["evals_without_improvement"])


# ---------------------------------------------------------------------------
# dev_small evaluation (full rows, official metrics)
# ---------------------------------------------------------------------------

def read_dev_rows(path: str | Path) -> tuple[list[int], list[str], list[str]]:
    """Read ``ID, Franco_clean, Egyptian`` from a ``rows_<split>.parquet`` file.

    The model input is ``Franco_clean`` (INTERFACES.md §8.1), the text paired
    with the reference: the clean stage removed copied foreign words (P7)
    from ``Franco_clean`` and ``Egyptian`` together, while the raw ``Franco``
    column still has them (59 of 188 dev_small rows). ``model.predict`` still
    does its own cleaning and chunking, exactly as on test day;
    ``clean_franco`` leaves ``Franco_clean`` unchanged.
    """
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("dev evaluation requires pyarrow; install requirements.txt") from exc
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"dev rows not found: {path}")
    table = pq.read_table(path, columns=["ID", "Franco_clean", "Egyptian"])
    ids = [int(x) for x in table["ID"].to_pylist()]
    franco = table["Franco_clean"].to_pylist()
    egyptian = table["Egyptian"].to_pylist()
    if not ids:
        raise ValueError(f"{path} has no rows")
    return ids, franco, egyptian


class DevSmallEvaluator:
    """Score a model on full dev_small rows with ``src/evaluation/metrics.py``.

    During training M3/M4 must decode **greedily** (INTERFACES.md §7.1). If the
    model's ``predict`` accepts a ``decode`` keyword, ``decode="greedy"`` is
    passed; M2 (CTC) is always greedy and has no such keyword.
    """

    def __init__(self, rows_path: str | Path, *, batch_size: int = 64,
                 max_rows: int | None = None) -> None:
        ids, franco, egyptian = read_dev_rows(rows_path)
        if max_rows is not None:
            ids, franco, egyptian = ids[:max_rows], franco[:max_rows], egyptian[:max_rows]
        self.ids, self.franco, self.references = ids, franco, egyptian
        self.batch_size = int(batch_size)

    def __len__(self) -> int:
        return len(self.ids)

    def __call__(self, model) -> dict:
        from src.evaluation.metrics import corpus_metrics
        from src.preprocessing.cleaner import to_arabic_digits

        kwargs = {"batch_size": self.batch_size}
        if "decode" in inspect.signature(model.predict).parameters:
            kwargs["decode"] = "greedy"
        predictions = model.predict(self.franco, **kwargs)
        if len(predictions) != len(self.franco):
            raise ValueError("model.predict returned a different number of rows")
        predictions = [to_arabic_digits(p) for p in predictions]
        return corpus_metrics(self.references, predictions,
                              reference_ids=self.ids, prediction_ids=self.ids)


EvalFn = Callable[[object], dict]


def format_metrics(metrics: dict, keys: Sequence[str] = ("cer", "wer", "exact_match")) -> str:
    """``cer=0.1234 wer=0.4567 exact_match=0.0000`` (4 decimals, INTERFACES §8.1)."""
    return " ".join(f"{k}={metrics[k]:.4f}" for k in keys if k in metrics)
