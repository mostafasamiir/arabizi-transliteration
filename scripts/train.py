"""Train any neural model (M2 / M3 / M4) from its YAML config, with resume.

Owner: Member 3. The loop itself lives in ``src/training/trainer.py``; this
script only builds the pieces from the config and the command line.

Examples (run from the repo root)::

    # quick tuning run on the 200k-chunk train_tune pool
    python scripts/train.py --config configs/bilstm_ctc.yaml \\
        --run-name m2_f3_2026-12-10_smoke --train-data tune --max-steps 2000

    # continue the same run after a stop (same machine / same output folder)
    python scripts/train.py --run-name m2_f3_2026-12-10_smoke --resume --max-steps 4000

    # continue on Kaggle from the previous notebook version's output
    python scripts/train.py --run-name m2_f3_2026-12-10_full --train-data full \\
        --resume-from /kaggle/input/<previous-output>/checkpoints/m2_f3_2026-12-10_full \\
        --data-dir /kaggle/input/datasets/ali0sama/arabizi-team-data

Config: ``configs/base.yaml`` is loaded first and the model config is merged
on top of it (model config wins). Trainer settings live in the model
config's ``training:`` section; any key left out uses the INTERFACES.md §7.1
default (see ``TrainerSettings``). On ``--resume`` the run's own saved
``last/config.yaml`` is used, so a resumed run cannot silently change model
or data settings; only the run-length options below may change.

Outputs: ``<output-dir>/<run-name>/`` (default ``checkpoints/<run-name>``),
layout documented in ``src/training/trainer.py``. The best model there is
ready for ``scripts/evaluate.py``.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import re
import sys
from functools import partial
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RUN_RE = re.compile(r"^[a-z0-9]+_[a-z0-9]+_\d{4}-\d{2}-\d{2}_[a-z0-9-]+$")

# config model.name -> (module, class, uses CTC targets)
# M4 (Member 4) registers its transformer here when it exists.
MODEL_REGISTRY: dict[str, tuple[str, str, bool]] = {
    "bilstm_ctc": ("src.models.bilstm_ctc", "BiLSTMCTC", True),
    "seq2seq_attention": ("src.models.seq2seq_attention", "Seq2SeqAttention", False),
    "transformer": ("src.models.transformer", "CharTransformer", False),
}

# Options that may change when a run is resumed (they only decide how long it runs).
RESUME_OVERRIDES = ("max_steps", "max_epochs", "max_time_min", "num_workers")


def deep_merge(base: dict, override: dict) -> dict:
    """Return ``base`` updated recursively with ``override`` (override wins)."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: Path) -> dict:
    """``configs/base.yaml`` merged with the model config at ``path``."""
    base_path = ROOT / "configs" / "base.yaml"
    base = (yaml.safe_load(base_path.read_text(encoding="utf-8")) or {}) if base_path.is_file() else {}
    model_cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return deep_merge(base, model_cfg)


def resolve(path: Path | str) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def model_entry(config: dict) -> tuple[type, bool]:
    name = (config.get("model") or {}).get("name")
    if name not in MODEL_REGISTRY:
        raise ValueError(f"config model.name {name!r} is not trainable; known: {sorted(MODEL_REGISTRY)}")
    module, cls_name, ctc = MODEL_REGISTRY[name]
    return getattr(importlib.import_module(module), cls_name), ctc


def load_word_vocab(args, config: dict, data_dir: Path, run_dir: Path, last_dir: Path | None):
    """F4 word vocabulary: from the resumed run, --vocab-dir, the dataset, or built from train chunks.

    Building streams all train chunks once (a few minutes) and saves the
    result as ``<run_dir>/vocab_words.json``; pass that folder as
    ``--vocab-dir`` to later runs to skip the rebuild.
    """
    from src.features.word_features import WordVocab

    if last_dir is not None:
        return WordVocab.load(last_dir / "vocab_words.json")
    candidates = []
    if args.vocab_dir is not None:
        candidates.append(resolve(args.vocab_dir) / "vocab_words.json")
    candidates.append(data_dir / (config.get("paths") or {}).get("vocab_words", "processed/vocab_words.json"))
    for path in candidates:
        if path.is_file():
            print(f"[word vocab] loading {path}", flush=True)
            return WordVocab.load(path)
    min_freq = int((config.get("vocabulary") or {}).get("word_min_freq", 50))
    print(f"[word vocab] not found ({', '.join(str(c) for c in candidates)}); building from train chunks "
          f"(min_freq {min_freq}) ...", flush=True)
    vocab = WordVocab.from_train_chunks(data_dir, min_freq=min_freq)
    run_dir.mkdir(parents=True, exist_ok=True)
    vocab.save(run_dir / "vocab_words.json")
    print(f"[word vocab] {len(vocab):,} words kept; saved to {run_dir / 'vocab_words.json'}", flush=True)
    return vocab


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, help="model config (required unless resuming)")
    p.add_argument("--run-name", required=True, help="<model>_<features>_<YYYY-MM-DD>_<tag>, lowercase")
    p.add_argument("--train-data", choices=("tune", "full"),
                   help="tune = 200k train_tune chunks, full = every train chunk (default max 1 epoch)")
    p.add_argument("--data-dir", type=Path, help="dataset root with processed/ and splits/ (overrides config)")
    p.add_argument("--vocab-dir", type=Path,
                   help="folder with vocab_franco.json / vocab_arabic.json (default: <data-dir>/processed)")
    p.add_argument("--output-dir", type=Path, help="parent of the run folder (default: config output_dir)")
    p.add_argument("--resume", action="store_true", help="continue <output-dir>/<run-name> from its last/ state")
    p.add_argument("--resume-from", type=Path,
                   help="run folder of an earlier session (e.g. read-only Kaggle input); copied, then resumed")
    p.add_argument("--init-from", type=Path,
                   help="initialize a new run from model weights only; uses a fresh optimizer and schedule")
    p.add_argument("--max-steps", type=int, help="override training.max_steps")
    p.add_argument("--max-epochs", type=float, help="override training.max_epochs")
    p.add_argument("--max-time-min", type=float, help="stop cleanly after N minutes this session (Kaggle: ~690)")
    p.add_argument("--num-workers", type=int, help="override training.num_workers")
    p.add_argument("--eval-every", type=int, help="override training.eval_every (new runs; smoke tests)")
    p.add_argument("--checkpoint-every", type=int, help="override training.checkpoint_every (new runs)")
    p.add_argument("--log-every", type=int, help="override training.log_every (new runs)")
    p.add_argument("--dev-rows", type=int,
                   help="score only the first N dev_small rows during training (smoke tests only)")
    p.add_argument("--device", help="cpu or cuda (default: cuda if available)")
    return p


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)

    import torch  # noqa: F401  (imported late so --help is fast)
    from src.features.vocab import CharVocab
    from src.training.callbacks import DevSmallEvaluator
    from src.training.dataset import ChunkDataset, collate_chunks
    from src.training.trainer import Trainer, TrainerSettings, copy_run_for_resume, set_seed

    if not RUN_RE.fullmatch(args.run_name):
        raise ValueError("run name must be lowercase <model>_<features>_YYYY-MM-DD_<tag>, "
                         "e.g. m2_f3_2026-12-10_smoke")
    resuming = bool(args.resume or args.resume_from)
    if resuming and args.init_from:
        raise ValueError("--init-from starts a new run; do not combine it with --resume/--resume-from")

    # ---- where the run lives -------------------------------------------------
    if args.config is not None:
        config = load_config(args.config)
    elif not resuming:
        raise ValueError("--config is required for a new run")
    else:
        config = {}
    output_dir = resolve(args.output_dir or config.get("output_dir", "checkpoints"))
    run_dir = output_dir / args.run_name

    if args.resume_from:
        copy_run_for_resume(resolve(args.resume_from), run_dir)
    last_dir = Trainer.find_last(run_dir)
    if resuming:
        if last_dir is None:
            raise FileNotFoundError(f"nothing to resume: no last/trainer_state.pt under {run_dir}")
        saved = yaml.safe_load((last_dir / "config.yaml").read_text(encoding="utf-8")) or {}
        if args.config is not None and saved.get("model") != config.get("model"):
            raise ValueError("--config model settings differ from the run being resumed; "
                             "start a new run name for a new experiment")
        config = saved
    elif last_dir is not None:
        raise FileExistsError(f"{run_dir} already holds a run; use --resume, or a new --run-name")

    run_meta = config.setdefault("run", {})
    if resuming:
        if args.train_data and args.train_data != run_meta.get("train_data"):
            raise ValueError(f"run was trained on {run_meta.get('train_data')!r}, not {args.train_data!r}")
    else:
        if args.train_data is None:
            raise ValueError("--train-data tune|full is required for a new run")
        run_meta.update({"run_name": args.run_name, "train_data": args.train_data,
                         "config_path": str(args.config).replace("\\", "/")})
        if args.init_from:
            run_meta["initialized_from"] = str(resolve(args.init_from)).replace("\\", "/")
            run_meta["initialization"] = "weights_only_warm_start; fresh optimizer and scheduler"
    train_data = run_meta["train_data"]

    training = config.setdefault("training", {})
    if not resuming:
        for key in ("eval_every", "checkpoint_every", "log_every"):
            value = getattr(args, key)
            if value is not None:
                training[key] = value
        if train_data == "full" and training.get("max_epochs") is None:
            training["max_epochs"] = 1  # INTERFACES §2: full training = up to 1 epoch
    for key in RESUME_OVERRIDES:
        value = getattr(args, key)
        if value is not None:
            training[key] = value
    settings = TrainerSettings.from_config(config)
    set_seed(settings.seed)

    # ---- data, vocab, model ------------------------------------------------------
    data_dir = resolve(args.data_dir or config.get("data_dir", "data"))
    paths = config.get("paths") or {}
    if resuming:
        franco_path, arabic_path = last_dir / "vocab_franco.json", last_dir / "vocab_arabic.json"
    elif args.vocab_dir is not None:
        vocab_dir = resolve(args.vocab_dir)
        franco_path, arabic_path = vocab_dir / "vocab_franco.json", vocab_dir / "vocab_arabic.json"
    else:
        franco_path = data_dir / paths.get("vocab_franco", "processed/vocab_franco.json")
        arabic_path = data_dir / paths.get("vocab_arabic", "processed/vocab_arabic.json")
    for path in (franco_path, arabic_path):
        if not path.is_file():
            raise FileNotFoundError(f"vocabulary not found: {path} (build it with scripts/build_features.py "
                                    f"or pass --vocab-dir)")
    franco_vocab = CharVocab.load(franco_path)
    arabic_vocab = CharVocab.load(arabic_path)

    model_cls, ctc = model_entry(config)
    extra = {}
    if (config.get("model") or {}).get("word_features"):
        extra["word_vocab"] = load_word_vocab(args, config, data_dir, run_dir, last_dir if resuming else None)
    model = model_cls(franco_vocab, arabic_vocab, config, **extra)
    if args.init_from:
        if config.get("model", {}).get("name") != "bilstm_ctc":
            raise ValueError("--init-from is currently supported only for M2 (bilstm_ctc)")
        from src.models.bilstm_ctc import warm_start_m2
        warm_start = warm_start_m2(model, resolve(args.init_from))
        print(f"[init] warm-started M2 weights: {json.dumps(warm_start, ensure_ascii=False)}", flush=True)
    split = "train_tune" if train_data == "tune" else "train"
    print(f"[data] indexing {split} chunks under {data_dir} ...", flush=True)
    dataset = ChunkDataset(data_dir, split, franco_vocab, arabic_vocab, ctc=ctc)
    collate = partial(collate_chunks, franco_vocab=franco_vocab, arabic_vocab=arabic_vocab, ctc=ctc)
    dev_path = data_dir / paths.get("rows_dev_small", "processed/rows_dev_small.parquet")
    evaluator = DevSmallEvaluator(dev_path, batch_size=int((config.get("evaluation") or {}).get("batch_size", 64)),
                                  max_rows=args.dev_rows)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] {config['model']['name']}: {n_params:,} parameters; vocab franco={len(franco_vocab)} "
          f"arabic={len(arabic_vocab)}; dev_small rows={len(evaluator)}", flush=True)

    trainer = Trainer(model, dataset, collate, settings, run_dir, config=config,
                      evaluator=evaluator, device=args.device)
    if resuming:
        trainer.resume(last_dir)
    info = trainer.train()

    print(json.dumps({k: info[k] for k in ("status", "stop_reason", "step", "epochs_done",
                                           "train_time_min", "best")}, ensure_ascii=False, indent=2))
    if info["best"].get("step") is not None:
        try:
            shown = run_dir.relative_to(ROOT).as_posix()
        except ValueError:
            shown = run_dir.as_posix()
        print("\nScore the best checkpoint on the full dev split with:\n"
              f"  python scripts/evaluate.py --config \"{shown}/config.yaml\" --checkpoint \"{shown}\" "
              f"--run-name {args.run_name} --owner <name> --model <M2|M3|M4> --features <f..> "
              f"--train-data {train_data} --train-steps {info['best']['step']} "
              f"--train-time-min {info['train_time_min']}")
    return 130 if info["status"] == "interrupted" else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"train: error: {exc}") from exc
