"""Evaluate a saved model on full development rows and write run artifacts.

M2 uses its model-level ``predict`` method, which calls the shared cleaning
and chunk joiner. Other model types are routed through Member 4's predictor
when that public API is available; this script does not recreate it.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import corpus_metrics

RUN_RE = re.compile(r"^[a-z0-9]+_[a-z0-9]+_\d{4}-\d{2}-\d{2}_[a-z0-9-]+$")


def assemble_results(ids: list[int], franco: list[str], references: list[str],
                     predictions: list[str]) -> tuple[dict, dict]:
    """Validate rows and apply output digit formatting before scoring/writing."""
    from src.preprocessing.cleaner import to_arabic_digits
    n = len(ids)
    if not (len(franco) == len(references) == len(predictions) == n):
        raise ValueError("dev IDs, inputs, references, and predictions must have equal row counts")
    if len(set(ids)) != n:
        raise ValueError("dev rows contain duplicate IDs")
    if any(not isinstance(value, str) for value in (*franco, *references, *predictions)):
        raise ValueError("dev inputs, references, and predictions must all be strings")
    predictions = [to_arabic_digits(value) for value in predictions]
    if any(not output for output in predictions):
        raise ValueError("model returned an empty prediction for at least one dev row")
    metrics = corpus_metrics(references, predictions, reference_ids=ids, prediction_ids=ids)
    rows = {"ID": ids, "Franco": franco, "Egyptian": references, "Predicted": predictions}
    return metrics, rows


def _read_dev(data_dir: Path, split: str) -> tuple[list[int], list[str], list[str]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("evaluation requires pyarrow; install requirements.txt") from exc
    path = data_dir / "processed" / f"rows_{split}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"development Parquet not found: {path}")
    source = pq.ParquetFile(path)
    expected = ["ID", "Franco", "Franco_clean", "Egyptian"]
    if source.schema_arrow.names != expected:
        raise ValueError(f"{path} columns must be {expected}, got {source.schema_arrow.names}")
    ids: list[int] = []
    franco: list[str] = []
    references: list[str] = []
    # The model reads Franco_clean, NOT the raw Franco column (INTERFACES §8.1).
    # The clean stage removed copied foreign words (P7) from Franco_clean AND
    # from Egyptian together; the raw column still has them, so predicting
    # from it gives the model words its reference no longer contains (949 of
    # 2,901 dev rows). The hidden test set comes with those words already
    # removed (course notes 2-3, FAQ Q1-Q2), so Franco_clean is the input that
    # looks like the test. Franco_clean is stable under clean_franco().
    for i in range(source.num_row_groups):
        group = source.read_row_group(i, columns=["ID", "Franco_clean", "Egyptian"])
        ids.extend(group["ID"].to_pylist())
        franco.extend(group["Franco_clean"].to_pylist())
        references.extend(group["Egyptian"].to_pylist())
    ids_path = data_dir / "splits" / f"{split}_ids.txt"
    if not ids_path.is_file():
        raise FileNotFoundError(f"frozen {split} IDs not found: {ids_path}")
    frozen = [int(x) for x in ids_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    # The frozen file lists the IDs picked before cleaning; the clean stage may
    # drop some of them (v2: 99 of 3,000 dev, 12 of 200 dev_small). The rows
    # must be exactly the surviving frozen IDs, in frozen order, nothing extra.
    present = set(ids)
    if len(present) != len(ids) or [i for i in frozen if i in present] != ids:
        raise ValueError(f"{path} row IDs/order differ from frozen {split}_ids.txt "
                         "(rows must be the frozen IDs that survived cleaning, in frozen order)")
    return ids, franco, references


DECODER_FLAGS = ("decode", "beam_size", "length_penalty", "beam_stop")


def apply_decoder(model, overrides: dict | None) -> dict:
    """Set decoder overrides on a loaded M3/M4 model; return the settings it will really use.

    The checkpoint's config.yaml gives the defaults (beam 5, length penalty
    0.6, INTERFACES §7.1); a flag only changes the loaded model in memory,
    never the checkpoint folder. ``beam_stop`` exists only for M3.
    """
    overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
    attrs = {"decode": "decode_mode", "beam_size": "beam_size", "length_penalty": "length_penalty",
             "beam_stop": "beam_stop"}
    for key, value in overrides.items():
        attr = attrs[key]
        if not hasattr(model, attr):
            raise ValueError(f"--{key.replace('_', '-')} is not supported by {type(model).__name__}")
        setattr(model, attr, value)
    if not hasattr(model, "decode_mode"):
        return {"decode": "model default"}
    used = {"decode": model.decode_mode}
    if model.decode_mode == "beam":
        used.update(beam_size=int(getattr(model, "beam_size", 5)),
                    length_penalty=float(getattr(model, "length_penalty", 0.6)),
                    beam_stop=getattr(model, "beam_stop", "k_finished"))
    return used


def _predict(model_name: str, checkpoint: Path, config: dict, rows: list[str], batch_size: int,
             decoder: dict | None = None, used: dict | None = None) -> list[str]:
    """Predict ``rows``; ``used`` (a dict, if given) receives the decoder settings really used."""
    used = {} if used is None else used
    if model_name.lower() == "m2":
        from src.models.bilstm_ctc import BiLSTMCTC
        if any(v is not None for v in (decoder or {}).values()):
            raise ValueError("M2 decodes with greedy CTC; decoder flags do not apply")
        model = BiLSTMCTC.load(checkpoint, map_location="cuda" if _cuda_available() else "cpu")
        used.update(decode="greedy CTC")
        return model.predict(rows, batch_size=batch_size)
    if model_name.lower() == "m3":
        # Decoding follows the checkpoint's evaluation settings (beam 5, length penalty 0.6)
        # unless a decoder flag overrides them for this run.
        from src.models.seq2seq_attention import Seq2SeqAttention
        model = Seq2SeqAttention.load(checkpoint, map_location="cuda" if _cuda_available() else "cpu")
        used.update(apply_decoder(model, decoder))
        return model.predict(rows, batch_size=batch_size)
    try:
        from src.inference.predictor import Predictor
    except ImportError as exc:
        raise RuntimeError("Member 4 shared Predictor is not available; generic checkpoint evaluation is blocked") from exc
    if not hasattr(Predictor, "load"):
        raise RuntimeError("Member 4 Predictor has no documented load API yet; generic evaluation is blocked")
    predictor = Predictor.load(checkpoint, config=config)
    if not hasattr(predictor, "predict"):
        raise RuntimeError("loaded shared Predictor has no predict(rows) API")
    used.update(apply_decoder(predictor.model, decoder))
    return predictor.predict(rows, batch_size=batch_size)


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, help="dataset root; overrides config")
    parser.add_argument("--split", choices=("dev", "dev_small"), default="dev")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--model", choices=("M1", "M2", "M3", "M4"), required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--train-data", choices=("tune", "full"), required=True)
    parser.add_argument("--train-steps", type=int, required=True)
    parser.add_argument("--train-time-min", type=float, required=True)
    parser.add_argument("--notes", default="")
    parser.add_argument("--batch-size", type=int, default=64)
    # Decoder overrides (M3/M4); default: the checkpoint's config.yaml. Recorded in the results JSON.
    parser.add_argument("--decode", choices=("beam", "greedy"))
    parser.add_argument("--beam-size", type=int)
    parser.add_argument("--length-penalty", type=float)
    parser.add_argument("--beam-stop", choices=("k_finished", "bounded"), help="M3 only")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not RUN_RE.fullmatch(args.run_name):
        raise ValueError("run name must be lowercase <model>_<features>_YYYY-MM-DD_<tag>")
    if args.train_steps < 0 or args.train_time_min < 0 or args.batch_size < 1:
        raise ValueError("training steps/time must be nonnegative and batch size positive")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    root = args.data_dir or Path(config.get("data_dir", "data"))
    data_dir = root if root.is_absolute() else ROOT / root
    if args.beam_size is not None and args.beam_size < 1:
        raise ValueError("--beam-size must be at least 1")
    ids, franco, references = _read_dev(data_dir, args.split)
    decoder = {k: getattr(args, k) for k in DECODER_FLAGS}
    used: dict = {}
    device = "cuda" if _cuda_available() else "cpu"
    if device == "cuda":
        import torch
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    predictions = _predict(args.model, args.checkpoint, config, franco, args.batch_size, decoder, used)
    predict_minutes = (time.perf_counter() - start) / 60
    peak_mb = None
    if device == "cuda":
        import torch
        peak_mb = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    metrics, table_data = assemble_results(ids, franco, references, predictions)

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("writing evaluation artifacts requires pyarrow") from exc
    results_dir = ROOT / "experiments" / "results"
    if args.split == "dev_small":
        results_dir = results_dir / "dev_small"
    results_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pydict(table_data), results_dir / f"{args.run_name}_predictions.parquet")
    metadata = {
        "run_name": args.run_name,
        "owner": args.owner,
        "model": args.model,
        "features": args.features,
        "train_data": args.train_data,
        "train_steps": args.train_steps,
        "dev_input": "Franco_clean",                 # INTERFACES §8.1 dev input protocol
        "dev_cer": metrics["cer"],
        "dev_wer": metrics["wer"],
        "dev_exact_match": metrics["exact_match"],
        # numerators and denominators, so CERs can be summed or compared exactly
        "dev_char_errors": metrics["char_errors"],
        "dev_reference_characters": metrics["reference_characters"],
        "dev_word_errors": metrics["word_errors"],
        "dev_reference_words": metrics["reference_words"],
        "decoder": used,                             # what decoding really ran with
        "predict_minutes": round(predict_minutes, 2),
        "predict_device": device,
        "predict_batch_size": args.batch_size,
        "peak_gpu_mb": peak_mb,
        "train_time_min": args.train_time_min,
        "checkpoint_path": str(args.checkpoint),
        "config_path": str(args.config),
        "notes": args.notes if args.split == "dev" else f"dev_small diagnostic; not official. {args.notes}".strip(),
    }
    if args.split != "dev":
        metadata["notes"] = f"{args.split} diagnostic; not an official full-dev result. {args.notes}".strip()
    (results_dir / f"{args.run_name}.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"split": args.split, "rows": len(ids), **metrics, "decoder": used,
                      "predict_minutes": round(predict_minutes, 2)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"evaluate: error: {exc}") from exc
