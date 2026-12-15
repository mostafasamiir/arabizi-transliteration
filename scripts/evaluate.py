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


# Decoder flags. None everywhere means "the model's own default": greedy CTC for
# M2, the checkpoint's config.yaml for M3/M4 (beam 5, length penalty 0.6,
# INTERFACES §7.1). A flag only changes the loaded model in memory, never the
# checkpoint folder, and the results JSON records what really ran ("decoding").
DECODER_FLAGS = ("decode", "beam_size", "length_penalty", "beam_stop", "beam_width", "beam_top_k",
                 "char_lm", "lm_weight")
M2_ONLY = ("beam_width", "beam_top_k", "char_lm", "lm_weight")  # CTC prefix beam (Member 2)
SEQ2SEQ_ONLY = ("beam_size", "length_penalty", "beam_stop")  # M3/M4 beam search


def _flag(key: str) -> str:
    return "--" + key.replace("_", "-")


def apply_decoder(model, overrides: dict | None) -> dict:
    """Set decoder overrides on a loaded M3/M4 model; return the settings it will really use.

    ``beam_stop`` exists only for M3. Returns e.g. ``{"method": "greedy"}`` or
    ``{"method": "beam", "beam_size": 5, "length_penalty": 0.6, "beam_stop": "bounded"}``.
    """
    overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
    attrs = {"decode": "decode_mode", "beam_size": "beam_size", "length_penalty": "length_penalty",
             "beam_stop": "beam_stop"}
    for key, value in overrides.items():
        attr = attrs[key]
        if not hasattr(model, attr):
            raise ValueError(f"{_flag(key)} is not supported by {type(model).__name__}")
        setattr(model, attr, value)
    if not hasattr(model, "decode_mode"):
        return {"method": "model default"}
    used = {"method": model.decode_mode}
    if model.decode_mode == "beam":
        used.update(beam_size=int(getattr(model, "beam_size", 5)),
                    length_penalty=float(getattr(model, "length_penalty", 0.6)),
                    beam_stop=getattr(model, "beam_stop", "k_finished"))
    return used


def _predict(model_name: str, checkpoint: Path, config: dict, rows: list[str], batch_size: int,
             decoder: dict | None = None, used: dict | None = None, *,
             return_timing: bool = False) -> list[str] | tuple[list[str], float]:
    """Predict ``rows`` with decoder overrides (keys of ``DECODER_FLAGS``).

    ``used`` (a dict, if given) receives the decoder settings really used. With
    ``return_timing`` the prediction seconds (model loading excluded) are returned too.
    """
    used = {} if used is None else used
    flags = {k: v for k, v in (decoder or {}).items() if v is not None}
    decode = flags.pop("decode", None)
    if model_name.lower() == "m2":
        wrong = [k for k in SEQ2SEQ_ONLY if k in flags]
        if wrong or decode == "beam":
            raise ValueError(f"M2 decodes with CTC ('greedy' or 'prefix_beam'); "
                             f"{', '.join(map(_flag, wrong)) or '--decode beam'} does not apply")
        from src.models.bilstm_ctc import BiLSTMCTC
        model = BiLSTMCTC.load(checkpoint, map_location="cuda" if _cuda_available() else "cpu")
        lm_path = flags.get("char_lm")
        lm_weight = flags.get("lm_weight")
        if lm_path is not None and (decode != "prefix_beam" or lm_weight is None):
            raise ValueError("--char-lm requires --decode prefix_beam and --lm-weight")
        if lm_weight is not None and lm_path is None:
            raise ValueError("--lm-weight requires --char-lm")
        start = time.perf_counter()
        if decode in (None, "greedy"):
            used.update(method="greedy")
            predictions = model.predict(rows, batch_size=batch_size)
        else:
            width, top_k = flags.get("beam_width", 4), flags.get("beam_top_k")
            used.update(method="ctc_prefix_beam", beam_width=width, top_nonblank_per_frame=top_k)
            predict_options = {}
            if lm_path is not None:
                from src.features.char_ngram_lm import CharNgramLM
                lm = CharNgramLM.load(lm_path, vocab_tokens=model.arabic_vocab.tokens)
                predict_options.update(lm=lm, lm_weight=float(lm_weight))
                used.update(char_lm=str(lm_path), lm_order=lm.order, lm_weight=float(lm_weight))
            predictions = model.predict(rows, batch_size=batch_size, decode=decode,
                                        beam_width=width, token_top_k=top_k, **predict_options)
        elapsed = time.perf_counter() - start
        return (predictions, elapsed) if return_timing else predictions
    wrong = [k for k in M2_ONLY if k in flags]
    if wrong or decode == "prefix_beam":
        raise ValueError(f"CTC prefix beam decoding is only available for M2 "
                         f"({', '.join(map(_flag, wrong)) or '--decode prefix_beam'})")
    overrides = {"decode": decode, **flags}
    if model_name.lower() == "m3":
        # Decoding follows the checkpoint's evaluation settings (beam 5, length penalty 0.6)
        # unless a decoder flag overrides them for this run.
        from src.models.seq2seq_attention import Seq2SeqAttention
        model = Seq2SeqAttention.load(checkpoint, map_location="cuda" if _cuda_available() else "cpu")
        used.update(apply_decoder(model, overrides))
        start = time.perf_counter()
        predictions = model.predict(rows, batch_size=batch_size)
        elapsed = time.perf_counter() - start
        return (predictions, elapsed) if return_timing else predictions
    try:
        from src.inference.predictor import Predictor
    except ImportError as exc:
        raise RuntimeError("Member 4 shared Predictor is not available; generic checkpoint evaluation is blocked") from exc
    if not hasattr(Predictor, "load"):
        raise RuntimeError("Member 4 Predictor has no documented load API yet; generic evaluation is blocked")
    predictor = Predictor.load(checkpoint, config=config)
    if not hasattr(predictor, "predict"):
        raise RuntimeError("loaded shared Predictor has no predict(rows) API")
    used.update(apply_decoder(predictor.model, overrides))
    start = time.perf_counter()
    predictions = predictor.predict(rows, batch_size=batch_size)
    elapsed = time.perf_counter() - start
    return (predictions, elapsed) if return_timing else predictions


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
    # Decoder overrides; default: the model's own (M2 greedy CTC, M3/M4 the checkpoint's config.yaml).
    parser.add_argument("--decode", choices=("greedy", "beam", "prefix_beam"),
                        help="greedy (any model); beam (M3/M4); prefix_beam (M2 CTC)")
    parser.add_argument("--beam-width", type=int, help="M2 prefix beam width (default 4)")
    parser.add_argument("--beam-top-k", type=int,
                        help="M2: optional top nonblank labels per frame; blank is always included")
    parser.add_argument("--char-lm", type=Path, help="M2 Arabic target character n-gram LM")
    parser.add_argument("--lm-weight", type=float,
                        help="M2 shallow-fusion weight; tune on dev_small only")
    parser.add_argument("--beam-size", type=int, help="M3/M4 beam size")
    parser.add_argument("--length-penalty", type=float, help="M3/M4 GNMT length penalty alpha")
    parser.add_argument("--beam-stop", choices=("k_finished", "bounded"), help="M3 only")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not RUN_RE.fullmatch(args.run_name):
        raise ValueError("run name must be lowercase <model>_<features>_YYYY-MM-DD_<tag>")
    if args.train_steps < 0 or args.train_time_min < 0 or args.batch_size < 1:
        raise ValueError("training steps/time must be nonnegative and batch size positive")
    if any(v is not None and v < 1 for v in (args.beam_width, args.beam_top_k, args.beam_size)):
        raise ValueError("beam width, beam top-k and beam size must be positive")
    if args.lm_weight is not None and args.lm_weight < 0:
        raise ValueError("LM weight must be nonnegative")
    if (args.char_lm is None) != (args.lm_weight is None):
        raise ValueError("--char-lm and --lm-weight must be provided together")
    if args.char_lm is not None and args.model != "M2":
        raise ValueError("--char-lm is only supported for M2")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    root = args.data_dir or Path(config.get("data_dir", "data"))
    data_dir = root if root.is_absolute() else ROOT / root
    ids, franco, references = _read_dev(data_dir, args.split)
    decoder = {k: getattr(args, k) for k in DECODER_FLAGS}
    used: dict = {}
    device = "cuda" if _cuda_available() else "cpu"
    if device == "cuda":
        import torch
        torch.cuda.reset_peak_memory_stats()
    predictions, inference_seconds = _predict(args.model, args.checkpoint, config, franco, args.batch_size,
                                              decoder, used, return_timing=True)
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
        "decoding": used,                            # what decoding really ran with
        "inference_seconds": inference_seconds,      # prediction only, model loading excluded
        "inference_device": device,
        "inference_batch_size": args.batch_size,
        "peak_gpu_mb": peak_mb,
        "dev_cer": metrics["cer"],
        "dev_wer": metrics["wer"],
        "dev_exact_match": metrics["exact_match"],
        # numerators and denominators, so CERs can be summed or compared exactly
        "char_errors": metrics["char_errors"],
        "reference_characters": metrics["reference_characters"],
        "word_errors": metrics["word_errors"],
        "reference_words": metrics["reference_words"],
        "exact_matches": metrics["exact_matches"],
        "train_time_min": args.train_time_min,
        "checkpoint_path": str(args.checkpoint),
        "config_path": str(args.config),
        "notes": args.notes if args.split == "dev" else f"dev_small diagnostic; not official. {args.notes}".strip(),
    }
    if args.split != "dev":
        metadata["notes"] = f"{args.split} diagnostic; not an official full-dev result. {args.notes}".strip()
    (results_dir / f"{args.run_name}.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"split": args.split, "rows": len(ids), "decoding": used,
                      "inference_seconds": inference_seconds, **metrics},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"evaluate: error: {exc}") from exc
