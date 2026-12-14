"""Compare M2 greedy and CTC prefix beam decoders on identical frame scores.

Run a quick ``dev_small`` screening first, then repeat with ``--split dev``
only if a beam looks useful. Each decoder sees the same checkpoint outputs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate import _read_dev, assemble_results
from src.models.bilstm_ctc import BiLSTMCTC


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-prefix", required=True,
                        help="prefix such as m2_f3_2026-12-14_ctc-screen")
    parser.add_argument("--owner", required=True)
    parser.add_argument("--train-data", choices=("tune", "full"), required=True)
    parser.add_argument("--train-steps", type=int, required=True)
    parser.add_argument("--train-time-min", type=float, required=True)
    parser.add_argument("--split", choices=("dev_small", "dev"), default="dev_small")
    parser.add_argument("--max-rows", type=int, default=None,
                        help="screen on a small leading sample before scaling up")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--beam-widths", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--beam-top-k", type=int, default=None,
                        help="optional top nonblank labels per frame; blank is always included")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or any(width < 1 for width in args.beam_widths):
        raise ValueError("batch size and beam widths must be positive")
    if args.beam_top_k is not None and args.beam_top_k < 1:
        raise ValueError("beam top-k must be positive")
    if args.max_rows is not None and args.max_rows < 1:
        raise ValueError("max rows must be positive")

    checkpoint = args.checkpoint if args.checkpoint.is_absolute() else ROOT / args.checkpoint
    data_dir = args.data_dir if args.data_dir.is_absolute() else ROOT / args.data_dir
    config_path = checkpoint / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    model = BiLSTMCTC.load(checkpoint, map_location="cuda" if _cuda_available() else "cpu")
    ids, franco, references = _read_dev(data_dir, args.split)
    if args.max_rows is not None:
        ids, franco, references = (values[:args.max_rows]
                                   for values in (ids, franco, references))

    decoders = {"greedy": ("greedy", 1, None)}
    for width in sorted(set(args.beam_widths)):
        decoders[f"beam{width}"] = ("prefix_beam", width, None)
        if args.beam_top_k is not None:
            decoders[f"beam{width}_top{args.beam_top_k}"] = (
                "prefix_beam", width, args.beam_top_k)
    predictions, timings = model.predict_many(franco, batch_size=args.batch_size,
                                               decoders=decoders)

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("writing decoder comparisons requires pyarrow") from exc
    results_dir = ROOT / "experiments" / "results"
    if args.split == "dev_small":
        results_dir = results_dir / "dev_small"
    results_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for decoder_name, output in predictions.items():
        run_name = f"{args.run_prefix}_{decoder_name}"
        metrics, table = assemble_results(ids, franco, references, output)
        pq.write_table(pa.Table.from_pydict(table), results_dir / f"{run_name}_predictions.parquet")
        method, width, top_k = decoders[decoder_name]
        metadata = {
            "run_name": run_name,
            "owner": args.owner,
            "model": "M2",
            "features": ("f2" if (config.get("model") or {}).get("feature") == "one_hot" else "f3"),
            "train_data": args.train_data,
            "train_steps": args.train_steps,
            "dev_input": "Franco_clean",
            "dev_split": args.split,
            "decoding": ({"method": "greedy"} if method == "greedy" else {
                "method": "ctc_prefix_beam", "beam_width": width,
                "top_nonblank_per_frame": top_k}),
            "inference_seconds": timings[decoder_name],
            "dev_cer": metrics["cer"],
            "dev_wer": metrics["wer"],
            "dev_exact_match": metrics["exact_match"],
            "char_errors": metrics["char_errors"],
            "reference_characters": metrics["reference_characters"],
            "word_errors": metrics["word_errors"],
            "reference_words": metrics["reference_words"],
            "exact_matches": metrics["exact_matches"],
            "train_time_min": args.train_time_min,
            "checkpoint_path": str(checkpoint),
            "config_path": str(config_path),
            "notes": ("Decoder screening sample; not official full-dev."
                      if args.max_rows is not None or args.split == "dev_small"
                      else "Decoder comparison on full dev."),
        }
        (results_dir / f"{run_name}.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        summary[decoder_name] = {
            "run_name": run_name, "rows": metrics["rows"],
            "cer": metrics["cer"], "wer": metrics["wer"],
            "exact_match": metrics["exact_match"],
            "inference_seconds": timings[decoder_name],
        }
    print(json.dumps({"split": args.split, "results_dir": str(results_dir),
                      "decoders": summary}, ensure_ascii=False, indent=2))
    return 0


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"compare_ctc_decoders: error: {exc}") from exc
