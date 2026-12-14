"""M4.2: decode the full dev split with other decoder settings and check chunk joins.

Owner: Member 4. Same M4 weights, only the decoder changes (Member 1's plan M4.2):

    python scripts/m4_decoding.py --checkpoint <M4 checkpoint> --dev <data>/processed/rows_dev.parquet \
        --decode greedy --run-name m4_f3_2026-12-14_greedy
    python scripts/m4_decoding.py ... --decode beam --beam-size 3 --run-name m4_f3_2026-12-14_beam3

It does exactly what Predictor / evaluate.py do (read Franco_clean, clean, chunk,
decode in sorted batches of 64, join, P6 formatting), but it keeps every chunk's
output so it can also measure:

  * CER / WER with the official metric code (global: summed edits / summed length)
  * decoding time and peak GPU memory
  * chunk joins: is the error rate within 5 characters of a join higher than
    elsewhere? (the reference is only used to MEASURE, never to change output)

Writes experiments/results/<run>_predictions.parquet (same columns as
evaluate.py, so scripts/score_test_like.py can read it) and <run>_decoding.json.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rapidfuzz.distance import Levenshtein

from src.evaluation.metrics import clean_metric_text, corpus_metrics
from src.inference.predictor import Predictor
from src.preprocessing.chunker import join_row, split_row
from src.preprocessing.cleaner import clean_franco, to_arabic_digits

MARK = "\x00"     # invisible marker put at each join, only to find its position
WINDOW = 5        # "near a join" = within this many characters


def metric_text(text):
    """The text exactly as the official metric compares it."""
    return clean_metric_text(to_arabic_digits(text))


def join_positions(plan, outputs):
    """Positions (in the metric text of the row) where two chunks of one line meet."""
    marked = []
    for i, chunk in enumerate(plan.chunks):
        last_of_line = i + 1 == len(plan.chunks) or plan.chunks[i + 1].line != chunk.line
        marked.append(outputs[i] if last_of_line else outputs[i] + MARK)
    text = metric_text(join_row(plan, marked))
    positions = []
    removed = 0
    for i, char in enumerate(text):
        if char == MARK:
            positions.append(i - removed)
            removed += 1
    return positions


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dev", required=True, help="rows_dev.parquet")
    parser.add_argument("--decode", choices=["greedy", "beam"], default="beam")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--length-penalty", type=float, default=0.6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--limit", type=int, help="only the first N rows (quick test)")
    args = parser.parse_args()

    import torch

    # 1. Model and data -------------------------------------------------------
    predictor = Predictor.load(args.checkpoint, decode=args.decode)
    model = predictor.model
    model.beam_size = args.beam_size
    model.length_penalty = args.length_penalty

    table = pq.read_table(args.dev, columns=["ID", "Franco_clean", "Egyptian"]).to_pydict()
    ids, franco, references = table["ID"], table["Franco_clean"], table["Egyptian"]
    if args.limit:
        ids, franco, references = ids[:args.limit], franco[:args.limit], references[:args.limit]

    # 2. Decode (the same steps as CharTransformer.predict) -------------------
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    plans = [split_row(clean_franco(text)) for text in franco]
    all_chunks = []
    for r, plan in enumerate(plans):
        for k, chunk in enumerate(plan.chunks):
            all_chunks.append((r, k, chunk.text))
    all_chunks.sort(key=lambda item: -len(item[2]))

    outputs = [[""] * len(plan.chunks) for plan in plans]
    for begin in range(0, len(all_chunks), args.batch_size):
        batch = all_chunks[begin:begin + args.batch_size]
        results = model.decode_chunks([text for (_, _, text) in batch], decode=args.decode)
        for (r, k, _), arabic in zip(batch, results):
            outputs[r][k] = arabic

    predictions = [to_arabic_digits(join_row(plan, out)) for plan, out in zip(plans, outputs)]
    minutes = (time.time() - start) / 60
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None

    # 3. Official scores --------------------------------------------------------
    scores = corpus_metrics(references, predictions)

    # 4. Chunk joins --------------------------------------------------------------
    n_joins = 0
    rows_with_joins = 0
    cut_words = 0                      # joins inside one long word (sep "")
    empty_chunk_outputs = 0
    near_errors = near_chars = far_errors = far_chars = 0
    for plan, out, ref, pred in zip(plans, outputs, references, predictions):
        empty_chunk_outputs += sum(1 for o in out if not o.strip())
        joins = join_positions(plan, out)
        if not joins:
            continue
        rows_with_joins += 1
        n_joins += len(joins)
        for i, chunk in enumerate(plan.chunks[:-1]):
            if plan.chunks[i + 1].line == chunk.line and chunk.sep == "":
                cut_words += 1

        ref_text, pred_text = metric_text(ref), metric_text(pred)
        near = [False] * (len(pred_text) + 1)
        for j in joins:
            for p in range(max(0, j - WINDOW), min(len(near), j + WINDOW + 1)):
                near[p] = True
        near_chars += sum(near[:len(pred_text)])
        far_chars += len(pred_text) - sum(near[:len(pred_text)])
        for op in Levenshtein.editops(ref_text, pred_text):
            if near[min(op.dest_pos, len(near) - 1)]:
                near_errors += 1
            else:
                far_errors += 1

    joins = {
        "joins": n_joins,
        "rows_with_joins": rows_with_joins,
        "joins_inside_a_word": cut_words,
        "empty_chunk_outputs": empty_chunk_outputs,
        "window_chars": WINDOW,
        "errors_near_joins": near_errors,
        "chars_near_joins": near_chars,
        "error_rate_near_joins": round(near_errors / max(near_chars, 1), 4),
        "errors_elsewhere": far_errors,
        "chars_elsewhere": far_chars,
        "error_rate_elsewhere": round(far_errors / max(far_chars, 1), 4),
    }

    # 5. Save -----------------------------------------------------------------------
    out_dir = ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"ID": ids, "Franco": franco, "Egyptian": references, "Predicted": predictions}) \
        .to_parquet(out_dir / f"{args.run_name}_predictions.parquet", index=False)
    report = {
        "run_name": args.run_name,
        "checkpoint": str(args.checkpoint),
        "dev_input": "Franco_clean",
        "decoder": {"decode": args.decode, "beam_size": args.beam_size if args.decode == "beam" else 1,
                    "length_penalty": args.length_penalty if args.decode == "beam" else None,
                    "batch_size": args.batch_size, "max_length": "1.3 x chunk + 10"},
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "decode_minutes": round(minutes, 2),
        "peak_gpu_gb": round(peak_gb, 2) if peak_gb is not None else None,
        "chunks": len(all_chunks),
        "metrics": scores,
        "chunk_joins": joins,
    }
    (out_dir / f"{args.run_name}_decoding.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
