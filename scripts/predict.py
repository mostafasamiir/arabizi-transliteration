"""Build and validate a submission from a checkpoint, M1234, M124 or saved predictions.

    python scripts/predict.py --checkpoint checkpoints/<run_name>
    python scripts/predict.py --ensemble <M1> <M2> <M3> <M4> --input data/raw/test.csv --sample data/raw/sample_submission.csv
"""

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference.predictor import Predictor, model_type
from src.inference.submission import layout_source
from src.preprocessing.cleaner import to_arabic_digits
from src.preprocessing.noise import line_mask
from src.preprocessing.normalizer import unify_line_breaks
from src.preprocessing.reader import read_batches


def read_test(path):
    """All (IDs, Franco texts) of a test.csv, in file order."""
    ids, franco, bad_rows = [], [], []
    for batch in read_batches(path, bad_rows=bad_rows, preserve_ids=True):
        if batch.egyptian is not None:
            raise ValueError("Expected a two-column ID,Franco input file")
        ids.extend(batch.ids)
        franco.extend(batch.franco)
    bad_rows = [bad for bad in bad_rows if bad.reason != "blank line"]  # no row to lose
    if bad_rows:
        raise ValueError(f"Rejected {len(bad_rows)} input rows, first at line {bad_rows[0].line}")
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected at least one row and unique input IDs")
    return ids, franco


def sample_header(path, ids):
    """Copy only the column names and verify that this sample belongs to the input."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, strict=True)
        header = next(reader, [])
        if len(header) != 2 or not all(c.strip() for c in header) or header[0] == header[1]:
            raise ValueError("Expected two distinct sample submission columns")
        # Skip only physical blank records. A CSV record such as "," still counts.
        records = (row for row in reader if row)
        for row_id in ids:
            row = next(records, [])
            if len(row) != 2 or row[0] != str(row_id):
                raise ValueError(f"Sample submission IDs/order differ at input ID {row_id}")
        if next(records, None) is not None:
            raise ValueError("Sample submission has extra rows")
    return header


def write_submission(path, ids, predictions, columns=("ID", "Egyptian")):
    """UTF-8 CSV, one record per row; fields with line breaks are quoted automatically."""
    if len(ids) != len(predictions):
        raise ValueError("Prediction count differs from input row count")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(list(columns))
        for row_id, text in zip(ids, predictions):
            writer.writerow([row_id, text])


def flatten_prediction(text):
    """Join lines with a space, preserving word boundaries and within-line spacing."""
    return " ".join(line.strip() for line in text.splitlines() if line.strip())


def check_submission(path, ids, franco, columns=("ID", "Egyptian"), *, single_line=False):
    """The automatic checks of INTERFACES §10. Returns True when all pass."""
    # Re-open the file we just wrote, exactly like a grader would.
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if not rows or any(len(row) != 2 for row in rows):
        print("  [FAIL] Expected two CSV columns in every row")
        return False
    header, body = rows[0], rows[1:]
    out_ids = [row[0] for row in body]
    out_text = [row[1] if len(row) > 1 else "" for row in body]

    checks = []
    checks.append((f"columns are {', '.join(columns)}", header == list(columns)))
    checks.append(("same number of rows as test.csv", len(body) == len(ids) == len(franco)))
    checks.append(("same IDs in the same order", out_ids == [str(i) for i in ids]))

    empty, wrong_lines = [], []
    blank_sources = 0
    for row_id, source, text in zip(out_ids, franco, out_text):
        expected = line_mask(layout_source(source))
        if single_line:
            expected = [any(expected)]
        actual = line_mask(unify_line_breaks(text))
        if not any(actual):
            if any(expected):
                empty.append(row_id)
            else:
                blank_sources += 1
        if expected != actual or (single_line and text != flatten_prediction(text)):
            wrong_lines.append(row_id)
    checks.append((f"empty predictions ({blank_sources} for blank cleaned sources, "
                   f"{len(empty)} for sources with content)", not empty))
    layout = "single-line predictions" if single_line else "matching line count and blank positions"
    checks.append((f"{layout} ({len(wrong_lines)} differ)", not wrong_lines))

    unformatted = [i for i, text in zip(out_ids, out_text) if text != to_arabic_digits(text)]
    checks.append((f"Arabic digits and punctuation ({len(unformatted)} rows differ)", not unformatted))

    has_arabic = any(re.search("[؀-ۿ]", text) for text in out_text)
    checks.append(("Arabic text is readable in the file", has_arabic))

    print("\nChecks before submitting:")
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    for name, rows_list in (("empty", empty), ("line-layout", wrong_lines), ("format", unformatted)):
        if rows_list:
            print(f"  first {name} IDs: {rows_list[:10]}")
    return all(ok for _, ok in checks)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checkpoint", type=Path, help="single model checkpoint")
    mode.add_argument("--ensemble", nargs="+", type=Path, metavar="FOLDER",
                      help="checkpoint folders in M1 M2 M3 M4 order (M1 M2 M4 with --legacy-m124)")
    mode.add_argument("--from-parquet", nargs="+", type=Path, metavar="FILE",
                      help="prediction files in M1 M2 M3 M4 order (M1 M2 M4 with --legacy-m124)")
    parser.add_argument("--legacy-m124", action="store_true",
                        help="run the old 9.8760%% M124 vote; required for three inputs")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "submissions" / "cache")
    parser.add_argument("--block-rows", type=int, default=128, help="ensemble recovery block size")
    parser.add_argument("--m2-decode", choices=("prefix_beam", "greedy"),
                        help="ensemble defaults to prefix beam 4 with top 16, single M2 defaults to greedy")
    parser.add_argument("--m2-char-lm", type=Path, help="Arabic character LM for M2 prefix-beam decoding")
    parser.add_argument("--m2-lm-weight", type=float, help="shallow-fusion weight selected on dev_small")
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "raw" / "test.csv")
    parser.add_argument("--output", type=Path, help="default: submissions/<checkpoint name>_test.csv")
    schema = parser.add_mutually_exclusive_group()
    schema.add_argument("--columns", default="ID,Egyptian", help="ID,Egyptian for competition output")
    schema.add_argument("--sample", type=Path, help="use the competition sample header and check its IDs")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--greedy", action="store_true", help="greedy instead of beam search (faster)")
    parser.add_argument("--device", help="cpu or cuda (default: cuda if available)")
    parser.add_argument("--word-selector", type=Path, metavar="FOLDER",
                        help="apply a trained word selector (scripts/train_word_selector.py) after the M1234 vote")
    parser.add_argument("--selector-m1", type=Path, metavar="FOLDER",
                        help="M1 checkpoint for the selector's features with --from-parquet "
                             "(default: checkpoints/<the selector's M1>); --ensemble always uses its own M1")
    parser.add_argument("--dev-multiline", action="store_true",
                        help="preserve lines for frozen dev comparisons only")
    args = parser.parse_args(argv)
    inputs = args.ensemble or args.from_parquet
    if args.legacy_m124 and not inputs:
        parser.error("--legacy-m124 needs --ensemble or --from-parquet")
    if inputs:
        # The count alone must never pick the ensemble: a missing M4 file would
        # otherwise run M124 silently with M3 in M4's place.
        if len(inputs) != (3 if args.legacy_m124 else 4):
            parser.error("Expected M1 M2 M3 M4, or M1 M2 M4 together with --legacy-m124")
        print("Weighted M1234 (5% guard)" if len(inputs) == 4 else "Legacy M124 (3% guard)")
    selector = None
    if args.word_selector or args.selector_m1:
        if not inputs or args.legacy_m124 or not args.word_selector:
            parser.error("--word-selector needs the four-model --ensemble or --from-parquet")
        if args.ensemble and args.selector_m1:
            parser.error("--selector-m1 is for --from-parquet; --ensemble uses its own M1 checkpoint")
        from src.inference.word_selector import INFO_FILE, WordSelector
        info = json.loads((args.word_selector / INFO_FILE).read_text(encoding="utf-8"))
        m1 = args.ensemble[0] if args.ensemble else args.selector_m1 or ROOT / "checkpoints" / info["m1_checkpoint"]
        try:            # content hash: the ensemble's M1 must be the exact M1 the selector learned from
            selector = WordSelector.load(args.word_selector, m1)
        except ValueError as error:
            parser.error(str(error))
        print(f"Word selector {info['name']}: margin {selector.margin}, M1 features from {m1}")
    columns = [c.strip() for c in args.columns.split(",")]
    if len(columns) != 2 or not all(columns) or len(set(columns)) != 2:
        parser.error("--columns requires two distinct nonempty names")
    if min(args.batch_size, args.block_rows) < 1:
        parser.error("Batch and block sizes must be positive")
    if args.from_parquet and (args.greedy or args.m2_decode):
        parser.error("Saved predictions are already decoded")
    if args.greedy and args.m2_decode:
        parser.error("Choose --greedy for all models or --m2-decode for M2 alone")
    if args.m2_char_lm is not None and (args.greedy or args.m2_decode != "prefix_beam"):
        parser.error("--m2-char-lm requires --m2-decode prefix_beam")
    if (args.m2_char_lm is None) != (args.m2_lm_weight is None):
        parser.error("--m2-char-lm and --m2-lm-weight must be provided together")
    if args.m2_lm_weight is not None and args.m2_lm_weight <= 0:
        parser.error("--m2-lm-weight must be positive")
    if args.m2_char_lm and args.from_parquet:
        parser.error("saved predictions already include decoding; cannot add an LM")
    if args.m2_char_lm and args.checkpoint and model_type(args.checkpoint) != "bilstm_ctc":
        parser.error("--m2-char-lm requires an M2 checkpoint")
    if args.checkpoint and args.m2_decode and model_type(args.checkpoint) != "bilstm_ctc":
        parser.error("--m2-decode requires an M2 checkpoint")
    # A dev replay must never land on the competition file by default.
    if args.dev_multiline:
        default = "dev_replay.csv"
    else:
        default = f"{args.checkpoint.name}_test.csv" if args.checkpoint else "solution.csv"
    output = args.output or ROOT / "submissions" / default
    protected = [args.input] + ([args.sample] if args.sample else []) + (args.from_parquet or [])
    if output.suffix.lower() != ".csv" or any(output.resolve() == p.resolve() for p in protected):
        parser.error("Output must be a separate CSV file")

    print(f"Reading {args.input} ...")
    ids, franco = read_test(args.input)
    if args.sample:
        columns = sample_header(args.sample, ids)
    if not args.dev_multiline and columns != ["ID", "Egyptian"]:
        parser.error("Competition output requires ID,Egyptian. Use --dev-multiline for legacy dev runs.")
    print(f"  {len(ids):,} rows")

    start = time.monotonic()
    if args.checkpoint:
        predictor = Predictor.load(args.checkpoint, device=args.device,
                                   decode="greedy" if args.greedy else args.m2_decode,
                                   char_lm_path=args.m2_char_lm, lm_weight=args.m2_lm_weight or 0.0)
        print(f"  model: {predictor.name}")
        predictions = predictor.predict(franco, batch_size=args.batch_size)
    elif args.ensemble:
        from src.inference.submission import from_checkpoints
        predictions = from_checkpoints(args.ensemble, ids, franco, cache=args.cache_dir,
                                       batch_size=args.batch_size, block_rows=args.block_rows,
                                       device=args.device, m2_decode=args.m2_decode or "prefix_beam",
                                       greedy=args.greedy, m2_char_lm=args.m2_char_lm,
                                       m2_lm_weight=args.m2_lm_weight or 0.0, selector=selector)
    else:
        from src.inference.submission import from_parquet
        predictions = from_parquet(args.from_parquet, ids, franco, selector=selector)
    minutes = (time.monotonic() - start) / 60
    print(f"Predicted {len(predictions):,} rows in {minutes:.1f} min")

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, prefix=output.name + ".", suffix=".tmp", delete=False) as f:
        pending = Path(f.name)
    if not args.dev_multiline:
        predictions = [flatten_prediction(text) for text in predictions]
    write_submission(pending, ids, predictions, columns)
    if not check_submission(pending, ids, franco, columns, single_line=not args.dev_multiline):
        print(f"FAILED validation. Inspect {pending}. Destination unchanged.")
        return 1
    pending.replace(output)
    print(f"Wrote {output}")
    print("DEV REPLAY ONLY" if args.dev_multiline else "READY TO SUBMIT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
