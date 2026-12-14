"""Test day: test.csv -> submission CSV (INTERFACES.md §10).

Owner: Member 4.

    python scripts/predict.py --checkpoint checkpoints/<run_name>
    python scripts/predict.py --checkpoint checkpoints/<run_name> --input data/raw/test.csv --greedy

Steps:
  1. read test.csv with Member 1's reader (BOM, line breaks inside quotes, long fields)
  2. predict every row with the shared Predictor (clean -> chunk -> decode -> join)
  3. write submissions/<run_name>_test.csv with the columns ID, Egyptian
  4. run the checks from INTERFACES §10 and print PASS / FAIL for each
"""

import argparse
import csv
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference.predictor import Predictor
from src.preprocessing.reader import read_batches


def read_test(path):
    """All (IDs, Franco texts) of a test.csv, in file order."""
    ids, franco, bad_rows = [], [], []
    for batch in read_batches(path, bad_rows=bad_rows):
        ids.extend(batch.ids)
        franco.extend(batch.franco)
    for bad in bad_rows:
        print(f"  warning: could not read a row: {bad}")
    return ids, franco


def write_submission(path, ids, predictions, columns=("ID", "Egyptian")):
    """UTF-8 CSV, one record per row; fields with line breaks are quoted automatically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(list(columns))
        for row_id, text in zip(ids, predictions):
            writer.writerow([row_id, text])


def check_submission(path, ids, franco, columns=("ID", "Egyptian")):
    """The automatic checks of INTERFACES §10. Returns True when all pass."""
    # Re-open the file we just wrote, exactly like a grader would.
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    out_ids = [row[0] for row in body]
    out_text = [row[1] if len(row) > 1 else "" for row in body]

    checks = []
    checks.append((f"columns are {', '.join(columns)}", header == list(columns)))
    checks.append(("same number of rows as test.csv", len(body) == len(ids)))
    checks.append(("same IDs in the same order", out_ids == [str(i) for i in ids]))

    empty = [i for i, text in zip(out_ids, out_text) if not text.strip()]
    checks.append((f"no empty predictions ({len(empty)} empty)", not empty))

    # Line counts: compared with the raw test row, as the competition asks
    # (cleaning never adds or drops a line, so this is also what the model saw).
    wrong_lines = [i for i, f_text, a_text in zip(out_ids, franco, out_text)
                   if f_text.count("\n") != a_text.count("\n")]
    checks.append((f"same number of lines per row as the test file ({len(wrong_lines)} differ)", not wrong_lines))

    latin_digits = [i for i, text in zip(out_ids, out_text) if re.search("[0-9]", text)]
    checks.append((f"no 0-9 digits, only ٠-٩ ({len(latin_digits)} rows have them)", not latin_digits))

    has_arabic = any(re.search("[؀-ۿ]", text) for text in out_text)
    checks.append(("Arabic text is readable in the file", has_arabic))

    print("\nChecks before submitting:")
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    for name, rows_list in (("empty", empty), ("line-count", wrong_lines)):
        if rows_list:
            print(f"  first {name} IDs: {rows_list[:10]}")
    return all(ok for _, ok in checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="checkpoint folder of the chosen model")
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "raw" / "test.csv")
    parser.add_argument("--output", type=Path, help="default: submissions/<checkpoint name>_test.csv")
    parser.add_argument("--columns", default="ID,Egyptian",
                        help="output header, comma-separated; copy it from Kaggle's sample submission (e.g. id,arabic)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--greedy", action="store_true", help="greedy instead of beam search (faster)")
    parser.add_argument("--device", help="cpu or cuda (default: cuda if available)")
    args = parser.parse_args()

    output = args.output or ROOT / "submissions" / f"{args.checkpoint.name}_test.csv"

    print(f"Reading {args.input} ...")
    ids, franco = read_test(args.input)
    print(f"  {len(ids):,} rows")

    print(f"Loading {args.checkpoint} ...")
    predictor = Predictor.load(args.checkpoint, device=args.device,
                               decode="greedy" if args.greedy else None)
    print(f"  model: {predictor.name}")

    start = time.time()
    predictions = predictor.predict(franco, batch_size=args.batch_size)
    minutes = (time.time() - start) / 60
    print(f"Predicted {len(predictions):,} rows in {minutes:.1f} min")

    columns = [c.strip() for c in args.columns.split(",")]
    write_submission(output, ids, predictions, columns)
    print(f"Wrote {output}")

    all_ok = check_submission(output, ids, franco, columns)
    print("\nREADY TO SUBMIT" if all_ok else "\nSOME CHECKS FAILED - look at them before submitting")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
