"""M4.1: why are some predictions much shorter than their reference?

Owner: Member 4. Diagnosis only: it reads the reference, so nothing here may
be used to change predictions (Member 1's plan, INTERFACES.md §8.1).

    python scripts/m4_short_rows.py experiments/results/m4_f3_2026-12-14_paired_predictions.parquet

A row is "short" when the prediction is under 90% of the reference length.
Each short row is put into one group:

  A  the reference has a different number of lines than the Franco
     (its content does not follow the input line by line)
  B  the lines line up, but some reference line is much longer than its
     own Franco line (extra text inside the line, e.g. an English translation)
  C  the lines line up, and some OUTPUT line is much shorter than its own
     Franco line (the model stopped early or skipped text)
  E  none of these (ordinary errors)

It also counts, over ALL rows, output lines that look cut short or that hit
the length cap.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.error_analysis import prepare

TYPICAL = 0.81      # usual Arabic length / Franco length of one line
MIN_LINE = 30       # only judge lines with at least this many Franco characters


def classify(franco, reference, prediction):
    """Group (A/B/C/E) of one row, and the number of output lines that look cut short."""
    f_lines = franco.split("\n")
    r_lines = reference.split("\n")
    p_lines = prediction.split("\n")
    if len(f_lines) != len(r_lines):
        return "A", 0

    cut_short = 0
    longer_reference = 0
    for f, r, p in zip(f_lines, r_lines, p_lines):
        if len(f) < MIN_LINE:
            continue
        expected = TYPICAL * len(f)
        if len(prepare(p)) < 0.6 * expected:
            cut_short += 1
        elif len(prepare(r)) > 1.4 * expected:
            longer_reference += 1

    if cut_short > 0:
        return "C", cut_short
    if longer_reference > 0:
        return "B", 0
    return "E", 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions", help="a *_predictions.parquet from scripts/evaluate.py")
    parser.add_argument("--manifest", default=str(ROOT / "experiments" / "dev_views_manifest.json"))
    args = parser.parse_args()

    df = pd.read_parquet(args.predictions)
    matched = set()
    if Path(args.manifest).is_file():
        views = json.loads(Path(args.manifest).read_text(encoding="utf-8"))["views"]
        matched = set(int(i) for i in views["matched_structure"])

    errors, ratios = [], []
    for ref, pred in zip(df["Egyptian"], df["Predicted"]):
        ref, pred = prepare(ref), prepare(pred)
        errors.append(Levenshtein.distance(ref, pred))
        ratios.append(len(pred) / max(len(ref), 1))
    df["errors"] = errors
    df["ratio"] = ratios
    total = df["errors"].sum()

    groups = {}
    cut_short_lines = 0
    cap_lines = 0
    for _, row in df.iterrows():
        group, cut = classify(row["Franco"], row["Egyptian"], row["Predicted"])
        cut_short_lines += cut
        for f, p in zip(row["Franco"].split("\n"), row["Predicted"].split("\n")):
            if f and len(p) >= 1.3 * len(f) + 10:
                cap_lines += 1
        if row["ratio"] < 0.9:
            groups.setdefault(group, []).append(row)

    short = df[df["ratio"] < 0.9]
    print(f"short rows: {len(short)} of {len(df)}, holding {short['errors'].sum() / total:.1%} of all character errors")
    print(f"  of which in the matched-structure view: {sum(int(i) in matched for i in short['ID'])}")
    names = {"A": "reference has a different line structure",
             "B": "reference line longer than its own Franco line",
             "C": "output line cut short (early stop / skipped text)",
             "E": "none of these"}
    for group in "ABCE":
        rows = groups.get(group, [])
        edits = sum(r["errors"] for r in rows)
        print(f"  {group}  {names[group]:<50} {len(rows):>4} rows  {edits / total:6.1%} of all errors")
        for r in sorted(rows, key=lambda r: -r["errors"])[:5]:
            print(f"       e.g. ID {r['ID']} ({r['errors']} edits)")
    print(f"all rows: output lines cut short = {cut_short_lines}, output lines at the length cap = {cap_lines}")


if __name__ == "__main__":
    main()
