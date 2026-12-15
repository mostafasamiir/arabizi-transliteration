"""Error analysis of the final ensembles, side by side (Member 4).

    python scripts/ensemble_error_analysis.py \
        experiments/results/m4_f3_2026-12-14_paired_predictions.parquet \
        experiments/results/ensemble_m124/beam_guarded_predictions.parquet \
        experiments/results/m2_m3bounded_m1_guarded_predictions.parquet

For each predictions file (same 2,901 paired dev rows, any order) it prints:
  * official CER / WER and the edits split into deletions, substitutions, insertions
  * how much of the error sits in rows whose reference has a different line
    structure than its Franco (a reference mismatch, see scripts/m4_short_rows.py),
    and the CER of all other rows ("genuine" transliteration errors)
  * CER on the TA's matched-structure rows
  * error rate per character category (hamza, ة/ه, ى/ي, Arabizi digits ...)
  * for the LAST file: the most common substitutions and wrong words in the
    matched-structure rows, i.e. the genuine errors left to fix

Diagnosis only: it reads the references, so nothing here may change predictions.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from m4_short_rows import classify
from src.evaluation.error_analysis import analyze, prepare
from src.evaluation.metrics import corpus_metrics


def summary(df, matched):
    """One table row of numbers for one predictions file."""
    scores = corpus_metrics(list(df["Egyptian"]), list(df["Predicted"]))
    deletions = substitutions = insertions = 0
    errors, lengths, mismatch, in_matched = [], [], [], []
    for _, row in df.iterrows():
        ref, pred = prepare(row["Egyptian"]), prepare(row["Predicted"])
        for op in Levenshtein.editops(ref, pred):
            if op.tag == "delete":
                deletions += 1
            elif op.tag == "replace":
                substitutions += 1
            else:
                insertions += 1
        errors.append(Levenshtein.distance(ref, pred))
        lengths.append(len(ref))
        group, _ = classify(row["Franco"], row["Egyptian"], row["Predicted"])
        mismatch.append(group in "AB")
        in_matched.append(int(row["ID"]) in matched)

    def cer_of(keep):
        return sum(e for e, k in zip(errors, keep) if k) / max(sum(n for n, k in zip(lengths, keep) if k), 1)

    total = sum(errors)
    return {
        "CER %": round(scores["cer"] * 100, 2),
        "WER %": round(scores["wer"] * 100, 2),
        "exact": scores["exact_matches"],
        "edits": total,
        "deletions": deletions,
        "substitutions": substitutions,
        "insertions": insertions,
        "mismatch rows": sum(mismatch),
        "errors in mismatch rows %": round(100 * sum(e for e, m in zip(errors, mismatch) if m) / total, 1),
        "CER other rows %": round(cer_of([not m for m in mismatch]) * 100, 2),
        "matched CER %": round(cer_of(in_matched) * 100, 2),
    }


def genuine_errors(df, matched, top=20):
    """Most common substitutions and wrong words in the matched-structure rows."""
    substitutions = Counter()
    words = Counter()
    for _, row in df.iterrows():
        if int(row["ID"]) not in matched:
            continue
        ref, pred = prepare(row["Egyptian"]), prepare(row["Predicted"])
        for op in Levenshtein.editops(ref, pred):
            if op.tag == "replace":
                substitutions[(ref[op.src_pos], pred[op.dest_pos])] += 1
        lines = zip(row["Franco"].split("\n"), row["Egyptian"].split("\n"), row["Predicted"].split("\n"))
        for f_line, r_line, p_line in lines:
            f_words, r_words, p_words = f_line.split(), r_line.split(), p_line.split()
            if len(f_words) == len(r_words) == len(p_words):          # only lines that line up word by word
                for f, r, p in zip(f_words, r_words, p_words):
                    if r != p:
                        words[(f, r, p)] += 1
    return substitutions.most_common(top), words.most_common(top)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions", nargs="+", help="*_predictions.parquet files (ID, Franco, Egyptian, Predicted)")
    parser.add_argument("--manifest", default=str(ROOT / "experiments" / "dev_views_manifest.json"))
    args = parser.parse_args()

    views = json.loads(Path(args.manifest).read_text(encoding="utf-8"))["views"]
    matched = set(int(i) for i in views["matched_structure"])

    rows, categories = [], {}
    frames = []
    for path in args.predictions:
        df = pd.read_parquet(path).sort_values("ID").reset_index(drop=True)
        if frames and list(df["ID"]) != list(frames[0]["ID"]):
            raise ValueError(f"{path}: different rows than {args.predictions[0]}")
        frames.append(df)
        name = Path(path).name.replace("_predictions.parquet", "")
        rows.append({"run": name, **summary(df, matched)})
        report = analyze(df["Egyptian"], df["Predicted"])
        categories[name] = {r["category"]: f"{r['error_rate']:.1%} ({r['errors']})" for r in report["categories"]}

    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nError rate per category (errors):")
    print(pd.DataFrame(categories).to_string())

    substitutions, words = genuine_errors(frames[-1], matched)
    print(f"\nGenuine errors of {rows[-1]['run']} (matched-structure rows)")
    print("most common substitutions (reference -> predicted):")
    print("  " + ", ".join(f"{r}->{p} {n}" for (r, p), n in substitutions))
    print("most common wrong words (Franco | reference | predicted):")
    for (f, r, p), n in words:
        print(f"  {n:4d}  {f} | {r} | {p}")


if __name__ == "__main__":
    main()
