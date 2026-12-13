"""
Score dev predictions twice: on full dev (official) and on the test-like subset.

The Project FAQ says the hidden test set has no Latin words in the Arabic
(Q1), no Arabic words in the Franco (Q2), and every Franco number written with
digits in the Arabic (Q5). Dev still has rows that break these rules; the
test-like subset leaves them out (noise.faq_exclusion_reason), so models are
compared on rows like the ones they will meet in the test. Full dev stays the
official score (INTERFACES.md §8.1).

Usage (PowerShell, from the project root)
-----------------------------------------
    .venv\\Scripts\\python.exe scripts\\score_test_like.py experiments\\results\\*_predictions.parquet
    .venv\\Scripts\\python.exe scripts\\score_test_like.py a_predictions.parquet b_predictions.parquet --out experiments\\test_like_scores.json

Each predictions file has the §8.4 columns ID, Franco, Egyptian, Predicted
and covers the full dev split. Prints one row per file and, with --out, saves
the numbers as JSON.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import corpus_metrics  # noqa: E402
from src.preprocessing.noise import faq_exclusion_reason  # noqa: E402


def exclusions(rows_dev: Path) -> dict:
    """ID → reason for every dev row that could not occur in the test set."""
    d = pq.read_table(rows_dev, columns=["ID", "Franco_clean", "Egyptian"]).to_pydict()
    out = {}
    for i, fr, eg in zip(d["ID"], d["Franco_clean"], d["Egyptian"]):
        reason = faq_exclusion_reason(fr, eg)
        if reason:
            out[i] = reason
    return out


def score_file(path: Path, excluded: dict) -> dict:
    t = pq.read_table(path, columns=["ID", "Egyptian", "Predicted"]).to_pydict()
    ids, ref, hyp = t["ID"], t["Egyptian"], t["Predicted"]
    full = corpus_metrics(ref, hyp, reference_ids=ids, prediction_ids=ids)
    keep = [k for k, i in enumerate(ids) if i not in excluded]
    sub = corpus_metrics([ref[k] for k in keep], [hyp[k] for k in keep],
                         reference_ids=[ids[k] for k in keep], prediction_ids=[ids[k] for k in keep])
    name = path.name.removesuffix("_predictions.parquet")
    return {
        "run_name": name,
        "dev_rows": full["rows"], "dev_cer": round(full["cer"], 4), "dev_wer": round(full["wer"], 4),
        "test_like_rows": sub["rows"], "test_like_cer": round(sub["cer"], 4), "test_like_wer": round(sub["wer"], 4),
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Full-dev and test-like dev scores")
    parser.add_argument("predictions", nargs="+", help="*_predictions.parquet files (globs allowed)")
    parser.add_argument("--dev", default="data/processed/rows_dev.parquet")
    parser.add_argument("--out", default=None, help="optional JSON output")
    args = parser.parse_args()

    paths = sorted({Path(p) for pattern in args.predictions for p in glob.glob(pattern)})
    if not paths:
        print("No predictions files matched.")
        return 1
    excluded = exclusions(Path(args.dev))
    reasons = Counter(excluded.values())
    print(f"Test-like subset leaves out {len(excluded):,} dev rows: "
          + ", ".join(f"{n} {r}" for r, n in reasons.most_common()))

    results = []
    for p in paths:
        try:
            results.append(score_file(p, excluded))
        except ValueError as err:    # not a full-dev file (other split, other IDs)
            print(f"skipped {p.name}: {err}")
    print(f"\n{'run':<40} {'dev CER':>8} {'dev WER':>8}   {'test-like CER':>13} {'WER':>7}  rows")
    for r in sorted(results, key=lambda r: r["test_like_cer"]):
        print(f"{r['run_name']:<40} {r['dev_cer']:>8.4f} {r['dev_wer']:>8.4f}   "
              f"{r['test_like_cer']:>13.4f} {r['test_like_wer']:>7.4f}  {r['test_like_rows']}/{r['dev_rows']}")
    if args.out:
        Path(args.out).write_text(json.dumps({"excluded_rows": dict(reasons), "runs": results},
                                             ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
