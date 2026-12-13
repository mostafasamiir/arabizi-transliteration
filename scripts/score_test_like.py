"""
Score dev predictions on full dev (official) and three diagnostic views:
the test-like subset (FAQ rules), the matched-structure subset (TA: content
corresponds line by line and blank lines match exactly), and the rows that
copy removal did not touch.

The Project FAQ says the hidden test set has no Latin words in the Arabic
(Q1), no Arabic words in the Franco (Q2), and every Franco number written with
digits in the Arabic (Q5). Dev still has rows that break these rules; the
test-like subset leaves them out (noise.faq_exclusion_reason). Full dev stays
the official score (INTERFACES.md §8.1).

Every file is checked first and rejected with a message when it is stale or
does not follow the dev protocol:
  * IDs must be unique and exactly the current dev IDs, in order;
  * references must equal the current rows_dev Egyptian column;
  * the input (Franco column) must be rows_dev Franco_clean, the side paired
    with the reference. Files predicted from the raw Franco column are
    rejected unless --allow-raw (then scored and marked "raw input").

Usage (PowerShell, from the project root)
-----------------------------------------
    .venv\\Scripts\\python.exe scripts\\score_test_like.py experiments\\results\\*_predictions.parquet
    .venv\\Scripts\\python.exe scripts\\score_test_like.py a_predictions.parquet --out experiments\\test_like_scores.json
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
from src.preprocessing.cleaner import clean_franco  # noqa: E402
from src.preprocessing.noise import faq_exclusion_reason, structure_matches  # noqa: E402


class StaleFile(ValueError):
    """A predictions file that does not match the current dev split."""


def load_dev(rows_dev: Path) -> dict:
    """The current dev split plus, per row, its exclusion reason and whether P7 changed it."""
    d = pq.read_table(rows_dev, columns=["ID", "Franco", "Franco_clean", "Egyptian"]).to_pydict()
    d["reason"] = [faq_exclusion_reason(f, e) for f, e in zip(d["Franco_clean"], d["Egyptian"])]
    d["untouched"] = [clean_franco(raw) == fc for raw, fc in zip(d["Franco"], d["Franco_clean"])]
    d["matched"] = [structure_matches(f, e) for f, e in zip(d["Franco_clean"], d["Egyptian"])]
    return d


DATA_VERSION = "Kaggle dataset version 2 (course-notes cleaning; 2,901 dev rows)"


def write_manifest(dev: dict, path: Path) -> None:
    """Save the row IDs of every view, so every model is compared on the same rows."""
    ids = dev["ID"]
    views = {
        "full_dev": ids,
        "test_like": [i for i, r in zip(ids, dev["reason"]) if not r],
        "matched_structure": [i for i, m in zip(ids, dev["matched"]) if m],
        "untouched_by_p7": [i for i, u in zip(ids, dev["untouched"]) if u],
    }
    path.write_text(json.dumps({"data_version": DATA_VERSION,
                                "counts": {k: len(v) for k, v in views.items()},
                                "views": views}, indent=1), encoding="utf-8")


def exclusions(rows_dev: Path) -> dict:
    """ID → reason for every dev row that could not occur in the test set."""
    d = load_dev(rows_dev)
    return {i: r for i, r in zip(d["ID"], d["reason"]) if r}


def check_file(t: dict, dev: dict, allow_raw: bool) -> str:
    """Raise StaleFile unless the file matches the current dev split; return the input kind."""
    ids = t["ID"]
    if len(set(ids)) != len(ids):
        raise StaleFile("duplicate IDs")
    if ids != dev["ID"]:
        raise StaleFile(f"{len(ids)} rows whose IDs/order differ from the current dev split "
                        f"({len(dev['ID'])} rows); it is probably from an older data version")
    if t["Egyptian"] != dev["Egyptian"]:
        bad = sum(a != b for a, b in zip(t["Egyptian"], dev["Egyptian"]))
        raise StaleFile(f"{bad} references differ from rows_dev; older data version")
    if t["Franco"] == dev["Franco_clean"]:
        return "paired (Franco_clean)"
    if t["Franco"] == dev["Franco"]:
        if allow_raw:
            return "raw input"
        raise StaleFile("predicted from the raw Franco column; re-run with Franco_clean as input "
                        "(INTERFACES §8.1), or pass --allow-raw to score it anyway")
    raise StaleFile("the Franco column matches neither Franco_clean nor the raw Franco")


def score(t: dict, keep: list) -> dict:
    ids = [t["ID"][k] for k in keep]
    m = corpus_metrics([t["Egyptian"][k] for k in keep], [t["Predicted"][k] for k in keep],
                       reference_ids=ids, prediction_ids=ids)
    return {"rows": m["rows"], "cer": round(m["cer"], 4), "wer": round(m["wer"], 4)}


def score_file(path: Path, dev: dict, allow_raw: bool = False) -> dict:
    t = pq.read_table(path, columns=["ID", "Franco", "Egyptian", "Predicted"]).to_pydict()
    kind = check_file(t, dev, allow_raw)
    n = len(t["ID"])
    return {
        "run_name": path.name.removesuffix("_predictions.parquet"),
        "input": kind,
        "full_dev": score(t, list(range(n))),
        "test_like": score(t, [k for k in range(n) if not dev["reason"][k]]),
        "untouched_by_p7": score(t, [k for k in range(n) if dev["untouched"][k]]),
        "matched_structure": score(t, [k for k in range(n) if dev["matched"][k]]),
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Full-dev, test-like and untouched-row dev scores")
    parser.add_argument("predictions", nargs="+", help="*_predictions.parquet files (globs allowed)")
    parser.add_argument("--dev", default="data/processed/rows_dev.parquet")
    parser.add_argument("--allow-raw", action="store_true", help="also score files predicted from raw Franco")
    parser.add_argument("--out", default=None, help="optional JSON output")
    parser.add_argument("--manifest", default=None, help="optional JSON with the row IDs of every view")
    args = parser.parse_args()

    paths = sorted({Path(p) for pattern in args.predictions for p in glob.glob(pattern)})
    if not paths:
        print("No predictions files matched.")
        return 1
    dev = load_dev(Path(args.dev))
    reasons = Counter(r for r in dev["reason"] if r)
    print(f"Test-like subset leaves out {sum(reasons.values()):,} of {len(dev['ID']):,} dev rows: "
          + ", ".join(f"{n} {r}" for r, n in reasons.most_common()))
    print(f"Rows untouched by copy removal (P7): {sum(dev['untouched']):,}; "
          f"rows with matched line structure (TA): {sum(dev['matched']):,}")
    if args.manifest:
        write_manifest(dev, Path(args.manifest))

    results = []
    for p in paths:
        try:
            results.append(score_file(p, dev, args.allow_raw))
        except StaleFile as err:
            print(f"REJECTED {p.name}: {err}")
    if results:
        print(f"\n{'run':<36} {'full dev':>9} {'test-like':>10} {'matched':>8} {'untouched':>10}   (CER)")
        for r in sorted(results, key=lambda r: r["matched_structure"]["cer"]):
            print(f"{r['run_name']:<36} {r['full_dev']['cer']:>9.4f} {r['test_like']['cer']:>10.4f} "
                  f"{r['matched_structure']['cer']:>8.4f} {r['untouched_by_p7']['cer']:>10.4f}")
    if args.out:
        Path(args.out).write_text(json.dumps({"excluded_rows": dict(reasons), "runs": results},
                                             ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved {args.out}")
    return 0 if results else 1


if __name__ == "__main__":
    sys.exit(main())
