"""
Choose M1's dictionary alignment ("equal" vs "prefix") on held-out TRAINING rows.

Same protocol as scripts/m1_hyphen_experiment.py: 3,000 matched-structure
training rows (seed 42) are held out together with every training row that
has the same Franco text; M1 is built from the remaining chunks once per
alignment and scored on the held-out rows with the official metrics. Dev is
only used afterwards, once, to confirm the choice.

Usage (PowerShell, from the project root)
-----------------------------------------
    .venv\\Scripts\\python.exe scripts\\m1_alignment_experiment.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from m1_hyphen_experiment import chunks_without, pick_holdout  # noqa: E402
from src.evaluation.metrics import clean_metric_text, corpus_metrics, edit_distance  # noqa: E402
from src.models.ngram_baseline import ALIGNMENTS, NgramBaseline  # noqa: E402
from src.preprocessing.cleaner import to_arabic_digits  # noqa: E402


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Choose M1's dictionary alignment on held-out training rows")
    ap.add_argument("--config", default="configs/ngram_baseline.yaml")
    ap.add_argument("--base-config", default="configs/base.yaml")
    ap.add_argument("--rows", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="experiments/m1_alignment_holdout.json")
    args = ap.parse_args()

    base = yaml.safe_load(open(args.base_config, encoding="utf-8"))
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    data = Path(base["data_dir"]) / "processed"
    held, excluded = pick_holdout(data / "rows_train.parquet", args.rows, args.seed)
    ids = sorted(held)
    src = [held[i][0] for i in ids]
    ref = [held[i][1] for i in ids]
    refs_clean = [clean_metric_text(to_arabic_digits(r)) for r in ref]
    print(f"Held out {len(ids):,} matched-structure train rows ({len(excluded):,} left out of the dictionary)")

    results, per_row = {}, {}
    for alignment in ALIGNMENTS:
        started = time.time()
        # Frozen to the setup this experiment was run with: no context rules
        # (docs/m1_context.md came later and is chosen separately).
        run_cfg = {**cfg, "dictionary": {**cfg.get("dictionary", {}), "alignment": alignment, "context": False,
                                                         "digit_words": False}}
        model = NgramBaseline(run_cfg)
        stats = model.fit(chunks_without(data / "chunks_train.parquet", excluded))
        hyp = model.predict(src)
        m = corpus_metrics(ref, hyp, reference_ids=ids, prediction_ids=ids)
        per_row[alignment] = [edit_distance(r, clean_metric_text(to_arabic_digits(h))) for r, h in zip(refs_clean, hyp)]
        results[alignment] = {"cer": round(m["cer"], 5), "wer": round(m["wer"], 5), "char_errors": m["char_errors"],
                              "word_pairs_counted": stats["word_pairs_counted"],
                              "dictionary_size": stats["dictionary_size"],
                              "build_min": round((time.time() - started) / 60, 1)}
        print(f"  {alignment}: built and scored in {results[alignment]['build_min']} min")
    for alignment in ALIGNMENTS:
        diff = [a - b for a, b in zip(per_row[alignment], per_row["equal"])]
        results[alignment]["rows_better_than_equal"] = sum(d < 0 for d in diff)
        results[alignment]["rows_worse_than_equal"] = sum(d > 0 for d in diff)

    print(f"\n{'alignment':<10} {'CER':>8} {'WER':>8} {'edits':>9} {'pairs':>12} {'dict':>9} {'better':>7} {'worse':>6}")
    for a, r in results.items():
        print(f"{a:<10} {r['cer']:>8.4f} {r['wer']:>8.4f} {r['char_errors']:>9,} {r['word_pairs_counted']:>12,} "
              f"{r['dictionary_size']:>9,} {r['rows_better_than_equal']:>7} {r['rows_worse_than_equal']:>6}")
    best = min(results, key=lambda k: results[k]["char_errors"])
    print(f"\nLowest edits: {best}")
    Path(args.out).write_text(json.dumps({"held_out_rows": len(ids), "seed": args.seed, "results": results,
                                          "best": best, "held_out_ids": ids}, indent=1), encoding="utf-8")
    print(f"Saved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
