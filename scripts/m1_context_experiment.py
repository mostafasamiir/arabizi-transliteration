"""
Choose whether M1 uses context rules (dictionary.context) on held-out TRAINING rows.

Same protocol as scripts/m1_hyphen_experiment.py: 3,000 matched-structure
training rows (seed 42) are held out together with every training row with
the same Franco text. M1 is built once from the remaining chunks with the
context rules learned (a second pass over the chunks); the held-out rows are
then predicted with the rules off, and on at several reliability thresholds
(minimum share of the context's top spelling). Dev is only used afterwards,
once, to confirm the choice.

Usage (PowerShell, from the project root)
-----------------------------------------
    .venv\\Scripts\\python.exe scripts\\m1_context_experiment.py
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
from src.models.ngram_baseline import NgramBaseline  # noqa: E402
from src.preprocessing.cleaner import to_arabic_digits  # noqa: E402

THRESHOLDS = (0.6, 0.7, 0.8, 0.9)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Choose M1's context rules on held-out training rows")
    ap.add_argument("--config", default="configs/ngram_baseline.yaml")
    ap.add_argument("--base-config", default="configs/base.yaml")
    ap.add_argument("--rows", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="experiments/m1_context_holdout.json")
    args = ap.parse_args()

    base = yaml.safe_load(open(args.base_config, encoding="utf-8"))
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    cfg = {**cfg, "dictionary": {**cfg.get("dictionary", {}), "context": True, "context_min_share": min(THRESHOLDS),
                                                 "digit_words": False}}
    data = Path(base["data_dir"]) / "processed"
    held, excluded = pick_holdout(data / "rows_train.parquet", args.rows, args.seed)
    ids = sorted(held)
    src = [held[i][0] for i in ids]
    ref = [held[i][1] for i in ids]
    refs_clean = [clean_metric_text(to_arabic_digits(r)) for r in ref]
    print(f"Held out {len(ids):,} matched-structure train rows ({len(excluded):,} left out of the dictionary)")

    started = time.time()
    model = NgramBaseline(cfg)
    chunks = data / "chunks_train.parquet"
    stats = model.fit(chunks_without(chunks, excluded), context_chunks=chunks_without(chunks, excluded))
    print(f"Built in {(time.time() - started) / 60:.1f} min: {stats['context_rules']:,} context rules")
    all_rules = dict(model.context_rules)

    def run(name: str, use: bool, threshold: float = 0.0) -> dict:
        model.use_context = use
        model.context_rules = {k: v for k, v in all_rules.items() if v[1] >= threshold}
        hyp = model.predict(src)
        m = corpus_metrics(ref, hyp, reference_ids=ids, prediction_ids=ids)
        rows = [edit_distance(r, clean_metric_text(to_arabic_digits(h))) for r, h in zip(refs_clean, hyp)]
        return {"name": name, "rules": len(model.context_rules) if use else 0, "cer": round(m["cer"], 5),
                "wer": round(m["wer"], 5), "char_errors": m["char_errors"], "_rows": rows}

    results = [run("off", False)] + [run(f"on, share >= {t}", True, t) for t in THRESHOLDS]
    base_rows = results[0]["_rows"]
    print(f"\n{'setting':<18} {'rules':>8} {'CER':>8} {'WER':>8} {'edits':>9} {'better':>7} {'worse':>6}")
    for r in results:
        diff = [a - b for a, b in zip(r.pop("_rows"), base_rows)]
        r["rows_better"], r["rows_worse"] = sum(d < 0 for d in diff), sum(d > 0 for d in diff)
        print(f"{r['name']:<18} {r['rules']:>8,} {r['cer']:>8.4f} {r['wer']:>8.4f} {r['char_errors']:>9,} "
              f"{r['rows_better']:>7} {r['rows_worse']:>6}")
    best = min(results, key=lambda r: r["char_errors"])
    print(f"\nLowest edits: {best['name']}")
    Path(args.out).write_text(json.dumps({"held_out_rows": len(ids), "seed": args.seed, "results": results,
                                          "best": best["name"], "held_out_ids": ids}, indent=1), encoding="utf-8")
    print(f"Saved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
