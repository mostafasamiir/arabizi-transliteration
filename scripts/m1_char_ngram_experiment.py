"""
E7: tune M1's character n-gram fallback (F1) on held-out TRAINING rows.

Same protocol as the other M1 experiments: 3,000 matched-structure training
rows (seed 42) are held out together with every training row with the same
Franco text. M1 is built ONCE from the remaining chunks with the current
config (prefix alignment, context rules; digit words off, they don't touch
F1). Then only F1 is refit for each variant (refit_char_ngrams), changing one
setting at a time from the control, and the held-out rows are predicted.
Dev is only used afterwards, once, to confirm a winner.

Usage (PowerShell, from the project root)
-----------------------------------------
    .venv\\Scripts\\python.exe scripts\\m1_char_ngram_experiment.py                    (round 1)
    .venv\\Scripts\\python.exe scripts\\m1_char_ngram_experiment.py --round combined   (round 2)
    (add --data-dir D:\\SEM7\\NLP\\Project\\data when running from another folder)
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

CONTROL = {"max_n": 4, "train_pairs": 60000, "decoding": "viterbi"}
VARIANTS = [
    ("control", {}),
    ("max_n 3", {"max_n": 3}),
    ("max_n 5", {"max_n": 5}),
    ("train_pairs 30k", {"train_pairs": 30000}),
    ("train_pairs 120k", {"train_pairs": 120000}),
    ("train_pairs 240k", {"train_pairs": 240000}),
    ("greedy decoding", {"decoding": "greedy"}),
]
# Second round: the two settings that each beat the control, combined, and
# one step further on each.
COMBINATIONS = [
    ("control", {}),
    ("max_n 5 + 240k", {"max_n": 5, "train_pairs": 240000}),
    ("max_n 6", {"max_n": 6}),
    ("max_n 6 + 240k", {"max_n": 6, "train_pairs": 240000}),
    ("max_n 5 + 480k", {"max_n": 5, "train_pairs": 480000}),
]


def fallback_counts(model: NgramBaseline, rows) -> "tuple[int, int, int]":
    """(tokens, tokens needing F1, F1 parts), routed exactly like predict() (model.f1_line_counts)."""
    tokens = need = parts = 0
    for row in rows:
        for line in row.split("\n"):
            tokens += len(line.split())
            n, p = model.f1_line_counts(line)
            need += n
            parts += p
    return tokens, need, parts


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="E7: tune M1's F1 fallback on held-out training rows")
    ap.add_argument("--config", default="configs/ngram_baseline.yaml")
    ap.add_argument("--base-config", default="configs/base.yaml")
    ap.add_argument("--data-dir", default=None, help="default: data_dir from the base config")
    ap.add_argument("--rows", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None,
                    help="default: experiments/m1_char_ngram_holdout.json (single) or ..._round2.json (combined)")
    ap.add_argument("--round", choices=("single", "combined"), default="single",
                    help="single: one change at a time; combined: the second round")
    args = ap.parse_args()
    if args.out is None:          # each round keeps its own results file
        args.out = ("experiments/m1_char_ngram_holdout_round2.json" if args.round == "combined"
                    else "experiments/m1_char_ngram_holdout.json")

    base = yaml.safe_load(open(args.base_config, encoding="utf-8"))
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    cfg = {**cfg, "dictionary": {**cfg.get("dictionary", {}), "digit_words": False},
           "char_ngrams": {**cfg.get("char_ngrams", {}), **CONTROL}}
    data = Path(args.data_dir or base["data_dir"]) / "processed"
    held, excluded = pick_holdout(data / "rows_train.parquet", args.rows, args.seed)
    ids = sorted(held)
    src = [held[i][0] for i in ids]
    ref = [held[i][1] for i in ids]
    refs_clean = [clean_metric_text(to_arabic_digits(r)) for r in ref]
    print(f"Held out {len(ids):,} matched-structure train rows ({len(excluded):,} left out of training)")

    started = time.time()
    model = NgramBaseline(cfg)
    chunks = data / "chunks_train.parquet"
    model.fit(chunks_without(chunks, excluded),
              context_chunks=chunks_without(chunks, excluded) if model.use_context else None)
    n_tokens, n_need, n_parts = fallback_counts(model, src)
    print(f"Built in {(time.time() - started) / 60:.1f} min; F1 candidates: {len(model.f1_candidates):,}; "
          f"held-out tokens needing F1: {n_need:,} of {n_tokens:,} ({n_need / max(n_tokens, 1):.1%}); "
          f"F1 parts: {n_parts:,}")

    results, rows = [], {}
    for name, change in (VARIANTS if args.round == "single" else COMBINATIONS):
        t = time.time()
        size = model.refit_char_ngrams(**{**CONTROL, **change})
        fit_s = time.time() - t
        t = time.time()
        hyp = model.predict(src)
        pred_s = time.time() - t
        m = corpus_metrics(ref, hyp, reference_ids=ids, prediction_ids=ids)
        rows[name] = [edit_distance(r, clean_metric_text(to_arabic_digits(h))) for r, h in zip(refs_clean, hyp)]
        used = min({**CONTROL, **change}["train_pairs"], len(model.f1_candidates))
        results.append({"name": name, "settings": {**CONTROL, **change}, "pairs_used": used,
                        "table_size": size, "cer": round(m["cer"], 5), "wer": round(m["wer"], 5),
                        "char_errors": m["char_errors"], "f1_fit_s": round(fit_s, 1), "predict_s": round(pred_s, 1)})
    base_rows = rows["control"]
    print(f"\n{'variant':<18} {'pairs':>8} {'table':>7} {'CER':>8} {'WER':>8} {'edits':>9} {'better':>7} {'worse':>6} {'fit s':>6}")
    for r in results:
        diff = [a - b for a, b in zip(rows[r["name"]], base_rows)]
        r["rows_better"], r["rows_worse"] = sum(d < 0 for d in diff), sum(d > 0 for d in diff)
        print(f"{r['name']:<18} {r['pairs_used']:>8,} {r['table_size']:>7,} {r['cer']:>8.5f} {r['wer']:>8.5f} "
              f"{r['char_errors']:>9,} {r['rows_better']:>7} {r['rows_worse']:>6} {r['f1_fit_s']:>6}")
    best = min(results, key=lambda r: r["char_errors"])
    print(f"\nLowest edits: {best['name']}")
    Path(args.out).write_text(json.dumps({"held_out_rows": len(ids), "seed": args.seed, "control": CONTROL,
                                          "results": results, "best": best["name"], "held_out_ids": ids},
                                         ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Saved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
