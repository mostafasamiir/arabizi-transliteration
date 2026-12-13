"""
Choose whether M1 reads digit-only Arabizi words (72 = haq) on held-out TRAINING rows.

Same protocol as the other M1 experiments: 3,000 matched-structure training
rows (seed 42) are held out together with every training row with the same
Franco text. M1 is built from the remaining chunks with the current config
(prefix alignment, context rules), digit words are learned from the
remaining training rows, and the held-out rows are predicted with digit
words off and on. Dev is only used afterwards, once, to confirm the choice.

Usage (PowerShell, from the project root)
-----------------------------------------
    .venv\\Scripts\\python.exe scripts\\m1_digit_word_experiment.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from m1_hyphen_experiment import chunks_without, pick_holdout  # noqa: E402
from src.evaluation.metrics import clean_metric_text, corpus_metrics, edit_distance  # noqa: E402
from src.models.ngram_baseline import NgramBaseline  # noqa: E402
from src.preprocessing.cleaner import to_arabic_digits  # noqa: E402


def row_lines_without(path: Path, excluded: set):
    source = pq.ParquetFile(path)
    for g in range(source.num_row_groups):
        t = source.read_row_group(g, columns=["ID", "Franco_clean", "Egyptian"]).to_pydict()
        for i, fr, eg in zip(t["ID"], t["Franco_clean"], t["Egyptian"]):
            if i in excluded:
                continue
            fl = [l for l in fr.split("\n") if l.strip()]
            el = [l for l in eg.split("\n") if l.strip()]
            if len(fl) == len(el):
                yield from zip(fl, el)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Choose M1's digit-word reading on held-out training rows")
    ap.add_argument("--config", default="configs/ngram_baseline.yaml")
    ap.add_argument("--base-config", default="configs/base.yaml")
    ap.add_argument("--rows", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="experiments/m1_digit_word_holdout.json")
    args = ap.parse_args()

    base = yaml.safe_load(open(args.base_config, encoding="utf-8"))
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    cfg = {**cfg, "dictionary": {**cfg.get("dictionary", {}), "digit_words": True}}
    data = Path(base["data_dir"]) / "processed"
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
    n_words = model.fit_digit_words(row_lines_without(data / "rows_train.parquet", excluded))
    print(f"Built in {(time.time() - started) / 60:.1f} min; digit words: "
          + ", ".join(f"{d} -> {e['word']} (default {e['default']}, {len(e['rules'])} rules)"
                      for d, e in model.digit_words.items()))

    results, rows = {}, {}
    for name, use in (("off", False), ("on", True)):
        model.use_digit_words = use
        hyp = model.predict(src)
        m = corpus_metrics(ref, hyp, reference_ids=ids, prediction_ids=ids)
        rows[name] = [edit_distance(r, clean_metric_text(to_arabic_digits(h))) for r, h in zip(refs_clean, hyp)]
        results[name] = {"cer": round(m["cer"], 5), "wer": round(m["wer"], 5), "char_errors": m["char_errors"]}
    diff = [a - b for a, b in zip(rows["on"], rows["off"])]
    results["on"]["rows_better"] = sum(d < 0 for d in diff)
    results["on"]["rows_worse"] = sum(d > 0 for d in diff)
    tokens = sum(1 for s in src for w in s.split() if w in model.digit_words)
    print(f"\n{'setting':<5} {'CER':>8} {'WER':>8} {'edits':>9}   (held-out tokens that are digit words: {tokens})")
    for name, r in results.items():
        print(f"{name:<5} {r['cer']:>8.5f} {r['wer']:>8.5f} {r['char_errors']:>9,}")
    print(f"on vs off: {results['on']['rows_better']} rows better, {results['on']['rows_worse']} worse")
    Path(args.out).write_text(json.dumps({"held_out_rows": len(ids), "seed": args.seed, "digit_words": model.digit_words,
                                          "held_out_digit_word_tokens": tokens, "results": results,
                                          "held_out_ids": ids}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Saved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
