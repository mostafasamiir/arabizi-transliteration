"""
Choose M1's hyphen mode (keep / split / auto) on held-out TRAINING rows.

Dev is used only for the final confirmation, so the choice is not tuned on
it. Steps:
1. Pick N training rows with matched line structure (TA: the test's
   content corresponds line by line), seed 42. Every training row with the
   same cleaned Franco text is held out too, so no copy leaks into the
   dictionary.
2. Build M1 from the chunks of all other training rows (once: the hyphen
   mode only changes prediction).
3. Predict the held-out rows from Franco_clean with each mode; score with
   the official metrics; count rows that each mode improves or worsens
   compared with "keep".

Usage (PowerShell, from the project root)
-----------------------------------------
    .venv\\Scripts\\python.exe scripts\\m1_hyphen_experiment.py
    .venv\\Scripts\\python.exe scripts\\m1_hyphen_experiment.py --rows 3000 --out experiments\\m1_hyphen_holdout.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import corpus_metrics, clean_metric_text, edit_distance  # noqa: E402
from src.models.ngram_baseline import HYPHEN_MODES, NgramBaseline  # noqa: E402
from src.preprocessing import splitter  # noqa: E402
from src.preprocessing.cleaner import to_arabic_digits  # noqa: E402
from src.preprocessing.noise import structure_matches  # noqa: E402


def pick_holdout(rows_train: Path, n: int, seed: int) -> "tuple[dict, set]":
    """(held-out rows {ID: (Franco_clean, Egyptian)}, every train ID to leave out of the dictionary)."""
    source = pq.ParquetFile(rows_train)
    candidates, keys = [], {}
    for g in range(source.num_row_groups):
        t = source.read_row_group(g, columns=["ID", "Franco_clean", "Egyptian"]).to_pydict()
        for i, f, e in zip(t["ID"], t["Franco_clean"], t["Egyptian"]):
            keys[i] = splitter.group_key(f)
            if structure_matches(f, e):
                candidates.append(i)
    held = set(random.Random(seed).sample(candidates, n))
    held_keys = {keys[i] for i in held}
    excluded = {i for i, k in keys.items() if k in held_keys}
    texts = {}
    for g in range(source.num_row_groups):
        t = source.read_row_group(g, columns=["ID", "Franco_clean", "Egyptian"]).to_pydict()
        for i, f, e in zip(t["ID"], t["Franco_clean"], t["Egyptian"]):
            if i in held:
                texts[i] = (f, e)
    return texts, excluded


def chunks_without(path: Path, excluded: set):
    source = pq.ParquetFile(path)
    for g in range(source.num_row_groups):
        t = source.read_row_group(g, columns=["ID", "Franco_clean", "Egyptian"]).to_pydict()
        for i, f, e in zip(t["ID"], t["Franco_clean"], t["Egyptian"]):
            if i not in excluded:
                yield f, e


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Choose M1's hyphen mode on held-out training rows")
    ap.add_argument("--config", default="configs/ngram_baseline.yaml")
    ap.add_argument("--base-config", default="configs/base.yaml")
    ap.add_argument("--rows", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="experiments/m1_hyphen_holdout.json")
    args = ap.parse_args()

    base = yaml.safe_load(open(args.base_config, encoding="utf-8"))
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    # Frozen to the setup this experiment was run with (docs/m1_hyphens.md):
    # the dictionary alignment that was the default then. The prefix
    # alignment (docs/m1_alignment.md) came later and is chosen separately.
    cfg = {**cfg, "dictionary": {**cfg.get("dictionary", {}), "alignment": "equal", "context": False,
                                                     "digit_words": False}}
    data = Path(base["data_dir"]) / "processed"
    started = time.time()
    held, excluded = pick_holdout(data / "rows_train.parquet", args.rows, args.seed)
    print(f"Held out {len(held):,} matched-structure train rows; {len(excluded):,} train rows left out of the dictionary")

    model = NgramBaseline(cfg)
    stats = model.fit(chunks_without(data / "chunks_train.parquet", excluded))
    print(f"Built in {(time.time() - started) / 60:.1f} min: dictionary {stats['dictionary_size']:,} words")

    ids = sorted(held)
    src = [held[i][0] for i in ids]
    ref = [held[i][1] for i in ids]
    refs_clean = [clean_metric_text(to_arabic_digits(r)) for r in ref]
    per_row, results = {}, {}
    for mode in HYPHEN_MODES:
        model.hyphens = mode
        hyp = model.predict(src)
        m = corpus_metrics(ref, hyp, reference_ids=ids, prediction_ids=ids)
        per_row[mode] = [edit_distance(r, clean_metric_text(to_arabic_digits(h))) for r, h in zip(refs_clean, hyp)]
        results[mode] = {"cer": round(m["cer"], 5), "wer": round(m["wer"], 5), "char_errors": m["char_errors"]}
    for mode in HYPHEN_MODES:
        diff = [a - b for a, b in zip(per_row[mode], per_row["keep"])]
        results[mode]["rows_better_than_keep"] = sum(d < 0 for d in diff)
        results[mode]["rows_worse_than_keep"] = sum(d > 0 for d in diff)

    print(f"\n{'mode':<6} {'CER':>8} {'WER':>8} {'edits':>9} {'better':>7} {'worse':>6}   ({len(ids):,} held-out rows)")
    for mode, r in results.items():
        print(f"{mode:<6} {r['cer']:>8.4f} {r['wer']:>8.4f} {r['char_errors']:>9,} "
              f"{r['rows_better_than_keep']:>7} {r['rows_worse_than_keep']:>6}")
    best = min(results, key=lambda k: results[k]["char_errors"])
    print(f"\nLowest edits: {best}")
    Path(args.out).write_text(json.dumps({"held_out_rows": len(ids), "seed": args.seed,
                                          "train_rows_left_out": len(excluded), "results": results,
                                          "best": best, "held_out_ids": ids}, indent=1), encoding="utf-8")
    print(f"Saved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
