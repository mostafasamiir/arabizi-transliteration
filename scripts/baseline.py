"""
Build, save and evaluate M1 (word dictionary + F1 char n-gram fallback).

Usage (PowerShell, from the project root)
-----------------------------------------
    .venv\\Scripts\\python.exe scripts\\baseline.py
    .venv\\Scripts\\python.exe scripts\\baseline.py --config configs\\ngram_baseline.yaml --tag base

Writes (INTERFACES.md §7.2, §8.3, §8.4):
    checkpoints/<run_name>/weights.json, config.yaml
    experiments/results/<run_name>.json
    experiments/results/<run_name>_predictions.parquet

Scoring: until Member 2's src/evaluation/metrics.py exists, CER / WER / exact
match are computed here with the §8.1 definitions (rapidfuzz edit distance,
totals over the whole set) and the results file is marked "provisional".
Re-score with scripts/evaluate.py once metrics.py is merged.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from rapidfuzz.distance import Levenshtein

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.ngram_baseline import NgramBaseline  # noqa: E402


def read_chunks(path: Path, max_chunks: int):
    """Yield (Franco_clean, Egyptian) pairs from chunks_train.parquet, in file order."""
    source = pq.ParquetFile(path)
    seen = 0
    for i in range(source.num_row_groups):
        group = source.read_row_group(i, columns=["Franco_clean", "Egyptian"])
        for fr, ar in zip(group["Franco_clean"].to_pylist(), group["Egyptian"].to_pylist()):
            if seen >= max_chunks:
                return
            seen += 1
            yield fr, ar


def provisional_scores(predictions, references) -> dict:
    """CER, WER and exact match exactly as defined in INTERFACES.md §8.1."""
    char_edits = sum(Levenshtein.distance(p, r) for p, r in zip(predictions, references))
    char_total = sum(len(r) for r in references)
    word_edits = sum(Levenshtein.distance(p.split(), r.split()) for p, r in zip(predictions, references))
    word_total = sum(len(r.split()) for r in references)
    exact = sum(p == r for p, r in zip(predictions, references)) / len(references)
    return {
        "dev_cer": round(char_edits / char_total, 4),
        "dev_wer": round(word_edits / word_total, 4),
        "dev_exact_match": round(exact, 4),
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Build and evaluate M1")
    parser.add_argument("--config", default="configs/ngram_baseline.yaml")
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--tag", default="base")
    parser.add_argument("--dev", default=None, help="default: rows_dev.parquet from base.yaml")
    args = parser.parse_args()

    base = yaml.safe_load(open(args.base_config, encoding="utf-8"))
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    data_dir = Path(base["data_dir"])
    run_name = f"m1_f1_{dt.date.today().isoformat()}_{args.tag}".lower()

    started = time.time()
    model = NgramBaseline(cfg)
    fit_stats = model.fit(read_chunks(data_dir / base["paths"]["chunks_train"], cfg["data"]["max_chunks"]))
    build_min = (time.time() - started) / 60
    print(f"Built in {build_min:.1f} min: {fit_stats}")

    ckpt = Path("checkpoints") / run_name
    model.save(ckpt)

    dev_path = Path(args.dev) if args.dev else data_dir / base["paths"]["rows_dev"]
    dev = pq.read_table(dev_path, columns=["ID", "Franco", "Egyptian"]).to_pydict()
    t = time.time()
    predicted = model.predict(dev["Franco"])
    predict_s = time.time() - t
    scores = provisional_scores(predicted, dev["Egyptian"])

    results_dir = Path("experiments/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"ID": dev["ID"], "Franco": dev["Franco"], "Egyptian": dev["Egyptian"], "Predicted": predicted}),
        results_dir / f"{run_name}_predictions.parquet",
    )
    result = {
        "run_name": run_name, "owner": "Member 1", "model": "M1", "features": "F1",
        "train_data": f"first {cfg['data']['max_chunks']:,} chunks of chunks_train",
        "train_steps": 0, **scores,
        "train_time_min": round(build_min, 1),
        "checkpoint_path": str(ckpt).replace("\\", "/"),
        "config_path": args.config.replace("\\", "/"),
        "notes": (f"PROVISIONAL scores (computed in scripts/baseline.py with the §8.1 definitions; "
                  f"re-score with metrics.py). Split: {dev_path.name} ({len(predicted)} rows). "
                  f"Predict time {predict_s:.1f} s. {fit_stats}"),
    }
    (results_dir / f"{run_name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{dev_path.name}: CER {scores['dev_cer']:.4f} · WER {scores['dev_wer']:.4f} · "
          f"exact {scores['dev_exact_match']:.4f}  (predict {predict_s:.1f} s, provisional metrics)")
    print(f"Results: {results_dir / (run_name + '.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
