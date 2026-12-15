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

Scoring: the official src/evaluation/metrics.py (corpus_metrics), the same
function scripts/evaluate.py uses for M2-M4. evaluate.py itself cannot load
M1 (it has no checkpoint loader for a non-neural model), so M1 is scored here.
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import corpus_metrics  # noqa: E402
from src.models.ngram_baseline import NgramBaseline  # noqa: E402


def read_chunks(path: Path, max_chunks: int, only_ids: "set | None" = None):
    """
    Yield (Franco_clean, Egyptian) pairs from chunks_train.parquet, in file
    order. With only_ids, only chunks whose chunk_id is in the set (the frozen
    tuning subset, data/splits/train_tune_chunk_ids.txt).
    """
    source = pq.ParquetFile(path)
    seen = 0
    for i in range(source.num_row_groups):
        group = source.read_row_group(i, columns=["chunk_id", "Franco_clean", "Egyptian"])
        for cid, fr, ar in zip(group["chunk_id"].to_pylist(), group["Franco_clean"].to_pylist(),
                               group["Egyptian"].to_pylist()):
            if only_ids is not None and cid not in only_ids:
                continue
            if seen >= max_chunks:
                return
            seen += 1
            yield fr, ar


def row_line_pairs(path: Path, only_ids: "set | None" = None):
    """Yield (Franco line, Arabic line) pairs from rows whose non-empty line counts match."""
    source = pq.ParquetFile(path)
    for i in range(source.num_row_groups):
        t = source.read_row_group(i, columns=["ID", "Franco_clean", "Egyptian"]).to_pydict()
        for rid, fr, eg in zip(t["ID"], t["Franco_clean"], t["Egyptian"]):
            if only_ids is not None and rid not in only_ids:
                continue
            fl = [l for l in fr.split("\n") if l.strip()]
            el = [l for l in eg.split("\n") if l.strip()]
            if len(fl) == len(el):
                yield from zip(fl, el)


def official_scores(ids, predictions, references) -> dict:
    """CER, WER and exact match from the official metrics (INTERFACES.md §8.1)."""
    m = corpus_metrics(references, predictions, reference_ids=ids, prediction_ids=ids)
    return {
        "dev_cer": round(m["cer"], 4),
        "dev_wer": round(m["wer"], 4),
        "dev_exact_match": round(m["exact_match"], 4),
        "exact_matches": m["exact_matches"],
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Build and evaluate M1")
    parser.add_argument("--config", default="configs/ngram_baseline.yaml")
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--tag", default="base")
    parser.add_argument("--dev", default=None, help="default: rows_dev.parquet from base.yaml")
    parser.add_argument("--tune", action="store_true",
                        help="build from the frozen 200,000-chunk tuning subset instead of the pool")
    args = parser.parse_args()

    base = yaml.safe_load(open(args.base_config, encoding="utf-8"))
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    data_dir = Path(base["data_dir"])
    run_name = f"m1_f1_{dt.date.today().isoformat()}_{args.tag}".lower()

    started = time.time()
    model = NgramBaseline(cfg)
    tune_ids = None
    if args.tune:
        ids_file = data_dir / base["paths"]["splits_dir"] / "train_tune_chunk_ids.txt"
        tune_ids = {line.strip() for line in ids_file.read_text(encoding="utf-8").splitlines() if line.strip()}
    used = 0

    def counted(chunks):
        nonlocal used
        for pair in chunks:
            used += 1
            yield pair

    chunks_path = data_dir / base["paths"]["chunks_train"]
    # dictionary.context needs a second pass over the same chunks.
    context_chunks = (read_chunks(chunks_path, cfg["data"]["max_chunks"], tune_ids)
                      if cfg.get("dictionary", {}).get("context") else None)
    fit_stats = model.fit(counted(read_chunks(chunks_path, cfg["data"]["max_chunks"], tune_ids)),
                          context_chunks=context_chunks)
    if cfg.get("dictionary", {}).get("digit_words"):
        # Digit words come from line-aligned training ROWS (the chunk stage
        # dropped most of their sentences); the tuning run uses only the rows
        # behind its tuning chunks.
        tune_rows = {int(c.rsplit("_", 1)[0]) for c in tune_ids} if tune_ids is not None else None
        fit_stats["digit_words"] = model.fit_digit_words(
            row_line_pairs(data_dir / base["paths"]["rows_train"], tune_rows))
    if model.uses_word_lm:
        # Sentence-level spelling choice (docs/m1_word_lm.md): fit() kept the
        # competing spellings; the bigram model learns from the training answers.
        # A --tune build learns only from the rows behind its tuning chunks.
        from scripts.add_word_lm import answer_lines
        tune_rows = {int(c.rsplit("_", 1)[0]) for c in tune_ids} if tune_ids is not None else None
        fit_stats["word_lm"] = model.fit_word_lm(
            answer_lines(data_dir / base["paths"]["rows_train"], tune_rows))
    build_min = (time.time() - started) / 60
    print(f"Built in {build_min:.1f} min: {fit_stats}")

    ckpt = Path("checkpoints") / run_name
    model.save(ckpt)

    dev_path = Path(args.dev) if args.dev else data_dir / base["paths"]["rows_dev"]
    # Input = Franco_clean, the side paired with the reference (INTERFACES §8.1,
    # same as scripts/evaluate.py); the predictions file stores that input.
    dev = pq.read_table(dev_path, columns=["ID", "Franco_clean", "Egyptian"]).to_pydict()
    t = time.time()
    predicted = model.predict(dev["Franco_clean"])
    predict_s = time.time() - t
    scores = official_scores(dev["ID"], predicted, dev["Egyptian"])

    results_dir = Path("experiments/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"ID": dev["ID"], "Franco": dev["Franco_clean"], "Egyptian": dev["Egyptian"], "Predicted": predicted}),
        results_dir / f"{run_name}_predictions.parquet",
    )
    result = {
        "run_name": run_name, "owner": "Member 1", "model": "M1", "features": "F1",
        "train_data": (f"train_tune subset ({used:,} chunks)" if tune_ids is not None
                       else f"{used:,} chunks of chunks_train (limit {cfg['data']['max_chunks']:,})"),
        "train_steps": 0,
        "dev_input": "Franco_clean",                 # INTERFACES §8.1 dev input protocol
        **{k: v for k, v in scores.items() if k.startswith("dev_")},
        "train_time_min": round(build_min, 1),
        "checkpoint_path": str(ckpt).replace("\\", "/"),
        "config_path": args.config.replace("\\", "/"),
        "notes": (f"Official metrics (src/evaluation/metrics.py). Split: {dev_path.name} "
                  f"({len(predicted)} rows, {scores['exact_matches']} exact). "
                  f"Predict time {predict_s:.1f} s. {fit_stats}"),
    }
    (results_dir / f"{run_name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{dev_path.name}: CER {scores['dev_cer']:.4f} · WER {scores['dev_wer']:.4f} · "
          f"exact {scores['exact_matches']}/{len(predicted)}  (predict {predict_s:.1f} s, official metrics)")
    print(f"Results: {results_dir / (run_name + '.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
