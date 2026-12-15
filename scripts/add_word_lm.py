"""Add the sentence-level spelling choice (word_lm) to a trained M1 checkpoint.

    python scripts/add_word_lm.py --checkpoint checkpoints/m1_f1_2026-12-14_official

Everything M1 already learned is copied unchanged. From the training data only,
the script adds each dictionary word's competing spellings (the same word-pair
counts as fit()) and a word bigram model of the Arabic training answers
(src/models/word_lm.py). It then scores full dev from Franco_clean, like
scripts/baseline.py, and writes experiments/results/<run>.json and
<run>_predictions.parquet. Weight and smoothing were chosen on dev
(docs/m1_word_lm.md).
"""

import argparse
import datetime as dt
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.baseline import official_scores, read_chunks  # noqa: E402
from src.models.ngram_baseline import NgramBaseline, count_word_pairs  # noqa: E402

COPIED = ("dictionary", "attach_words", "context_rules", "digit_words", "number_followers", "mapper")


def answer_lines(path: Path, only_ids: "set | None" = None):
    """
    Every line of the Egyptian answers in rows_train, in file order. With
    only_ids, only the rows whose ID is in the set (the tuning rows, so a
    --tune build never sees the rest of the training data).
    """
    source = pq.ParquetFile(path)
    for i in range(source.num_row_groups):
        group = source.read_row_group(i, columns=["ID", "Egyptian"])
        for rid, text in zip(group["ID"].to_pylist(), group["Egyptian"].to_pylist()):
            if only_ids is None or rid in only_ids:
                yield from text.split("\n")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True, help="trained M1 checkpoint folder")
    p.add_argument("--base-config", default="configs/base.yaml")
    p.add_argument("--data-dir", type=Path, help="dataset root (overrides base.yaml data_dir)")
    p.add_argument("--tag", default="wordlm")
    p.add_argument("--weight", type=float, default=0.2)
    p.add_argument("--smoothing", type=float, default=100.0)
    p.add_argument("--min-share", type=float, default=0.05)
    p.add_argument("--max-alternatives", type=int, default=5)
    p.add_argument("--min-pair-count", type=int, default=2)
    args = p.parse_args(argv)

    base = yaml.safe_load(Path(args.base_config).read_text(encoding="utf-8"))
    data_dir = args.data_dir or Path(base["data_dir"])
    run_name = f"m1_f1_{dt.date.today().isoformat()}_{args.tag}".lower()

    old = NgramBaseline.load(args.checkpoint)
    config = dict(old.config)
    config["word_lm"] = {"weight": args.weight, "smoothing": args.smoothing, "min_share": args.min_share,
                         "max_alternatives": args.max_alternatives, "min_pair_count": args.min_pair_count}
    model = NgramBaseline(config)
    for name in COPIED:
        setattr(model, name, getattr(old, name))

    started = time.time()
    counts = count_word_pairs(read_chunks(data_dir / base["paths"]["chunks_train"], config["data"]["max_chunks"]),
                              lower=not model.case_sensitive, alignment=model.alignment)
    by_franco = defaultdict(Counter)
    for (f, a), n in counts.items():
        by_franco[f][a] += n
    del counts
    model.alternatives = model.alternatives_from(by_franco)
    del by_franco
    print(f"alternatives: {len(model.alternatives):,} dictionary words", flush=True)
    stats = model.fit_word_lm(answer_lines(data_dir / base["paths"]["rows_train"]))
    build_min = (time.time() - started) / 60
    print(f"Built in {build_min:.1f} min: {stats}", flush=True)

    ckpt = ROOT / "checkpoints" / run_name
    model.save(ckpt)

    dev_path = data_dir / base["paths"]["rows_dev"]
    dev = pq.read_table(dev_path, columns=["ID", "Franco_clean", "Egyptian"]).to_pydict()
    model = NgramBaseline.load(ckpt)          # score exactly what was saved
    t = time.time()
    predicted = model.predict(dev["Franco_clean"])
    predict_s = time.time() - t
    scores = official_scores(dev["ID"], predicted, dev["Egyptian"])

    results_dir = ROOT / "experiments" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"ID": dev["ID"], "Franco": dev["Franco_clean"], "Egyptian": dev["Egyptian"],
                             "Predicted": predicted}),
                   results_dir / f"{run_name}_predictions.parquet")
    result = {
        "run_name": run_name, "owner": "Member 1", "model": "M1", "features": "F1",
        "train_data": f"chunks_train word pairs + rows_train answers (word_lm), base {args.checkpoint.name}",
        "train_steps": 0, "dev_input": "Franco_clean",
        **{k: v for k, v in scores.items() if k.startswith("dev_")},
        "train_time_min": round(build_min, 1),
        "checkpoint_path": f"checkpoints/{run_name}",
        "config_path": f"checkpoints/{run_name}/config.yaml",
        "notes": (f"Official metrics. {dev_path.name} ({len(predicted)} rows, {scores['exact_matches']} exact). "
                  f"Predict time {predict_s:.1f} s. word_lm {config['word_lm']}. {stats}"),
    }
    (results_dir / f"{run_name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{dev_path.name}: CER {scores['dev_cer']:.4f} · WER {scores['dev_wer']:.4f}  (predict {predict_s:.1f} s)")
    print(f"Checkpoint: {ckpt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
