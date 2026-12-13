"""Build train-only character vocabularies from Member 1's Parquet artifacts.

Production mode reads only the official train chunks. ``--fixture`` is an
explicit isolated smoke path and cannot write under production artifact
folders; its tiny embedded pairs are never suitable for training/results.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.vocab import CharVocab
from src.preprocessing.normalizer import lowercase


FIXTURE_PAIRS = (
    ("n2l w t7weel el ta2a", "نقل وتحويل الطاقة"),
    ("3ayz ta3mel eh?", "عايز تعمل إيه؟"),
    ("meshal: 50 ba2ara x 30 ratl", "مثال: 50 بقرة × 30 رطل"),
)
CHUNK_COLUMNS = ["chunk_id", "ID", "k", "Franco_clean", "Egyptian"]
DEV_COLUMNS = ["ID", "Franco", "Franco_clean", "Egyptian"]


def load_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(config, dict):
        raise ValueError(f"config must be a YAML mapping: {path}")
    return config


def _parquet():
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("production vocabulary building requires pyarrow") from exc
    return pq


def _load_train_ids(path: Path) -> set[int]:
    if not path.is_file():
        raise FileNotFoundError(f"frozen train ID file not found: {path}")
    ids = {int(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}
    if not ids:
        raise ValueError(f"frozen train ID file is empty: {path}")
    return ids


def _oov_summary(path: Path, vocab: CharVocab, column: str, *, lowercase_text: bool = False) -> dict:
    pq = _parquet()
    if not path.is_file():
        raise FileNotFoundError(f"dev Parquet not found: {path}")
    source = pq.ParquetFile(path)
    if source.schema_arrow.names != DEV_COLUMNS:
        raise ValueError(f"{path} columns must be {DEV_COLUMNS}, got {source.schema_arrow.names}")
    if column not in {"Franco_clean", "Egyptian"}:
        raise ValueError(f"unsupported dev vocabulary column: {column}")
    total = oov = 0
    for i in range(source.num_row_groups):
        texts = source.read_row_group(i, columns=[column])[column].to_pylist()
        for text in texts:
            if not isinstance(text, str):
                raise ValueError(f"non-text value in {path}, column {column}")
            if lowercase_text:
                text = lowercase(text)
            total += len(text)
            oov += sum(char not in vocab.token_to_id for char in text)
    return {"characters": total, "oov_characters": oov,
            "oov_rate": oov / total if total else 0.0}


def _fixture_output_is_safe(output_dir: Path) -> None:
    root = PROJECT_ROOT.resolve()
    protected = [root / "data" / "processed", root / "checkpoints", root / "experiments" / "results"]
    resolved = output_dir.resolve()
    for target in protected:
        if resolved == target or target in resolved.parents:
            raise ValueError(f"fixture output may not overwrite production artifacts: {resolved}")


def build_fixture(output_dir: Path) -> dict:
    """Build isolated test vocabularies from only the tiny embedded fixtures."""
    _fixture_output_is_safe(output_dir)
    src = CharVocab.from_texts((a for a, _ in FIXTURE_PAIRS), min_freq=1,
                               side="franco", training_provenance="isolated test fixture; not training data")
    tgt = CharVocab.from_texts((b for _, b in FIXTURE_PAIRS), min_freq=1,
                               side="arabic", training_provenance="isolated test fixture; not training data")
    src.save(output_dir / "vocab_franco.json")
    tgt.save(output_dir / "vocab_arabic.json")
    report = {"mode": "fixture_only", "training_allowed": False,
              "rows": len(FIXTURE_PAIRS), "min_freq": 1,
              "source_vocab_size": len(src), "target_vocab_size": len(tgt),
              "note": "Not an official split or model-quality result."}
    (output_dir / "vocab_build_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def build_production(data_dir: Path, output_dir: Path, min_freq: int = 50,
                     *, lowercase_franco: bool = False) -> dict:
    """Stream the official train chunks and save independent source/target vocabs."""
    if min_freq != 50:
        raise ValueError("production min_freq is fixed at 50 by INTERFACES.md §5")
    pq = _parquet()
    chunks_path = data_dir / "processed" / "chunks_train.parquet"
    train_ids = _load_train_ids(data_dir / "splits" / "train_ids.txt")
    if not chunks_path.is_file():
        raise FileNotFoundError(f"official training chunks not found: {chunks_path}")
    source = pq.ParquetFile(chunks_path)
    if source.schema_arrow.names != CHUNK_COLUMNS:
        raise ValueError(f"{chunks_path} columns must be {CHUNK_COLUMNS}, got {source.schema_arrow.names}")
    source_counts: Counter[str] = Counter()
    target_counts: Counter[str] = Counter()
    rows = 0
    for group_i in range(source.num_row_groups):
        group = source.read_row_group(group_i, columns=["ID", "Franco_clean", "Egyptian"])
        ids = group["ID"].to_pylist()
        src_texts = group["Franco_clean"].to_pylist()
        tgt_texts = group["Egyptian"].to_pylist()
        for row_id, src, tgt in zip(ids, src_texts, tgt_texts):
            if row_id not in train_ids:
                raise ValueError(f"chunk row ID {row_id} is outside frozen train IDs")
            if not isinstance(src, str) or not src or not isinstance(tgt, str) or not tgt:
                raise ValueError(f"empty or non-text training chunk at row group {group_i}, item {rows}")
            source_counts.update(lowercase(src) if lowercase_franco else src)
            target_counts.update(tgt)
            rows += 1
    if rows == 0:
        raise ValueError(f"no training chunks found in {chunks_path}")
    source_vocab = CharVocab(source_counts, min_freq=min_freq, side="franco",
                             training_provenance="official train chunks only",
                             metadata={"training_chunks": rows,
                                       "lowercase_franco": bool(lowercase_franco)})
    target_vocab = CharVocab(target_counts, min_freq=min_freq, side="arabic",
                             training_provenance="official train chunks only",
                             metadata={"training_chunks": rows})
    dev_path = data_dir / "processed" / "rows_dev.parquet"
    dev_summary = {
        "franco": _oov_summary(dev_path, source_vocab, "Franco_clean",
                                lowercase_text=lowercase_franco),
        "arabic": _oov_summary(dev_path, target_vocab, "Egyptian"),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    source_vocab.save(output_dir / "vocab_franco.json")
    target_vocab.save(output_dir / "vocab_arabic.json")
    report = {
        "mode": "production", "training_split": "train", "rows": rows,
        "min_freq": min_freq, "source_vocab_size": len(source_vocab),
        "lowercase_franco": bool(lowercase_franco),
        "target_vocab_size": len(target_vocab),
        "source_characters_counted": sum(source_counts.values()),
        "target_characters_counted": sum(target_counts.values()),
        "source_rare_types": sum(count < min_freq for count in source_counts.values()),
        "target_rare_types": sum(count < min_freq for count in target_counts.values()),
        "dev_oov": dev_summary,
        "oov_policy": "characters with train frequency below 50 or unseen map to <unk>",
    }
    (output_dir / "vocab_build_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "base.yaml")
    parser.add_argument("--data-dir", type=Path, help="root containing processed/ and splits/ (overrides config)")
    parser.add_argument("--output-dir", type=Path, help="writable vocabulary/report folder")
    parser.add_argument("--min-freq", type=int, default=50)
    parser.add_argument("--lowercase-franco", action="store_true",
                        help="lowercase Franco before counting source vocabulary characters")
    parser.add_argument("--fixture", action="store_true", help="isolated tiny fixture mode; not training data")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.fixture:
        if args.output_dir is None:
            raise SystemExit("--fixture requires --output-dir outside production artifact folders")
        report = build_fixture(args.output_dir)
    else:
        config = load_config(args.config)
        data_dir = args.data_dir or Path(config.get("data_dir", "data"))
        if not data_dir.is_absolute():
            data_dir = PROJECT_ROOT / data_dir
        # Keep outputs in the writable project working directory by default;
        # the mounted Kaggle input root may be read-only.
        output_dir = args.output_dir or (PROJECT_ROOT / "data" / "processed")
        report = build_production(data_dir, output_dir, min_freq=args.min_freq,
                                  lowercase_franco=args.lowercase_franco)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"build_features: error: {exc}") from exc
