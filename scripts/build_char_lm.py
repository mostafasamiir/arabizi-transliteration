"""Train an Arabic character n-gram LM from the official train chunks only."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features.char_ngram_lm import CharNgramLM
from src.features.vocab import CharVocab


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--vocab-dir", type=Path, help="folder containing vocab_arabic.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--order", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--min-count", type=int, default=1)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("building the character LM requires pyarrow") from exc
    data_dir = args.data_dir if args.data_dir.is_absolute() else ROOT / args.data_dir
    vocab_dir = args.vocab_dir or data_dir / "processed"
    if not vocab_dir.is_absolute():
        vocab_dir = ROOT / vocab_dir
    chunks_path = data_dir / "processed" / "chunks_train.parquet"
    if not chunks_path.is_file():
        raise FileNotFoundError(f"official training chunks not found: {chunks_path}")
    vocab_path = vocab_dir / "vocab_arabic.json"
    if not vocab_path.is_file():
        raise FileNotFoundError(f"target vocabulary not found: {vocab_path}")

    vocab = CharVocab.load(vocab_path)
    parquet = pq.ParquetFile(chunks_path)
    if "Egyptian" not in parquet.schema_arrow.names:
        raise ValueError(f"{chunks_path} has no Egyptian target column")

    def train_sequences():
        seen = 0
        for group_index in range(parquet.num_row_groups):
            texts = parquet.read_row_group(group_index, columns=["Egyptian"])["Egyptian"].to_pylist()
            for text in texts:
                if not isinstance(text, str):
                    raise TypeError(f"null/non-string Egyptian target in row group {group_index}")
                yield vocab.encode(text)
            seen += len(texts)
            print(f"[lm-data] row groups {group_index + 1}/{parquet.num_row_groups}; "
                  f"chunks read={seen:,}", flush=True)

    print(f"[lm] training order-{args.order} target-char LM from {chunks_path}", flush=True)
    lm = CharNgramLM.train(train_sequences(), vocab.tokens, order=args.order,
                           alpha=args.alpha, min_count=args.min_count)
    output = args.output if args.output.is_absolute() else ROOT / args.output
    lm.save(output)
    print(f"[lm] saved {output}; sequences={lm.sequences_seen:,}; "
          f"target IDs={lm.tokens_seen:,}; contexts={len(lm.contexts):,}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
