"""Shared pytest fixtures.

``data_dir``: a tiny fake dataset (48 train chunks in 3 row groups, a 24-chunk
train_tune list, 3 dev_small rows, char vocabularies) written to ``tmp_path``,
used by the trainer and M3 tests. It lives here, not in a test module, because
pytest loads conftest.py automatically: ``from tests.x import ...`` breaks on
machines (e.g. Kaggle) where another package named ``tests`` is installed.
"""

from __future__ import annotations

from pathlib import Path

import pytest


WORDS = [("ana", "انا"), ("enta", "انت"), ("bet", "بيت"), ("kbir", "كبير"), ("w", "و"), ("da", "دا")]


def _pairs(n_rows: int = 12, chunks_per_row: int = 4) -> list[tuple]:
    rows = []
    for row_id in range(1, n_rows + 1):
        for k in range(chunks_per_row):
            a = WORDS[(row_id + k) % len(WORDS)]
            b = WORDS[(row_id * 3 + k) % len(WORDS)]
            rows.append((f"{row_id}_{k}", row_id, k, f"{a[0]} {b[0]}", f"{a[1]} {b[1]}"))
    return rows


def make_dataset(root: Path) -> Path:
    """48 train chunks in 3 row groups, a 24-chunk train_tune list, 3 dev_small rows, vocabs."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from src.features.vocab import CharVocab

    processed, splits = root / "processed", root / "splits"
    processed.mkdir(parents=True)
    splits.mkdir(parents=True)
    rows = _pairs()
    schema = pa.schema([("chunk_id", pa.string()), ("ID", pa.int64()), ("k", pa.int32()),
                        ("Franco_clean", pa.string()), ("Egyptian", pa.string())])
    table = pa.Table.from_pydict({name: [r[i] for r in rows] for i, name in enumerate(schema.names)},
                                 schema=schema)
    pq.write_table(table, processed / "chunks_train.parquet", row_group_size=16)
    (splits / "train_ids.txt").write_text("\n".join(str(i) for i in range(1, 13)) + "\n", encoding="utf-8")
    (splits / "train_tune_chunk_ids.txt").write_text("\n".join(r[0] for r in rows[::2]) + "\n",
                                                     encoding="utf-8")
    dev = {"ID": [101, 102, 103],
           "Franco": ["ana bet\nenta kbir", "w da", "bet kbir"],
           "Franco_clean": ["ana bet\nenta kbir", "w da", "bet kbir"],
           "Egyptian": ["انا بيت\nانت كبير", "و دا", "بيت كبير"]}
    dev_schema = pa.schema([("ID", pa.int64()), ("Franco", pa.string()),
                            ("Franco_clean", pa.string()), ("Egyptian", pa.string())])
    pq.write_table(pa.Table.from_pydict(dev, schema=dev_schema), processed / "rows_dev_small.parquet")
    CharVocab.from_texts([r[3] for r in rows], min_freq=1, side="franco").save(processed / "vocab_franco.json")
    CharVocab.from_texts([r[4] for r in rows], min_freq=1, side="arabic").save(processed / "vocab_arabic.json")
    return root




@pytest.fixture()
def data_dir(tmp_path):
    pytest.importorskip("pyarrow")
    return make_dataset(tmp_path / "data")
