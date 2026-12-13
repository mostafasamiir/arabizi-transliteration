"""Lazy Parquet chunk data, deterministic length buckets, and collation.

Text is encoded only at batch time. Index metadata uses compact ``array``
buffers; Parquet row groups are cached per worker and never copied wholesale
into Python text lists. Training consumes Member 1's frozen chunks and split
IDs; this module never opens the raw CSV or creates a split.
"""

from __future__ import annotations

import random
from array import array
from collections import OrderedDict
from pathlib import Path
from typing import Iterator, Sequence

import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from src.features.vocab import CharVocab
from src.preprocessing.cleaner import clean_franco
from src.preprocessing.chunker import RowPlan, split_row
from src.preprocessing.normalizer import lowercase


TRAIN_COLUMNS = ["chunk_id", "ID", "k", "Franco_clean", "Egyptian"]


def _parquet():
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Parquet datasets require pyarrow; install requirements.txt") from exc
    return pq


class ChunkDataset(Dataset):
    """Map-style lazy reader for ``train`` and ``train_tune`` chunks.

    ``data_dir`` is the shared local/Kaggle dataset root containing
    ``processed/`` and ``splits/``. Only row-group, row-position, and length
    metadata is indexed at initialization. A bounded worker-local LRU stores
    decoded Arrow row groups on demand.
    """

    def __init__(self, data_dir: str | Path, split: str,
                 franco_vocab: CharVocab, arabic_vocab: CharVocab,
                 *, ctc: bool = False, cache_row_groups: int = 2,
                 lowercase_franco: bool = False) -> None:
        if split not in {"train", "train_tune"}:
            raise ValueError("ChunkDataset supports train/train_tune; use InferenceChunkDataset for dev")
        if cache_row_groups < 1:
            raise ValueError("cache_row_groups must be positive")
        self.data_dir = Path(data_dir)
        self.path = self.data_dir / "processed" / "chunks_train.parquet"
        self.split = split
        self.franco_vocab = franco_vocab
        self.arabic_vocab = arabic_vocab
        self.ctc = bool(ctc)
        self.lowercase_franco = bool(lowercase_franco)
        self.cache_row_groups = cache_row_groups
        self._cache: OrderedDict[int, object] = OrderedDict()
        self._parquet_file = None
        self.lengths = array("H")
        self.row_groups = array("H")
        self.row_positions = array("I")
        self.group_indices: list[array] = []
        self._index()

    def _index(self) -> None:
        pq = _parquet()
        if not self.path.is_file():
            raise FileNotFoundError(f"chunk parquet not found: {self.path}")
        parquet = pq.ParquetFile(self.path)
        if parquet.schema_arrow.names != TRAIN_COLUMNS:
            raise ValueError(f"{self.path} columns must be {TRAIN_COLUMNS}, got {parquet.schema_arrow.names}")
        if parquet.num_row_groups >= 65536:
            raise ValueError("too many Parquet row groups for compact index")
        train_ids_path = self.data_dir / "splits" / "train_ids.txt"
        if not train_ids_path.is_file():
            raise FileNotFoundError(f"frozen training IDs not found: {train_ids_path}")
        train_ids = {int(line) for line in train_ids_path.read_text(encoding="utf-8").splitlines() if line.strip()}
        allowed_tune = None
        if self.split == "train_tune":
            tune_path = self.data_dir / "splits" / "train_tune_chunk_ids.txt"
            if not tune_path.is_file():
                raise FileNotFoundError(f"frozen tuning chunk IDs not found: {tune_path}")
            allowed_tune = {line.strip() for line in tune_path.read_text(encoding="utf-8").splitlines() if line.strip()}
        self.group_indices = [array("I") for _ in range(parquet.num_row_groups)]
        found_tune: set[str] = set()
        for group_id in range(parquet.num_row_groups):
            group = parquet.read_row_group(group_id, columns=["chunk_id", "ID", "Franco_clean"])
            ids = group["ID"].to_pylist()
            chunks = group["chunk_id"].to_pylist() if allowed_tune is not None else None
            texts = group["Franco_clean"].to_pylist()
            for row_pos, (row_id, text) in enumerate(zip(ids, texts)):
                if not isinstance(text, str) or not text:
                    raise ValueError(f"empty/non-text source in {self.path}, row group {group_id}, row {row_pos}")
                if row_id not in train_ids:
                    raise ValueError(f"chunk row ID {row_id} is not in frozen train_ids.txt")
                if len(text) > 65535 or row_pos > 0xFFFFFFFF:
                    raise ValueError("chunk length or row position exceeds compact index limits")
                if allowed_tune is not None and chunks[row_pos] not in allowed_tune:
                    continue
                index = len(self.lengths)
                effective_text = lowercase(text) if self.lowercase_franco else text
                self.lengths.append(len(effective_text))
                self.row_groups.append(group_id)
                self.row_positions.append(row_pos)
                self.group_indices[group_id].append(index)
                if allowed_tune is not None:
                    found_tune.add(chunks[row_pos])
        if allowed_tune is not None and found_tune != allowed_tune:
            missing = len(allowed_tune - found_tune)
            raise ValueError(f"train_tune IDs are not a subset of training chunks ({missing} missing IDs)")
        if not self.lengths:
            raise ValueError(f"no chunks found for split {self.split!r}")

    def __len__(self) -> int:
        return len(self.lengths)

    def _row_group(self, group_id: int):
        if group_id not in self._cache:
            if self._parquet_file is None:
                self._parquet_file = _parquet().ParquetFile(self.path)
            group = self._parquet_file.read_row_group(group_id, columns=TRAIN_COLUMNS)
            self._cache[group_id] = group
            self._cache.move_to_end(group_id)
            while len(self._cache) > self.cache_row_groups:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(group_id)
        return self._cache[group_id]

    def __getitem__(self, index: int) -> dict:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        group_id = self.row_groups[index]
        pos = self.row_positions[index]
        row = self._row_group(group_id).slice(pos, 1).to_pylist()[0]
        source = lowercase(row["Franco_clean"]) if self.lowercase_franco else row["Franco_clean"]
        if len(source) != self.lengths[index]:
            raise RuntimeError("Parquet source changed after the dataset index was built")
        return {
            "id": row["chunk_id"], "raw_franco": source,
            "raw_arabic": row["Egyptian"], "src": self.franco_vocab.encode(source),
            "tgt": self.arabic_vocab.encode(row["Egyptian"]),
        }

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_cache"] = OrderedDict()
        state["_parquet_file"] = None
        return state

    def length_batches(self, batch_size: int, *, seed: int = 42, epoch: int = 0,
                       shuffle: bool = True, bucket_size_multiplier: int = 20) -> Iterator[list[int]]:
        """Yield deterministic batches grouped by Parquet row group and length.

        Shuffling is local to a row group so a worker can serve the batch
        without repeatedly loading unrelated row groups. Every sample occurs
        exactly once, including the final partial batch.
        """
        if batch_size < 1 or bucket_size_multiplier < 1:
            raise ValueError("batch_size and bucket_size_multiplier must be positive")
        rng = random.Random(seed + epoch)
        groups = list(range(len(self.group_indices)))
        if shuffle:
            rng.shuffle(groups)
        for group_id in groups:
            indices = list(self.group_indices[group_id])
            if shuffle:
                rng.shuffle(indices)
            pool_size = batch_size * bucket_size_multiplier
            batches: list[list[int]] = []
            for start in range(0, len(indices), pool_size):
                pool = indices[start:start + pool_size]
                pool.sort(key=self.lengths.__getitem__)
                for offset in range(0, len(pool), batch_size):
                    batch = pool[offset:offset + batch_size]
                    if shuffle:
                        rng.shuffle(batch)
                    batches.append(batch)
            if shuffle:
                rng.shuffle(batches)
            yield from batches


def collate_chunks(samples: Sequence[dict], franco_vocab: CharVocab,
                   arabic_vocab: CharVocab, *, ctc: bool = False,
                   inference: bool = False) -> dict:
    """Pad IDs batch-first and return the shared contract dictionary."""
    if not samples:
        raise ValueError("cannot collate an empty batch")
    src_sequences = [s["src"] for s in samples]
    if any(not seq for seq in src_sequences):
        raise ValueError("source sequences must be nonempty")
    src_lengths = [len(seq) for seq in src_sequences]
    max_src = max(src_lengths)
    src = torch.full((len(samples), max_src), franco_vocab.pad_id, dtype=torch.long)
    for i, seq in enumerate(src_sequences):
        src[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)

    if inference:
        target_sequences = [[] for _ in samples]
    else:
        raw_targets = [s["tgt"] for s in samples]
        if any(not seq for seq in raw_targets):
            raise ValueError("target sequences must be nonempty for training/evaluation")
        target_sequences = [seq if ctc else [arabic_vocab.sos_id, *seq, arabic_vocab.eos_id]
                            for seq in raw_targets]
    target_lengths = [len(seq) for seq in target_sequences]
    max_tgt = max(max(target_lengths, default=0), 1)
    tgt = torch.full((len(samples), max_tgt), arabic_vocab.pad_id, dtype=torch.long)
    for i, seq in enumerate(target_sequences):
        if seq:
            tgt[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
    batch = {
        "src": src,
        "src_len": torch.tensor(src_lengths, dtype=torch.long),
        "tgt": tgt,
        "tgt_len": torch.tensor(target_lengths, dtype=torch.long),
        "ids": [s["id"] for s in samples],
        "raw_franco": [s["raw_franco"] for s in samples],
        "raw_arabic": [s.get("raw_arabic", "") for s in samples],
    }
    if all("chunk_meta" in sample for sample in samples):
        batch["chunk_meta"] = [sample["chunk_meta"] for sample in samples]
    return batch


class InferenceChunkDataset(Dataset):
    """Franco-only dev chunks made without target-derived boundaries."""

    def __init__(self, data_dir: str | Path, split: str, franco_vocab: CharVocab,
                 *, max_chars: int = 256) -> None:
        if split not in {"dev", "dev_small"}:
            raise ValueError("inference chunks are only defined for dev/dev_small")
        self.path = Path(data_dir) / "processed" / f"rows_{split}.parquet"
        if not self.path.is_file():
            raise FileNotFoundError(f"row Parquet not found: {self.path}")
        source = _parquet().ParquetFile(self.path)
        expected = ["ID", "Franco", "Franco_clean", "Egyptian"]
        if source.schema_arrow.names != expected:
            raise ValueError(f"{self.path} columns must be {expected}, got {source.schema_arrow.names}")
        self.franco_vocab = franco_vocab
        self.records: list[dict] = []
        self.row_plans: dict[int, RowPlan] = {}
        for group_id in range(source.num_row_groups):
            # Egyptian is intentionally not requested: no target-derived
            # alignment or feature fitting is possible in inference mode.
            group = source.read_row_group(group_id, columns=["ID", "Franco_clean"])
            for row_id, raw in zip(group["ID"].to_pylist(), group["Franco_clean"].to_pylist()):
                if not isinstance(raw, str):
                    raise ValueError(f"non-text Franco value for row {row_id}")
                row_id = int(row_id)
                plan = split_row(clean_franco(raw), max_chars=max_chars)
                self.row_plans[row_id] = plan
                for k, chunk in enumerate(plan.chunks):
                    self.records.append({
                        "id": f"{row_id}_{k}", "raw_franco": chunk.text, "raw_arabic": "",
                        "tgt": [],
                        "chunk_meta": {"row_id": row_id, "k": k, "line": chunk.line,
                                       "sep": chunk.sep, "n_lines": plan.n_lines},
                    })

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index].copy()
        record["src"] = self.franco_vocab.encode(record["raw_franco"])
        return record

    def reconstruct(self, chunk_predictions: dict[str, str]) -> tuple[list[int], list[str]]:
        """Join chunk predictions into full rows in their Parquet order."""
        from src.preprocessing.chunker import join_row
        row_ids = list(self.row_plans)
        outputs = []
        for row_id in row_ids:
            plan = self.row_plans[row_id]
            ids = [f"{row_id}_{k}" for k in range(len(plan.chunks))]
            missing = [chunk_id for chunk_id in ids if chunk_id not in chunk_predictions]
            if missing:
                raise ValueError(f"missing {len(missing)} chunk predictions for row {row_id}")
            outputs.append(join_row(plan, [chunk_predictions[chunk_id] for chunk_id in ids]))
        return row_ids, outputs


class LengthBucketBatchSampler(Sampler[list[int]]):
    """PyTorch sampler adapter for :meth:`ChunkDataset.length_batches`."""

    def __init__(self, dataset: ChunkDataset, batch_size: int, *, seed: int = 42,
                 shuffle: bool = True, bucket_size_multiplier: int = 20) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle
        self.bucket_size_multiplier = bucket_size_multiplier
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        return self.dataset.length_batches(
            self.batch_size, seed=self.seed, epoch=self.epoch, shuffle=self.shuffle,
            bucket_size_multiplier=self.bucket_size_multiplier)

    def __len__(self) -> int:
        return sum((len(group) + self.batch_size - 1) // self.batch_size
                   for group in self.dataset.group_indices)


def make_dataloader(data_dir: str | Path, split: str, franco_vocab: CharVocab,
                    arabic_vocab: CharVocab, *, batch_size: int = 64, ctc: bool = False,
                    seed: int = 42, epoch: int = 0, shuffle: bool | None = None,
                    num_workers: int = 0, inference: bool = False) -> DataLoader:
    """Build a chunk loader for train splits; row inference is explicitly separate."""
    if split in {"dev", "dev_small"}:
        if not inference:
            raise ValueError("dev splits contain full rows; use inference=True for Franco-only chunks")
        dataset = InferenceChunkDataset(data_dir, split, franco_vocab)
        from functools import partial
        collate = partial(collate_chunks, franco_vocab=franco_vocab,
                          arabic_vocab=arabic_vocab, ctc=ctc, inference=True)
        return DataLoader(dataset, batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, collate_fn=collate,
                          pin_memory=torch.cuda.is_available())
    if inference:
        raise ValueError("inference=True is reserved for dev/dev_small row chunks")
    dataset = ChunkDataset(data_dir, split, franco_vocab, arabic_vocab, ctc=ctc)
    do_shuffle = split in {"train", "train_tune"} if shuffle is None else shuffle
    sampler = LengthBucketBatchSampler(dataset, batch_size, seed=seed, shuffle=do_shuffle)
    sampler.set_epoch(epoch)
    from functools import partial
    collate = partial(collate_chunks, franco_vocab=franco_vocab,
                      arabic_vocab=arabic_vocab, ctc=ctc)
    return DataLoader(dataset, batch_sampler=sampler, num_workers=num_workers,
                      collate_fn=collate, pin_memory=torch.cuda.is_available())
