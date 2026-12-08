"""
Train / dev / dev_small split (INTERFACES.md §3.2).

Rules
-----
- The unit is the original ROW (ID), split BEFORE chunking, so all chunks of
  a row land on the same side.
- Rows with identical cleaned Franco text form one GROUP and always land on
  the same side (otherwise the model could see a dev input during training).
  On the full data there is only one such group (2 rows), but the rule costs
  nothing and protects test.csv-like duplicates.
- dev = 3,000 rows drawn from 4 Franco-length buckets
  (< 1400 · 1400-2000 · 2000-3100 · >= 3100 characters, the quartiles), each
  bucket getting a share proportional to its size (≈ 750 rows each).
- dev_small = 200 rows drawn from dev with the same bucket rule.
- train = every other row.
- Seed 42. Same input → same split, on any machine.

    rows_clean.parquet ──► length bucket + group key per row
                       ──► dev groups (per bucket) ──► dev_small (from dev)
                       ──► data/splits/{train,dev,dev_small}_ids.txt
                       ──► rows_{train,dev,dev_small}.parquet

The splits are FROZEN once published: never re-run this with other settings
after the team starts training.
"""

from __future__ import annotations

import bisect
import hashlib
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

DEFAULT_BUCKET_EDGES = (1400, 2000, 3100)


def length_bucket(n_chars: int, edges: Sequence[int] = DEFAULT_BUCKET_EDGES) -> int:
    """
    Bucket index of a row from its Franco_clean length.

    Examples
    --------
    >>> [length_bucket(n) for n in (0, 1399, 1400, 1999, 2000, 3099, 3100, 6805)]
    [0, 0, 1, 1, 2, 2, 3, 3]
    """
    return bisect.bisect_right(edges, n_chars)


def group_key(franco_clean: str) -> bytes:
    """
    16-byte key shared by rows with the same cleaned Franco text.

    Storing keys instead of the texts keeps memory small (543k rows → ~40 MB).

    >>> group_key("ana") == group_key("ana") != group_key("enta")
    True
    """
    return hashlib.md5(franco_clean.encode("utf-8")).digest()


def allocate(total: int, sizes: Sequence[int]) -> List[int]:
    """
    Split `total` into parts proportional to `sizes` (largest remainder), so
    the parts add up to exactly `total`.

    Examples
    --------
    >>> allocate(3000, [136208, 136542, 133551, 136620])
    [753, 754, 738, 755]
    >>> allocate(10, [1, 1, 1])
    [4, 3, 3]
    """
    grand = sum(sizes)
    exact = [total * s / grand for s in sizes]
    parts = [int(x) for x in exact]
    # Hand the leftover units to the largest fractional parts; ties go to the
    # earlier bucket so the result is deterministic.
    order = sorted(range(len(sizes)), key=lambda i: (-(exact[i] - parts[i]), i))
    for i in order[: total - sum(parts)]:
        parts[i] += 1
    return parts


def select_stratified(
    ids: Sequence[int],
    lengths: Sequence[int],
    keys: Sequence[bytes],
    n_select: int,
    seed: int,
    edges: Sequence[int] = DEFAULT_BUCKET_EDGES,
) -> List[int]:
    """
    Pick about `n_select` rows, stratified by length bucket, keeping groups
    (rows with the same key) whole. Returns the chosen IDs, sorted.

    Each bucket's quota comes from allocate(). Inside a bucket the groups are
    shuffled and taken in that order; a group that would overshoot the quota is
    skipped, so with groups of 1-2 rows every quota is met exactly.

    Parameters
    ----------
    ids, lengths, keys : one entry per row, same order.
    n_select : how many rows to pick in total.
    seed : random seed (42 for the project).

    Example
    -------
    >>> ids = list(range(1, 9)); lengths = [100, 200, 1500, 1600, 2500, 2600, 4000, 4100]
    >>> keys = [bytes([i]) for i in ids]
    >>> chosen = select_stratified(ids, lengths, keys, 4, seed=42)
    >>> len(chosen), sorted({length_bucket(lengths[i - 1]) for i in chosen})
    (4, [0, 1, 2, 3])
    """
    # key → list of row IDs, and key → bucket (all rows of a group have the
    # same text, hence the same length and bucket).
    groups: Dict[bytes, List[int]] = defaultdict(list)
    group_bucket: Dict[bytes, int] = {}
    for row_id, n, key in zip(ids, lengths, keys):
        groups[key].append(row_id)
        group_bucket.setdefault(key, length_bucket(n, edges))

    n_buckets = len(edges) + 1
    bucket_groups: List[List[bytes]] = [[] for _ in range(n_buckets)]
    bucket_rows = [0] * n_buckets
    for key, members in groups.items():
        b = group_bucket[key]
        bucket_groups[b].append(key)
        bucket_rows[b] += len(members)

    quotas = allocate(n_select, bucket_rows)
    rng = random.Random(seed)
    chosen: List[int] = []
    for b in range(n_buckets):
        # Sort by the group's first ID before shuffling, so the result does
        # not depend on dict order or on the input order of equal keys.
        candidates = sorted(bucket_groups[b], key=lambda k: groups[k][0])
        rng.shuffle(candidates)
        taken = 0
        for key in candidates:
            if taken == quotas[b]:
                break
            size = len(groups[key])
            if taken + size > quotas[b]:
                continue
            chosen.extend(groups[key])
            taken += size
    return sorted(chosen)


def sample_ids(ids: Sequence, n: int, seed: int) -> List:
    """
    A fixed random sample of `n` items (e.g. the 200,000 tuning chunk IDs),
    returned in the input order. If n >= len(ids), all items are returned.

    >>> sample_ids(["a", "b", "c", "d"], 2, seed=42)
    ['a', 'd']
    """
    if n >= len(ids):
        return list(ids)
    picked = set(random.Random(seed).sample(range(len(ids)), n))
    return [x for i, x in enumerate(ids) if i in picked]


def write_ids(path: Path, ids: Iterable) -> None:
    """Write one ID per line (UTF-8, '\\n' line ends)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for x in ids:
            f.write(f"{x}\n")


def read_ids(path: Path, as_int: bool = True) -> List:
    """Read an ID file written by write_ids()."""
    with open(path, encoding="utf-8") as f:
        return [int(line) if as_int else line.rstrip("\n") for line in f if line.strip()]


def non_empty_lines(text: str) -> List[str]:
    """
    The non-empty lines of a cleaned row (the same lines the chunker uses).

    >>> non_empty_lines("satr 1\\n\\nsatr 2\\n")
    ['satr 1', 'satr 2']
    """
    return [line for line in text.split("\n") if line]
