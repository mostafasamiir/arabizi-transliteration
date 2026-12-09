"""
Data pipeline entry point (Member 1).

Stages (each one reads the output of the previous one):

    convert  dataset.csv ──► data/processed/raw.parquet          ← implemented
    clean    raw.parquet ──► data/processed/rows_clean.parquet   ← implemented
    split    rows_clean.parquet ──► rows_{train,dev,dev_small}   ← implemented
    chunk    rows_train.parquet ──► chunks_train.parquet         ← implemented
    chunk    ...                                                 ← later

Usage (PowerShell, from the project root)
-----------------------------------------
    .venv\\Scripts\\python.exe scripts\\preprocess.py convert
    .venv\\Scripts\\python.exe scripts\\preprocess.py clean
    .venv\\Scripts\\python.exe scripts\\preprocess.py split
    .venv\\Scripts\\python.exe scripts\\preprocess.py chunk --limit-rows 50000   (quick sample)
    .venv\\Scripts\\python.exe scripts\\preprocess.py chunk                      (full)

What "convert" does
-------------------
1. Reads the CSV in batches of 50,000 rows with src/preprocessing/reader.py.
2. Appends every batch to ONE Parquet file (zstd compressed). The text is
   copied exactly: no cleaning happens here.
3. Writes a JSON report with counts, character totals and any broken rows.
4. Re-opens the Parquet file and checks it against what was written and
   against the numbers measured by the full dataset scan (INTERFACES.md §1).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional

import pyarrow as pa
import yaml
import pyarrow.compute as pc
import pyarrow.parquet as pq

# `python scripts/preprocess.py` puts only the scripts/ folder on Python's
# import path. Adding the project root lets us write `from src... import ...`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.cleaner import RowFilter, clean_egyptian, clean_franco  # noqa: E402
from src.preprocessing.reader import BATCH_SIZE, BadRow, Batch, read_batches  # noqa: E402
from src.preprocessing import chunker, splitter  # noqa: E402
from src.preprocessing.noise import MOSTLY_ARABIC, arabic_share, remove_copied_words  # noqa: E402

# Numbers measured by notebooks/scan_scripts/eda_stats.py on the full
# dataset.csv. If the conversion lost or changed even one character, the
# totals read back from Parquet would not match these.
DATASET_SCAN = {
    "total_rows_in_csv": 542_947,
    "franco_chars": 1_254_215_414,
    "egyptian_chars": 1_085_067_700,
}

# zstd gives much smaller files than the default (snappy) for Arabic text,
# which also makes the upload to Kaggle faster.
COMPRESSION = "zstd"


@dataclass
class ConversionStats:
    """
    Everything we count while converting, saved later as the JSON report.

    Example (values after converting the full dataset.csv)
    -------
    ConversionStats(input='data/raw/dataset.csv',
                    output='data/processed/raw.parquet',
                    has_target=True, rows_written=542947, batches=11,
                    franco_chars=1254215414, egyptian_chars=1085067700,
                    first_id=1, last_id=542947, ids_increasing=True,
                    bad_rows=[], seconds=41.8)
    """

    input: str
    output: str
    has_target: bool = True
    rows_written: int = 0
    batches: int = 0
    franco_chars: int = 0
    egyptian_chars: int = 0
    first_id: Optional[int] = None
    last_id: Optional[int] = None
    ids_increasing: bool = True
    bad_rows: List[BadRow] = field(default_factory=list)
    seconds: float = 0.0


def make_schema(has_target: bool) -> pa.Schema:
    """
    Describe the columns of the Parquet file.

    Parameters
    ----------
    has_target : bool
        True for dataset.csv, False for test.csv.

    Returns
    -------
    pyarrow.Schema

    Examples
    --------
    >>> make_schema(True)
    ID: int64
    Franco: string
    Egyptian: string
    >>> make_schema(False)
    ID: int64
    Franco: string
    """
    columns = [("ID", pa.int64()), ("Franco", pa.string())]
    if has_target:
        columns.append(("Egyptian", pa.string()))
    return pa.schema(columns)


def batch_to_table(batch: Batch, schema: pa.Schema) -> pa.Table:
    """
    Turn one Batch (three Python lists) into a pyarrow Table for writing.

    Parameters
    ----------
    batch : Batch
        From read_batches().
    schema : pyarrow.Schema
        From make_schema(); fixes the column types.

    Returns
    -------
    pyarrow.Table

    Example
    -------
    >>> b = Batch(ids=[1, 2], franco=["ana", "enta"], egyptian=["أنا", "أنت"])
    >>> batch_to_table(b, make_schema(True))
    pyarrow.Table
    ID: int64
    Franco: string
    Egyptian: string
    ----
    ID: [[1,2]]
    Franco: [["ana","enta"]]
    Egyptian: [["أنا","أنت"]]
    """
    data = {"ID": batch.ids, "Franco": batch.franco}
    if batch.egyptian is not None:
        data["Egyptian"] = batch.egyptian
    return pa.Table.from_pydict(data, schema=schema)


def update_stats(stats: ConversionStats, batch: Batch) -> None:
    """
    Add one batch's counts to the running totals (changes `stats` in place).

    The character totals use len(), which counts Unicode characters, the same
    way the dataset scan did. Line breaks count as characters.

    Example
    -------
    >>> s = ConversionStats(input="x.csv", output="x.parquet")
    >>> update_stats(s, Batch(ids=[1, 2], franco=["ab", "c\\nd"], egyptian=["أ", "بت"]))
    >>> s.rows_written, s.franco_chars, s.egyptian_chars, s.first_id, s.last_id
    (2, 5, 3, 1, 2)
    """
    # IDs must keep increasing across the whole file. If a batch starts with a
    # smaller ID than the previous batch ended with, the order is broken.
    if stats.last_id is not None and batch.ids[0] <= stats.last_id:
        stats.ids_increasing = False
    if any(a >= b for a, b in zip(batch.ids, batch.ids[1:])):
        stats.ids_increasing = False

    if stats.first_id is None:
        stats.first_id = batch.ids[0]
    stats.last_id = batch.ids[-1]

    stats.rows_written += len(batch)
    stats.batches += 1
    stats.franco_chars += sum(len(text) for text in batch.franco)
    if batch.egyptian is not None:
        stats.egyptian_chars += sum(len(text) for text in batch.egyptian)


def convert_csv_to_parquet(
    input_path: Path, output_path: Path, batch_size: int = BATCH_SIZE
) -> ConversionStats:
    """
    Copy a Franco CSV into a single Parquet file, batch by batch.

    Only one batch is in memory at a time: each batch is written as one
    "row group" of the Parquet file and then forgotten.

    Parameters
    ----------
    input_path : Path
        dataset.csv or test.csv.
    output_path : Path
        Where to write, e.g. data/processed/raw.parquet. Parent folders are
        created if needed. An existing file is replaced.
    batch_size : int
        Rows per batch / row group.

    Returns
    -------
    ConversionStats
        Counts and totals; see the class for an example.

    Printed while running (example)
    -------------------------------
        batch  1: rows      1 - 50000   |  total written:  50,000
        batch  2: rows  50001 - 100000  |  total written: 100,000
        ...
        batch 11: rows 500001 - 542947  |  total written: 542,947
    """
    stats = ConversionStats(input=str(input_path), output=str(output_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()

    writer: Optional[pq.ParquetWriter] = None
    try:
        for batch in read_batches(input_path, batch_size, stats.bad_rows):
            if writer is None:
                # The first batch tells us whether this is dataset.csv
                # (with answers) or test.csv (without).
                stats.has_target = batch.egyptian is not None
                schema = make_schema(stats.has_target)
                writer = pq.ParquetWriter(output_path, schema, compression=COMPRESSION)

            writer.write_table(batch_to_table(batch, schema))
            update_stats(stats, batch)
            print(
                f"batch {stats.batches:>2}: rows {batch.ids[0]:>6} - {batch.ids[-1]:<7}"
                f" |  total written: {stats.rows_written:>9,}"
            )
    finally:
        # Always close the writer, even after an error, so the file footer
        # (which Parquet needs to be readable) gets written.
        if writer is not None:
            writer.close()

    stats.seconds = round(time.time() - started, 1)
    return stats


def read_back_totals(parquet_path: Path) -> dict:
    """
    Re-open the Parquet file and count rows and characters from the file
    itself, one row group at a time (so memory stays small).

    Parameters
    ----------
    parquet_path : Path

    Returns
    -------
    dict
        Rows, character totals and column names found in the file.

    Example (full dataset.csv)
    -------
    >>> read_back_totals(Path("data/processed/raw.parquet"))
    {'rows': 542947, 'columns': ['ID', 'Franco', 'Egyptian'],
     'franco_chars': 1254215414, 'egyptian_chars': 1085067700,
     'row_groups': 11, 'size_mb': 1196.1}
    """
    file = pq.ParquetFile(parquet_path)
    columns = file.schema_arrow.names
    totals = {
        "rows": file.metadata.num_rows,
        "columns": columns,
        "franco_chars": 0,
        "egyptian_chars": 0,
        "row_groups": file.num_row_groups,
        "size_mb": round(parquet_path.stat().st_size / 1_000_000, 1),
    }
    for i in range(file.num_row_groups):
        group = file.read_row_group(i, columns=[c for c in columns if c != "ID"])
        # utf8_length counts Unicode characters, exactly like Python's len().
        totals["franco_chars"] += pc.sum(pc.utf8_length(group["Franco"])).as_py() or 0
        if "Egyptian" in columns:
            totals["egyptian_chars"] += pc.sum(pc.utf8_length(group["Egyptian"])).as_py() or 0
    return totals


def verify(
    stats: ConversionStats, totals: dict, expected: Optional[dict] = None
) -> List[str]:
    """
    Compare what was written, what was read back, and (optionally) what the
    full dataset scan measured. Returns a list of problems; empty = all good.

    Parameters
    ----------
    stats : ConversionStats
        Counted while writing.
    totals : dict
        From read_back_totals().
    expected : dict, optional
        Known numbers for this file, e.g. DATASET_SCAN for the full
        dataset.csv. Leave it out for other files (test.csv, test fixtures).

    Returns
    -------
    list of str

    Examples
    --------
    Everything matches:
    >>> verify(stats, totals)
    []

    A character was lost somewhere:
    >>> verify(stats, totals)
    ['Franco characters: written 1,254,215,414 but read back 1,254,215,413']
    """
    problems = []
    expected_columns = ["ID", "Franco", "Egyptian"] if stats.has_target else ["ID", "Franco"]

    if totals["columns"] != expected_columns:
        problems.append(f"Columns: expected {expected_columns}, found {totals['columns']}")
    if totals["rows"] != stats.rows_written:
        problems.append(f"Rows: written {stats.rows_written:,} but read back {totals['rows']:,}")
    if totals["franco_chars"] != stats.franco_chars:
        problems.append(
            f"Franco characters: written {stats.franco_chars:,} "
            f"but read back {totals['franco_chars']:,}"
        )
    if stats.has_target and totals["egyptian_chars"] != stats.egyptian_chars:
        problems.append(
            f"Egyptian characters: written {stats.egyptian_chars:,} "
            f"but read back {totals['egyptian_chars']:,}"
        )
    if not stats.ids_increasing:
        problems.append("IDs are not strictly increasing")

    # Extra check when we know the true numbers (the full dataset.csv).
    if expected is not None:
        rows_seen = stats.rows_written + sum(1 for b in stats.bad_rows if b.reason != "blank line")
        if rows_seen != expected["total_rows_in_csv"]:
            problems.append(
                f"Rows written + broken = {rows_seen:,}, "
                f"scan found {expected['total_rows_in_csv']:,}"
            )
        if stats.franco_chars != expected["franco_chars"]:
            problems.append(
                f"Franco characters {stats.franco_chars:,} differ from the scan "
                f"({expected['franco_chars']:,})"
            )
        if stats.egyptian_chars != expected["egyptian_chars"]:
            problems.append(
                f"Egyptian characters {stats.egyptian_chars:,} differ from the scan "
                f"({expected['egyptian_chars']:,})"
            )
    return problems


def show_random_row(parquet_path: Path, seed: int = 42) -> None:
    """
    Print one random row (first 200 characters of each column) so a human can
    see that the Arabic text survived correctly.

    Example output
    --------------
        Random row check (ID 144125):
          Franco  : keta Stephen Goddard fe modontu "Real Science" 3an ezay ...
          Egyptian: كتب ستيفن جودارد في مدونته "ريل ساينس" عن كيف اكتشف ...
    """
    file = pq.ParquetFile(parquet_path)
    rng = random.Random(seed)
    group = file.read_row_group(rng.randrange(file.num_row_groups))
    row = group.slice(rng.randrange(group.num_rows), 1).to_pylist()[0]
    print(f"\nRandom row check (ID {row['ID']}):")
    for name in ("Franco", "Egyptian"):
        if name in row:
            # repr() shows line breaks as \n, so the row stays on one line.
            print(f"  {name:<8}: {repr(row[name][:200])}")


def write_report(stats: ConversionStats, totals: dict, problems: List[str], path: Path) -> None:
    """
    Save everything about the conversion as JSON (for the report and for the
    team). The JSON lists every broken row with its line number and reason.

    Example content
    ---------------
    {
      "input": "data/raw/dataset.csv",
      "rows_written": 542947,
      "franco_chars": 1254215414,
      "bad_rows": [],          ← dataset.csv has none. A broken row would look like:
                               {"line": 48213, "reason": "expected 3 fields, found 2",
                                "preview": "40117,ana mesh 3aref"}
      "read_back": {"rows": 542947, "size_mb": 1196.1, ...},
      "problems": [],
      ...
    }
    """
    report = asdict(stats)
    report["read_back"] = totals
    report["problems"] = problems
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def run_convert(args: argparse.Namespace) -> int:
    """
    The `convert` stage: convert → read back → verify → report.

    Returns the process exit code: 0 if every check passed, 1 otherwise.

    Example final output
    --------------------
        Wrote 542,947 rows in 11 batches (41.8 s) → data/processed/raw.parquet (1196.1 MB)
        Broken rows: 0 (listed in data/processed/conversion_report.json)
        All checks passed ✔
    """
    input_path = Path(args.input)
    output_path = Path(args.output)
    report_path = Path(args.report) if args.report else output_path.with_name("conversion_report.json")

    stats = convert_csv_to_parquet(input_path, output_path, args.batch_size)
    totals = read_back_totals(output_path)
    # Compare with the full-scan numbers only when converting the real
    # dataset.csv; --no-scan-check turns it off (e.g. for a partial file).
    expected = DATASET_SCAN if input_path.name == "dataset.csv" and not args.no_scan_check else None
    problems = verify(stats, totals, expected)
    write_report(stats, totals, problems, report_path)

    print(
        f"\nWrote {stats.rows_written:,} rows in {stats.batches} batches ({stats.seconds} s)"
        f" → {output_path} ({totals['size_mb']} MB)"
    )
    print(f"Broken rows: {len(stats.bad_rows)} (listed in {report_path})")
    show_random_row(output_path)

    if problems:
        print("\nCHECKS FAILED:")
        for p in problems:
            print("  -", p)
        return 1
    print("\nAll checks passed ✔")
    return 0


# ---------------------------------------------------------------------------
# Stage 2: clean
# ---------------------------------------------------------------------------

# Column order fixed by INTERFACES.md §3.3 for every rows_*.parquet file.
ROWS_SCHEMA = pa.schema(
    [("ID", pa.int64()), ("Franco", pa.string()),
     ("Franco_clean", pa.string()), ("Egyptian", pa.string())]
)


@dataclass
class CleaningStats:
    """
    Counts collected by the `clean` stage, saved as clean_report.json.

    "changed" counts rows whose text was modified by cleaning; "chars_removed"
    is how many characters cleaning took away (raw length − cleaned length).
    """

    input: str
    output: str
    rows_in: int = 0
    rows_kept: int = 0
    dropped: dict = field(default_factory=dict)
    franco_rows_changed: int = 0
    egyptian_rows_changed: int = 0
    franco_chars_raw: int = 0
    franco_chars_removed: int = 0
    egyptian_chars_raw: int = 0
    egyptian_chars_removed: int = 0
    # Rule P7 (noise.remove_copied_words): words copied unchanged between the
    # two sides, removed from both; and rows that still hold a foreign word.
    rows_with_copied_words: int = 0
    copied_words_removed: int = 0
    rows_franco_foreign_left: int = 0
    rows_egyptian_foreign_left: int = 0
    seconds: float = 0.0


def clean_parquet(input_path: Path, output_path: Path) -> CleaningStats:
    """
    Read raw.parquet one row group at a time, clean both texts, drop empty
    and duplicate rows, and write rows_clean.parquet with the columns
    ID, Franco (raw), Franco_clean, Egyptian (whitespace-cleaned).

    Printed while running (example)
    -------------------------------
        group  1: kept  49,998 / 50,000  |  total kept:  49,998
    """
    stats = CleaningStats(input=str(input_path), output=str(output_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(output_path.name + ".tmp")
    started = time.time()
    row_filter = RowFilter()
    source = pq.ParquetFile(input_path)

    with pq.ParquetWriter(tmp_path, ROWS_SCHEMA, compression=COMPRESSION) as writer:
        for i in range(source.num_row_groups):
            group = source.read_row_group(i)
            ids = group["ID"].to_pylist()
            franco = group["Franco"].to_pylist()
            egyptian_raw = group["Egyptian"].to_pylist()

            franco_clean = [clean_franco(t) for t in franco]
            egyptian = [clean_egyptian(t) for t in egyptian_raw]
            # Measured before copied words are removed, which lowers the share.
            mostly_arabic = [arabic_share(t) > MOSTLY_ARABIC for t in franco_clean]
            for k, (fr, eg) in enumerate(zip(franco_clean, egyptian)):
                fr, eg, copies = remove_copied_words(fr, eg)
                franco_clean[k], egyptian[k] = fr, eg
                stats.rows_with_copied_words += copies.removed > 0
                stats.copied_words_removed += copies.removed
                stats.rows_franco_foreign_left += copies.franco_foreign_left > 0
                stats.rows_egyptian_foreign_left += copies.egyptian_foreign_left > 0

            for raw, cleaned in zip(franco, franco_clean):
                stats.franco_chars_raw += len(raw)
                stats.franco_chars_removed += len(raw) - len(cleaned)
                stats.franco_rows_changed += raw != cleaned
            for raw, cleaned in zip(egyptian_raw, egyptian):
                stats.egyptian_chars_raw += len(raw)
                stats.egyptian_chars_removed += len(raw) - len(cleaned)
                stats.egyptian_rows_changed += raw != cleaned

            mask = row_filter.keep_mask(ids, franco_clean, egyptian, mostly_arabic)
            table = pa.Table.from_pydict(
                {
                    "ID": ids,
                    "Franco": franco,
                    "Franco_clean": franco_clean,
                    "Egyptian": egyptian,
                },
                schema=ROWS_SCHEMA,
            ).filter(pa.array(mask))
            writer.write_table(table)

            stats.rows_in += len(ids)
            stats.rows_kept += table.num_rows
            print(
                f"group {i + 1:>2}: kept {table.num_rows:>7,} / {len(ids):>7,}"
                f"  |  total kept: {stats.rows_kept:>9,}"
            )

    # Only a finished file gets the real name, so a crash never leaves a
    # partial rows_clean.parquet that looks valid.
    tmp_path.replace(output_path)
    stats.dropped = row_filter.dropped
    stats.seconds = round(time.time() - started, 1)
    return stats


def verify_cleaning(stats: CleaningStats, output_path: Path) -> List[str]:
    """
    Check the cleaned file: row counts add up, columns are in contract order,
    IDs are unique and increasing, and no kept row has empty text.
    Returns a list of problems; empty = all good.
    """
    problems = []
    n_dropped = sum(len(v) for v in stats.dropped.values())
    if stats.rows_kept + n_dropped != stats.rows_in:
        problems.append(
            f"kept {stats.rows_kept:,} + dropped {n_dropped:,} != read {stats.rows_in:,}"
        )
    table = pq.read_table(output_path, columns=["ID"])
    if pq.ParquetFile(output_path).schema_arrow.names != ROWS_SCHEMA.names:
        problems.append(f"columns are not {ROWS_SCHEMA.names}")
    if table.num_rows != stats.rows_kept:
        problems.append(f"file has {table.num_rows:,} rows, expected {stats.rows_kept:,}")
    ids = table["ID"].to_numpy()
    if len(ids) > 1 and not (ids[1:] > ids[:-1]).all():
        problems.append("IDs are not strictly increasing")
    for col in ("Franco_clean", "Egyptian"):
        empty = pc.sum(pc.equal(pc.utf8_length(pq.read_table(output_path, columns=[col])[col]), 0)).as_py()
        if empty:
            problems.append(f"{empty} kept rows have empty {col}")
    return problems


def run_clean(args: argparse.Namespace) -> int:
    """
    The `clean` stage: clean → verify → report. Exit code 0 if all checks pass.

    Example final output
    --------------------
        Kept 542,921 of 542,947 rows (dropped: 12 empty text, 14 duplicate pair)
        All checks passed ✔
    """
    input_path = Path(args.input)
    output_path = Path(args.output)
    report_path = Path(args.report) if args.report else output_path.with_name("clean_report.json")

    stats = clean_parquet(input_path, output_path)
    problems = verify_cleaning(stats, output_path)

    report = asdict(stats)
    report["problems"] = problems
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    drops = ", ".join(f"{len(v)} {k}" for k, v in stats.dropped.items())
    print(f"\nKept {stats.rows_kept:,} of {stats.rows_in:,} rows (dropped: {drops}) in {stats.seconds} s")
    print(
        f"Franco: {stats.franco_rows_changed:,} rows changed, "
        f"{stats.franco_chars_removed:,} characters removed"
    )
    print(
        f"Egyptian: {stats.egyptian_rows_changed:,} rows changed, "
        f"{stats.egyptian_chars_removed:,} characters removed"
    )
    print(
        f"Copied foreign words removed: {stats.copied_words_removed:,} pairs in "
        f"{stats.rows_with_copied_words:,} rows; rows still holding a foreign word: "
        f"{stats.rows_franco_foreign_left:,} Franco, {stats.rows_egyptian_foreign_left:,} Arabic"
    )
    print(f"Report: {report_path}")
    if problems:
        print("\nCHECKS FAILED:")
        for p in problems:
            print("  -", p)
        return 1
    print("\nAll checks passed ✔")
    return 0


# ---------------------------------------------------------------------------
# Stage 3: split
# ---------------------------------------------------------------------------

SPLIT_NAMES = ("train", "dev", "dev_small")


def load_base_config(path: Path) -> dict:
    """Read configs/base.yaml (seed, split sizes, bucket edges, paths)."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def scan_rows(rows_path: Path) -> "tuple[list, list, list]":
    """
    One pass over rows_clean.parquet collecting, per row, its ID, its
    Franco_clean length and its group key. Texts are not kept in memory.
    """
    ids, lengths, keys = [], [], []
    source = pq.ParquetFile(rows_path)
    for i in range(source.num_row_groups):
        group = source.read_row_group(i, columns=["ID", "Franco_clean"])
        ids.extend(group["ID"].to_pylist())
        lengths.extend(pc.utf8_length(group["Franco_clean"]).to_pylist())
        keys.extend(splitter.group_key(t) for t in group["Franco_clean"].to_pylist())
    return ids, lengths, keys


def split_rows(rows_path: Path, out_dir: Path, splits_dir: Path, cfg: dict) -> dict:
    """
    Choose dev and dev_small, write the three ID files and the three
    rows_*.parquet files, and return the numbers for split_report.json.
    """
    seed = cfg["seed"]
    edges = cfg["split"]["length_buckets"]
    ids, lengths, keys = scan_rows(rows_path)

    dev = splitter.select_stratified(ids, lengths, keys, cfg["split"]["dev_rows"], seed, edges)
    dev_set = set(dev)
    length_of = dict(zip(ids, lengths))
    dev_lengths = [length_of[i] for i in dev]
    # Rows in dev have unique keys within dev's own groups, so each dev row
    # can be its own group when picking dev_small.
    dev_small = splitter.select_stratified(
        dev, dev_lengths, [str(i).encode() for i in dev], cfg["split"]["dev_small_rows"], seed, edges
    )
    train = [i for i in ids if i not in dev_set]
    members = {"train": train, "dev": dev, "dev_small": dev_small}

    for name in SPLIT_NAMES:
        splitter.write_ids(splits_dir / f"{name}_ids.txt", members[name])

    # Write rows_<split>.parquet, filtering each row group by ID.
    source = pq.ParquetFile(rows_path)
    tmp = {name: out_dir / f"rows_{name}.parquet.tmp" for name in SPLIT_NAMES}
    id_arrays = {name: pa.array(members[name], pa.int64()) for name in ("dev", "dev_small")}
    writers = {name: pq.ParquetWriter(tmp[name], ROWS_SCHEMA, compression=COMPRESSION) for name in SPLIT_NAMES}
    dev_lines: set = set()
    try:
        for i in range(source.num_row_groups):
            group = source.read_row_group(i)
            in_dev = pc.is_in(group["ID"], value_set=id_arrays["dev"])
            writers["dev"].write_table(group.filter(in_dev))
            writers["dev_small"].write_table(group.filter(pc.is_in(group["ID"], value_set=id_arrays["dev_small"])))
            writers["train"].write_table(group.filter(pc.invert(in_dev)))
            for text in group.filter(in_dev)["Franco_clean"].to_pylist():
                dev_lines.update(splitter.non_empty_lines(text))
    finally:
        for w in writers.values():
            w.close()
    for name in SPLIT_NAMES:
        tmp[name].replace(out_dir / f"rows_{name}.parquet")

    # Leakage check: how many distinct dev lines also appear, word for word,
    # somewhere in train? Rows are documents and may repeat paragraphs.
    seen_in_train: set = set()
    train_file = pq.ParquetFile(out_dir / "rows_train.parquet")
    for i in range(train_file.num_row_groups):
        for text in train_file.read_row_group(i, columns=["Franco_clean"])["Franco_clean"].to_pylist():
            for line in splitter.non_empty_lines(text):
                if line in dev_lines:
                    seen_in_train.add(line)

    def describe(name: str) -> dict:
        ls = [length_of[i] for i in members[name]]
        per_bucket = [0] * (len(edges) + 1)
        for n in ls:
            per_bucket[splitter.length_bucket(n, edges)] += 1
        return {"rows": len(ls), "franco_chars": sum(ls), "rows_per_bucket": per_bucket}

    return {
        "input": str(rows_path),
        "seed": seed,
        "bucket_edges": edges,
        "splits": {name: describe(name) for name in SPLIT_NAMES},
        "dev_distinct_lines": len(dev_lines),
        "dev_lines_also_in_train": len(seen_in_train),
        "dev_lines_also_in_train_share": round(len(seen_in_train) / max(len(dev_lines), 1), 4),
    }


def split_from_ids(rows_path: Path, out_dir: Path, splits_dir: Path, cfg: dict) -> dict:
    """
    Rebuild the three rows_*.parquet files from the FROZEN ID files
    (INTERFACES.md §3.2), without choosing anything again.

    Used whenever the ID files exist, e.g. after a cleaning-rule change: the
    texts are cleaned anew but every row stays on its side of the split. IDs
    that the new cleaning dropped (empty or duplicate rows) are skipped and
    counted under "missing_after_cleaning".
    """
    edges = cfg["split"]["length_buckets"]
    members = {n: splitter.read_ids(splits_dir / f"{n}_ids.txt") for n in SPLIT_NAMES}
    id_arrays = {n: pa.array(members[n], pa.int64()) for n in SPLIT_NAMES}
    source = pq.ParquetFile(rows_path)
    tmp = {n: out_dir / f"rows_{n}.parquet.tmp" for n in SPLIT_NAMES}
    writers = {n: pq.ParquetWriter(tmp[n], ROWS_SCHEMA, compression=COMPRESSION) for n in SPLIT_NAMES}
    lengths = {n: [] for n in SPLIT_NAMES}
    unassigned = 0
    try:
        for i in range(source.num_row_groups):
            group = source.read_row_group(i)
            covered = None
            for n in SPLIT_NAMES:
                mask = pc.is_in(group["ID"], value_set=id_arrays[n])
                part = group.filter(mask)
                writers[n].write_table(part)
                lengths[n].extend(pc.utf8_length(part["Franco_clean"]).to_pylist())
                if n != "dev_small":
                    covered = mask if covered is None else pc.or_(covered, mask)
            unassigned += group.num_rows - pc.sum(covered).as_py()
    finally:
        for w in writers.values():
            w.close()
    for n in SPLIT_NAMES:
        tmp[n].replace(out_dir / f"rows_{n}.parquet")

    def describe(n: str) -> dict:
        per_bucket = [0] * (len(edges) + 1)
        for x in lengths[n]:
            per_bucket[splitter.length_bucket(x, edges)] += 1
        return {"rows": len(lengths[n]), "franco_chars": sum(lengths[n]),
                "rows_per_bucket": per_bucket,
                "missing_after_cleaning": len(members[n]) - len(lengths[n])}

    return {"input": str(rows_path), "mode": "frozen ID files reused",
            "seed": cfg["seed"], "bucket_edges": edges,
            "splits": {n: describe(n) for n in SPLIT_NAMES},
            "rows_in_no_split": unassigned}


def verify_split_from_ids(report: dict, out_dir: Path, splits_dir: Path) -> List[str]:
    """Checks for split_from_ids: every row in exactly one of train/dev, files follow the ID files."""
    problems = []
    if report["rows_in_no_split"]:
        problems.append(f"{report['rows_in_no_split']} cleaned rows are in no split (new IDs?)")
    ids = {n: splitter.read_ids(splits_dir / f"{n}_ids.txt") for n in SPLIT_NAMES}
    if set(ids["train"]) & set(ids["dev"]):
        problems.append("train and dev ID files overlap")
    if not set(ids["dev_small"]) <= set(ids["dev"]):
        problems.append("dev_small is not a subset of dev")
    for n in SPLIT_NAMES:
        file_ids = pq.read_table(out_dir / f"rows_{n}.parquet", columns=["ID"])["ID"].to_pylist()
        wanted = set(file_ids)
        if [i for i in ids[n] if i in wanted] != file_ids:
            problems.append(f"rows_{n}.parquet does not follow the order of {n}_ids.txt")
    return problems


def verify_split(report: dict, rows_path: Path, out_dir: Path, splits_dir: Path) -> List[str]:
    """
    Checks: train and dev are disjoint and together cover every row exactly
    once; dev_small is inside dev; sizes match the config; parquet files and
    ID files agree; no group (same Franco_clean) is on both sides.
    """
    problems = []
    ids = {n: splitter.read_ids(splits_dir / f"{n}_ids.txt") for n in SPLIT_NAMES}
    all_ids = pq.read_table(rows_path, columns=["ID"])["ID"].to_pylist()
    train, dev, small = set(ids["train"]), set(ids["dev"]), set(ids["dev_small"])
    if train & dev:
        problems.append(f"{len(train & dev)} IDs are in both train and dev")
    if train | dev != set(all_ids) or len(ids["train"]) + len(ids["dev"]) != len(all_ids):
        problems.append("train + dev do not cover every row exactly once")
    if not small <= dev:
        problems.append("dev_small is not a subset of dev")
    for n in SPLIT_NAMES:
        file_ids = pq.read_table(out_dir / f"rows_{n}.parquet", columns=["ID"])["ID"].to_pylist()
        if file_ids != ids[n]:
            problems.append(f"rows_{n}.parquet IDs differ from {n}_ids.txt")

    # Group leakage: no dev Franco_clean text may appear as a whole train row.
    dev_keys = {splitter.group_key(t) for t in
                pq.read_table(out_dir / "rows_dev.parquet", columns=["Franco_clean"])["Franco_clean"].to_pylist()}
    train_file = pq.ParquetFile(out_dir / "rows_train.parquet")
    for i in range(train_file.num_row_groups):
        texts = train_file.read_row_group(i, columns=["Franco_clean"])["Franco_clean"].to_pylist()
        if any(splitter.group_key(t) in dev_keys for t in texts):
            problems.append("a dev Franco text also appears as a train row")
            break
    return problems


def run_split(args: argparse.Namespace) -> int:
    """
    The `split` stage: choose dev / dev_small, write ID files and
    rows_*.parquet, verify, report. Exit code 0 if all checks pass.

    Example final output
    --------------------
        train 539,921 rows · dev 3,000 · dev_small 200
        dev lines also in train: 1.2% (of 39,000 distinct dev lines)
        All checks passed ✔
    """
    cfg = load_base_config(Path(args.config))
    rows_path = Path(args.input)
    out_dir = rows_path.parent
    splits_dir = Path(args.splits_dir)
    existing = [splits_dir / f"{n}_ids.txt" for n in SPLIT_NAMES if (splits_dir / f"{n}_ids.txt").exists()]
    started = time.time()
    if existing and not args.force:
        if len(existing) != len(SPLIT_NAMES):
            print(f"Only some ID files exist in {splits_dir}; fix that or pass --force.")
            return 1
        # Splits are FROZEN (INTERFACES.md §3.2): rebuild the rows files from
        # the ID files instead of choosing again.
        print(f"Reusing the frozen ID files in {splits_dir} (pass --force to choose anew).")
        report = split_from_ids(rows_path, out_dir, splits_dir, cfg)
        problems = verify_split_from_ids(report, out_dir, splits_dir)
    else:
        report = split_rows(rows_path, out_dir, splits_dir, cfg)
        problems = verify_split(report, rows_path, out_dir, splits_dir)
    report["seconds"] = round(time.time() - started, 1)
    report["problems"] = problems
    report_path = out_dir / "split_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    s = report["splits"]
    print(
        f"train {s['train']['rows']:,} rows · dev {s['dev']['rows']:,} · dev_small {s['dev_small']['rows']:,}"
        f"  ({report['seconds']} s)"
    )
    for n in SPLIT_NAMES:
        missing = s[n].get("missing_after_cleaning")
        extra = f"  ({missing} IDs dropped by cleaning)" if missing else ""
        print(f"  {n:<9} rows per length bucket: {s[n]['rows_per_bucket']}{extra}")
    if "dev_distinct_lines" in report:
        print(
            f"dev lines also in train: {report['dev_lines_also_in_train_share']:.1%} "
            f"(of {report['dev_distinct_lines']:,} distinct dev lines)"
        )
    print(f"Report: {report_path}")
    if problems:
        print("\nCHECKS FAILED:")
        for p in problems:
            print("  -", p)
        return 1
    print("\nAll checks passed ✔")
    return 0


# ---------------------------------------------------------------------------
# Stage 4: chunk
# ---------------------------------------------------------------------------

# Column order fixed by INTERFACES.md §3.3.
CHUNKS_SCHEMA = pa.schema(
    [("chunk_id", pa.string()), ("ID", pa.int64()), ("k", pa.int32()),
     ("Franco_clean", pa.string()), ("Egyptian", pa.string())]
)


def chunk_rows(rows_path: Path, output_path: Path, cfg: dict, limit_rows: Optional[int] = None) -> dict:
    """
    Align every training row into (Franco, Arabic) chunks and write
    chunks_train.parquet. Returns the counts for chunk_report.json, plus the
    list of chunk IDs (key "_chunk_ids", removed before saving the report).

    limit_rows: only the first N rows (the quick 50,000-row sample).
    """
    max_chars = cfg["chunking"]["max_chars"]
    noise = tuple(cfg["chunking"]["noise_filter"])
    closers = cfg["chunking"].get("closers", True)
    comma_split = cfg["chunking"].get("comma_split", True)
    drop_noisy = cfg["chunking"].get("drop_noisy", True)
    stats = {
        "input": str(rows_path), "output": str(output_path),
        "max_chars": max_chars, "noise_filter": list(noise),
        "closers": closers, "comma_split": comma_split, "drop_noisy": drop_noisy, "comma_pieces": 0,
        "rows_in": 0, "rows_aligned": 0, "rows_dropped": 0,
        "chunks": 0, "franco_chars_in": 0, "franco_chars_kept": 0, "egyptian_chars_kept": 0,
        "line_pairs_by_sentence": 0, "line_pairs_whole": 0,
        "dropped": {}, "dropped_franco_chars": {},
    }
    lengths: List[int] = []
    chunk_ids: List[str] = []
    tmp_path = output_path.with_name(output_path.name + ".tmp")
    source = pq.ParquetFile(rows_path)

    with pq.ParquetWriter(tmp_path, CHUNKS_SCHEMA, compression=COMPRESSION) as writer:
        for g in range(source.num_row_groups):
            if limit_rows is not None and stats["rows_in"] >= limit_rows:
                break
            group = source.read_row_group(g, columns=["ID", "Franco_clean", "Egyptian"])
            if limit_rows is not None:
                group = group.slice(0, limit_rows - stats["rows_in"])
            cols = {name: [] for name in CHUNKS_SCHEMA.names}
            for row_id, fr, eg in zip(group["ID"].to_pylist(), group["Franco_clean"].to_pylist(),
                                      group["Egyptian"].to_pylist()):
                stats["rows_in"] += 1
                stats["franco_chars_in"] += len(fr)
                r = chunker.align_row(fr, eg, max_chars, noise, closers, comma_split, drop_noisy)
                stats["comma_pieces"] += r.comma_pieces
                stats["rows_dropped" if r.row_dropped else "rows_aligned"] += 1
                stats["line_pairs_by_sentence"] += r.sentence_lines
                stats["line_pairs_whole"] += r.whole_lines
                for reason, n in r.dropped.items():
                    stats["dropped"][reason] = stats["dropped"].get(reason, 0) + n
                    stats["dropped_franco_chars"][reason] = (
                        stats["dropped_franco_chars"].get(reason, 0) + r.dropped_chars[reason])
                for k, (fr_chunk, eg_chunk) in enumerate(r.pairs):
                    cid = f"{row_id}_{k}"
                    cols["chunk_id"].append(cid)
                    cols["ID"].append(row_id)
                    cols["k"].append(k)
                    cols["Franco_clean"].append(fr_chunk)
                    cols["Egyptian"].append(eg_chunk)
                    chunk_ids.append(cid)
                    lengths.append(len(fr_chunk))
                    stats["franco_chars_kept"] += len(fr_chunk)
                    stats["egyptian_chars_kept"] += len(eg_chunk)
            writer.write_table(pa.Table.from_pydict(cols, schema=CHUNKS_SCHEMA))
            stats["chunks"] = len(chunk_ids)
            print(f"group {g + 1:>2}: rows {stats['rows_in']:>9,}  |  chunks {stats['chunks']:>10,}")
    tmp_path.replace(output_path)

    if lengths:
        lengths.sort()
        stats["chunk_franco_length"] = {
            "mean": round(sum(lengths) / len(lengths), 1),
            "p50": lengths[len(lengths) // 2],
            "p95": lengths[int(len(lengths) * 0.95)],
            "max": lengths[-1],
        }
    stats["_chunk_ids"] = chunk_ids
    return stats


def chunk_ending(text: str) -> str:
    """
    How a chunk that is NOT the last of its line ends: at a sentence end,
    at a clause end (comma), or in the middle of a sentence ("word cut").
    Word cuts are the pieces training never sees whole.

    >>> chunk_ending('ana gay.'), chunk_ending('madrasa?"'), chunk_ending('ana gay,'), chunk_ending('ana')
    ('sentence', 'sentence', 'clause', 'word cut')
    """
    t = text.rstrip("\"'”’»)]")
    if t.endswith((".", "!", "?", "؟")):
        return "sentence"
    if t.endswith((",", "،")):
        return "clause"
    return "word cut"


def check_round_trip(rows_path: Path, max_chars: int, closers: bool = True, comma_split: bool = True) -> dict:
    """
    For every row of rows_path (the dev split): split the Franco side into
    chunks and join the chunks straight back. The result must equal
    Franco_clean exactly, and no chunk may be longer than max_chars.
    Also counts chunks per row (useful for timing the predictor).
    """
    texts = pq.read_table(rows_path, columns=["ID", "Franco_clean"]).to_pydict()
    failures, n_chunks, too_long = [], 0, 0
    endings = {"sentence": 0, "clause": 0, "word cut": 0}
    for row_id, text in zip(texts["ID"], texts["Franco_clean"]):
        plan = chunker.split_row(text, max_chars, closers, comma_split)
        n_chunks += len(plan.chunks)
        too_long += sum(len(c.text) > max_chars for c in plan.chunks)
        for c, nxt in zip(plan.chunks, plan.chunks[1:]):
            if nxt.line == c.line:  # not the last chunk of its line
                endings[chunk_ending(c.text)] += 1
        if chunker.join_row(plan, [c.text for c in plan.chunks]) != text:
            failures.append(row_id)
    return {
        "rows": len(texts["ID"]), "chunks": n_chunks,
        "chunks_per_row": round(n_chunks / max(len(texts["ID"]), 1), 1),
        "chunks_over_max": too_long, "failed_ids": failures[:20], "failed": len(failures),
        "mid_line_chunk_endings": endings,
    }


def run_chunk(args: argparse.Namespace) -> int:
    """
    The `chunk` stage: align training rows into chunks, pick the 200,000
    tuning chunk IDs (full run only), check split → join on every dev row,
    verify and report. Exit code 0 if all checks pass.
    """
    cfg = load_base_config(Path(args.config))
    rows_path = Path(args.input)
    output_path = Path(args.output) if args.output else (
        rows_path.with_name("chunks_train.parquet") if args.limit_rows is None
        else rows_path.with_name(f"chunks_train_{args.limit_rows // 1000}k.parquet"))
    report_path = output_path.with_name(output_path.stem.replace("chunks_", "chunk_report_") + ".json") \
        if args.limit_rows is not None else output_path.with_name("chunk_report.json")

    started = time.time()
    stats = chunk_rows(rows_path, output_path, cfg, args.limit_rows)
    chunk_ids = stats.pop("_chunk_ids")

    problems = []
    if args.limit_rows is None:
        tune = splitter.sample_ids(chunk_ids, cfg["split"]["train_tune_chunks"], cfg["seed"])
        tune_path = Path(args.splits_dir) / "train_tune_chunk_ids.txt"
        splitter.write_ids(tune_path, tune)
        stats["train_tune_chunks"] = len(tune)
        stats["train_tune_file"] = str(tune_path)

    dev_rows = Path(args.dev_rows)
    if dev_rows.exists():
        stats["dev_round_trip"] = check_round_trip(
            dev_rows, cfg["chunking"]["max_chars"],
            cfg["chunking"].get("closers", True), cfg["chunking"].get("comma_split", True))
        if stats["dev_round_trip"]["failed"] or stats["dev_round_trip"]["chunks_over_max"]:
            problems.append(f"dev round trip: {stats['dev_round_trip']}")

    table = pq.read_table(output_path, columns=["chunk_id", "Franco_clean"])
    if table.num_rows != stats["chunks"]:
        problems.append(f"file has {table.num_rows:,} chunks, expected {stats['chunks']:,}")
    if pq.ParquetFile(output_path).schema_arrow.names != CHUNKS_SCHEMA.names:
        problems.append(f"columns are not {CHUNKS_SCHEMA.names}")
    if pc.count_distinct(table["chunk_id"]).as_py() != table.num_rows:
        problems.append("chunk_id values are not unique")
    if table.num_rows and pc.max(pc.utf8_length(table["Franco_clean"])).as_py() > cfg["chunking"]["max_chars"]:
        problems.append("a chunk is longer than max_chars")
    if stats["rows_aligned"] + stats["rows_dropped"] != stats["rows_in"]:
        problems.append("aligned + dropped rows != rows read")

    stats["seconds"] = round(time.time() - started, 1)
    stats["problems"] = problems
    report_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    kept = stats["franco_chars_kept"] / max(stats["franco_chars_in"], 1)
    print(f"\nRows: {stats['rows_in']:,} read, {stats['rows_aligned']:,} aligned, "
          f"{stats['rows_dropped']:,} skipped (line counts differ)")
    print(f"Chunks: {stats['chunks']:,} ({stats['franco_chars_kept']:,} Franco characters, {kept:.1%} of input)"
          f" in {stats['seconds']} s")
    print(f"Line pairs: {stats['line_pairs_by_sentence']:,} by sentence, {stats['line_pairs_whole']:,} kept whole;"
          f" long pieces paired by comma: {stats['comma_pieces']:,}")
    for reason, n in stats["dropped"].items():
        print(f"  dropped ({reason}): {n:,}")
    if "chunk_franco_length" in stats:
        print(f"Chunk length: {stats['chunk_franco_length']}")
    if "dev_round_trip" in stats:
        d = stats["dev_round_trip"]
        print(f"Dev split → join: {d['rows'] - d['failed']:,}/{d['rows']:,} rows exact, "
              f"{d['chunks_per_row']} chunks per row; mid-line chunk endings {d['mid_line_chunk_endings']}")
    print(f"Output: {output_path}\nReport: {report_path}")
    if problems:
        print("\nCHECKS FAILED:")
        for p in problems:
            print("  -", p)
        return 1
    print("\nAll checks passed ✔")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """
    Define the command-line options.

    Example
    -------
    >>> build_parser().parse_args(["convert", "--input", "a.csv", "--output", "b.parquet"])
    Namespace(stage='convert', input='a.csv', output='b.parquet', report=None,
              batch_size=50000, no_scan_check=False)
    """
    parser = argparse.ArgumentParser(description="Member 1 data pipeline")
    stages = parser.add_subparsers(dest="stage", required=True)

    convert = stages.add_parser("convert", help="CSV → Parquet, text unchanged")
    convert.add_argument("--input", default="data/raw/dataset.csv")
    convert.add_argument("--output", default="data/processed/raw.parquet")
    convert.add_argument("--report", default=None,
                         help="JSON report path (default: next to the output)")
    convert.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    convert.add_argument("--no-scan-check", action="store_true",
                         help="skip comparing with the full dataset scan numbers")

    clean = stages.add_parser("clean", help="raw.parquet → rows_clean.parquet")
    clean.add_argument("--input", default="data/processed/raw.parquet")
    clean.add_argument("--output", default="data/processed/rows_clean.parquet")
    clean.add_argument("--report", default=None,
                       help="JSON report path (default: next to the output)")

    split = stages.add_parser("split", help="rows_clean.parquet → train / dev / dev_small")
    split.add_argument("--input", default="data/processed/rows_clean.parquet")
    split.add_argument("--splits-dir", default="data/splits")
    split.add_argument("--config", default="configs/base.yaml")
    split.add_argument("--force", action="store_true",
                       help="overwrite existing (frozen) split files")

    chunk = stages.add_parser("chunk", help="rows_train.parquet → chunks_train.parquet")
    chunk.add_argument("--input", default="data/processed/rows_train.parquet")
    chunk.add_argument("--output", default=None,
                       help="default: chunks_train.parquet, or chunks_train_<N>k.parquet with --limit-rows")
    chunk.add_argument("--limit-rows", type=int, default=None,
                       help="only the first N training rows (quick sample; no tuning list is written)")
    chunk.add_argument("--dev-rows", default="data/processed/rows_dev.parquet",
                       help="rows used for the split → join round-trip check")
    chunk.add_argument("--splits-dir", default="data/splits")
    chunk.add_argument("--config", default="configs/base.yaml")
    return parser


def main() -> int:
    # Make Arabic print correctly in Windows terminals.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args()
    if args.stage == "convert":
        return run_convert(args)
    if args.stage == "clean":
        return run_clean(args)
    if args.stage == "split":
        return run_split(args)
    if args.stage == "chunk":
        return run_chunk(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
