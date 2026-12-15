"""
Reading the project's CSV files (dataset.csv and test.csv) safely, in batches.

Why this file exists
--------------------
dataset.csv is 3.25 GB and has three traps (see INTERFACES.md §1 and §3.1):

1. It starts with a byte-order mark (BOM). Read with plain "utf-8", the first
   column would be called "\\ufeffID" instead of "ID".
2. 97% of rows contain line breaks *inside* the quoted text, for example:

       1,"n2l w t7weel el ta2a
       by7sl n2l el ta2a ...","نقل وتحويل الطاقة
       بيحصل نقل الطاقة ..."

   That is ONE row spread over several physical lines.
3. Rows are long (up to ~6,800 characters), longer than Python's default
   CSV field-size limit.

Every part of the project that reads these CSVs (scripts/preprocess.py now,
Member 4's scripts/predict.py on test day) MUST use read_batches() so the
files are always parsed the same way.

Why the built-in csv module and not pandas
------------------------------------------
pandas turns text such as "NA", "null" or "None" into missing values by
default, which would silently delete rows. The csv module keeps every value
as the exact text it read, and lets us report broken rows instead of
skipping them.

The flow
--------
    dataset.csv ──► read_batches() ──► Batch(ids, franco, egyptian)  (50,000 rows)
                         │          ──► Batch(...)                   (next 50,000)
                         │          ──► ...
                         └──► bad_rows list (rows that could not be read)
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, List, Optional

# Rows are read in groups of this size, so the 3.25 GB file never sits in
# memory at once. 50,000 rows ≈ 200-300 MB of text.
BATCH_SIZE = 50_000

# Python's default limit is 131,072 characters per field. Our longest field is
# about 6,800 characters, but we raise the limit a lot so no real row can ever
# hit it. (2**31 - 1 is the largest value that works on Windows.)
FIELD_SIZE_LIMIT = 2**31 - 1

# The two header layouts the project uses.
TRAIN_HEADER = ["ID", "Franco", "Egyptian"]  # dataset.csv
TEST_HEADER = ["ID", "Franco"]               # test.csv (no answers)

# How many characters of a broken row we keep in the report, so a human can
# look at it without the report becoming huge.
PREVIEW_CHARS = 120


@dataclass
class BadRow:
    """
    One row that could not be read and was therefore NOT written.

    Attributes
    ----------
    line : int
        The physical line in the CSV file where the row starts (1 = header).
    reason : str
        Why the row was rejected.
    preview : str
        The first characters of the raw row, for a human to look at.

    Example
    -------
    >>> BadRow(line=48213, reason="expected 3 fields, found 2",
    ...        preview="40117,ana mesh 3aref")
    BadRow(line=48213, reason='expected 3 fields, found 2', preview='40117,ana mesh 3aref')
    """

    line: int
    reason: str
    preview: str


@dataclass
class Batch:
    """
    A group of consecutive valid rows, stored column by column.

    Column-by-column storage (three lists) is exactly what Parquet wants, so
    the writer can turn a Batch into a table without any reshaping.

    Attributes
    ----------
    ids : list of int
    franco : list of str
        The Franco text exactly as it appears in the file (line breaks kept).
    egyptian : list of str, or None
        The Arabic text, or None when reading test.csv (it has no answers).

    Example
    -------
    >>> b = Batch(ids=[1, 2], franco=["ana 3ayza", "enta fein?"],
    ...           egyptian=["أنا عايزة", "أنت فين؟"])
    >>> len(b)
    2
    """

    ids: List[int | str] = field(default_factory=list)
    franco: List[str] = field(default_factory=list)
    egyptian: Optional[List[str]] = field(default_factory=list)

    def __len__(self) -> int:
        """Number of rows in the batch. Example: a full batch → 50000."""
        return len(self.ids)


def detect_layout(header: List[str]) -> bool:
    """
    Check the header row and tell whether the file contains the Arabic answers.

    Parameters
    ----------
    header : list of str
        The first row of the CSV, as returned by csv.reader.

    Returns
    -------
    bool
        True for dataset.csv (has "Egyptian"), False for test.csv.

    Raises
    ------
    ValueError
        If the header is neither of the two expected layouts. Better to stop
        immediately than to silently read the wrong columns.

    Examples
    --------
    >>> detect_layout(["ID", "Franco", "Egyptian"])
    True
    >>> detect_layout(["ID", "Franco"])
    False
    >>> detect_layout(["id", "franco"])          # the competition's testset.csv
    False
    >>> detect_layout(["id", "text"])  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ValueError: Unexpected CSV header ['id', 'text']; expected ...
    """
    # Strip spaces around names (" Franco" → "Franco") and ignore letter case:
    # the competition's testset.csv may write "id, franco".
    cleaned = [name.strip().lower() for name in header]
    if cleaned == [n.lower() for n in TRAIN_HEADER]:
        return True
    if cleaned == [n.lower() for n in TEST_HEADER]:
        return False
    raise ValueError(
        f"Unexpected CSV header {header!r}; expected {TRAIN_HEADER} or {TEST_HEADER}"
    )


def parse_row(
    row: List[str], n_fields: int, start_line: int, numeric_id: bool = True
) -> "tuple[Optional[list], Optional[BadRow]]":
    """
    Validate one CSV row and turn its ID into an integer.

    Exactly one of the two returned values is None:
    - a good row returns (values, None)
    - a broken row returns (None, BadRow)

    Parameters
    ----------
    row : list of str
        The fields of one row, as returned by csv.reader.
    n_fields : int
        3 for dataset.csv, 2 for test.csv.
    start_line : int
        Physical line where this row starts, used only for the report.

    Returns
    -------
    (list or None, BadRow or None)

    Examples
    --------
    A normal row (the Franco text contains a line break, which is fine):

    >>> parse_row(["7", "ana\\nhena", "أنا\\nهنا"], 3, 20)
    ([7, 'ana\\nhena', 'أنا\\nهنا'], None)

    A row with a missing field:

    >>> parse_row(["8", "ana bas"], 3, 25)
    (None, BadRow(line=25, reason='expected 3 fields, found 2', preview='8,ana bas'))

    A row whose ID is not a number:

    >>> parse_row(["x9", "a", "ب"], 3, 30)
    (None, BadRow(line=30, reason="ID is not an integer: 'x9'", preview='x9,a,ب'))

    Note: rows with EMPTY text are valid here. Dropping them is the cleaning
    step's job, so the conversion never loses data on its own.
    """
    if len(row) != n_fields:
        return None, BadRow(
            line=start_line,
            reason=f"expected {n_fields} fields, found {len(row)}",
            preview=",".join(row)[:PREVIEW_CHARS],
        )
    if not numeric_id:  # competition IDs: any nonempty text, kept as written
        if not row[0].strip():
            return None, BadRow(line=start_line, reason="empty ID",
                                preview=",".join(row)[:PREVIEW_CHARS])
        return list(row), None
    try:
        row_id = int(row[0])
    except ValueError:
        return None, BadRow(
            line=start_line,
            reason=f"ID is not an integer: {row[0]!r}",
            preview=",".join(row)[:PREVIEW_CHARS],
        )
    # Keep the text EXACTLY as read: no strip(), no cleaning.
    return [row_id, *row[1:]], None


def read_batches(
    path: "str | Path",
    batch_size: int = BATCH_SIZE,
    bad_rows: Optional[List[BadRow]] = None,
    *,
    preserve_ids: bool = False,
) -> Iterator[Batch]:
    """
    Read a Franco CSV file and yield its valid rows in batches.

    This is a generator: it reads only one batch at a time, hands it to the
    caller, and continues reading when the caller asks for the next one. So
    memory use stays at one batch no matter how big the file is.

    Parameters
    ----------
    path : str or Path
        dataset.csv or test.csv.
    batch_size : int, default 50,000
        Rows per batch. The last batch is usually smaller.
    bad_rows : list, optional
        If given, every rejected row is appended to it as a BadRow, so the
        caller can report them. Blank physical lines are also recorded.
    preserve_ids : bool
        Keep the original spelling of numeric competition IDs, including leading zeros.

    Yields
    ------
    Batch
        For dataset.csv: ids, franco and egyptian are filled.
        For test.csv: egyptian is None.

    Raises
    ------
    ValueError
        If the header is not one of the expected layouts.

    Example
    -------
    >>> problems = []
    >>> for batch in read_batches("data/raw/dataset.csv", bad_rows=problems):
    ...     print(len(batch), batch.ids[0], batch.ids[-1])
    50000 1 50000          # first batch: rows with ID 1 … 50,000
    50000 50001 100000     # second batch
    ...
    42947 500001 542947    # last batch is smaller
    >>> len(problems)
    0                      # (or the number of rows that could not be read)
    """
    # Allow very long fields (see FIELD_SIZE_LIMIT above).
    csv.field_size_limit(FIELD_SIZE_LIMIT)

    # encoding="utf-8-sig": removes the BOM at the start of the file.
    # newline="": REQUIRED by the csv module so that line breaks inside quoted
    #             fields stay part of the text instead of ending the row.
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, strict=preserve_ids)

        header = next(reader, [])
        # header → ['ID', 'Franco', 'Egyptian']
        has_target = detect_layout(header)
        n_fields = 3 if has_target else 2

        batch = Batch(egyptian=[] if has_target else None)

        # reader.line_num = number of physical lines read so far. A row that
        # spans lines 2-14 leaves line_num at 14, so the NEXT row starts at 15.
        next_row_start = reader.line_num + 1

        while True:
            try:
                row = next(reader)
            except StopIteration:
                break
            except csv.Error as error:  # strict mode: report where, not just what
                raise ValueError(f"Malformed CSV at line {reader.line_num}: {error}") from error
            start_line = next_row_start
            next_row_start = reader.line_num + 1

            # csv.reader returns [] for a completely blank physical line.
            if not row:
                if bad_rows is not None:
                    bad_rows.append(BadRow(start_line, "blank line", ""))
                continue

            values, problem = parse_row(row, n_fields, start_line, numeric_id=not preserve_ids)
            if problem is not None:
                if bad_rows is not None:
                    bad_rows.append(problem)
                continue

            # values → [1, 'n2l w t7weel el ta2a\nby7sl ...', 'نقل وتحويل الطاقة\n...']
            batch.ids.append(row[0] if preserve_ids else values[0])
            batch.franco.append(values[1])
            if has_target:
                batch.egyptian.append(values[2])

            if len(batch) == batch_size:
                yield batch
                batch = Batch(egyptian=[] if has_target else None)

        # Whatever is left after the loop is the last, smaller batch.
        if len(batch) > 0:
            yield batch
