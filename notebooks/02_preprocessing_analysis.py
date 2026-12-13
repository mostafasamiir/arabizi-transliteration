# %% [markdown]
# # 02 · Preprocessing and chunking analysis (Member 1)
#
# What every pipeline stage did to the data, and why the chunks look the way
# they do. Companion to `01_eda` (which looks at the raw data).
#
# * **Inputs:** the stage reports in `data/processed/*_report.json`,
#   `raw.parquet`, `rows_train.parquet`, `rows_dev.parquet` and
#   `chunks_train_50k.parquet` (Kaggle dataset version 2).
# * **Outputs:** figures in `docs/figures/prep_*.png`, numbers in
#   `experiments/preprocessing_summary.json` (both used by the report).
#
# Sections: 1 the pipeline in numbers · 2 cleaning, rule by rule ·
# 3 frozen splits · 4 training chunks · 5 the chunking fixes, measured ·
# 6 dev: split → join · 7 summary.

# %%
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import preprocess  # noqa: E402  (the pipeline stages, for chunk_ending and check_round_trip)
from src.preprocessing import chunker  # noqa: E402
from src.preprocessing.cleaner import clean_egyptian, clean_franco  # noqa: E402
from src.preprocessing.noise import remove_copied_words  # noqa: E402

DATA = ROOT / "data" / "processed"
FIG = ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 160, "display.max_colwidth", 110)
report = {name: json.loads((DATA / f"{name}_report.json").read_text(encoding="utf-8"))
          for name in ("conversion", "clean", "split", "chunk")}
summary = {}

# %% [markdown]
# ## 1 · The pipeline in numbers
#
# `convert` → `clean` → `split` → `chunk`, run with `scripts/preprocess.py`.
# Each stage writes a report and checks its own output (all checks passed).

# %%
clean, split, chunk = report["clean"], report["split"], report["chunk"]
drops = {k: len(v) for k, v in clean["dropped"].items()}
stages = pd.DataFrame([
    ("raw rows (CSV → Parquet)", clean["rows_in"], ""),
    ("after cleaning", clean["rows_kept"], ", ".join(f"{v:,} {k}" for k, v in drops.items())),
    ("train rows", split["splits"]["train"]["rows"], "frozen ID files reused"),
    ("dev rows", split["splits"]["dev"]["rows"], f"{split['splits']['dev']['missing_after_cleaning']} frozen dev IDs dropped by cleaning"),
    ("train rows aligned for chunks", chunk["rows_aligned"], f"{chunk['rows_dropped']:,} rows: line counts differ"),
    ("training chunks", chunk["chunks"], f"at most {chunk['max_chars']} Franco characters each"),
], columns=["stage", "count", "note"])
print(stages.to_string(index=False, formatters={"count": "{:,}".format}))
summary["rows_raw"] = clean["rows_in"]
summary["rows_clean"] = clean["rows_kept"]
summary["clean_dropped"] = drops
summary["rows_train"] = split["splits"]["train"]["rows"]
summary["rows_dev"] = split["splits"]["dev"]["rows"]
summary["rows_dev_small"] = split["splits"]["dev_small"]["rows"]
summary["chunks"] = chunk["chunks"]

# %% [markdown]
# **Where the Franco characters go.** From the raw text to the training
# chunks, step by step. Most of the loss is whole rows whose two sides do not
# have the same number of lines: they cannot be aligned safely, so they are
# not used for training (they would still be predicted normally).

# %%
fr_raw = clean["franco_chars_raw"]
fr_clean = fr_raw - clean["franco_chars_removed"]
fr_train = chunk["franco_chars_in"]
lost = chunk["dropped_franco_chars"]
funnel = [("raw Franco", fr_raw), ("after cleaning", fr_clean), ("train split", fr_train)]
left = fr_train
for reason in ("line counts differ", "foreign word left", "piece over max_chars",
               "number written as words", "length ratio outside noise range",
               "piece without letters on one side"):
    left -= lost.get(reason, 0)
    funnel.append((f"− {reason}", left))
# What is left over: the spaces and line breaks between the pieces, which a
# chunk does not need (chunks of one line are rejoined with one space).
funnel.append(("− spaces / line breaks between pieces", chunk["franco_chars_kept"]))
funnel = pd.DataFrame(funnel, columns=["step", "Franco characters"])
funnel["share of train"] = funnel["Franco characters"] / fr_train
print(funnel.to_string(index=False, formatters={"Franco characters": "{:,}".format,
                                                "share of train": "{:.1%}".format}))
print(f"\nChunks keep {chunk['franco_chars_kept']:,} characters = "
      f"{chunk['franco_chars_kept'] / fr_train:.1%} of the train split")
summary["franco_kept_share_of_train"] = round(chunk["franco_chars_kept"] / fr_train, 4)
summary["franco_chars_dropped_by_reason"] = lost

# %%
fig, ax = plt.subplots(figsize=(8, 3.8))
reasons = sorted(lost.items(), key=lambda kv: kv[1])
ax.barh([r for r, _ in reasons], [v / fr_train * 100 for _, v in reasons], color="#C44E52")
for i, (_, v) in enumerate(reasons):
    ax.text(v / fr_train * 100 + 0.2, i, f"{v / fr_train:.2%}", va="center", fontsize=8)
ax.set(xlabel="% of train-split Franco characters", title="Why training text is not turned into chunks")
fig.tight_layout()
fig.savefig(FIG / "prep_drop_reasons.png", dpi=150)
plt.show()

# %% [markdown]
# ## 2 · Cleaning, rule by rule
#
# The rules are in `INTERFACES.md` §4. P1–P6 change one text at a time
# (`clean_franco`, `clean_egyptian`); P7 needs both texts of a row
# (`noise.remove_copied_words`). One real example of each, taken from the
# first 50,000 raw rows.

# %%
raw = pq.ParquetFile(DATA / "raw.parquet").read_row_group(0).to_pydict()
INVISIBLE = {chr(c) for c in (0x200B, 0x200E, 0x200F, 0x202A, 0x202B, 0x202C, 0x202D, 0x202E, 0xFEFF)}
CURLY = {chr(0x2019), chr(0x2018), "`", chr(0xB4)}


def window(text, i, width=40):
    return text[max(0, i - width):i + width].replace("\n", " ⏎ ")


def find(pred, col):
    for rid, fr, eg in zip(raw["ID"], raw["Franco"], raw["Egyptian"]):
        text = fr if col == "Franco" else eg
        i = pred(text)
        if i is not None and i >= 0:
            return rid, fr, eg, i
    return None


def first_index(chars):
    return lambda t: next((k for k, ch in enumerate(t) if ch in chars), None)


examples = []
for rule, col, pred, fn in [
    ("P1 invisible marks", "Franco", first_index(INVISIBLE), clean_franco),
    ("P2 curly apostrophe", "Franco", first_index(CURLY), clean_franco),
    ("P3 tabs / repeated spaces", "Franco", lambda t: t.find("  ") if "  " in t else None, clean_franco),
    ("P6 digits", "Egyptian", lambda t: next((k for k, ch in enumerate(t) if ch.isascii() and ch.isdigit()), None), clean_egyptian),
]:
    hit = find(pred, col)
    if hit:
        rid, fr, eg, i = hit
        before = fr if col == "Franco" else eg
        after = fn(before)
        examples.append((rule, rid, repr(window(before, i)), repr(window(after, max(0, i - 2)))))
from src.preprocessing.cleaner import EMOJI  # noqa: E402
hit = find(lambda t: (m.start() if (m := EMOJI.search(t)) else None), "Franco")
if hit:
    rid, fr, eg, i = hit
    examples.append(("P5 emoji", rid, repr(window(fr, i)), repr(window(clean_franco(fr), max(0, i - 2)))))
for rid, fr, eg in zip(raw["ID"], raw["Franco"], raw["Egyptian"]):
    f, e = clean_franco(fr), clean_egyptian(eg)
    f2, e2, s = remove_copied_words(f, e)
    if s.removed and len(f) < 1500:
        line_f = next(l for l, l2 in zip(f.split("\n"), f2.split("\n")) if l != l2)
        line_f2 = next(l2 for l, l2 in zip(f.split("\n"), f2.split("\n")) if l != l2)
        examples.append(("P7 copied word (Franco side)", rid, repr(line_f[:90]), repr(line_f2[:90])))
        break
ex = pd.DataFrame(examples, columns=["rule", "ID", "before", "after"])
for _, r in ex.iterrows():
    print(f"{r.rule}  (ID {r.ID})\n   before: {r.before}\n   after:  {r.after}\n")

# %%
changed = pd.DataFrame([
    ("Franco", clean["franco_rows_changed"], clean["franco_chars_removed"], clean["franco_chars_raw"]),
    ("Arabic", clean["egyptian_rows_changed"], clean["egyptian_chars_removed"], clean["egyptian_chars_raw"]),
], columns=["side", "rows changed", "characters removed", "characters raw"])
changed["share removed"] = changed["characters removed"] / changed["characters raw"]
print(changed.to_string(index=False, formatters={"rows changed": "{:,}".format,
                                                 "characters removed": "{:,}".format,
                                                 "characters raw": "{:,}".format,
                                                 "share removed": "{:.2%}".format}))
print(f"\nP7: {clean['copied_words_removed']:,} copied word pairs removed in "
      f"{clean['rows_with_copied_words']:,} rows; still holding a foreign word: "
      f"{clean['rows_franco_foreign_left']:,} Franco rows, {clean['rows_egyptian_foreign_left']:,} Arabic rows "
      f"(their sentences are dropped at the chunk stage)")
summary["copied_word_pairs_removed"] = clean["copied_words_removed"]
summary["rows_with_copied_words"] = clean["rows_with_copied_words"]

# %% [markdown]
# ## 3 · Frozen splits
#
# Dev (3,000 rows) and dev_small (200 rows) were drawn once from four length
# buckets with seed 42, keeping rows with identical Franco text on the same
# side. Later cleaning changes never re-draw them: the rows files are rebuilt
# from the frozen ID files, and IDs that cleaning drops are skipped.

# %%
edges = split["bucket_edges"]
labels = [f"< {edges[0]:,}", f"{edges[0]:,}–{edges[1]:,}", f"{edges[1]:,}–{edges[2]:,}", f"≥ {edges[2]:,}"]
buckets = pd.DataFrame({name: split["splits"][name]["rows_per_bucket"] for name in ("train", "dev", "dev_small")},
                       index=labels)
shares = buckets / buckets.sum()
print(pd.concat({"rows": buckets, "share": shares.round(3)}, axis=1).to_string())
print("\nIDs dropped by cleaning:", {n: split["splits"][n]["missing_after_cleaning"] for n in ("train", "dev", "dev_small")})
summary["rows_per_bucket"] = {n: split["splits"][n]["rows_per_bucket"] for n in ("train", "dev", "dev_small")}

# %% [markdown]
# ## 4 · Training chunks
#
# Measured on `chunks_train_50k.parquet` (the chunks of the first 50,000
# training rows, same rules as the full pool).

# %%
chunks = pq.read_table(DATA / "chunks_train_50k.parquet").to_pandas()
chunks["fr_len"] = chunks.Franco_clean.str.len()
chunks["eg_len"] = chunks.Egyptian.str.len()
chunks["ratio"] = chunks.eg_len / chunks.fr_len
per_row = chunks.groupby("ID").size()
print(f"{len(chunks):,} chunks from {per_row.size:,} aligned rows; "
      f"{per_row.median():.0f} chunks per row (median), {per_row.mean():.1f} mean")
print(chunks[["fr_len", "eg_len", "ratio"]].describe(percentiles=[.05, .5, .95]).round(2).to_string())
print(f"\nLine pairs: {chunk['line_pairs_by_sentence']:,} paired sentence by sentence, "
      f"{chunk['line_pairs_whole']:,} kept whole (sentence counts differed) → "
      f"{chunk['line_pairs_by_sentence'] / (chunk['line_pairs_by_sentence'] + chunk['line_pairs_whole']):.1%} by sentence; "
      f"{chunk['comma_pieces']:,} long sentences paired clause by clause")
summary["chunk_franco_length"] = chunk["chunk_franco_length"]
summary["chunks_per_row_median"] = float(per_row.median())
summary["line_pairs_by_sentence_share"] = round(
    chunk["line_pairs_by_sentence"] / (chunk["line_pairs_by_sentence"] + chunk["line_pairs_whole"]), 4)

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].hist(chunks.fr_len, bins=64, color="#4C72B0")
axes[0].set(xlabel="Franco characters per chunk", ylabel="chunks", title="Chunks are packed up to 256 characters")
axes[1].hist(chunks.ratio, bins=60, color="#55A868")
axes[1].axvline(0.6, color="black", ls="--", lw=1)
axes[1].axvline(1.2, color="black", ls="--", lw=1)
axes[1].set(xlabel="Arabic ÷ Franco length per chunk", title="Kept chunks lie inside the 0.6–1.2 noise filter")
fig.tight_layout()
fig.savefig(FIG / "prep_chunk_lengths.png", dpi=150)
plt.show()

# %% [markdown]
# ## 5 · The chunking fixes, measured
#
# Two rules were added to the first chunker (PR #4): sentences also end
# after closing quotes or brackets (`madrasa?" "sa7`), and over-long
# sentences are cut, and paired, at commas before falling back to word
# boundaries. Here both versions run on the same 20,000 training rows.

# %%
rows = pq.ParquetFile(DATA / "rows_train.parquet").read_row_group(0, columns=["Franco_clean", "Egyptian"]).to_pydict()
fr_rows, eg_rows = rows["Franco_clean"][:20000], rows["Egyptian"][:20000]


def run(closers, comma_split):
    kept = total = too_long = 0
    for fr, eg in zip(fr_rows, eg_rows):
        r = chunker.align_row(fr, eg, closers=closers, comma_split=comma_split)
        total += len(fr)
        kept += sum(len(f) for f, _ in r.pairs)
        too_long += r.dropped_chars.get(chunker.DROP_TOO_LONG, 0)
    return kept / total, too_long / total


fixes = pd.DataFrame(
    [("first chunker", *run(False, False)), ("+ closing quotes", *run(True, False)), ("+ commas (current)", *run(True, True))],
    columns=["rules", "Franco characters kept", "dropped as too long"],
)
print(fixes.to_string(index=False, formatters={"Franco characters kept": "{:.1%}".format,
                                               "dropped as too long": "{:.2%}".format}))
summary["chunking_fixes"] = {r: {"kept": round(k, 4), "too_long": round(t, 4)} for r, k, t in fixes.itertuples(index=False)}

# %% [markdown]
# ## 6 · Dev: split → join
#
# Dev and test rows are cut on the Franco side only and the model outputs are
# joined back with `join_row`. Joining the Franco chunks themselves must give
# the cleaned row back exactly, spaces and line breaks included (CER counts
# them, Project FAQ Q4). Chunk endings inside a line show where a chunk had
# to stop: at a sentence end (best), at a comma, or between two words (worst:
# the model loses the context on both sides of the cut).

# %%
rt = preprocess.check_round_trip(DATA / "rows_dev.parquet", 256, True, True)
old = preprocess.check_round_trip(DATA / "rows_dev.parquet", 256, False, False)
print(f"Round trip: {rt['rows'] - rt['failed']:,} / {rt['rows']:,} dev rows exact; "
      f"{rt['chunks']:,} chunks, {rt['chunks_per_row']} per row, {rt['chunks_over_max']} over 256")


def endings(d):
    e = d["mid_line_chunk_endings"]
    n = sum(e.values())
    return {k: v / n for k, v in e.items()}


ends = pd.DataFrame({"first chunker": endings(old), "current": endings(rt)}).T
print("\nWhere a chunk ends when the line continues:")
print(ends.to_string(float_format="{:.1%}".format))
summary["dev_round_trip_exact"] = f"{rt['rows'] - rt['failed']}/{rt['rows']}"
summary["dev_chunk_endings"] = {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in ends.T.to_dict().items()}

# %% [markdown]
# ## 7 · Summary
#
# | Step | Result |
# | :-- | :-- |
# | Cleaning | 542,947 → 524,472 rows (18,446 with Arabic text in the Franco column, 13 empty, 16 duplicates); 7.16M copied foreign word pairs removed; Arabic-side digits Arabic-Indic; emoji removed |
# | Splits | Frozen: 521,571 train / 2,901 dev / 188 dev_small rows, same length-bucket balance |
# | Chunks | 6.52M chunks, 926M Franco characters (77.5% of the train split); 99% of line pairs aligned sentence by sentence |
# | Biggest loss | Rows whose line counts differ (≈19% of train characters), not used for training |
# | Fixes | Comma splitting keeps 5 points more Franco text (72.1% → 77.2% on 20k rows) and cuts far fewer chunks between words (10.3% → 1.1% of dev chunk endings); long sentences now end at a comma instead |
# | Dev | Every row joins back exactly |

# %%
out = ROOT / "experiments" / "preprocessing_summary.json"
out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Saved {out.relative_to(ROOT)} and {len(list(FIG.glob('prep_*.png')))} figures in {FIG.relative_to(ROOT)}")
