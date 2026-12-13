# %% [markdown]
# # 01 · Exploratory Data Analysis (Member 1)
#
# What the raw data looks like **before** cleaning, and every kind of noise we
# found, grouped and measured (course note 6: "cluster the similar ones
# together, and see how much each cluster contributes to the overall data").
#
# * **Input:** `data/processed/raw.parquet` (the CSV converted unchanged; no
#   cleaning yet).
# * **Sample:** a fixed random 10% of rows (seed 42), so the notebook runs in a
#   few minutes. Full-data counts from the pipeline reports are shown next to
#   the sample estimates where they exist.
# * **Outputs:** figures in `docs/figures/eda_*.png`, numbers in
#   `experiments/eda_summary.json` (both used by the report).
#
# Sections: 1 size and structure · 2 alignment · 3 the Franco alphabet ·
# 4 the Arabic side · 5 special cases (clusters) · 6 decisions.

# %%
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT))
from src.preprocessing.cleaner import EMOJI, clean_egyptian, clean_franco  # noqa: E402
from src.preprocessing.noise import (  # noqa: E402
    ARABIC_LETTER, LATIN_LETTER, MOSTLY_ARABIC, arabic_share, noise_reason, remove_copied_words,
)

DATA = ROOT / "data" / "processed"
FIG = ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SEED, SHARE = 42, 0.10
pd.set_option("display.width", 160, "display.max_colwidth", 90)
summary = {"sample_share": SHARE, "seed": SEED}

# %%
# Load a fixed 10% random sample of the raw rows, one row group at a time.
source = pq.ParquetFile(DATA / "raw.parquet")
rng = random.Random(SEED)
rows = []
for g in range(source.num_row_groups):
    t = source.read_row_group(g).to_pydict()
    for i, fr, eg in zip(t["ID"], t["Franco"], t["Egyptian"]):
        if rng.random() < SHARE:
            rows.append((i, fr or "", eg or ""))
df = pd.DataFrame(rows, columns=["ID", "Franco", "Egyptian"])
N_ALL = source.metadata.num_rows
summary["rows_total"] = N_ALL
summary["rows_sample"] = len(df)
print(f"{N_ALL:,} rows in the dataset; sample of {len(df):,} rows")

# %% [markdown]
# ## 1 · Size and structure
#
# Each row is a **document**, not a sentence: thousands of characters spread
# over many lines. That is why rows are cut into chunks of at most 256
# characters for training (`INTERFACES.md` §3.4).

# %%
def lines(text):
    return text.split("\n")

df["fr_chars"] = df.Franco.str.len()
df["eg_chars"] = df.Egyptian.str.len()
df["fr_lines"] = df.Franco.map(lambda t: len(lines(t)))
df["fr_nonempty"] = df.Franco.map(lambda t: sum(1 for l in lines(t) if l.strip()))
df["eg_nonempty"] = df.Egyptian.map(lambda t: sum(1 for l in lines(t) if l.strip()))
df["fr_words"] = df.Franco.map(lambda t: len(t.split()))

q = [0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
size = df[["fr_chars", "eg_chars", "fr_lines", "fr_nonempty", "fr_words"]].quantile(q).round(0)
size.loc["mean"] = df[["fr_chars", "eg_chars", "fr_lines", "fr_nonempty", "fr_words"]].mean().round(0)
print(size.astype(int).to_string())
empty_line_share = 1 - df.fr_nonempty.sum() / df.fr_lines.sum()
print(f"\nEmpty lines: {empty_line_share:.1%} of all Franco lines")
summary["franco_chars_quantiles"] = {str(k): int(v) for k, v in df.fr_chars.quantile(q).items()}
summary["franco_chars_median"] = int(df.fr_chars.median())
summary["franco_lines_median"] = int(df.fr_lines.median())
summary["empty_line_share"] = round(float(empty_line_share), 4)

# %%
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.hist(df.fr_chars.clip(upper=8000), bins=80, color="#4C72B0")
for edge in (1400, 2000, 3100):
    ax.axvline(edge, color="#C44E52", ls="--", lw=1)
ax.set(xlabel="Franco characters per row (clipped at 8,000)", ylabel="rows (10% sample)",
       title="Row length; dashed lines = the dev length buckets 1,400 / 2,000 / 3,100")
fig.tight_layout()
fig.savefig(FIG / "eda_row_length.png", dpi=150)
plt.show()

# %% [markdown]
# ## 2 · Alignment between the two sides
#
# Training needs pieces that match on both sides. Lines are the natural unit:
# the n-th non-empty Franco line is paired with the n-th non-empty Arabic line,
# but only when both sides have the same number of non-empty lines.

# %%
df["lines_match"] = df.fr_nonempty == df.eg_nonempty
ratio = (df.eg_chars / df.fr_chars.replace(0, np.nan)).dropna()
print(f"Rows with the same number of non-empty lines: {df.lines_match.mean():.1%}")
print(f"Arabic ÷ Franco characters per row: median {ratio.median():.2f}, "
      f"5–95%: {ratio.quantile(.05):.2f}–{ratio.quantile(.95):.2f}")
summary["rows_line_counts_match"] = round(float(df.lines_match.mean()), 4)
summary["length_ratio_median"] = round(float(ratio.median()), 3)

fig, ax = plt.subplots(figsize=(8, 3.5))
ax.hist(ratio.clip(0, 2), bins=100, color="#55A868")
ax.axvspan(0.6, 1.2, color="#55A868", alpha=0.12, label="noise filter keeps 0.6–1.2")
ax.set(xlabel="Arabic ÷ Franco length per row (clipped at 2)", ylabel="rows",
       title="Arabic text is shorter: Arabizi spells out vowels the Arabic script leaves out")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "eda_length_ratio.png", dpi=150)
plt.show()

# %% [markdown]
# ## 3 · The Franco alphabet
#
# Arabizi writes Arabic sounds that have no Latin letter with **digits**
# (`3` = ع, `7` = ح, `2` = ء, `5` = خ …) and sometimes digit + apostrophe
# (`3'` = غ). So digits inside words are letters and must never be removed or
# changed, unlike digits that form a number.

# %%
fr_text = "\n".join(df.Franco)
in_word_digit = re.compile(r"(?<=[A-Za-z'])\d|\d(?=[A-Za-z'])")
digit_letters = Counter(m.group() for m in in_word_digit.finditer(fr_text))
total_letters = sum(1 for ch in fr_text if ch.isalpha() or ch.isdigit())
print("Digits used as letters (inside words), share of all letters:")
for d, c in digit_letters.most_common():
    print(f"  {d}: {c:>9,}  ({c / total_letters:.2%})")
upper_rows = df.Franco.str.contains(r"[A-Z]").mean()
print(f"\nRows with capital letters: {upper_rows:.1%}  (kept: names and English terms)")
elong = df.Franco.str.contains(r"([A-Za-z])\1\1").mean()
print(f"Rows with a letter repeated 3+ times (gedaaan): {elong:.1%}  (kept: the Arabic side often stretches too)")
summary["digit_letters"] = dict(digit_letters.most_common())
summary["rows_with_capitals"] = round(float(upper_rows), 4)
summary["rows_with_elongation"] = round(float(elong), 4)

# %%
fig, ax = plt.subplots(figsize=(6, 3))
ds = [d for d, _ in digit_letters.most_common()]
ax.bar(ds, [digit_letters[d] / total_letters * 100 for d in ds], color="#8172B2")
ax.set(xlabel="digit", ylabel="% of all letters", title="Digits used as letters in Arabizi")
fig.tight_layout()
fig.savefig(FIG / "eda_digit_letters.png", dpi=150)
plt.show()

# %% [markdown]
# ## 4 · The Arabic side
#
# The Arabic target is what the score is computed on, so it is changed as
# little as possible. Spelling variants (alef forms, final yaa) and diacritics
# are kept because the hidden test answers keep them.

# %%
DIACRITICS = "[" + chr(0x064B) + "-" + chr(0x0652) + "]"
ALEF_FORMS = "[" + chr(0x0622) + chr(0x0623) + chr(0x0625) + "]"
eg = df.Egyptian
arabic_side = {
    "rows with diacritics": eg.str.contains(DIACRITICS).mean(),
    "rows with hamza alef forms": eg.str.contains(ALEF_FORMS).mean(),
    "rows with Latin letters": eg.str.contains(r"[A-Za-z]").mean(),
    "rows with digits 0-9": eg.str.contains(r"[0-9]").mean(),
    "rows with Arabic-Indic digits": eg.str.contains("[" + chr(0x0660) + "-" + chr(0x0669) + "]").mean(),
}
for k, v in arabic_side.items():
    print(f"{k:<32} {v:6.1%}")
summary["arabic_side"] = {k: round(float(v), 4) for k, v in arabic_side.items()}

# %% [markdown]
# ## 5 · Special cases, clustered
#
# Every kind of noise found, with its share of rows (and of words where that
# is meaningful), an example, and what the pipeline does with it. The texts
# are cleaned with the shared functions first, so the copied-word check sees
# the same text the pipeline sees.

# %%
df["fr_clean"] = df.Franco.map(clean_franco)
df["eg_clean"] = df.Egyptian.map(clean_egyptian)
df["arabic_share"] = df.Franco.map(lambda t: arabic_share(t))

copies = df.apply(lambda r: remove_copied_words(r.fr_clean, r.eg_clean)[2], axis=1)
df["copied"] = [c.removed for c in copies]
df["fr_left"] = [c.franco_foreign_left for c in copies]
df["eg_left"] = [c.egyptian_foreign_left for c in copies]

INVISIBLE = "[" + "".join(chr(c) for c in (0x200B, 0x200E, 0x200F, 0x202A, 0x202B, 0x202C,
                                            0x202D, 0x202E, 0x2066, 0x2067, 0x2068, 0x2069,
                                            0xFEFF, 0x061C)) + "]"
NUMBER_TOKEN = re.compile(r"(?:^|\s)\d+(?:[.,:/-]\d+)*(?=[\s.,!?;:]|$)")
ANY_DIGIT = re.compile("[0-9" + chr(0x0660) + "-" + chr(0x0669) + "]")
URL = re.compile(r"https?://|www\.|\S+@\S+\.\w+")
mostly_ar = df.arabic_share > MOSTLY_ARABIC
has_ar_fr = df.Franco.map(lambda t: bool(ARABIC_LETTER.search(t)))
has_lat_eg = df.Egyptian.map(lambda t: bool(LATIN_LETTER.search(t)))
mixed_word = df.fr_clean.map(lambda t: any(ARABIC_LETTER.search(w) and LATIN_LETTER.search(w) for w in t.split()))
num_as_words = df.apply(lambda r: bool(NUMBER_TOKEN.search(r.fr_clean)) and not ANY_DIGIT.search(r.eg_clean), axis=1)


def example(mask, col="Franco", width=90):
    hit = df[mask]
    if hit.empty:
        return ""
    r = hit.iloc[0]
    return f"ID {r.ID}: " + r[col].replace("\n", " ⏎ ")[:width]


clusters = [
    ("Franco side mostly Arabic script (>20% of words)", mostly_ar, "Franco",
     "row dropped (P7); 3.4% of rows, the Franco column holds Arabic text"),
    ("Arabic-script words in Franco, copied in the Arabic", ~mostly_ar & (df.copied > 0) & has_ar_fr, "Franco",
     "word removed from both sides (P7)"),
    ("Half-Latin half-Arabic broken words in Franco", ~mostly_ar & mixed_word, "fr_clean",
     "sentence pair dropped in training (chunk stage)"),
    ("Latin words in the Arabic text", has_lat_eg & ~mostly_ar, "Egyptian",
     "removed from both sides when copied, else sentence pair dropped"),
    ("Number in Franco written as Arabic words", num_as_words & ~mostly_ar, "fr_clean",
     "sentence pair dropped in training (course note 6)"),
    ("Digits 0-9 in the Arabic text", df.Egyptian.str.contains(r"[0-9]"), "Egyptian",
     "converted to Arabic-Indic (P6)"),
    ("Emoji (either side)", (df.Franco + df.Egyptian).map(lambda t: bool(EMOJI.search(t))), "Franco",
     "removed (P5)"),
    ("URLs / e-mail addresses", df.Franco.map(lambda t: bool(URL.search(t))), "Franco",
     "web text; a URL copied into the Arabic is a Latin word, removed from both sides (P7)"),
    ("Invisible direction marks in Franco", df.Franco.map(lambda t: bool(re.search(INVISIBLE, t))), "Franco",
     "removed (P1)"),
    ("Line counts differ between the sides", ~df.lines_match, "Franco",
     "row not used for training chunks; still in dev"),
]
table = pd.DataFrame(
    [(name, int(mask.sum()), mask.mean(), decision, example(mask, col)) for name, mask, col, decision in clusters],
    columns=["cluster", "rows (sample)", "share of rows", "what the pipeline does", "example"],
)
print(table[["cluster", "rows (sample)", "share of rows", "what the pipeline does"]]
      .to_string(index=False, formatters={"share of rows": "{:.2%}".format}))
summary["clusters"] = {name: round(float(mask.mean()), 4) for name, mask, _, _ in clusters}

# %%
# One example per cluster (first matching row of the sample).
for _, r in table.iterrows():
    print(f"- {r.cluster}\n    {r.example}")

# %% [markdown]
# **Word-level view.** Row shares overstate how much text is affected: a row
# with one copied "في" counts as a whole row. As a share of words:

# %%
fr_words = df.fr_clean.map(lambda t: len(t.split())).sum()
eg_words = df.eg_clean.map(lambda t: len(t.split())).sum()
ar_words_in_fr = df.fr_clean.map(lambda t: sum(1 for w in t.split() if ARABIC_LETTER.search(w))).sum()
lat_words_in_eg = df.eg_clean.map(lambda t: sum(1 for w in t.split() if LATIN_LETTER.search(w))).sum()
words = {
    "Arabic-script words in Franco": ar_words_in_fr / fr_words,
    "Copied word pairs removed (P7, both directions)": df.copied.sum() / fr_words,
    "Latin words in the Arabic text": lat_words_in_eg / eg_words,
}
for k, v in words.items():
    print(f"{k:<34} {v:6.2%} of words")
summary["word_shares"] = {k.strip(): round(float(v), 4) for k, v in words.items()}

# %% [markdown]
# **Why 20% for "mostly Arabic"?** The share of Arabic-script words per row is
# two-humped: ordinary rows have a few copied words (under 5%), broken rows
# are almost entirely Arabic (over 80%), and almost nothing sits in between.
# Any cut-off from 20% to 80% drops the same rows.

# %%
s = df.arabic_share[df.arabic_share > 0]
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.hist(s, bins=40, color="#C44E52", log=True)
ax.axvline(MOSTLY_ARABIC, color="black", ls="--", lw=1, label=f"cut-off {MOSTLY_ARABIC:.0%}")
ax.set(xlabel="share of Franco words written in Arabic script (rows with any)",
       ylabel="rows (log scale)", title="Two humps: a few copied words, or a row that is not Arabizi at all")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "eda_arabic_share.png", dpi=150)
plt.show()
summary["rows_mostly_arabic"] = round(float(mostly_ar.mean()), 4)

# %%
fig, ax = plt.subplots(figsize=(8, 4))
t = table.sort_values("share of rows")
ax.barh(t.cluster, t["share of rows"] * 100, color="#4C72B0")
ax.set(xlabel="% of rows (10% sample)", title="Special cases by share of rows")
fig.tight_layout()
fig.savefig(FIG / "eda_clusters.png", dpi=150)
plt.show()

# %% [markdown]
# ## 6 · Decisions taken from this analysis
#
# | Finding | Decision |
# | :-- | :-- |
# | Rows are documents (median about 2,000 characters, 13 lines) | Chunk to 256 characters by line → sentence → clause (§3.4) |
# | 88% of rows have matching non-empty line counts | Train only on those; dev keeps every row |
# | Digits are letters inside Franco words | Never change Franco digits; keep case and repeats (P4) |
# | 66% of targets write numbers with 0-9, the test uses ٠-٩ | Convert Arabic-side digits (P6) and model outputs |
# | Arabic words copied into Franco, Latin words copied into Arabic | Remove from both sides (P7) |
# | 3.4% of rows have Arabic text in the Franco column | Drop the row (P7) |
# | Broken half-script words, numbers written as words | Drop the sentence pair in training |
# | Emoji in about 1% of rows | Remove (P5) |
# | Diacritics, alef / yaa variants in the target | Keep: the answers are scored as written |

# %%
out = ROOT / "experiments" / "eda_summary.json"
out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Saved {out.relative_to(ROOT)} and {len(list(FIG.glob('eda_*.png')))} figures in {FIG.relative_to(ROOT)}")
