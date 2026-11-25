"""


Run this BEFORE training a transliteration / translation model. It tells you:
  * how long the sequences are (to pick a max sequence length),
  * whether the pairs look word-aligned,
  * how much noise there is (duplicates, URLs, emoji, mixed scripts,
    letter elongation, stray punctuation),
  * what the character vocabularies look like,
  * a few random examples to eyeball.


Expected input
--------------
A UTF-8 CSV (a BOM is tolerated) with a header row and exactly 3 columns:
    id, franco, egypt
where `id` is expected to run 1, 2, 3, ... with no gaps.

Output
------
Plain text printed to stdout (percentiles, percentages, counters, samples).

Known quirks (kept as-is on purpose; the logic is unchanged)
------------------------------------------------------------
* `n` (used as the denominator for means/percentages) counts ALL data rows,
  including malformed ones that are skipped, so means are slightly low if
  many rows are malformed.
* A skipped malformed row leaves `prev_id` untouched, which makes the
  "ids sequential" check report False even if the ids themselves are fine.
* Random samples differ every run (no seed). Add `random.seed(0)` for
  reproducible output.
* An empty file (no data rows) crashes in `pct()` / division by `n`.
"""



import csv, sys, re, hashlib, random, json
from collections import Counter

# Make sure Arabic text prints correctly
sys.stdout.reconfigure(encoding="utf-8")

# Allow very large CSV fields (some rows may contain long multi-line texts).
csv.field_size_limit(10**9)

path = sys.argv[1]

def pct(v, ps):
    """Nearest-rank percentiles.

    v  : list of numbers
    ps : iterable of percentiles in [0, 100]
    Returns {percentile: value}, where value is the element at index
    int(p/100 * n) of the sorted list (clamped to the last element).
    """
    v = sorted(v); n = len(v)
    return {p: v[min(n - 1, int(p / 100 * n))] for p in ps}

#Example: if franco chars pct shows {50: 40, 90: 120, 99: 300}, then:
#A typical row is about 40 characters.
#90% of rows are 120 characters or shorter.
#1% of rows are longer than 300 characters.


# Percentiles reported for every length distribution.
PS = [1, 10, 25, 50, 75, 90, 95, 99, 99.9]



# ---------------------------------------------------------------------------
# Accumulators
# ---------------------------------------------------------------------------
# Per-row lengths. "fl"/"el" = character length of franco / egypt side.
fl, el = [], []
# Number of lines (split on "\n") per franco field.
flines = []
# Whitespace-separated word counts per row.
words_f, words_e = [], []

rows = 0          # total data rows read (excluding header)
empty = 0         # rows that are malformed OR have an empty side
cols = None       # header row

# Line / word alignment between the two sides.
line_eq = 0           # rows where franco and egypt have the same number of lines
word_eq_row = 0       # rows where franco and egypt have the same number of words
line_tot = 0          # total aligned line pairs examined
line_word_eq = 0      # aligned line pairs with the same number of words

upper_rows = 0        # franco rows containing any uppercase letter (casing noise)

# Character frequency tables, built on a 5% sample (every 20th row) for speed.
fr_chars, eg_chars = Counter(), Counter()

# Digit usage in franco text. In Arabizi, digits stand for Arabic letters
# (2=ء, 3=ع, 5=خ, 7=ح, 8=غ, 9=ق/ص), so this shows the writer's conventions.
digits = Counter()

# Duplicate detection via 8-byte MD5 prefixes (64-bit; collisions negligible).
pair_h = Counter()    # hash of the exact (franco, egypt) pair
fr_h = Counter()      # hash of normalized franco only (lowercase, collapsed spaces)

# Letter elongation ("sooooo", "ههههه") counters.
elong_f = 0           # franco rows with a Latin letter repeated 3+ times
elong_e = 0           # egypt rows with an Arabic letter repeated 3+ times

# Punctuation spacing on the Arabic side's question marks.
space_q = 0           # question marks preceded by a space
noq_space = 0         # question marks glued to the previous non-space char

# Assorted noise counters (rows affected).
url_rows = 0
emoji_rows = 0
latin_in_eg = 0       # Arabic-side rows still containing Latin letters
arabic_in_fr = 0      # Franco-side rows containing Arabic-script letters
tashkeel_rows = 0     # Arabic-side rows containing diacritics

# ID continuity.
ids_seq_ok = True
prev_id = 0

# How many franco strings fit common max-sequence-lengths.
le128_f = 0
le256_f = 0

crlf_inside = 0       # fields containing a carriage return
multi_line_rows = 0   # franco fields spanning more than one line

# Reservoir of 6 uniformly random rows for eyeballing.
reservoir = []


# ---------------------------------------------------------------------------
# Regexes
# ---------------------------------------------------------------------------
# Emoji (U+1F300-U+1FAFF) plus Misc Symbols & Dingbats (U+2600-U+27BF).
emoji_re = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
# http://, https:// or www.
url_re = re.compile(r"https?://|www\.")
# Same Latin letter 3+ times in a row (case-insensitive): "hhhh", "lolll".
run3 = re.compile(r"([a-z])\1\1", re.I)
# Same Arabic letter 3+ times in a row: "ههههه", "ااااا".
run3_ar = re.compile("([ء-ي])\\1\\1")
# Tashkeel / Arabic diacritics (U+064B-U+0652).
tash = re.compile("[ً-ْ]")
# Any basic Latin letter.
latin = re.compile("[A-Za-z]")
# Any character in the Arabic block (U+0600-U+06FF).
arab = re.compile("[؀-ۿ]")



# ---------------------------------------------------------------------------
# Single pass over the CSV
# ---------------------------------------------------------------------------
# newline="" is required by the csv module so quoted multi-line fields survive.
with open(path, encoding="utf-8-sig", newline="") as f:
    r = csv.reader(f)
    cols = next(r)  # header row

    for row in r:
        rows += 1

        # --- Structure check -------------------------------------------------
        # Anything other than exactly 3 fields is malformed: count it and skip.
        if len(row) != 3:
            empty += 1
            continue
        i, fr, eg = row  # id, franco text, egyptian-arabic text

        # --- ID continuity ---------------------------------------------------
        try:
            ii = int(i)
            if ii != prev_id + 1:
                ids_seq_ok = False
            prev_id = ii
        except ValueError:
            ids_seq_ok = False

        # --- Empty sides (row is still processed below) ----------------------
        if not fr.strip() or not eg.strip():
            empty += 1

        # --- Stray carriage returns -----------------------------------------
        if "\r" in fr or "\r" in eg:
            crlf_inside += 1

        # --- Character lengths ----------------------------------------------
        fl.append(len(fr))
        el.append(len(eg))
        le128_f += len(fr) <= 128
        le256_f += len(fr) <= 256

        # --- Line counts and line/word alignment -----------------------------
        fls, els = fr.split("\n"), eg.split("\n")
        flines.append(len(fls))
        if len(fls) > 1:
            multi_line_rows += 1
        if len(fls) == len(els):
            line_eq += 1
            # Compare word counts line by line; for transliteration data the
            # two sides should usually have the same number of words.
            for a, b in zip(fls, els):
                line_tot += 1
                line_word_eq += len(a.split()) == len(b.split())

        # --- Word counts -----------------------------------------------------
        wf, we = len(fr.split()), len(eg.split())
        words_f.append(wf)
        words_e.append(we)
        word_eq_row += wf == we

        # --- Casing noise ----------------------------------------------------
        if any(c.isupper() for c in fr):
            upper_rows += 1

        # --- Character vocabulary (5% sample: every 20th row) ----------------
        if rows % 20 == 0:
            fr_chars.update(fr)
            eg_chars.update(eg)

        # --- Digit usage in franco (Arabizi letter-substitution digits) ------
        for c in fr:
            if c.isdigit():
                digits[c] += 1

        # --- Duplicates ------------------------------------------------------
        # Exact pair duplicates (NUL separator avoids ambiguous concatenation).
        pair_h[hashlib.md5((fr + "\x00" + eg).encode()).digest()[:8]] += 1
        # Same franco input after lowercasing + whitespace normalization:
        # repeated inputs, possibly with different outputs (label noise).
        fr_h[hashlib.md5(" ".join(fr.lower().split()).encode()).digest()[:8]] += 1

        # --- Letter elongation ----------------------------------------------
        if run3.search(fr):
            elong_f += 1
        if run3_ar.search(eg):
            elong_e += 1

        # --- Question-mark spacing on the Arabic side ------------------------
        space_q += eg.count(" ؟") + eg.count(" ?")
        noq_space += len(re.findall(r"[^\s][؟?]", eg))

        # --- Noise: URLs, emoji, mixed scripts, diacritics -------------------
        if url_re.search(fr) or url_re.search(eg):
            url_rows += 1
        if emoji_re.search(fr) or emoji_re.search(eg):
            emoji_rows += 1
        if latin.search(eg):
            latin_in_eg += 1
        if arab.search(fr):
            arabic_in_fr += 1
        if tash.search(eg):
            tashkeel_rows += 1

        # --- Reservoir sampling (Algorithm R, k=6) ---------------------------
        # Keeps 6 rows chosen uniformly at random without a second pass.
        # Text is truncated to 160 chars to keep the report readable.
        if len(reservoir) < 6:
            reservoir.append((i, fr[:160], eg[:160]))
        elif random.random() < 6 / rows:
            reservoir[random.randrange(6)] = (i, fr[:160], eg[:160])

n = rows
print("columns:", cols, "rows:", n, "bad/empty:", empty, "ids 1..n sequential:", ids_seq_ok, "CR inside fields:", crlf_inside)
print("franco chars pct:", pct(fl, PS), "mean", round(sum(fl) / n), "max", max(fl))
print("egypt chars pct:", pct(el, PS), "mean", round(sum(el) / n), "max", max(el))
print("franco words pct:", pct(words_f, PS), "mean", round(sum(words_f) / n))
print("lines/row pct:", pct(flines, PS), "multi-line rows %:", round(100 * multi_line_rows / n, 2))
print("franco <=128 chars %:", round(100 * le128_f / n, 2), "<=256 %:", round(100 * le256_f / n, 2))
print("total franco chars:", sum(fl), "total egypt chars:", sum(el))
print("rows same #lines %:", round(100 * line_eq / n, 2), "| lines with same #words %:", round(100 * line_word_eq / max(1, line_tot), 2))
print("rows same #words %:", round(100 * word_eq_row / n, 2))
print("rows with uppercase %:", round(100 * upper_rows / n, 2))
print("digits in franco:", dict(sorted(digits.items())))
print("exact dup pairs (extra copies):", sum(c - 1 for c in pair_h.values()), "| dup franco (extra copies):", sum(c - 1 for c in fr_h.values()))
print("rows w/ 3+ repeated latin letter %:", round(100 * elong_f / n, 2), "| arabic 3+ repeated %:", round(100 * elong_e / n, 2))
print("egypt '?' with space before:", space_q, "without:", noq_space)
print("rows with url %:", round(100 * url_rows / n, 3), "emoji %:", round(100 * emoji_rows / n, 3))
print("egypt rows containing latin %:", round(100 * latin_in_eg / n, 2), "| franco rows containing arabic %:", round(100 * arabic_in_fr / n, 3), "| egypt rows with tashkeel %:", round(100 * tashkeel_rows / n, 2))
def vocab(c):
    return {"size": len(c), "lt3_in_5pct_sample": sum(1 for v in c.values() if v < 3)}
print("franco char vocab (5% sample):", vocab(fr_chars))
print("egypt char vocab (5% sample):", vocab(eg_chars))
print("top non-alnum franco chars:", [(k, v) for k, v in fr_chars.most_common(80) if not k.isalnum()][:20])
print("top egypt non-arabic chars:", [(k, v) for k, v in eg_chars.most_common(120) if not arab.match(k)][:20])
print("random samples:")
for s in reservoir:
    print(json.dumps(s, ensure_ascii=False))
