# M1: hyphenated Franco words (Member 1)

**Why.** Hyphens are very common in the Franco text: about 57,700 hyphenated
tokens on dev, 78% of them the article `el-` (`el-nas`, `el-3alam`, `el-7aya`),
the rest prefixes (`be-shakl`) and compounds. Only 426 are numbers or ranges
(`10-12`). The Arabic writes most of them as one word (`الناس`), and M1
learned many such whole words, but an unseen hyphenated word fell back to the
character mapping as a single string.

**Modes** (`output.hyphens` in `configs/ngram_baseline.yaml`, M1 only; the
shared cleaning and the neural models are unchanged):

| Mode | What M1 does with `el-xyz` |
| :-- | :-- |
| `keep` | one word, as before |
| `split` | `el` + `xyz`, each translated; the prefix joiner attaches `ال` |
| `auto` | the dictionary's whole word if it knows `el-xyz`, otherwise `split` |

**Never split:**
- numbers, dates and ranges: a part without a Latin letter (`10-12`, `2020-2021`, `COVID-19`);
- spelled-out letters: every part one character (`k-t-b`, which the answer
  writes `ك-ت-ب`; split, its last letter `ب` would attach to the next word);
- codes: a part mixing capitals and digits (`HLA-B27`, `B2-B3`);
- all-capital tokens (`HLA-DR`).

The split parts are translated and joined **as one group** (so `el` becomes an
attached `ال` inside it), and only then is the token's own punctuation put
back: `"el-fanoos` → `"الفانوس`, `(el-rabetet` → `(الرابطة`.

## Choosing the mode on held-out training rows (not dev)

`scripts/m1_hyphen_experiment.py`:

1. Picks 3,000 training rows with matched line structure (seed 42). Training
   rows with the same Franco text are held out too, so nothing leaks.
2. Builds M1 once from all other training chunks (the mode only affects
   prediction).
3. Scores each mode on the held-out rows with the official metrics, and
   counts rows each mode improves or worsens compared with `keep`.

| Mode | CER | WER | Rows better | Rows worse |
| :-- | --: | --: | --: | --: |
| keep | 0.0676 | 0.1773 | — | — |
| split | 0.0667 | 0.1795 | 441 | 339 |
| **auto** | **0.0657** | **0.1755** | **622** | **63** |

`split` lowers CER but raises WER and worsens almost as many rows as it
improves: it breaks words that M1 already knew whole. `auto` keeps those and
only splits unknown words, so it wins on CER, WER and rows (about 10 improved
for every 1 made worse). **`auto` is the default.**

## Confirmation on dev (once, after choosing)

| M1 (full pool) | Full dev CER / WER | Matched structure |
| :-- | --: | --: |
| keep | 0.1216 / 0.2419 | 0.0668 |
| **auto** | **0.1193 / 0.2394** | **0.0652** |

The tuning-subset dictionary gains more (0.1585 → 0.1527 CER), because it
knows fewer whole hyphenated words.
