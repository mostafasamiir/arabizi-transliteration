# M1: learning the dictionary from more chunks (Member 1)

**Why.** M1's dictionary is learned by pairing Franco and Arabic words by
position, and so far only in chunks whose two sides have the **same number of
words**: just **28%** of the training chunks. In 66% the Franco side has more
words, and in **48% of all chunks** the extra words are exactly the
standalone prefix words that Arabic attaches to the next word:
`el nas` ↔ `الناس`, `w enta` ↔ `وأنت`, `lel bet` ↔ `للبيت`.

**What changed** (`dictionary.alignment` in `configs/ngram_baseline.yaml`, M1 only):

| Alignment | Chunks used |
| :-- | :-- |
| `equal` | same word count only, paired by position (old behaviour) |
| `prefix` | also chunks that line up once the standalone prefix words `el` `w` `b` `l` `f` (and `we`, `be`, `le`, `lel`, `bel`, `wel`, `fel` …) are joined to the next word; chains combine (`w el nas` ↔ `والناس`) |

In a merged pair the Arabic word must **start with that prefix**; the pair
learned is the word without it (`nas` ↔ `ناس`), and at prediction time the
prefix joiner puts `ال` back (`el nas` → `الناس`). If any prefix in a chunk
doesn't match, the **whole chunk is skipped**, so one wrong guess can't shift
the other pairs.

**Effect on the data** (first 600k chunks): **3.2× more word pairs**
(2.6M → 8.3M). The most frequent new pairs are common words the dictionary
had seen too rarely (`fe` ↔ `في`, `elly` ↔ `اللي`, `momken` ↔ `ممكن`). Among
words seen at least 5 times, the top Arabic choice changed for 1.5%, mostly
corrections (`elmo7eet`: `المحيطات` → `المحيط`; `el-teqneya`: `التكنولوجيا` → `التقنية`).

## Chosen on held-out training rows (not dev)

`scripts/m1_alignment_experiment.py`, with the same protocol as the hyphen
experiment: 3,000 matched-structure training rows held out (seed 42, plus
training rows with the same Franco text), M1 built from the rest once per
alignment, and scored with the official metrics.

| Alignment | CER | WER | Word pairs | Dictionary | Rows better | Rows worse |
| :-- | --: | --: | --: | --: | --: | --: |
| equal | 0.0657 | 0.1755 | 28.2M | 861k | — | — |
| **prefix** | **0.0585** | **0.1566** | 90.2M | 1.62M | **2,617** | 284 |

**`prefix` is the default** (both M1 configs).

## Confirmation on dev (once)

| M1 | Full dev CER / WER | Matched structure |
| :-- | --: | --: |
| equal (full pool) | 0.1193 / 0.2394 | 0.0652 |
| **prefix (full pool)** | **0.1123 / 0.2213** | **0.0580** |
| equal (tuning subset) | 0.1527 / 0.3336 | 0.0984 |
| prefix (tuning subset) | 0.1354 / 0.2856 | 0.0805 |

**Cost:** building takes 3.5 min instead of 1.6, and the checkpoint is 47 MB
(dictionary of 1.63M words). Prediction speed is unchanged (about 3 s for
full dev).

**Not done (possible next step):** chunks where the Arabic side has more words,
or where the counts still differ after merging, would need a real word
aligner (dynamic programming with anchors). That's left for later, because a
pure-Python aligner over 6.5M chunks is too slow for the current deadline.
