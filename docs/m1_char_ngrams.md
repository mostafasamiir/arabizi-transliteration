# M1: tuning the character n-gram fallback, F1 (Member 1)

**Why.** Words M1's dictionary doesn't know are transliterated letter by
letter by F1 (character n-grams learned from word pairs). On dev, **5.0% of
tokens need F1** (53,690 of 1.06M tokens; 56,683 F1 parts, since one
hyphenated token can have several unknown parts). That's counted with exactly
the routing prediction uses (`NgramBaseline.f1_line_counts`): standalone
prefix words joined to the next word (`el ana`), hyphen splits, Arabic
script, numbers and dictionary words never reach F1. Earlier counts in this
doc (14.1% on dev, 12.4% on held-out rows) wrongly included standalone `el`
and other attached prefixes, about 94,000 of them.
F1's settings had never been tuned: longest n-gram 4, the 60,000 most
frequent word pairs to learn from, Viterbi decoding.

**What changed.**
- `NgramBaseline.refit_char_ngrams(**settings)` rebuilds only F1 from the
  candidate pairs kept in memory after `fit()`. The dictionary, context
  rules and digit words stay as they are, so each variant takes seconds to a
  few minutes instead of a 10-minute rebuild.
- All F1 settings are read from `char_ngrams` in the config (`max_n`,
  `train_pairs`, `decoding`, `max_franco_seg`, `max_arabic_seg`,
  `insertion_penalty`).
- New defaults in both M1 configs: **`max_n: 6`, `train_pairs: 240000`**.

## Chosen on held-out training rows (not dev)

`scripts/m1_char_ngram_experiment.py` (`--round single` writes
`experiments/m1_char_ngram_holdout.json`, `--round combined` writes
`..._round2.json`, so neither overwrites the other), with the same protocol as the other M1
experiments (3,000 matched-structure training rows, seed 42; M1 built once
with the current setup, then only F1 refit per variant). About 901,000 F1
candidate pairs are available.

**Round 1: one change at a time** (`--round single`):

| Variant | CER | WER | Edits | Rows better | Rows worse |
| :-- | --: | --: | --: | --: | --: |
| control (n ≤ 4, 60k, Viterbi) | 0.05636 | 0.14797 | 275,118 | — | — |
| n ≤ 3 | 0.05764 | 0.14968 | 281,377 | 707 | 1,677 |
| n ≤ 5 | 0.05576 | 0.14739 | 272,175 | 1,279 | 598 |
| 30k pairs | 0.05683 | 0.14846 | 277,423 | 903 | 1,349 |
| 120k pairs | 0.05614 | 0.14756 | 274,019 | 1,172 | 998 |
| 240k pairs | 0.05581 | 0.14719 | 272,426 | 1,350 | 964 |
| greedy decoding | 0.05625 | 0.14823 | 274,572 | 1,208 | 1,235 |

Longer n-grams and more training pairs both help; shorter n-grams and fewer
pairs hurt. Greedy decoding is roughly even with Viterbi (about as many rows
worse as better), so Viterbi stays.

**Round 2: the two winners combined** (`--round combined`):

| Variant | CER | WER | Edits | Rows better | Rows worse |
| :-- | --: | --: | --: | --: | --: |
| control | 0.05636 | 0.14797 | 275,118 | — | — |
| n ≤ 5 + 240k | 0.05500 | 0.14617 | 268,498 | 1,696 | 783 |
| n ≤ 6 | 0.05540 | 0.14698 | 270,414 | 1,536 | 515 |
| **n ≤ 6 + 240k** | **0.05436** | **0.14528** | **265,332** | **1,897** | 625 |
| n ≤ 5 + 480k | 0.05474 | 0.14562 | 267,222 | 1,781 | 748 |

**n ≤ 6 with 240k pairs** has the fewest edits: −3.5% CER and −1.8% WER on
the held-out rows, with 3 rows improved for every one made worse.

## Confirmation on dev (once)

| M1 | Full dev CER / WER | Test-like | Matched structure |
| :-- | --: | --: | --: |
| n ≤ 4, 60k (before) | 0.1103 / 0.2135 | 0.0851 | 0.0557 |
| **n ≤ 6, 240k** | **0.1080 / 0.2104** | **0.0828** | **0.0536** |
| tuning subset, before | 0.1346 / 0.2821 | 0.1091 | 0.0796 |
| tuning subset, n ≤ 6, 240k | 0.1289 / 0.2726 | 0.1034 | 0.0740 |

**Cost:** the n-gram table grows from about 26k to 256k entries; the
checkpoint from about 50 MB to 58 MB; prediction stays about 7 s for full
dev.

**Not done.** Even longer n-grams (n ≤ 7) or more pairs might help a little
more, since the trend hadn't levelled off at n ≤ 6. Left for later, as each
step makes the table and the build larger.
