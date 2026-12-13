# M1: context rules for ambiguous words (Member 1)

**Why.** M1 gives every Franco word its single most frequent Arabic spelling.
About 6,000 frequent words are ambiguous (the runner-up spelling has at least
15% of 20+ occurrences), and for them the single choice is wrong in about
2.7% of all word occurrences. Some are real meaning splits that the
neighbouring words resolve: `ba3d` is بعد "after" (`ba3d kda` → `بعد كده`) or
بعض "some" (`ba3d el nas` → `بعض الناس`); `3am` is عام or عم. Others are only
spelling habits (`ezay`: إزاي / ازاي), which context can't fix.

**What changed** (`dictionary.context` in both M1 configs, M1 only):

1. **Training, second pass.** For the ambiguous words, count which Arabic
   spelling goes with each **previous** Franco word and each **next** Franco
   word, over the same aligned chunks as the dictionary (standalone prefix
   words like `el` are skipped when looking for neighbours, at training and
   at prediction alike).
2. **Rules.** A context becomes a rule only if it occurred at least 5 times
   (`context_min_count`), its top spelling has at least 60% of them
   (`context_min_share`), and that spelling **differs** from the dictionary's
   answer. Rules that would change nothing are not stored. The full pool
   gives about 80,000 rules, saved in the checkpoint (`context_rules`).
3. **Prediction.** If the previous-word or next-word rule matches, its
   spelling replaces the dictionary's; if both match and disagree, the more
   reliable one (higher share) wins. Otherwise the dictionary answer stays.
   Only the Franco input is used, never the reference.

## Chosen on held-out training rows (not dev)

`scripts/m1_context_experiment.py`, with the same protocol as the hyphen and
alignment experiments (3,000 matched-structure training rows, seed 42).
Built once, predicted with the rules off and on at several reliability
thresholds:

| Setting | Rules | CER | WER | Rows better | Rows worse |
| :-- | --: | --: | --: | --: | --: |
| off | 0 | 0.0582 | 0.1551 | — | — |
| **on, share ≥ 0.6** | 79,893 | **0.0564** | **0.1480** | 2,167 | 236 |
| on, share ≥ 0.7 | 63,770 | 0.0564 | 0.1482 | 2,182 | 145 |
| on, share ≥ 0.8 | 56,538 | 0.0566 | 0.1488 | 2,134 | 99 |
| on, share ≥ 0.9 | 39,879 | 0.0569 | 0.1500 | 1,934 | 45 |

**0.6 has the fewest edits** and is the default. 0.7 is practically tied
(400 more edits out of 275,000) with fewer rows made worse (145 vs 236), so
it's a reasonable alternative if regressions matter more than the average.

## Confirmation on dev (once)

| M1 (full pool) | Full dev CER / WER | Matched structure |
| :-- | --: | --: |
| context off | 0.1120 / 0.2199 | 0.0576 |
| **context on** | **0.1103 / 0.2135** | **0.0557** |

**Cost:** building takes about 10 min instead of 5 (a second pass over 6.5M
chunks); the checkpoint grows to 50 MB; prediction stays about 5 s for full
dev.
