# Test-like dev score (Member 1)

**Why.** The Project FAQ describes the hidden test set: no Latin words left in
the Arabic (Q1), no Arabic words in the Franco (Q2), and every Franco number
written with digits in the Arabic (Q5). Our dev set (2,901 rows) still has
rows that break these rules: the cleaning removes copied words, but words it
could not match stay. Errors on those rows can never happen in the test
(Member 4's error analysis: "Latin words are always wrong").

**What.** The test-like subset leaves out every dev row that breaks one of the
three rules (`src.preprocessing.noise.faq_exclusion_reason`):

| Reason | Dev rows left out |
| :-- | --: |
| Arabic script in the Franco (broken words such as `khلال`), FAQ Q2 | 308 |
| A Latin word in the answer (`DNA`, `PM2.5`), FAQ Q1 | 246 |
| A Franco number written as Arabic words, FAQ Q5 | 67 |
| **Kept** | **2,280 of 2,901 (78.6%)** |

**Rules for using it.**
- **Full dev stays the official score** (INTERFACES.md §8.1). The test-like
  score is reported *next to* it, to check that the model ranking holds on
  rows like the test's.
- It is computed from the existing `*_predictions.parquet` files, with no
  re-prediction:

  ```powershell
  .venv\Scripts\python.exe scripts\score_test_like.py experiments\results\*_predictions.parquet --out experiments\test_like_scores.json
  ```

**Caveat.** Whole rows are left out, not just the offending words. 157 of
the left-out rows are also rows whose answer has more lines than the Franco
(text with no Franco counterpart, Member 4's finding). The other 194 such
rows stay in the subset, because the test is said to be "exactly like the
dataset" and probably has them too. So part of the drop in CER below comes
from leaving those 157 hard rows out, not only from the FAQ rules.

## M1 results

| Run | Full dev CER / WER | Test-like CER / WER |
| :-- | --: | --: |
| `m1_f1_2026-12-13_official` (lowercased, full pool) | 0.1296 / 0.2529 | **0.1080 / 0.2292** |
| `m1_f1_2026-12-13_full_cased` | 0.1305 / 0.2553 | 0.1089 / 0.2313 |
| `m1_f1_2026-12-13_tune_lower` | 0.1665 / 0.3538 | 0.1442 / 0.3287 |
| `m1_f1_2026-12-13_tune_cased` | 0.1682 / 0.3593 | 0.1458 / 0.3340 |

The lowercasing ablation gives the same answer on both (gain 0.0009–0.0016
on test-like, under the 0.002 threshold).

**M2, M3, M4:** run the command above on the three full-dev predictions files
(`m2_f3_2026-12-12_tune`, `m3_f3f4_2026-12-12_full`, M4's final run) and add
the rows here. If the ranking differs from full dev, the team should discuss
which model to submit.
