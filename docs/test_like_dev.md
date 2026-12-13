# Test-like dev score (Member 1)

**Why.** The Project FAQ describes the hidden test set: no Latin words left in
the Arabic (Q1), no Arabic words in the Franco (Q2), and every Franco number
written with digits in the Arabic (Q5). Our dev set (2,901 rows) still has
rows that break these rules: the cleaning removes copied words, but words it
could not match stay. Errors on those rows can never happen in the test
(Member 4's error analysis: "Latin words are always wrong").

## Dev input protocol (applies to every dev score)

Models predict from **`Franco_clean`**, the text paired with the reference,
not from the raw `Franco` column (INTERFACES §3.3, §8.1). The clean stage
removed copied foreign words (P7) from `Franco_clean` and `Egyptian`
together. In 949 of 2,901 dev rows the raw column still has them, so a
model reading it was given words its reference no longer contains (e.g.
ID 256: `O157:H7`). The test set comes with those words already removed, so
`Franco_clean` is the input that looks like the test. Prediction never needs
the reference: `clean_franco()` leaves `Franco_clean` unchanged.

**Every dev score made from the raw `Franco` column must be re-run** before
models are compared. `scripts/evaluate.py` and `scripts/baseline.py` now use
`Franco_clean`.

## The test-like subset

`src.preprocessing.noise.faq_exclusion_reason` leaves out every dev row that
breaks one of the three rules:

| Reason | Dev rows left out |
| :-- | --: |
| An Arabic **letter** in the Franco (broken words such as `khلال`), FAQ Q2. Arabic punctuation and tanween alone (`dah،`) don't count | 290 |
| A Latin word in the answer (`DNA`, `PM2.5`), FAQ Q1 | 246 |
| A Franco number written as Arabic words, FAQ Q5 | 67 |
| **Kept** | **2,298 of 2,901 (79.2%)** |

The scorer also reports a third check, the **1,952 rows that P7 did not
change** (raw and paired inputs are identical there), so no input choice can
explain a difference on those rows.

**How to run it** (from the existing `*_predictions.parquet` files, no re-prediction):

```powershell
.venv\Scripts\python.exe scripts\score_test_like.py experiments\results\*_predictions.parquet --out experiments\test_like_scores.json
```

It **rejects** files that don't match the current dev split, with a message
for each: duplicate or different IDs (e.g. the 3,000-row files from before
the course-notes cleaning), different references, or input taken from the
raw `Franco` column (`--allow-raw` scores those anyway, marked "raw input").

**Rules.** Full dev stays the official score (INTERFACES §8.1); the other
two are reported next to it.

**Caveats.**
- Whole rows are left out, not just the offending words. 157 of them are
  also rows whose answer has extra text with no Franco counterpart, so part
  of the CER drop comes from leaving those hard rows out.
- The number rule is a heuristic: on a line with two numbers, one in digits
  can hide another written as words.

## M1 results (paired input, numbers kept before the dictionary)

| Run | Full dev CER / WER | Test-like CER (2,298 rows) | Untouched by P7 (1,952 rows) |
| :-- | --: | --: | --: |
| `m1_f1_2026-12-13_official` (lowercased, full pool) | **0.1221 / 0.2465** | **0.1030** | 0.1048 |
| `m1_f1_2026-12-13_full_cased` | 0.1230 / 0.2489 | 0.1038 | 0.1058 |
| `m1_f1_2026-12-13_tune_lower` | 0.1590 / 0.3475 | 0.1392 | 0.1402 |
| `m1_f1_2026-12-13_tune_cased` | 0.1608 / 0.3531 | 0.1408 | 0.1419 |

The same M1 model scored 0.1296 when it read the raw `Franco` column. The
0.0075 difference is the input protocol, not a better model.

**M2, M3, M4:** re-run full-dev prediction with the updated
`scripts/evaluate.py`, then run the command above and add the rows here.
