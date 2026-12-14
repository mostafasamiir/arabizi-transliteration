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
| A Franco number whose value is missing from the answer (written as words, or a different value such as 3.75 → 375), FAQ Q5 | 138 |
| **Kept** | **2,227 of 2,901 (76.8%)** |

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
- Whole rows are left out, not just the offending words. 183 of them are
  also rows whose answer has extra text with no Franco counterpart (168 such
  rows stay in), so part of the CER drop comes from leaving those hard rows out.
- The number rule compares values: every Franco number on a line must
  appear in the answer's line with the same value, as often (grouping commas,
  digit scripts and a percent sign ignored; the decimal point kept). It is still a heuristic: an Arabizi word made only
  of digits (`72` = حق) counts as a number, so its row is left out.

## Matched-structure view (TA answers, 2026-12-13)

The TA confirmed that in the test **content corresponds line by line and
blank lines match exactly**. So dev rows whose two sides have a different
line layout (often the answer has text with no Franco counterpart, the rows
that hold about half of every model's errors) cannot occur in the test.
`noise.structure_matches` keeps a row when:

- its blank-line pattern (`[bool(line.strip()) for line in text.split("\n")]`)
  is identical on both sides, leading, repeated and trailing blank lines included;
- it has no Arabic letter in the Franco and no Latin word in the answer.

Digit-only tokens are **not** checked, because the TA confirmed they can be
Arabizi words (`72` = حق). **1,713 of 2,901 rows** qualify. This is the
closest view to the test and the one to compare models on, next to the
official full-dev score.

`experiments/dev_views_manifest.json` (committed) holds the row IDs of every
view and a SHA-256 fingerprint of the dev data (IDs, inputs, references).
Every run of `score_test_like.py` checks the current dev data against it and
**stops** if anything differs, so nobody compares models on another data
version by accident. Only after an agreed data change: `--write-manifest`.

## M1 results (paired input, numbers kept before the dictionary, final tanween kept, hyphens `auto`, prefix alignment, context rules, digit words, F1 n ≤ 6 / 240k)

| Run | Full dev CER / WER | Test-like (2,227) | **Matched structure (1,713)** | Untouched by P7 (1,952) |
| :-- | --: | --: | --: | --: |
| `m1_f1_2026-12-14_official` (lowercased, full pool) | **0.1080 / 0.2104** | 0.0828 | **0.0536** | 0.0912 |
| `m1_f1_2026-12-14_full_cased` | 0.1083 / 0.2116 | 0.0831 | 0.0538 | 0.0915 |
| `m1_f1_2026-12-14_tune_lower` | 0.1289 / 0.2726 | 0.1034 | 0.0740 | 0.1111 |
| `m1_f1_2026-12-14_tune_cased` | 0.1301 / 0.2755 | 0.1045 | 0.0750 | 0.1123 |

Hyphen handling (`auto`, chosen on held-out training rows; `docs/m1_hyphens.md`)
then lowered M1 from 0.1216 / 0.2419 to 0.1193 / 0.2394, and the prefix
alignment of the dictionary (`docs/m1_alignment.md`) to 0.1120 / 0.2199, and
context rules for ambiguous words (`docs/m1_context.md`) to 0.1103 / 0.2135, and a
tuned character n-gram fallback (`docs/m1_char_ngrams.md`) to **0.1080 / 0.2104**.

Keeping the word-final tanween (`جداً`, `أولاً`, `طبعاً`; the token splitter
used to strip it as punctuation; Arabic and Franco tokens now have separate
splitters, so a stray tanween on a Franco word like `3adaً` is still transliterated) lowered M1 from 0.1221 / 0.2465 to
**0.1216 / 0.2419** on full dev, and from 0.0675 to 0.0668 on the
matched-structure view.

Before the dev-input fix, M1 scored 0.1296 on full dev reading the raw
`Franco` column; 0.0075 of the drop to 0.1221 was the input protocol, not a
better model.

**M2, M3, M4:** re-run full-dev prediction with the updated
`scripts/evaluate.py` (it records `"dev_input": "Franco_clean"`), then run the
command above and add the rows here. `scripts/compare_models.py` (and the
`comparison_table()` the notebook calls) only ranks results files that record
this dev input. The training callback
(`DevSmallEvaluator`) now reads `Franco_clean` too, so checkpoint selection
during training follows the same protocol.
