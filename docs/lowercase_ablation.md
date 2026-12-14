# Lowercasing ablation (INTERFACES.md §4, Member 1)

**Question.** Rule P4 keeps letter case in the Franco input. The contract asks
whether lowercasing it lowers dev CER by **more than 0.002**, tested on the
tuning data with M1 and one neural model. Only then **may** the team switch.

## M1 (word dictionary + F1)

M1 was already case-insensitive by design: Franco words are looked up
lowercased, so `Ana`, `ANA` and `ana` share one dictionary entry, and F1
works on lowercase letters. The ablation compares that default with a
dictionary that **keeps case** (`dictionary.case_sensitive: true`,
`configs/ngram_baseline_cased.yaml`). F1 stays lowercase in both runs.

Official metrics (`src/evaluation/metrics.py`), full dev (2,901 rows), dev
input `Franco_clean` (INTERFACES §8.1), numbers copied before dictionary
lookup, word-final tanween kept, hyphens `auto`, prefix alignment, context rules, digit
words, F1 n ≤ 6 / 240k pairs. Re-run on 2026-12-14; same results as
`docs/test_like_dev.md`:

| Training data | Case kept | Lowercased | Lowercasing gain |
| :-- | --: | --: | --: |
| Tuning subset (200,000 chunks) | CER 0.1301 · WER 0.2755 | CER 0.1289 · WER 0.2726 | **0.0012** CER |
| Full pool (6.52M chunks) | CER 0.1083 · WER 0.2116 | CER 0.1080 · WER 0.2104 | **0.0003** CER |
| Matched structure, tuning data | 0.0750 | 0.0740 | 0.0010 |
| Matched structure, full pool | 0.0538 | 0.0536 | 0.0002 |

Run names: `m1_f1_2026-12-14_tune_cased`, `m1_f1_2026-12-14_tune_lower`,
`m1_f1_2026-12-14_full_cased`, `m1_f1_2026-12-14_official` (lowercased, full
pool).

**Reading.**
- **Lowercasing helps M1, but by less than the 0.002 threshold.** On the
  tuning data the gain is 0.0012. With 32× more data it shrinks to 0.0003:
  more data means each cased spelling (`Ana`, `ANA`) is seen often enough on
  its own.
- **Where the gain comes from.** With case kept, the dictionary has 1,738,202
  instead of 1,634,196 entries on the full pool. The extra entries can only be
  case variants (`Ana` next to `ana`): the same word's counts are split over
  several spellings, so fewer of them pass the dictionary thresholds, and a
  capitalised form never seen in training falls back to F1.
- **What case carries.** Capitals mark names and English terms (76% of rows
  have some; see `01_eda`). The Arabic script has no case, so a
  word-level model gains nothing from it. M1 keeps its lowercased default.

## The neural model (to run)

A character model reads every capital as a separate symbol, so the effect
can differ from M1's: case may help it spot names and English terms that it
should transliterate differently, or it may just spread the data over
26 more symbols. **M2 (BiLSTM-CTC) is the cheapest to run** and is proposed
for the neural half; its owner (Member 2) runs it on Kaggle.

Steps, with everything else equal to the M2 tuning run `m2_f3_2026-12-12_tune`:

1. Add `lowercase: true` to a copy of `configs/bilstm_ctc.yaml` under a new
   `ablation:` key (default false, so nothing changes for the other runs).
2. When it is true, lowercase the Franco text in the three places it enters
   the model, with `src.preprocessing.normalizer.lowercase()`:
   - the Franco vocabulary build (lowercased text, so it has no capitals);
   - `src/training/dataset.py`, where a training chunk's `Franco_clean` is
     encoded (around lines 139–143);
   - `BiLSTMCTC.predict` (`src/models/bilstm_ctc.py`, line 217): after
     `clean_franco(row)`, before `split_row`.
   For the ASCII letters Franco uses, lowercasing keeps every character
   count, so chunk plans and `join_row` are unaffected.
3. Train with the same seed and step budget on `train_tune_chunk_ids.txt`,
   score with `scripts/evaluate.py` on full dev, and compare with
   `m2_f3_2026-12-12_tune`.
4. Report both numbers here. The team switches only if **both** models gain
   more than 0.002 CER (contract §4, §11).

## Decision so far

M1: **keep case in the shared cleaning** (gain 0.0002–0.0012 < 0.002 on every view). M1
itself keeps looking words up lowercased, as before. Final decision after
the M2 run.
