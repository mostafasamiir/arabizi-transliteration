# M1: choosing spellings with a word bigram model (word_lm)

Owner: Member 1. Code: `src/models/word_lm.py`, `NgramBaseline` (`word_lm` config section),
`scripts/add_word_lm.py`. Tests: `tests/test_word_lm.py`.

## Why

M1 learns one Arabic spelling per Franco word, the most frequent one. Many words have
more than one common spelling: 475,515 dictionary words have a second spelling used at
least 5% of the time. Which one the answer uses depends on the neighbouring words.
On matched dev, two-thirds of all model errors are 1–2-character slips such as a
missing `ا`, `ي` or `ل`. Those are spelling choices, not decoding failures.

## How

1. **Competing spellings.** From the same word-pair counts as `fit()`, each dictionary
   word keeps up to 5 spellings whose share is at least 5% (`alternatives` in
   `weights.json`).
2. **Word bigram model.** Counts of words and word pairs over every line of the
   Egyptian training answers (`rows_train`, 174M words). Pairs seen once are dropped.
   The counts are stored as sorted 64-bit hashes in `word_lm.npz`, so the table stays
   a few hundred MB. Probability: `P(w|v) = (c(v,w) + β·P(w)) / (c(v,·) + β)`, with
   `P(w) = (c(w)+1) / (N+V)` and β = 100. `c(v,·)` sums only the kept pairs after `v`,
   so each word's probabilities still add up to one after rare pairs are dropped.
3. **Viterbi per line.** Each word's options are scored with
   `log share + 0.2 · log P(word | previous word)`. M1's own answer, including context
   rules and digit words, is always option one, and its score is never below the top
   spelling's. With `weight: 0`, or without the section, `predict()` is unchanged
   (tested). Numbers, F1 guesses and hyphen groups keep their single answer.
   Standalone punctuation (the `,` in `ana , 3ayz`) stays in the output but is
   skipped when scoring, as it is when the model learns from the answers.
4. **Tuning builds.** With `scripts/baseline.py --tune`, the bigram model learns only
   from the answers of the tuning rows, like the rest of M1.

Only training data is used. Weight 0.2 and β = 100 were chosen on dev from a grid of
weights 0–1 and β 100–3,000. Nearby settings (0.2–0.35) score within 0.01 points.

## Build

```powershell
.venv\Scripts\python.exe scripts\add_word_lm.py --checkpoint checkpoints\m1_f1_2026-12-14_official
```

This copies everything M1 learned, adds the spellings and the bigram model, saves
`checkpoints/m1_f1_<date>_wordlm` and scores full dev from `Franco_clean`. A full
rebuild with `scripts/baseline.py` does the same when the config has a `word_lm`
section.

## Results

Full dev, 2,901 rows, input `Franco_clean`, official metrics. The views are
diagnostics only (`scripts/score_test_like.py`).

| Run | Full dev CER | WER | Test-like | Matched | Untouched |
|---|---:|---:|---:|---:|---:|
| M1 E7 `m1_f1_2026-12-14_official` | 10.80% | 21.04% | 8.28% | 5.36% | 9.12% |
| **M1 E7 + word_lm `m1_f1_2026-12-15_wordlm`** | **10.61%** | **20.23%** | **8.09%** | **5.17%** | **8.94%** |

Most of the gain is in word choice: WER drops 0.81 points, and the cleanest view
(matched structure) improves most, by 3.5%.

In the four-model vote, swapping only M1 gives **9.4868%** instead of 9.5288%
(2,414 fewer character errors). It is frozen as `m1234_weighted_wordlm_v1`
([ensemble_m3_screen.md](ensemble_m3_screen.md#frozen-control-m1234_weighted_wordlm_v1)).

| Setting (full dev, one-line, prototype) | Full dev | Matched |
|---|---:|---:|
| weight 0 (unchanged M1) | 10.742% | 5.389% |
| weight 0.2, β 100, all pairs | 10.536% | 5.186% |
| weight 0.2, β 100, pairs seen ≥ 2 (kept) | 10.550% | 5.199% |
| weight 0.35, β 300 | 10.543% | 5.189% |
| weight 1.0, β 3,000 | 10.712% | 5.357% |

Build: 12–16 min on a laptop CPU. Prediction on full dev: 37 s.
Checkpoint: `weights.json` 98 MB (with 475,515 words' spellings) and
`word_lm.npz` 99 MB (1.6M words, 10.6M pairs).

**Tried and rejected on dev:** forcing every word to its majority spelling across
spelling variants (hamza, ة/ه, ى/ي) made every model worse (+0.1% to +1.7% errors);
retraining M1 on structure-matched rows only was worse on every view (5.54% matched).

