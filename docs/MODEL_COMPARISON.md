# Model Comparison: M1, M2, M3, M4

Owner: Member 3. All numbers are on the **full development split (2,901 rows)**, scored with the official
metric code (`src/evaluation/metrics.py`). Lower CER and WER are better; **CER is the ranking metric**.

- The tables and figures are produced by `scripts/compare_models.py` from each run's results JSON and
  `run_info.json`. They are copied here so they can be read on GitHub.
- `notebooks/04_model_comparison.ipynb` regenerates them when run locally with the results files.

## 1. Best run of each model

| Rank | Model | Features | Run | CER | WER | Exact rows | Train time | Dev decoding (2,901 rows) |
| ---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| 1 | **M3** Seq2Seq LSTM + attention | F3 + F4 | `m3_f3f4_2026-12-12_full` | **10.55%** | **19.04%** | 1 | 160 min | beam 27.9 min; greedy 2.1 min (CER 10.77%) |
| 2 | M2 BiLSTM + CTC | F3 | `m2_f3_2026-12-12_full` | 10.97% | 22.42% | 2 | 204 min | greedy CTC (not timed) |
| 3 | M4 Transformer | F3 | `m4_f3_2026-12-12_full` | 11.42% | 21.93% | 2 | 182 min | beam 82 min |
| 4 | M1 dictionary + n-gram fallback | F1 | `m1_f1_2026-12-13_official` | 12.96% | 25.29% | 2 | 1.7 min (no training) | 2.5 s |

**Is the comparison fair?**
- M2, M3 and M4 were trained by the same shared trainer, for exactly one pass over the same 6,523,898
  training chunks (101,939 batches of 64). Each run kept its checkpoint with the lowest `dev_small` CER.
- M1 needs no training: it counts word pairs over the training chunks.
- What differs is the architecture, the size (M2 2.5M parameters, M4 6.0M, M3 15.9M of which 10.5M is the
  F4 word table) and each model's own optimizer settings (`configs/*.yaml`).

**About the scores.**
- The metric was updated on 2026-12-13 (Project FAQ Q5/Q6: `,` `?` `;` `%` are compared in their Arabic
  forms). M1 was scored after the update; the neural runs just before it.
- Re-scoring the saved M3 predictions with the updated code changes CER by less than 0.0001 (WER 19.04% →
  19.02%), and Member 1 measured about 0.0002 for M1, so the ranking is unaffected.

![CER per run](figures/comparison_dev_cer.png)

![WER per run](figures/comparison_dev_wer.png)

## 2. All runs

| Run | Model | Features | Data | Steps | Train time | CER | WER |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `m3_f3f4_2026-12-12_full` | M3 | F3+F4 | full | 101,939 | 160 min | **10.55%** | **19.04%** |
| `m2_f3_2026-12-12_full` | M2 | F3 | full | 101,939 (best 100,000) | 204 min | 10.97% | 22.42% |
| `m2_f3_2026-12-12_tune` | M2 | F3 | tune | 120,000 (best 115,000) | 225 min | 11.22% | 23.15% |
| `m2_f2_2026-12-11_tune` * | M2 | F2 | tune | 100,000 (best 80,000) | 116 min | 11.27% | 23.31% |
| `m4_f3_2026-12-12_full` | M4 | F3 | full | 101,939 (best 100,000) | 182 min | 11.42% | 21.93% |
| `m3_f3f4_2026-12-12_tune` | M3 | F3+F4 | tune | 30,000 | 47 min | 11.65% | 22.01% |
| `m3_f3_2026-12-12_tune` | M3 | F3 | tune | 30,000 (best 25,000) | 24 min | 11.76% | 22.21% |
| `m3_f3f4f5_2026-12-12_tune` | M3 | F3+F4+F5 | tune | 30,000 (best 25,000) | 66 min | 11.79% | 22.17% |
| `m1_f1_2026-12-13_official` | M1 | F1 | all chunks | — | 1.7 min | 12.96% | 25.29% |

\* Reported by Member 2 in `docs/M2_RESULTS.md`. Its results JSON and training history were not kept, so this
run is missing from the generated tables and from the training-curve figure.

"tune" is the frozen 200,000-chunk tuning subset; "full" is one pass over all training chunks.

## 3. Comparisons inside one model

### Character vs word features (M3, same 30,000 steps on the tuning subset)

| Features | What each Franco character carries | CER | WER | Train time |
| :--- | :--- | ---: | ---: | ---: |
| F3 | a learned character embedding | 11.76% | 22.21% | 24 min |
| F3 + F4 | + its word's ID, length, digit/vowel pattern, `el/w/l/b` prefix flags, position | **11.65%** | **22.01%** | 47 min |
| F3 + F4 + F5 | + a char-CNN vector of its word | 11.79% | 22.17% | 66 min |

- Word features help a little: about 6,000 fewer character errors, at twice the training time.
- The char-to-word CNN does not help.

### One-hot vs learned embeddings (M2, tuning subset; Member 2)

| Features | CER | WER | Best step |
| :--- | ---: | ---: | ---: |
| F2 one-hot | 11.27% | 23.31% | 80,000 |
| F3 embeddings | 11.22% | 23.15% | 115,000 |

The two are almost equal. The runs did not have the same budget (see `docs/M2_RESULTS.md`).

### Word embeddings trained from scratch (F6; Member 4)

This is a qualitative comparison with no CER of its own (`docs/M4_RESULTS.md` §4):
- Word2Vec groups Arabizi words by meaning.
- FastText groups them by spelling.
- Both show that one word has many spellings (`7aga`/`haga`, `3ayz`/`3ayez`), which makes word-level
  identities sparse.

### Amount of data: tuning subset vs one full pass

| Model | Tuning subset (200k chunks) | Full data (6.5M chunks, 1 epoch) |
| :--- | ---: | ---: |
| M2 F3 | 11.22% (120k steps, ≈38 passes) | 10.97% |
| M3 F3+F4 | 11.65% (30k steps, ≈10 passes) | 10.55% |

More distinct examples helped more than repeated passes over the same ones.

### Decoding: beam search vs greedy

| Model | Decoding | CER | WER | Time for 2,901 rows (T4) |
| :--- | :--- | ---: | ---: | ---: |
| M3 | beam 5, length penalty 0.6 | **10.55%** | **19.04%** | 27.9 min |
| M3 | greedy | 10.77% | 19.33% | 2.1 min |
| M4 | beam 5, length penalty 0.6 | 11.42% | 21.93% | 82 min |
| M2 | greedy CTC (its only mode) | 10.97% | 22.42% | not timed |

For M3, beam search is worth 0.22 CER points for about 13 times the decoding time. It fits the 3-hour
test-day budget (`INTERFACES.md` §10) up to about 18,000 rows.

## 4. Training curves

![dev_small CER during training](figures/comparison_dev_small_curves.png)

`dev_small` (188 rows) was checked every 5,000 steps. It is a diagnostic only, not an official score.
- M2 learns fastest at the start.
- M3 passes it after about 45,000 steps, and was the only model still improving at the end of its epoch.
- M4 starts slowest (17.9% at 5,000 steps) and levels off near 11%.

## 5. What M3's attention learned

![M3 attention, chunk 1](figures/m3_attention_1.png)

![M3 attention, chunk 2](figures/m3_attention_2.png)

- **A sharp, near-diagonal band:** the model learned that transliteration is almost monotonic, with no
  alignment given.
- **Two Franco characters for one Arabic letter:** `gh` → `غ`, `e2` → `ق` (`manate2`), `ay` → `ي`.
- **Silent vowels are skipped:** in `tadafok` → `تدفق`, each Arabic letter attends to its consonant.

Another example is in `figures/m3_attention_3.png`.

## 6. Conclusions

1. **M3 is the best model** on both CER (10.55%) and WER (19.04%). It removes about 19% of the baseline's
   character errors and 25% of its word errors, and it is still best with greedy decoding (10.77%).
2. **Character-level features are the right base.** Word-level information (F4) adds about 0.1 CER
   point, and F5 adds nothing.
3. **One pass over all the data beats many passes over a subset**, for both M2 and M3.
4. **The LSTM models beat the Transformer with this budget.** M4 learns slower and decodes about 3 times
   slower than M3.
5. **There is an error floor:** 7.7% of dev rows have references with text that is not in the Franco, and
   they hold 45% of all character errors (Member 4's error analysis).
6. **Proposed for test day: M3 with beam search**, pending the team's confirmation.

## 7. Reproduce

```
python scripts/compare_models.py --attention-checkpoint checkpoints/m3_f3f4_2026-12-12_full
```

Inputs:
- each run's `experiments/results/<run>.json` and `checkpoints/<run>/run_info.json`;
- for the attention plots, the M3 checkpoint (private Kaggle dataset `arabizi-m3-final`).

Outputs go to `experiments/results/comparison/` (git-ignored). The figures above are copies of those files.
