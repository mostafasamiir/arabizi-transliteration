# M3 Results: Seq2Seq + Attention, and the Character vs Word Feature Study

Owner: Member 3. All numbers are **full development split (2,901 rows)**, scored by `scripts/evaluate.py`
with the official metric code. Training ran on Kaggle (one T4 GPU) with dataset version 2. Lower CER and
WER are better.

## 1. Final M3 run

| Run | Features | Training data | Steps | Train time | CER | WER | Exact rows |
|---|---|---|---:|---:|---:|---:|---:|
| `m3_f3f4_2026-12-12_full` | F3 + F4 | all 6,523,898 chunks, 1 epoch | 101,939 | 160 min | **10.55%** | **19.04%** | 1 / 2,901 |

- The run stopped as planned after one epoch (`stop_reason: max_epochs`). Its best `dev_small` checkpoint
  was the last one (step 101,939), so the model was still improving slowly.
- `dev_small` CER during training fell from 14.0% (5k steps) to 11.5% (30k), 10.7% (65k), and 10.4% (end).
  The scheduler halved the learning rate three times (1e-3 to 1.25e-4) as progress slowed.
- For comparison: full-trained M2 + F3 has 10.97% CER / 22.42% WER (`docs/M2_RESULTS.md`). The tuning-run F2/F3 feature comparison is also in that file. Full-trained M4 (F3) has 11.42% / 21.93% (`docs/M4_RESULTS.md`), and M1 has 12.96% / 25.29% (`m1_f1_2026-12-13_official`). M3 is best on both CER and WER; the full ranking is in `docs/report/member3_sections.md` (Table 1) and `notebooks/04_model_comparison.ipynb`.

## 2. Beam search against greedy decoding

Same checkpoint, same 2,901 rows, Kaggle T4:

| Decoding | CER | WER | Time for 2,901 rows |
|---|---:|---:|---:|
| Beam search (beam 5, length penalty 0.6) | **10.55%** | **19.04%** | 27.9 min |
| Greedy | 10.77% | 19.33% | 2.1 min |

Beam search removes about 12,000 character errors, but it is about 13 times slower. The test-day rule says to
use greedy if beam would take over 3 hours. Beam takes about 0.58 s per row, so it fits the rule for test
sets up to about 18,000 rows. Greedy M3 (10.77%) also beats full-trained M2 (10.97%).

## 3. Feature study: characters only vs adding word-level features

This is the same M3 model, trained on the same data with the same settings. Only the input features change.

- Data: the frozen 200,000-chunk `train_tune` subset.
- Budget: 30,000 steps each (about 9.6 passes over the subset).
- Evaluation: beam search on full dev.

| Run | Features | What the model sees for each Franco character | CER | WER | Train time |
|---|---|---|---:|---:|---:|
| `m3_f3_2026-12-12_tune` | F3 | learned character embedding only | 11.76% | 22.21% | 24 min |
| `m3_f3f4_2026-12-12_tune` | F3 + F4 | + its word's ID, length, digit/vowel pattern, `el/w/l/b` prefix flags, position | **11.65%** | **22.01%** | 47 min |
| `m3_f3f4f5_2026-12-12_tune` | F3 + F4 + F5 | + a char-CNN vector of its word | 11.79% | 22.17% | 66 min |

Greedy decoding shows the same order: 12.10% / 12.05% / 12.23% CER.

**What this shows**

- **Characters carry almost all of the information.** The characters-only model is within 0.11 CER points
  of the best one.
- **Word-level features (F4) help a little.** They remove about 6,000 character errors (−0.9% relative) and
  about 2,000 word errors. They also double the training time, because of the 164,124-word embedding table
  and the per-word feature computation.
- **The character-to-word encoder (F5) did not help.** It is slightly worse than F3 alone, and the slowest.
  Its word vector is computed from the same characters the encoder already reads, so it adds little new
  information within this budget.
- **We chose F3 + F4 for the full run**, because it scored best and was the only version still improving at 30,000 steps.

Answer to the assignment's question: **character-level features are the right base for this task**, and
word-level context is a small but real improvement on top of them.

## 4. What the errors look like

These examples are from the full run's dev predictions (`m3_f3f4_2026-12-12_full_predictions.parquet`).

- **Some references are reworded translations, not transliterations.** The Franco `7aga mawgooda 3ashan
  tlobeyat mo3ayana` is transliterated faithfully as `حاجة موجودة عشان تلبي المعينة`, but the reference
  reads `حاجة مصممة من قبل البشر عشان تلبي احتياج`. No transliteration model can match such rows, so they
  put a floor under CER.
- **Spelling variants count as errors.** For example, `إذا` vs `اذا`, and `تغيرات` vs `تغييرات`. The
  project forbids spelling normalization, so these remain errors.
- **Real model errors** concentrate on codes and acronyms. For example, `O157` became `أو١٥٧`, and `ADHD`
  became `إيه دي إتش دي` where the reference has the Arabic medical term.

## 5. Attention

`experiments/results/comparison/attention_<i>.png` (from `scripts/compare_models.py
--attention-checkpoint checkpoints/m3_f3f4_2026-12-12_full`) shows the attention weights for `dev_small` chunks:

- **A sharp, almost diagonal band.** Transliteration is close to monotonic, and the model learned that
  without any given alignment.
- **Two Franco characters for one Arabic letter.** For `gh` → `غ`, `2` → `ق` (`manate2`), and `ya` → `ي`,
  the weight is split over both Franco characters.
- **Silent vowels get almost no attention.** In `tadafok` → `تدفق`, the `a` and `o` are skipped. Each
  Arabic letter looks at its consonant.
- Spaces in the output attend to the Franco space, which keeps word boundaries aligned.

## 6. How to reproduce

The Kaggle commands are in `docs/kaggle_training.md`. Each run used:

```
python scripts/train.py --config configs/seq2seq_attention_f3.yaml --run-name m3_f3_2026-12-12_tune     --train-data tune --max-steps 30000
python scripts/train.py --config configs/seq2seq_attention.yaml    --run-name m3_f3f4_2026-12-12_tune   --train-data tune --max-steps 30000
python scripts/train.py --config configs/seq2seq_attention_f5.yaml --run-name m3_f3f4f5_2026-12-12_tune --train-data tune --max-steps 30000
python scripts/train.py --config configs/seq2seq_attention.yaml    --run-name m3_f3f4_2026-12-12_full   --train-data full --max-time-min 690
```

Each run was then scored with `scripts/evaluate.py --split dev`. The final checkpoint (weights, config and
vocabularies) is kept in a private Kaggle dataset shared with the team.
