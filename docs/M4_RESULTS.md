# M4 Results: Character Transformer, Error Analysis and F6

Owner: Member 4 (Amira El Sayed). All CER/WER numbers are on the **full development split (2,901 rows)**,
scored by `scripts/evaluate.py` with the official metric code. Training and scoring ran on Kaggle (one T4
GPU) with dataset version 2. Lower CER and WER are better.

## 1. Final M4 run

| Run | Features | Training data | Steps | Train time | CER | WER | Exact rows |
|---|---|---|---:|---:|---:|---:|---:|
| `m4_f3_2026-12-12_full` | F3 | all 6,523,898 chunks, 1 epoch | 101,939 (best 100,000) | 182 min | **11.42%** | **21.93%** | 2 / 2,901 |

- Model: 3 encoder + 3 decoder layers, d_model 256, 4 heads, feed-forward 1024, dropout 0.1, label
  smoothing 0.1; **5,990,914 parameters**. AdamW, learning rate 5e-4 with 4,000 warm-up steps
  (`configs/transformer.yaml`).
- Speed: about 13.5-14 training steps per second on one T4 with mixed precision.
- The run stopped as planned after one epoch (`stop_reason: max_epochs`). The best `dev_small` checkpoint
  was step 100,000 (CER 11.11%); the last check at 101,939 was 11.12%, so the model had levelled off.
- `dev_small` CER during the full run (from `run_info.json`): 17.9% at 5,000 steps, 14.4% at 10,000,
  12.3% at 30,000, 11.5% at 50,000, 11.3% at 75,000 and 11.1% at 100,000. Most of the gain came in the
  first 50,000 steps; the last 50,000 gained only 0.4 points. The learning rate was halved three times
  (5e-4 → 6.25e-5) when the curve flattened.

**Compared with the other models** (full dev): M1 ≈ 14.9%, full-trained M2 (F3) 10.97% / 22.42%, M3 (F3+F4)
10.55% / 19.04%. M4 is 0.45 CER points behind M2, but its WER is 0.49 points lower; it is 0.87 CER points behind M3.

## 2. Decoding time (test-day rule)

| Decoding | Rows | Time on a T4 |
|---|---:|---:|
| Beam search (beam 5, length penalty 0.6) | 2,901 | **82 min** (1 h 22 min) |

The test set is about the same size as dev, so M4 with beam search fits the 3-hour limit
(`INTERFACES.md` §10). The decoder uses a cache: each step only computes the newest output position
instead of re-running the whole decoder (`tests/test_models.py` checks that both give the same scores).

## 3. Error analysis of M4 (full dev)

From `src/evaluation/error_analysis.py` on `m4_f3_2026-12-12_full_predictions.parquet`.

**Where the errors come from**

| Finding | Number |
|---|---|
| Rows whose output is under 90% of the reference length | 223 of 2,901 (7.7%) |
| Share of all character errors in those rows | **45%** |
| CER without those rows | **7.5%** |

In these rows the reference contains text that is **not in the Franco at all** (for example a whole
paragraph of Arabic for a short bullet list of Franco). The model's output length follows the Franco
(output/Franco length ratio 0.80 in both groups), while the reference/Franco ratio is 1.03 for these rows
against 0.82 for the rest. This is a data issue, not a model failure: no model can write text that is not
in its input.

**Error rate by character category** (reference characters replaced or deleted)

| Category | Error rate |
|---|---:|
| Latin letters | 100% |
| Diacritics (tanween, shadda …) | 42.5% |
| Hamza forms ء أ إ آ ؤ ئ (Arabizi `2`) | 17.2% |
| ط (Arabizi `6`) | 15.6% |
| ق (Arabizi `8` / `9` / `2`) | 14.2% |
| Plain alef ا | 11.5% |
| Taa marbuta / haa ة ه | 11.2% |
| Alef maqsura / yaa ى ي | 10.4% |
| ح (Arabizi `7`) | 9.3% |
| ع (Arabizi `3`) | 8.9% |
| Other Arabic letters | 8.6% |
| Digits ٠-٩ | 6.6% |
| Space (word boundaries) | 5.6% |
| Line breaks | 4.5% |

- **Latin words** are always wrong: references keep English as written (`PM2.5`, `EPHT`), while the model
  writes it in Arabic letters (`بي إم ٢.٥`).
- **Diacritics and hamza** are the hardest Arabic characters: the Franco gives no signal for them.
- The Arabizi digits **`3` (ع) and `7` (ح)** are learned well (under 10% error).
- The most common error is a **deleted** character (ا, space, ل, ي), mostly from the rows above.
- CER after spelling normalization (ى→ي, أإآ→ا, no diacritics) is 11.0%, against 11.4%: spelling variants
  are only a small part of the error. *(Diagnostic only, never used to choose models.)*

**CER by Franco row length**

| Franco length | Rows | CER |
|---|---:|---:|
| < 1,400 | 720 | 8.2% |
| 1,400-2,000 | 735 | 5.7% |
| 2,000-3,100 | 718 | 7.4% |
| ≥ 3,100 | 728 | **16.6%** |

## 4. F6: word embeddings trained from scratch

`python -m src.features.word_embeddings --max-chunks 500000`: Word2Vec and FastText (skip-gram, 100
dimensions) trained only on the Franco side of 500,000 training chunks. **167,131 words**, 8 min on Kaggle CPU.

| Word | Word2Vec nearest words | FastText nearest words |
|---|---|---|
| `3ayz` (want) | 3ayez, m7tag, nawy, mst3d, 3noh | 3ayzh, 3ayzny, 3ayzneh, 3ayzha, 3ayzenk |
| `7aga` (thing) | haga, 7agat, tfr7, khatwa, tfre7 | k7aga, haga, b7aga, fe7aga, 7agat |
| `ana` (I) | Ana, Wana, wana, hb2a, fana | Ana, Wana, wana, atmana, 2bnny |

- **Word2Vec groups words by meaning** (context): "want" is next to "need" (`m7tag`) and "intending" (`nawy`).
- **FastText groups words by spelling** (character n-grams): the same word with prefixes and suffixes, and it
  gives a vector even to spellings it never saw.
- Both show how many ways Arabizi writes one word (`7aga`/`haga`, `3ayz`/`3ayez`, `ana`/`Ana`): a reason the
  character-level models do better than word-level ones.
