# Workload Distribution

**Team size:** 4 · **Timeline:** Week 10 → Week 13 (compressed plan, about 3.5 weeks)
**Rules everyone follows:** `INTERFACES.md` (the signed team contract)

## Principles

1. **Everyone writes code.** Each member owns one complete slice: a data or infrastructure part, at least one feature representation, one model, and one evaluation or inference part. There is no "git organizer", "integrator", or "report-only" role.
2. **Every file has one owner.** The owner writes the file and answers for it. The other members review it and may suggest changes.
3. **Shared Git workflow.** Everyone works on their own branches (`m1/<topic>`, `m2/<topic>`, …), opens their own pull requests, and merges them after **one approval from a peer**. Reviewers rotate (§5). Each member resolves their own merge conflicts.
4. **The contract comes first.** On Week 10, Day 1 the team reads and signs `INTERFACES.md`. It fixes the data formats, the chunking rules, the vocabulary, the batch format, the model interface and the results format, so the four members can work in parallel without waiting for each other.
5. **Everyone understands the whole project.** Members are graded individually on their understanding, so each member presents their slice to the team in Week 12 and must be able to explain all four models.

---

## 1. What the Dataset Means for the Work

The full scan of `dataset.csv` (`INTERFACES.md` §1) shaped this plan:

| Fact | Effect on the work |
| :--- | :--- |
| 3.25 GB file, rows span several lines | The CSV is converted to Parquet once (Member 1); nobody else opens the raw CSV |
| Each row is a **document** (median about 2,000 characters, 13 lines) | Rows are cut into **aligned chunks of at most 256 characters** (Member 1). Models train on chunks; predictions are joined back into rows (Member 4) |
| Non-empty lines align in 88% of rows, sentences inside them in 99% | The chunker ignores empty lines, aligns by line, then by sentence. Training data is **6.52 million chunks / 926 million characters** (measured after the course-notes cleaning) |
| Words rarely align one-to-one (Arabic joins words) | The word-level baseline learns word pairs only from lines with equal word counts (44% of aligned lines) and falls back to character n-grams |
| 1.25 billion characters in total | "Full" training means a **step budget**, not many epochs. Tuning uses 200,000 chunks |
| Kaggle sessions stop after 12 hours | The shared trainer **must resume** from checkpoints (Member 3) |
| Dev rows are about 2,000 characters each | Metrics need a fast edit-distance library (Member 2). Dev = 3,000 rows, `dev_small` = 200 rows |
| Target keeps diacritics, Latin words, digits, emojis | Error analysis measures each of these error types separately (Member 4) |

---

## 2. Ownership Overview

| | Member 1 | Member 2 | Member 3 | Member 4 |
| :--- | :--- | :--- | :--- | :--- |
| **Main area** | Data pipeline + baseline | Character representations + CTC | Word representations + Seq2Seq | Transformer + inference |
| **Features** | F1 Char n-grams | F2 One-hot, F3 Trainable char embeddings | F4 Word features, F5 Char-to-word encoder | F6 Self-trained word embeddings + context windows |
| **Model** | M1 Word dictionary + char n-gram fallback | M2 Char BiLSTM + CTC | M3 Seq2Seq LSTM + Attention | M4 Char Transformer |
| **Shared component** | CSV → Parquet, cleaning, splits, **chunker**, team Kaggle dataset | Tokenizer, vocabulary, data loader, **metrics** | **Trainer** (with resuming), callbacks, decoding, model comparison | Config, seed, logger, **predictor**, `predict.py`, demo, error analysis |
| **Report sections** | Dataset analysis, Preprocessing and chunking, Baseline | Character features, M2, Evaluation metrics, Char-vs-word study | Word features, M3, Training procedure, Model comparison | M4, Inference pipeline, Error analysis, Final selection, Demo |

---

## 3. Detailed Tasks per Member

### Member 1: Data Pipeline and Statistical Baseline (Mostafa Samir)

| File | Task |
| :--- | :--- |
| `scripts/preprocess.py` | Read the 3 GB CSV in pieces of 50,000 rows (UTF-8 with BOM, multi-line fields) → Parquet → cleaned rows → splits → chunks; log every count kept and dropped |
| `src/preprocessing/cleaner.py` | Remove the 12 rows with empty text and the 14 duplicate pairs; remove invisible characters (including the byte-order mark); replace tabs |
| `src/preprocessing/normalizer.py` | Collapse spaces and trim inside each line; keep case, digits, punctuation and line breaks (`INTERFACES.md` §4); the optional lowercasing used by the ablation |
| `src/preprocessing/splitter.py` | Dev = 3,000 rows from 4 length buckets, `dev_small` = 200 rows, rest = train; the 200,000-chunk tuning subset; seed 42 |
| `src/preprocessing/chunker.py` | **Franco-side splitting** (lines → sentences → packs of at most 256 characters); **training alignment** (line pairs → sentence pairs); noise filter 0.6–1.2; **joining** predicted chunks back into rows |
| `src/features/char_ngrams.py` | **F1**: character n-grams (n = 1…4) and their most likely Arabic mapping |
| `src/models/ngram_baseline.py` | **M1**: Franco word → most common Arabic word, learned from lines with equal word counts; unseen words go through the character n-gram mapping (longest match first) |
| `configs/base.yaml`, `configs/ngram_baseline.yaml` | Shared paths, seed, chunk size, noise-filter range; baseline settings |
| `notebooks/01_eda.ipynb`, `02_preprocessing_analysis.ipynb` | Dataset statistics (start from the scan scripts already written); chunking statistics; lowercasing ablation |
| `tests/test_preprocessing.py` | Case, digits and line breaks survive cleaning; split → join gives the original row back |
| **Also** | Uploads the Parquet files as the team's private Kaggle dataset |

**Key outputs:**
- **W10 Day 2:** a first `chunks_train` built from 50,000 rows, so the others can start training on real data.
- **W10 Day 3:** the full Parquet files and frozen splits.
- **W10 Day 7:** M1 baseline CER on the full dev split.

---

### Member 2: Character Representations and BiLSTM + CTC (Adam Amr)

| File | Task |
| :--- | :--- |
| `src/preprocessing/tokenizer.py` | Character tokenizer (both scripts) and word tokenizer with clitic splitting (`w`, `l`, `b`, `el`) for the word-level features |
| `src/features/vocab.py` | Two vocabularies built from the training chunks; minimum frequency 50; fixed special-token IDs 0–4 |
| `src/features/one_hot.py` | **F2**: one-hot character encoding |
| `src/features/char_embeddings.py` | **F3**: trainable character embedding layer (also used by M3 and M4) |
| `src/models/bilstm_ctc.py` | **M2**: stacked character BiLSTM with CTC loss; each input step repeated twice; CTC clean-up decoding |
| `src/training/dataset.py` | Chunk dataset: turns text into IDs batch by batch, groups similar lengths, supports the `train` / `train_tune` / `dev` / `dev_small` subsets, CTC option |
| `src/evaluation/metrics.py` | **CER, WER, exact match** on full rows, with a fast edit-distance library (the official metrics; everyone uses this file) |
| `scripts/build_features.py`, `scripts/evaluate.py` | Build the vocabularies; evaluate any checkpoint on the full dev split and write the results and predictions files |
| `configs/bilstm_ctc.yaml` | M2 hyper-parameters |
| `notebooks/03_feature_comparison.ipynb` | **Char-level vs word-level study**: F2 vs F3 vs F4/F6 on the tuning data, same step budget |
| `tests/test_metrics.py` | Metrics checked against hand-calculated examples, including multi-line rows |

**Key outputs:**
- **W10 Day 3:** `vocab.py`, `dataset.py` and `metrics.py` merged (everyone depends on them).
- **End of W11:** M2 trained on the full chunk pool.
- **W12 mid-week:** the char-vs-word study.

---

### Member 3: Word-Level Features, Seq2Seq with Attention, Training Loop (Ali Osama)

| File | Task |
| :--- | :--- |
| `src/features/word_features.py` | **F4**: word index, length, digit/vowel pattern, clitic flags, position in the line |
| `src/features/char2word.py` | **F5** (stretch goal): char-CNN encoder that turns a word's characters into one word vector |
| `src/models/seq2seq_attention.py` | **M3**: LSTM encoder–decoder with attention over the 256-character chunk; teacher forcing; word-aware encoder (F4) |
| `src/training/trainer.py` | Shared training loop for M2, M3 and M4: mixed precision, gradient clipping 1.0, step budget, **"last" checkpoint every 1,000 steps and resume after Kaggle's 12-hour limit** |
| `src/training/callbacks.py` | Evaluation on `dev_small` every 5,000 steps, keep the best checkpoint, early stopping after 4 evaluations without improvement, learning-rate schedule |
| `src/inference/decoding.py` | Greedy decoding and beam search (beam 5, length penalty 0.6, max length 1.3 × input + 10) |
| `scripts/train.py` | Train any model from its config, with a resume option |
| `scripts/compare_models.py` | Collect every results file into one comparison table and plots |
| `configs/seq2seq_attention.yaml` | M3 hyper-parameters |
| `notebooks/04_model_comparison.ipynb` | Final CER / WER / exact-match comparison of all runs |
| `tests/test_features.py` | Feature output shapes and edge cases |

**Key outputs:**
- **W10 Day 4:** the first version of the trainer, with resuming, merged. Until then, M2 and M4 use a short training loop of their own.
- **End of W11:** M3 trained with beam search.
- **W12 mid-week:** attention plots and the comparison table.

---

### Member 4 : Transformer, Inference Pipeline, Error Analysis, Demo (Amira El Sayed)

| File | Task |
| :--- | :--- |
| `src/utils/config.py`, `src/utils/seed.py`, `src/utils/logger.py` | Config loading with one data-folder setting (runs locally and on Kaggle unchanged); seed; experiment logging |
| `src/features/word_embeddings.py` | **F6**: Word2Vec / FastText trained **from scratch on the training split only** (no external or pretrained vectors) |
| `src/features/context_features.py` | Previous-chunk context option and neighbouring-word windows (stretch goal) |
| `src/models/transformer.py` | **M4**: character-level Transformer encoder–decoder on 256-character chunks |
| `src/inference/predictor.py` | Load any checkpoint → clean → chunk → **batched** prediction → join back into rows with the original line breaks |
| `scripts/predict.py` | `test.csv` (read like the training CSV) → submission CSV with one record per row and line breaks kept; automatic checks before submitting |
| `src/evaluation/error_analysis.py` | Errors split by type: Arabizi digits (`2` / `3` / `7` …), diacritics, Latin words, numbers, hamza / taa marbuta, seen vs unseen words, row length |
| `notebooks/05_error_analysis.ipynb` | Error analysis across all models |
| `demo/app.py` | Interactive demo: a short Arabizi sentence or a whole paragraph in, Arabic script out |
| `configs/transformer.yaml` | M4 hyper-parameters |
| `tests/test_models.py` | Smoke tests: every model runs predict and save → load on a tiny input |

**Key outputs:**
- **W10 Day 2:** config, seed and logger merged.
- **End of W11:** M4 trained; `predict.py` checked **and timed** on the full dev split (about 6 million characters).
- **End of W12:** error analysis and the working demo.

---

## 4. Timeline

| When | Member 1 | Member 2 | Member 3 | Member 4 |
| :--- | :--- | :--- | :--- | :--- |
| **W10 · Day 1** | Team meeting: read and sign `INTERFACES.md` (the dataset checks are already done) | ← | ← | ← |
| **W10 · Days 1–3** | CSV → Parquet; cleaning; **chunker**; 50k-row chunks (Day 2); **full splits + chunks + Kaggle dataset (Day 3)** | Tokenizer; **vocab + data loader + metrics (Day 3)** | **Trainer with resuming (Day 4)** + callbacks | Config, seed, logger (Day 2); start writing the Transformer |
| **W10 · Days 4–7** | F1 char n-grams; **M1 baseline + first full-dev CER** | F2 one-hot, F3 embeddings, M2 code; first run on tuning data | F4 word features, M3 code; first run on tuning data | M4 code; first run on tuning data; predictor skeleton |
| **W11** | Lowercasing ablation; chunking statistics for the report | Tune M2, then the **full run**; start the char-vs-word study | Beam search; tune M3, then the **full run** | F6 embeddings; tune M4, then the **full run**; **`predict.py` checked and timed on dev** |
| **W12 · first half** | Final tuning; **results frozen mid-week** | ← | ← | ← |
| **W12 · second half** | Report: dataset, preprocessing, chunking, baseline | Report: char features, M2, metrics, char-vs-word study | Comparison table + attention plots; report: word features, M3, training | Error analysis + demo; report: M4, inference, errors |
| **W12 · last day** | **Team decision on the final model** (lowest full-dev CER) | ← | ← | ← |
| **W13** | **Test day:** everyone runs `predict.py` with their own best model; the team checks the submission; demo rehearsal | ← | ← | ← |

### Time-Saving Rules
- **Tune on 200,000 chunks.** Only the best setup of each model gets a full run.
- **A full run is a step budget.** It runs for about **2 Kaggle sessions (about 24 GPU hours)** per model, resuming between sessions, not a fixed number of epochs.
- **GPU budget.** Each member trains on their own Kaggle account (about 30 GPU hours a week). Long runs start in the evening, so a session is never wasted.
- **Stretch goals.** F5 (char-to-word encoder) and the context-window features are done only if time allows. Without them the team still has 5 feature types (F1, F2, F3, F4, F6), above the minimum of 3.
- **Safety net.** M1 and M2 must be finished by the end of Week 11. Together they already meet the "at least 2 models" requirement, even if M3 or M4 run late.
- **Daily check-in.** A 10-minute stand-up each day so that blocked work shows up early.

---

## 5. Code Review Rotation

| Author | Reviewer | Why this pairing |
| :--- | :--- | :--- |
| Member 1 | Member 4 | Member 4's predictor uses the chunker and cleaning directly |
| Member 2 | Member 3 | Member 3's trainer uses the data loader directly |
| Member 3 | Member 2 | Member 2's M2 runs on the trainer |
| Member 4 | Member 1 | Member 1 checks that prediction joins chunks back exactly as the chunker split them |

Each reviewer is the main user of the code they review, so interface mistakes are found early.

---

## 6. Contribution Summary

| Member | Features | Model | Pipeline / Shared Code | Notebooks | Tests |
| :--- | :---: | :---: | :--- | :---: | :---: |
| Member 1 | F1 | M1 | Parquet conversion, cleaning, splits, chunker | 2 | 1 |
| Member 2 | F2, F3 | M2 | Tokenizer, vocabulary, data loader, metrics, evaluation script | 1 | 1 |
| Member 3 | F4, F5 | M3 | Trainer with resuming, callbacks, decoding, model comparison | 1 | 1 |
| Member 4 | F6 + context | M4 | Config / seed / logger, predictor, test prediction, error analysis, demo | 1 | 1 |

Every member owns **at least one feature representation and one model**, so each person contributes directly to the modelling work that is graded.
