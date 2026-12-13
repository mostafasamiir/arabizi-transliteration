# Egyptian Arabizi → Arabic Script Transliteration

**Natural Language Processing — Fall 2026**
Computer Engineering Department, Faculty of Engineering, Cairo University

---

## 1. Overview

Many Egyptians write Arabic online with Latin letters and digits. This is called **Arabizi** or **Franco-Arabic** (for example, `ana 3ayza aroo7 el gam3a`). Arabizi has no fixed spelling. One word can be written several ways, and digits stand for Arabic sounds that Latin letters do not have:

| Arabizi symbol | Arabic letter | Arabizi symbol | Arabic letter |
| :---: | :---: | :---: | :---: |
| `2` | ء / أ / إ | `5` / `kh` | خ |
| `3` | ع | `7` | ح |
| `3'` / `gh` | غ | `6` | ط |
| `7'` / `kh` | خ | `8` / `9` | ق (less common) |

The system reads **only the Franco text** and writes the matching **Egyptian Arabic text in Arabic script**. It keeps the dialect and the meaning, and it does **not** translate into Modern Standard Arabic.

| Input (Arabizi) | Expected Output |
| :--- | :--- |
| `ana 3ayza aroo7 el gam3a` | أنا عايزة أروح الجامعة |
| `enta 3amel eh?` | أنت عامل إيه؟ |
| `ana mesh fahma el mawdoo3` | أنا مش فاهمة الموضوع |
| `momken tes3edny?` | ممكن تساعدني؟ |

> **Note:** The project PDF shows the Arabic examples with the words in reverse order. The dataset itself stores Arabic in normal reading order, so this was only a copy-paste display problem.

---

## 2. Rules and Constraints

- **Use only `dataset.csv`.** Any external dataset, lexicon, or pretrained model trained on outside data gives the project a grade of **ZERO**. Embeddings (Word2Vec / FastText) may only be trained from scratch on our own training split.
- **Ranking metric:** Character Error Rate (**CER**). Lower is better.
- **Also reported:** Word Error Rate (**WER**) and **exact-match accuracy**.
- **Hidden test set:** released only **one day** before the final delivery, so prediction must run with a single command.
- **Requirements:** at least **3 feature representations** and at least **2 models**, compared on our own development split.

---

## 3. Dataset

| File | Rows | Columns |
| :--- | :--- | :--- |
| `data/raw/dataset.csv` (3.25 GB, UTF-8 with BOM) | 542,947 | `ID`, `Franco`, `Egyptian` |
| `data/raw/test.csv` (given on the day before delivery) | hidden | `ID`, `Franco` |

**Key facts from the full scan** (all numbers are in `INTERFACES.md` §1):
- Each row is a **whole document**, not a sentence: median 1,993 Franco characters, 322 words and 13 lines. In total that is 1.25 billion Franco characters.
- Non-empty lines match between Franco and Arabic in 88% of rows (69% if empty lines are counted; the Franco side often has extra blank lines), and sentences inside matching lines match 99% of the time. Words almost never match one-to-one, because Arabic joins words (`w t7weel` → `وتحويل`).
- The Arabic side is 72–104% as long as the Franco side.
- The target keeps diacritics (83% of rows), Latin names and terms (33% of rows), digits and emojis, so the output must reproduce them.
- Some targets are rewritten rather than transliterated (`NASA` → `وكالة ناسا`), which sets a lower limit on the CER any model can reach.

**Development split strategy** (frozen on Week 10, Day 3):
- **3,000 dev rows** chosen (about 6 million characters) and a **200-row `dev_small`** for checks during training; seed 42. The rest is training data. After the course-notes cleaning **2,901 / 188** of them remain.
- Drawn evenly from four row-length buckets.
- The split is done by row **before** chunking, so no row's chunks appear in both train and dev (prevents leakage).
- The split IDs are saved to `data/splits/`, so every member trains and evaluates on exactly the same data.

**Handling the size:**
- The CSV is read once, in pieces of 50,000 rows, and saved as Parquet. Every later step reads the Parquet files.
- For training, rows are cut into **aligned chunks of at most 256 Franco characters**: first by non-empty line, then by sentence (long sentences by comma). That gives 6.52 million chunks. At prediction time the chunks are joined back, and scores are always computed on full rows.
- Training runs can resume from a checkpoint, because Kaggle sessions stop after 12 hours.

---

## 4. Pipeline

```
 Franco text
     │
     ▼
┌──────────────────────┐   CSV → Parquet, cleaning (invisible chars, whitespace),
│ 1. Preprocessing     │   keep case, digits, punctuation, diacritics,
│                      │   line + sentence alignment → chunks of ≤ 256 characters
└─────────┬────────────┘   tokenization: character-level and word-level views
          ▼
┌──────────────────────┐   F1 character n-grams        F4 word-level features
│ 2. Feature           │   F2 one-hot characters       F5 char-to-word encoding
│    Extraction        │   F3 trainable char embeds    F6 self-trained word embeds
└─────────┬────────────┘                               (+ context window features)
          ▼
┌──────────────────────┐   M1 statistical n-gram / dictionary baseline
│ 3. Model Building    │   M2 character BiLSTM + CTC
│                      │   M3 Seq2Seq LSTM with attention
└─────────┬────────────┘   M4 Transformer encoder–decoder
          ▼
┌──────────────────────┐   CER (ranking) · WER · exact match on the dev split,
│ 4. Evaluation &      │   error analysis, best system selected
│    Testing           │   → predictions for the hidden test set + demo
└──────────────────────┘
```

### 4.1 Preprocessing (final decisions; see `INTERFACES.md` §2 and §4)
| Decision | Reason |
| :--- | :--- |
| Keep letter case (no lowercasing) | 76% of rows contain capitals, which mark names and English terms that are written differently in Arabic. With about 990M training characters, the extra symbols cause no sparsity. Lowercasing is tested as an ablation. |
| Keep every digit | `3`, `2` and `7` are among the most common characters in the input. |
| Do **not** squash repeated letters | The model learns from the data that `gedaaan` → `جدا`; squashing would lose counts such as `ههههه`. |
| Do **not** split punctuation | 99.9% of `?` in the target are attached to the word, so character models must copy that exactly. |
| Remove invisible characters; collapse whitespace inside lines; keep line breaks | Line breaks are needed for chunking and appear in the output. |
| Drop training chunks whose Arabic ÷ Franco length is outside 0.6–1.2 | The normal range is 0.72–1.04; pairs outside it are rewritten or misaligned. |
| Map apostrophe variants (`’` `‘` `` ` `` `´`) to `'` in the Franco input | They are the same Arabizi symbol (`3'` = غ); input side only, so the score cannot suffer. |
| Keep Arabic targets as they are, apart from whitespace cleanup | The output is graded exactly as written, including diacritics. |
| Do **not** normalize Arabic spelling (ى→ي, أإآ→ا) | Those letters are 2.47% of the target, so normalized output would add at least 0.0247 CER. The raw spelling is 98–99% consistent (في 99.2%, اللي 98.8%), so the model learns the majority form. |

### 4.2 Feature Representations
| ID | Representation | Level | Used by |
| :--- | :--- | :--- | :--- |
| F1 | Character n-grams (n = 1…4) | Character | M1 |
| F2 | One-hot character vectors | Character | M2 |
| F3 | Trainable character embeddings | Character | M2, M3, M4 |
| F4 | Word-level features (word index, length, digit/vowel pattern, clitic flags such as `w` / `el`, position in the line) | Word | M3 |
| F5 | Character-to-word encoder (char-CNN → word vector) *(stretch goal)* | Char → Word | M3 |
| F6 | Word2Vec / FastText trained **only on our training split** + previous-chunk context | Word + Context | M4 |

The experiments must answer the project's question directly: **are character-level features better than word-level features for transliteration?** `notebooks/03_feature_comparison.ipynb` compares them under the same training budget.

### 4.3 Models
| ID | Model | Main idea |
| :--- | :--- | :--- |
| M1 | Statistical baseline | Learns Franco word → Arabic word pairs from lines that have the same number of words on both sides, picks the most common Arabic form, and falls back to character n-gram mapping for unseen words. Fast and easy to interpret. |
| M2 | Char BiLSTM + CTC | Reads Franco characters and emits Arabic characters. CTC handles the different lengths without an explicit alignment; each input step is repeated twice to leave room for blanks. |
| M3 | Seq2Seq LSTM + Attention | Encoder–decoder with attention over the 256-character chunk, word-aware encoder (F4), and beam-search decoding. |
| M4 | Transformer | Character-level encoder–decoder with self-attention, so every character can use context from the whole chunk. |

All neural models work on chunks of at most 256 characters; the predictor joins the chunks back into full rows.

### 4.4 Evaluation
- **CER** = character edit distance divided by the number of reference characters (this is the ranking metric).
- **WER** = word edit distance divided by the number of reference words.
- **Exact match** = percentage of rows predicted perfectly (close to 0 for whole documents, but still reported).
- All three are computed on **full rows** of the 3,000-row dev split, never on chunks.
- Error analysis looks at: confusions per Arabizi symbol (for example `3` vs `2`, `a` → ا/ى/ة), diacritics, Latin words, numbers, alef/hamza/taa-marbuta errors, seen vs unseen words, and row length.

---

## 5. Project Structure

```
Project/
├── README.md                     ← this file
├── WORKLOAD.md                   ← task ownership for the 4 members
├── INTERFACES.md                 ← team contract: data formats, model API, results format
├── NLP-Project-F26.md            ← official project document
├── requirements.txt              ← Python dependencies
├── .gitignore                    ← keeps data/, checkpoints/ and large files out of git
│
├── configs/                      ← one YAML per experiment (hyper-parameters, paths)
│   ├── base.yaml                 ← shared settings: seed, paths, splits, chunk size, noise filter
│   ├── ngram_baseline.yaml
│   ├── bilstm_ctc.yaml
│   ├── seq2seq_attention.yaml
│   └── transformer.yaml
│
├── data/
│   ├── raw/                      ← dataset.csv, test.csv (never edited, never committed)
│   ├── processed/                ← Parquet rows + chunks, vocabularies
│   └── splits/                   ← fixed train / dev / dev_small ID lists
│
├── notebooks/                    ← exploration and analysis (no training logic here)
│   ├── 01_eda.ipynb              ← dataset statistics, symbol distributions
│   ├── 02_preprocessing_analysis.ipynb
│   ├── 03_feature_comparison.ipynb  ← char-level vs word-level study
│   ├── 04_model_comparison.ipynb    ← CER / WER / EM table + plots
│   └── 05_error_analysis.ipynb
│
├── src/                          ← reusable library code
│   ├── preprocessing/
│   │   ├── cleaner.py            ← broken / duplicate rows, invisible characters
│   │   ├── normalizer.py         ← invisible characters, whitespace (case and digits are kept)
│   │   ├── tokenizer.py          ← character and word tokenization
│   │   ├── splitter.py           ← de-duplication + stratified train/dev split
│   │   └── chunker.py            ← line + sentence alignment into ≤256-char chunks; joins predictions back
│   ├── features/
│   │   ├── vocab.py              ← Franco / Arabic character vocabularies, special tokens
│   │   ├── char_ngrams.py        ← F1
│   │   ├── one_hot.py            ← F2
│   │   ├── char_embeddings.py    ← F3
│   │   ├── word_features.py      ← F4
│   │   ├── char2word.py          ← F5
│   │   ├── word_embeddings.py    ← F6 (self-trained Word2Vec / FastText)
│   │   └── context_features.py   ← previous-chunk context, neighbouring-word windows
│   ├── models/
│   │   ├── ngram_baseline.py     ← M1
│   │   ├── bilstm_ctc.py         ← M2
│   │   ├── seq2seq_attention.py  ← M3
│   │   └── transformer.py        ← M4
│   ├── training/
│   │   ├── dataset.py            ← chunk dataset / batching / padding
│   │   ├── trainer.py            ← shared training loop, resumes after Kaggle's 12-hour limit
│   │   └── callbacks.py          ← dev_small evaluation, early stopping, checkpointing, LR schedule
│   ├── evaluation/
│   │   ├── metrics.py            ← CER, WER, exact match
│   │   └── error_analysis.py     ← confusion and breakdown reports
│   ├── inference/
│   │   ├── decoding.py           ← greedy and beam search
│   │   └── predictor.py          ← loads a checkpoint; clean → chunk → batch predict → join rows
│   └── utils/
│       ├── config.py             ← YAML config loading
│       ├── logger.py             ← experiment logging
│       └── seed.py               ← reproducibility
│
├── scripts/                      ← command-line entry points
│   ├── preprocess.py             ← CSV → Parquet → cleaned rows → splits → chunks
│   ├── build_features.py         ← builds vocabularies / feature files
│   ├── train.py                  ← trains any model from its config
│   ├── evaluate.py               ← dev-set CER / WER / EM
│   ├── compare_models.py         ← collects results into one comparison table
│   └── predict.py                ← test.csv → submission file
│
├── demo/
│   └── app.py                    ← interactive demo (Arabizi in, Arabic out)
│
├── checkpoints/                  ← trained weights (final model goes in the submission)
├── experiments/
│   ├── logs/                     ← training logs per run
│   └── results/                  ← metrics + dev predictions per run (feeds the comparison table)
├── submissions/                  ← prediction files for the hidden test set
├── docs/
│   ├── report/                   ← final project document
│   └── figures/                  ← plots used in the report
└── tests/                        ← unit tests (pytest)
    ├── test_preprocessing.py
    ├── test_features.py
    ├── test_metrics.py
    └── test_models.py
```

---

## 6. Setup

1. Training runs on **Kaggle notebooks** (each member on their own account). Locally, create a virtual environment with the **same Python and PyTorch versions as the Kaggle image**.
2. Install the dependencies listed in `requirements.txt`.
3. Data: attach the team's private Kaggle dataset (Parquet files), or put `dataset.csv` in `data/raw/` and run the preprocessing step. Data, checkpoints and submissions are **never committed to git** (see `.gitignore`).

## 7. Usage

Kaggle step-by-step (training, resuming, evaluating): `docs/kaggle_training.md`. `predict.py` and the demo are not written yet.

| Step | Command |
| :--- | :--- |
| Preprocess and split | `python scripts/preprocess.py --config configs/base.yaml` |
| Build features | `python scripts/build_features.py --config configs/base.yaml` |
| Train a model | `python scripts/train.py --config configs/<model>.yaml --run-name <run> --train-data tune` (or `full`) |
| Resume after a Kaggle cutoff | `python scripts/train.py --run-name <run> --resume` (or `--resume-from <previous output>/checkpoints/<run>`) |
| Evaluate on dev | `python scripts/evaluate.py --config checkpoints/<run>/config.yaml --checkpoint checkpoints/<run> --split dev --run-name <run> ...` |
| Compare all runs | `python scripts/compare_models.py` |
| Predict the test set | `python scripts/predict.py --checkpoint checkpoints/best --input data/raw/test.csv --output submissions/` |
| Run the demo | `python demo/app.py` |

### Test-Day Protocol (the test set arrives 24 h before delivery)
1. Put `test.csv` in `data/raw/`.
2. Run `predict.py` with the frozen best checkpoint. No retraining. (Its run time was measured on the full dev split in Week 11; if needed it uses greedy decoding instead of beam search.)
3. Check the submission file: same row count, IDs in the same order, no empty predictions, the same number of lines per row as the Franco input, and Arabic shows correctly when reopened.
4. As a fallback, also produce predictions from the second-best model.

---

## 8. Results (filled in at the end of the project)

| Model | Features | Dev CER ↓ | Dev WER ↓ | Exact Match ↑ |
| :--- | :--- | :---: | :---: | :---: |
| M1 Statistical baseline | F1 | – | – | – |
| M2 BiLSTM + CTC | F2 / F3 | – | – | – |
| M3 Seq2Seq + Attention | F3 + F4 | – | – | – |
| M4 Transformer | F3 + F6 | – | – | – |

**Final model:** _to be decided from dev CER, with WER and EM used as tie-breakers._

---

## 9. Final Deliverables Checklist

- [ ] Final project document (`docs/report/`): pipeline, preprocessing and features, architectures and training, CER/WER/EM results, final model selection with reasons
- [ ] All code: preprocessing, training, evaluation, submission generation
- [ ] Final model checkpoint (`checkpoints/`) in the framework's default format
- [ ] Working demo (`demo/app.py`)
- [ ] Hidden test set predictions (`submissions/`)

---

## 10. Team

| Member | Main area | See |
| :--- | :--- | :--- |
| Member 1 | Data pipeline (Parquet, cleaning, splits, chunker), character n-grams, statistical baseline | `WORKLOAD.md` |
| Member 2 | Character representations, BiLSTM + CTC, data loader, metrics | `WORKLOAD.md` |
| Member 3 | Word features, Seq2Seq + attention, shared trainer, model comparison | `WORKLOAD.md` |
| Member 4 | Self-trained embeddings, Transformer, prediction pipeline, error analysis, demo | `WORKLOAD.md` |

All members follow the signed team contract in `INTERFACES.md`.
