# Team Interface Contract

**Project:** Egyptian Arabizi → Arabic Script Transliteration

This file defines how the parts of the system connect and the rules every member follows. The decisions are **final** and are based on a full scan of `dataset.csv` (§1). Once the four members sign it (§12), everyone codes against it. A change needs the process in §11.

> **Terms used below**
> - **MUST**: required. Code that breaks this rule is not merged.
> - **SHOULD**: recommended. Skip it only with a reason written in the pull request.
> - **MAY**: allowed but optional.

---

## 1. Dataset Facts (measured on the full file)

| Fact | Value |
| :--- | :--- |
| File | `data/raw/dataset.csv`, 3.25 GB, UTF-8 **with a byte-order mark**, Windows line endings between rows |
| Columns | `ID`, `Franco`, `Egyptian` |
| Rows | 542,947; IDs run 1 → 542,947 with no gaps |
| Broken rows | **0** (every row has 3 fields and a numeric ID; confirmed by the Parquet conversion) |
| Rows with empty text | 12 (empty `Franco` or `Egyptian`); kept by the conversion, dropped by cleaning |
| Exact duplicate pairs | 14 extra copies (negligible) |
| What a row is | **A whole document, not a sentence.** 97% of rows contain line breaks inside the text field |
| Franco length per row | median **1,993** characters (322 words, 13 lines); 99th percentile 5,015; max 6,805 |
| Rows of 128 characters or less | 0.23% |
| Total text | 1.25 billion Franco characters, 1.09 billion Arabic characters |
| Same number of lines on both sides | **69%** of rows counting empty lines; **88%** when empty lines are ignored |
| Empty lines | In 53% of Franco rows but only 30% of Arabic rows; the Franco side often has blank lines between paragraphs where the Arabic has none |
| Empty-line policy cost | Copying Franco's empty lines into the output costs about 0.0009 CER; removing them all costs about 0.0010 |
| Same number of sentences inside matching lines | **99%** of line pairs |
| Same number of **words** on both sides | only 3.6% of rows, because Arabic joins words (`w t7weel` → `وتحويل`, `l gsm` → `لجسم`) |
| Arabic ÷ Franco length (aligned pieces) | 0.72 – 1.04 (1st – 99th percentile); Arabic is almost always **shorter** |
| Word order of `Egyptian` | Normal reading order (the reversed order in the PDF was only a copy-paste display problem) |
| Upper-case letters in Franco | 76% of rows (sentence starts, names, English terms) |
| Digits in Franco | `3` 26.7M · `2` 17.7M · `7` 14.6M · `5` 3.7M · `0` 1.7M · `1` 1.7M · `6` 1.6M · `9` 0.9M · `4` / `8` 0.5M each; Arabic-Indic and superscript digits appear rarely |
| `?` in the Arabic target | Attached to the word in 99.9% of cases (648,966 attached vs 749 with a space) |
| Arabic diacritics | In 83% of target rows; **76% of them are tanween** (e.g. `جداً`), about 0.24% of target characters in total |
| Alef / yaa spelling (أ إ آ ى) | **2.47%** of target characters. Spelling is consistent: في 99.2% (vs فى), اللي 98.8% (vs اللى), على 99.4% (vs علي), أنا 97.7% (vs انا), إيه 85% (vs ايه) |
| Apostrophes in Franco | Straight `'` 364,871; curly `’` 5,209; `‘` `` ` `` `´` under 100 each (5% sample) |
| Latin letters inside the Arabic target | In 33% of rows (names, units, English terms), about 0.06% of target characters |
| Arabic letters inside the Franco input | In 17% of rows |
| URLs / emojis | 4.7% / 1.1% of rows |
| Letter repeated 3+ times | Franco 19% of rows, Arabic 4% of rows |
| Distinct characters | About 1,070 on each side (in a 5% sample); about half of them appear fewer than 3 times |
| Label noise | Some targets are rewritten rather than transliterated (e.g. `NASA` → `وكالة ناسا`); this sets a floor on achievable CER |

---

## 2. Decisions at a Glance

| Topic | Decision | Reason (from §1) |
| :--- | :--- | :--- |
| File loading | Read the CSV **once**, in pieces of 50,000 rows, with UTF-8-with-BOM encoding and a large field-size limit; save as **Parquet** | 3.25 GB file, multi-line fields; Parquet loads in seconds |
| Training unit | **Aligned chunks of at most 256 Franco characters**, built from lines, then sentences (§3.4) | Rows are documents (median 2,000 characters). Non-empty lines align in 88% of rows and sentences inside them 99% of the time; words do not |
| Training data used | Only rows whose **non-empty** line counts match (88%) | Gives **6.52 million chunks / 926 million Franco characters** (measured after the course-notes cleaning, `chunk_report.json`), far more than the time allows; unaligned rows add risk, not value |
| Empty lines | **Ignored** when pairing lines for training; **copied from the Franco input** when joining predictions | Ignoring them raises usable rows from 69% to 88%; copying them is the cheaper of the two output policies |
| Prediction and scoring | Predict chunk by chunk, join back into full rows; **score full rows** | The test set is scored per row |
| Dev split | **3,000 rows chosen** (about 6 million characters), plus **`dev_small` = 200 rows** taken from it; **2,901 / 188 remain** after the course-notes cleaning drops rows whose Franco side is mostly Arabic script | Millions of characters already give a stable CER; a bigger dev set would make decoding too slow |
| Tuning data | **200,000 chunks** (about 40 million characters) | Fast hyper-parameter search |
| "Full" training | As many steps as the time budget allows, from the full chunk pool, up to 1 epoch | One epoch of about 990M characters will not finish before the deadline anyway |
| Letter case | **Keep it** (do **not** lowercase) | Case marks names and English terms that are written differently in Arabic; with about 990M characters, the extra 26 symbols are no sparsity problem. Member 1 tests lowercasing as an ablation |
| Digits | **Keep all** | `3`, `2`, `7` are among the most common characters |
| Repeated letters | **Do not squash** | The model learns that `gedaaan` → `جدا` from the data; squashing would lose `ههههه` counts |
| Punctuation | **Do not split** | 99.9% of `?` in the target are attached to the word |
| Arabic target | **Whitespace cleanup only**; diacritics, Latin words, digits and emojis are kept | The hidden reference keeps them, and CER counts them |
| Arabic spelling normalization (ى→ي, أإآ→ا) | **Never** in training targets or outputs; allowed only as an extra diagnostic in error analysis | Normalized output would add at least **0.0247 CER** (all أ إ آ ى in the reference become errors), while the raw spelling is 98–99% consistent and the model learns the majority form |
| Apostrophes in Franco | `’` `‘` `` ` `` `´` → `'` | Same symbol in Arabizi (`3'` = غ, `fat’et`); input side only, so it cannot hurt the score |
| Noisy pairs | Training chunks with Arabic ÷ Franco length outside **0.6 – 1.2** are dropped | Normal range is 0.72 – 1.04; outside it the pair is rewritten or misaligned |
| Seed | **42** | — |
| Environment | **Kaggle notebooks**, each member on their own account; everyone uses the Kaggle image's Python and PyTorch versions, and local environments copy those versions | About 120 free GPU hours a week across 4 accounts; the same versions everywhere |
| Resuming | Every neural run **MUST** resume after Kaggle's 12-hour session limit | Full-data runs are longer than one session |
| Ranking model | Lowest **full dev CER**; WER, then exact match, break ties | CER is the competition metric |

---

## 3. Data Files

**Owner:** Member 1 · **Used by:** everyone

### 3.1 Raw data
- `data/raw/dataset.csv` and `data/raw/test.csv` **MUST** never be edited.
- They **MUST** be read with UTF-8-with-BOM encoding, as CSV that allows line breaks inside quoted fields, with a large field-size limit, and in pieces of 50,000 rows.
- Data files and checkpoints **MUST NOT** be committed to git.
- **Sharing:** Member 1 uploads the Parquet files as **one private Kaggle dataset**, shared with the team. Everyone attaches it instead of uploading 3 GB themselves.

### 3.2 Splits
| Rule | Agreement |
| :--- | :--- |
| Unit of splitting | **The original row (ID)**, done **before** chunking; all chunks of a row stay on the same side. Rows with identical cleaned Franco text stay on the same side |
| Removed first | Rows with empty text and exact duplicate pairs; since the course notes also rows whose Franco side is mostly Arabic script (§4 P7). Counts in `clean_report.json` |
| Sizes | Dev = 3,000 rows · `dev_small` = 200 rows taken from dev · train = the rest |
| Stratification | Dev is drawn from 4 length buckets: under 1,400 · 1,400–2,000 · 2,000–3,100 · over 3,100 Franco characters (the measured quartiles) |
| Dev includes unaligned rows | **Yes.** Dev and test are chunked on the Franco side only, so every row can be scored |
| Files | `data/splits/train_ids.txt`, `dev_ids.txt`, `dev_small_ids.txt`, one row ID per line |
| Tuning subset | `data/splits/train_tune_chunk_ids.txt`, a fixed random 200,000 chunk IDs from train |
| Freezing | Published by **Week 10, Day 3**. After that the splits **MUST NOT** change |
| After a cleaning change | The `split` stage rebuilds the `rows_*.parquet` files **from the frozen ID files** and never chooses again; the ID files are never rewritten. IDs that the new cleaning drops (empty or duplicate rows) are skipped and counted in `split_report.json` |

### 3.3 Processed files (Parquet)
| File | Columns, in this order |
| :--- | :--- |
| `data/processed/rows_train.parquet`, `rows_dev.parquet`, `rows_dev_small.parquet` | `ID`, `Franco`, `Franco_clean`, `Egyptian` |
| `data/processed/chunks_train.parquet` | `chunk_id` (`<ID>_<k>`, k from 0), `ID`, `k`, `Franco_clean`, `Egyptian` |

- `Franco` is the original input, unchanged, kept for auditing only. `Franco_clean` is `clean_franco()` (P1–P3, P5) **and then** rule P7: copied foreign words removed. `Egyptian` is `clean_egyptian()` (P3, P5, P6 digits) **and then** P7, removing the same words. So `Franco_clean` and `Egyptian` are the paired texts; `Franco` is not paired with `Egyptian` in 949 of 2,901 dev rows. Mostly-Arabic, empty and duplicate rows are already dropped.
- CSV is used only for small human-readable outputs (predictions, submissions), always UTF-8.

### 3.4 Chunking
**Owner:** Member 1 · **Location:** `src/preprocessing/chunker.py` · **Used by:** the data pipeline (training) and the predictor (dev, test, demo)

**Franco-side splitting rule** (the same at training time and at prediction time):
1. Split the row at line breaks.
2. Split each line into sentences after `.` `!` `?` `؟` followed by a space, also when up to two closing quotes or brackets (`"` `'` `”` `’` `»` `)` `]`) sit between the punctuation and the space: `madrasa?" "sa7` → `madrasa?"` | `"sa7`.
3. A sentence longer than 256 characters is cut at commas (`,` `،`) first; a clause still longer than 256 is cut at word boundaries, and a single word longer than 256 in the middle. The pieces are packed back together up to 256.
4. Consecutive sentences **of the same line** are packed together while the chunk stays at most **256** characters. A chunk never crosses a line break.

**Training alignment** (training data only):
| Rule | Agreement |
| :--- | :--- |
| Empty lines | Removed from **both** sides before pairing (training only) |
| Row filter | Only rows with the **same number of non-empty lines** on both sides are used (88%) |
| Line pairing | The n-th non-empty Franco line is paired with the n-th non-empty Arabic line |
| Sentence pairing | If a line pair has the same number of sentences on both sides (99% do), sentences are paired; otherwise the whole line is one piece |
| Packing | Paired pieces are packed with the rule above; the Arabic side takes exactly the same pieces |
| Long sentence pairs | A piece whose Franco side is over 256 characters is paired **clause by clause** if both sides have the same number of commas (`,` `،`); clauses still over 256 are dropped |
| Too long | Pieces whose Franco side is over 256 characters and cannot be paired more finely are dropped |
| Foreign words and numbers as words | A piece that, after rule P7, still holds an Arabic-script word in Franco or a Latin word in Arabic, or a Franco number (`4`, `2024`) whose Arabic side has no digit (written as words), is dropped; the rest of the row is kept (course notes 2, 3 and 6; config `chunking.drop_noisy`) |
| Noise filter | Chunks with Arabic ÷ Franco length outside 0.6 – 1.2 are dropped |
| Logging | The number of rows, chunks and characters kept and dropped is logged and reported |

**Joining predictions back:**
| Rule | Agreement |
| :--- | :--- |
| Chunks of the same line | Joined with **one space**, or with **nothing** after a chunk that ends inside an over-long word (each `Chunk` records its separator; use `join_row()`) |
| Lines | Joined with **one line break**, in the original order. Empty lines in the Franco input are **not sent to the model**; they are copied into the output as empty lines in the same positions (§1: the cheaper policy) |
| Scoring | CER, WER and exact match are computed on the **full joined rows**, never on chunks |
| Context option | A model **MAY** read the previous chunk as extra context, but it only outputs its own chunk |

---

## 4. Shared Cleaning Function

**Owner:** Member 1 · **Location:** `src/preprocessing/` · **Used by:** everyone, including the predictor and the demo

| Rule | Agreement |
| :--- | :--- |
| Input → output | One raw Franco string → one cleaned Franco string (`clean_franco`). The Arabic side of the data has its own function (`clean_egyptian`) |
| Single source | Training, evaluation, test prediction and the demo **MUST** all call this function |
| Deterministic and never fails | Same input → same output; empty or strange input returns a string, never an error |
| Line breaks | **Kept** (the chunker needs them) |

### Cleaning rules (final)
| # | Applies to | Rule |
| :---: | :--- | :--- |
| P1 | Franco | Remove invisible characters (zero-width spaces, direction marks, the byte-order mark) |
| P2 | Franco | Map the apostrophe variants `’` `‘` `` ` `` `´` to the straight `'` |
| P3 | Both | Tabs, no-break spaces and other space characters become a normal space; Windows line breaks (CR LF), a lone CR and the Unicode line / paragraph separators become a normal line break; inside each line, collapse repeated spaces into one and trim the ends of the line |
| P4 | Both | Nothing else changes: **no lowercasing, no digit removal, no letter squashing, no punctuation splitting, no URL removal, no diacritic removal, no alef / yaa normalization, no Unicode normalization**. Franco digits are never changed (`3`, `2`, `7` are letters) |
| P5 | Both | Remove emoji, with the joiners, variation selectors and skin tones that belong to them. Arrows and stars (`→` `★`) are text symbols and stay (course note 4) |
| P6 | Arabic | Digits `0-9` and Persian digits become Arabic-Indic `٠-٩`: the test answers write numbers that way (course note 5). Model outputs go through `to_arabic_digits()` before they are scored or submitted; since the Project FAQ (Q5, Q6) it also writes `,` `?` `;` `%` as `،` `؟` `؛` `٪` (also the comma inside a number: `1,250,000` → `١،٢٥٠،٠٠٠`), while the decimal dot and quotes stay. The data pipeline converts digits only |
| P7 | Both (data pipeline) | A foreign word copied unchanged between the two sides (an Arabic-script word in Franco, a Latin word in Arabic, e.g. `في` / `في`, `DNA` / `DNA`) is removed from **both** sides; sentence punctuation after it is kept. The copy must be at a similar position in the line. Needs both texts, so it runs in the `clean` stage (`noise.remove_copied_words`), not at prediction time (course notes 2 and 3). A row whose Franco side is **more than 20% Arabic-script words** is dropped whole: the Franco column holds Arabic text there (3.4% of rows; the share is two-humped, almost no rows sit between 20% and 80%) |

> **Ablation (Member 1):** a lowercased version of P4 is tested on the tuning data with M1 and one neural model. If it lowers dev CER by more than 0.002, the team **MAY** switch through §11.

> **Word-level code** (M1 baseline, F4, F6) **MAY** split punctuation and clitics (`w`, `l`, `b`, `el`) inside its own tokenizer, but **MUST** return text with the original spacing.

---

## 5. Vocabulary

**Owner:** Member 2 · **Location:** `src/features/vocab.py` · **Used by:** M2, M3, M4

| Rule | Agreement |
| :--- | :--- |
| Two vocabularies | One for Franco characters, one for Arabic characters |
| Built from | **The training chunks only**, never dev or test |
| Minimum frequency | A character seen **fewer than 50 times** in the training chunks maps to `<unk>` (about half of the ~1,070 symbols are extremely rare) |
| Space | A normal character that the models output |
| Saved to | `data/processed/vocab_franco.json`, `data/processed/vocab_arabic.json` |
| Operations | text → list of IDs · list of IDs → text · vocabulary size · ID of a special token by name |
| Decoding back to text | Special tokens are removed; `<unk>` is dropped from the output |

### Fixed special-token IDs (the same in both vocabularies)
| ID | Token | Meaning | Used by |
| :---: | :--- | :--- | :--- |
| 0 | `<pad>` | Padding to equal length in a batch | All |
| 1 | `<sos>` | Start of output | M3, M4 |
| 2 | `<eos>` | End of output | M3, M4 |
| 3 | `<unk>` | Rare or unseen character | All |
| 4 | `<blank>` | CTC blank | M2 |

Normal characters start at ID 5, sorted by frequency (most frequent first).

---

## 6. Batch Format

**Owner:** Member 2 · **Location:** `src/training/dataset.py` · **Used by:** M2, M3, M4, the trainer

Every batch **MUST** contain these fields, with these exact names:

| Field | Content | Shape |
| :--- | :--- | :--- |
| `src` | Franco character IDs of the chunk, padded with `<pad>` | batch × max Franco length (≤ 256) |
| `src_len` | Real length of each Franco chunk | batch |
| `tgt` | Arabic character IDs: `<sos>` + characters + `<eos>`, padded | batch × max Arabic length |
| `tgt_len` | Real length of each Arabic sequence, including `<sos>` and `<eos>` | batch |
| `ids` | Chunk IDs (`<ID>_<k>`) | batch |
| `raw_franco` | Franco chunk strings | batch |
| `raw_arabic` | Arabic chunk strings | batch |

| Rule | Agreement |
| :--- | :--- |
| Unit | One item = **one chunk**, never a whole row |
| Order of dimensions | **Batch first** everywhere |
| Grouping | Chunks of similar length are batched together to reduce padding |
| Memory | Text is turned into IDs **batch by batch**; the loader never holds all ~6.9 million chunks as IDs at once, and never opens the raw CSV |
| CTC option | For M2 the loader can return `tgt` **without** `<sos>` / `<eos>` |
| Data subset | The loader takes a split name (`train`, `train_tune`, `dev`, `dev_small`) |

---

## 7. Model Contract

**Owner:** each model's author · **Used by:** trainer, evaluation, predictor, demo

| Operation | Input | Output | Required for |
| :--- | :--- | :--- | :--- |
| **Training step** | One batch (§6) | Loss value | M2, M3, M4 |
| **Predict** | List of **raw** Franco rows | List of Arabic rows, same length and order | All models |
| **Save** | Folder path | Writes the checkpoint folder (§7.2) | All models |
| **Load** | Folder path | Ready-to-use model | All models |

| Rule | Agreement |
| :--- | :--- |
| Plain text in, plain text out | **Predict** takes whole rows, runs cleaning (§4) and chunking (§3.4) itself, and returns whole finished Arabic rows. Decoding stays inside the model |
| Batched prediction | Chunks from many rows are predicted together in batches, never one at a time |
| Always an answer | **Predict** returns a string for every input; it never skips a row |
| No settings in the code | Hyper-parameters come from the model's YAML file (§9) |
| M1 exception | The statistical baseline has no training step; it still provides predict, save and load |

### 7.1 Fixed decoding and training rules
| Rule | Agreement |
| :--- | :--- |
| M2 length rule | The Arabic side is shorter in 99% of chunks, but CTC needs extra room for blanks between repeated letters, so M2 **MUST** repeat each input step **twice** inside the model |
| M3 / M4 decoding during training | **Greedy** decoding on `dev_small` |
| M3 / M4 final decoding | **Beam search, beam size 5**, length penalty 0.6 (switch to greedy if the timing rule in §10 requires it) |
| Maximum output length | 1.3 × chunk length + 10 characters (measured ratio is at most 1.04), so decoding always stops |
| Evaluation during training | Every **5,000 steps** on `dev_small`; the checkpoint with the **lowest `dev_small` CER** is kept |
| Early stopping | Stop after **4** evaluations in a row without improvement |
| Resuming | Every **1,000 steps** a "last" checkpoint (weights + optimizer + scheduler + step + data position) is saved, so a run cut off by Kaggle continues where it stopped |
| Gradient clipping | Max norm **1.0** for all neural models |
| Mixed precision | Allowed and recommended on GPU |
| Embeddings (F6) | Word2Vec / FastText are trained **from scratch on the training split only**. Pretrained downloaded vectors are **forbidden** (they count as external data → grade zero) |

### 7.2 Checkpoint folder
```
checkpoints/<run_name>/
├── weights          ← PyTorch default format (M1: its lookup tables)
├── config.yaml      ← exact settings used for this run
├── vocab_franco.json
└── vocab_arabic.json
```
The predictor can load any model from this folder alone.

---

## 8. Evaluation and Results

**Metric owner:** Member 2 (`src/evaluation/metrics.py`) · **Comparison owner:** Member 3 · **Error-analysis owner:** Member 4

### 8.1 Metrics
| Rule | Agreement |
| :--- | :--- |
| Single source | CER, WER and exact match **MUST** come from `metrics.py` |
| Dev input | Models predict from `Franco_clean`, the text paired with the reference, never from the raw `Franco` column (`scripts/evaluate.py`, `scripts/baseline.py`). The test set comes with copied words already removed (course notes 2–3), so `Franco_clean` is the test-like input. Prediction itself never needs the reference: `clean_franco()` leaves `Franco_clean` unchanged |
| Text compared | Full rows, after rule P3 (spaces collapsed, line ends trimmed); **no** other normalization. Diacritics, digits and Latin letters count. References and predictions both go through `to_arabic_digits()` (P6) before scoring, so dev answers are written like the test answers |
| CER | Total character edits ÷ total reference characters, over the whole set; spaces and line breaks count |
| WER | Total word edits ÷ total reference words, over the whole set (words split on any whitespace) |
| Exact match | Share of rows predicted exactly right (expect values near 0 for whole documents; still reported as required) |
| Speed | Edit distance is computed with a fast library, because each dev row is about 2,000 characters |
| Reporting | All three, as decimals with 4 places |
| Official results | Only from the **full dev split** (2,901 rows after cleaning, from the 3,000 frozen dev IDs). `dev_small` numbers are labelled as such |
| Test-like dev score (diagnostic) | `scripts/score_test_like.py` also scores the dev rows that could occur in the test per the Project FAQ (no Latin word in the answer, no Arabic letter in the Franco, every Franco number value present in the answer: 2,227 of 2,901 rows), the **1,713 matched-structure rows** (TA: content corresponds line by line, blank lines match exactly; same blank-line pattern, no Arabic letter in the Franco, no Latin word in the answer; digit-only tokens allowed), and the 1,952 rows that P7 did not change; `--manifest` saves the row IDs of every view. It rejects files with other IDs, other references or raw-Franco input. Reported **next to** the official score, never instead of it |
| Diagnostic CER (error analysis only) | Error analysis **MAY** also report CER after normalizing both sides (ى→ي, أإآ→ا, diacritics removed), to show how much error comes from spelling variants. It is never used to pick models or reported as the main score |

### 8.2 Run names
`<model>_<features>_<YYYY-MM-DD>_<tag>`, all lowercase, e.g. `m2_f3_2026-12-01_lr3e-4`.

### 8.3 Results file (one per run)
Saved to `experiments/results/<run_name>.json`:

| Field | Example |
| :--- | :--- |
| `run_name` | `m2_f3_2026-12-01_lr3e-4` |
| `owner` | `Member 2` |
| `model` | `M2` |
| `features` | `F3` |
| `train_data` | `tune` or `full` |
| `dev_input` | `Franco_clean` (§8.1). Files without it were predicted from raw Franco; `scripts/compare_models.py` does not rank them |
| `train_steps` | `120000` |
| `dev_cer` | `0.0841` |
| `dev_wer` | `0.2310` |
| `dev_exact_match` | `0.0012` |
| `train_time_min` | `420` |
| `checkpoint_path` | `checkpoints/m2_f3_2026-12-01_lr3e-4` |
| `config_path` | `configs/bilstm_ctc.yaml` |
| `notes` | Free text |

### 8.4 Predictions file (one per run)
`experiments/results/<run_name>_predictions.parquet` with the columns `ID`, `Franco`, `Egyptian` (reference), `Predicted`. Parquet, because 3,000 documents are too big to read comfortably as CSV. The column names **MUST NOT** change.

---

## 9. Configs, Reproducibility and Git

**Owner:** Member 4 (`src/utils/config.py`, `src/utils/seed.py`, `src/utils/logger.py`)

| Rule | Agreement |
| :--- | :--- |
| Shared settings | `configs/base.yaml` holds the seed (42), paths, split names, chunk size (256) and noise-filter range; every model config builds on it |
| One config per model | `ngram_baseline.yaml`, `bilstm_ctc.yaml`, `seq2seq_attention.yaml`, `transformer.yaml` |
| Seed | Set once at the start of every script |
| Paths | Relative to the project root, with one setting for the data folder so the same code runs locally and on Kaggle |
| New experiment | A new or copied config file, never an edit of an old one |
| Dependencies | `requirements.txt` includes `pyarrow` (Parquet) and a fast edit-distance library |
| Branches | `m1/<topic>`, `m2/<topic>`, `m3/<topic>`, `m4/<topic>`; nobody pushes directly to `main` |
| Pull requests | Merged by their author after **one approval** from the reviewer in the rotation (`WORKLOAD.md` §5) |
| Notebooks | Analysis and plots only; logic used by scripts lives in `src/`; outputs are cleared before committing |
| Tests | Each member's tests pass before they merge |

---

## 10. Test Day and Submission

**Owner:** Member 4 (`scripts/predict.py`) · **Run by:** everyone

| Rule | Agreement |
| :--- | :--- |
| Input | `data/raw/test.csv`, read with the same settings as `dataset.csv` (§3.1) |
| Output | `submissions/solution.csv` (ensemble) or `submissions/<run_name>_test.csv` (one checkpoint), UTF-8, **one record and one physical line per test row**: each prediction's lines are joined with a space after decoding and voting, as the competition flattens every text field. `--dev-multiline` keeps line breaks for frozen dev replays only and writes `submissions/dev_replay.csv` by default |
| Columns | `ID`, `Egyptian`, unless the TA announces another format |
| Row order | Same as `test.csv` |
| Checks before submitting | Same row count · same IDs in the same order · blank predictions only for entirely blank cleaned sources · single-line Egyptian predictions for competition CSVs (preserve layout for multiline dev replay) · no `0-9` digits in predictions (P6) · the file reopens correctly as CSV with Arabic visible |
| Timing | `predict.py` is timed on the full dev split (about 6M characters) by the end of Week 11. If the test set would take more than **3 hours**, greedy decoding replaces beam search |
| No retraining | Test day uses frozen checkpoints only |
| Final model | The run with the lowest **full dev CER**, chosen by the team on the last day of Week 12 |
| Backup | The second-best model's submission is also generated |

---

## 11. Changing This Contract

1. Whoever needs a change opens a pull request that edits this file and explains why.
2. **All members** whose code is affected approve it.
3. A row is added to the change log below.
4. The person who proposed the change updates any code that it breaks, or agrees with the owners who will.

**After results are frozen (middle of Week 12), no changes are allowed**, except bug fixes that every member approves.

### Change log
| Date | Change | Proposed by | Approved by |
| :--- | :--- | :--- | :--- |
| | First version, based on the full dataset scan | Team | All |
| 2026-12-08 | §4 P2/P3: no-break and other space characters become a space (132 in Franco, 444 in Arabic), and every line-break form becomes a normal line break (none in `dataset.csv`; protects `test.csv`). Tabs moved from P2 to P3 | Member 1 | *pending: M2, M3, M4* |
| 2026-12-08 | §3.4: sentences also end after closing quotes / brackets; long sentences cut at commas before word boundaries; long training pairs paired clause by clause when comma counts match; join uses each chunk's separator. On 50k rows: Franco characters kept 73.9% → 79.2%, dev chunks ending mid-sentence 10.3% → 1.1%, length-ratio profile of the added chunks unchanged | Member 1 | *pending: M2, M3, M4* |
| 2026-12-08 | §2: measured chunk pool 6.94M chunks / 990M Franco characters (was an estimate of 4.7M / 900M) | Member 1 | *pending: M2, M3, M4* |
| 2026-12-09 | Course notes on preprocessing. §4: new rules P5 (emoji removed, both sides), P6 (Arabic-side digits → Arabic-Indic; 66.6% of targets used `0-9`; model outputs pass through `to_arabic_digits()`), P7 (copied foreign words removed from both sides: 7.16M word pairs in 189k rows; rows whose Franco is over 20% Arabic script dropped: 18,446 rows); P4 no longer says "no emoji removal". §3.4: training pieces still holding a foreign word (150,935) or a Franco number written as Arabic words (31,308) are dropped. §3.2: split ID files unchanged, rows files rebuilt from them; dev 3,000 → 2,901 rows, dev_small 200 → 188. §2: chunk pool 6.52M / 926M characters. §8.1 / §10: references and predictions use Arabic-Indic digits | Member 1 | *pending: M2, M3, M4* |
| 2026-12-13 | Project FAQ Q5/Q6. §4 P6: `to_arabic_digits()` also maps `,` `?` `;` `%` to `،` `؟` `؛` `٪` (digit commas included; decimal dot and quotes unchanged). §8.1: `metrics.py` applies it to references as well as predictions. Training data unchanged (`clean_egyptian` still converts digits only). On dev, `%` is in 11% of answers and a comma inside a number in 6%; effect on M1 dev CER about 0.0002 | Member 1 | *pending: M2, M3, M4* |
| 2026-12-13 | §8.1: test-like dev score added as a diagnostic (`noise.faq_exclusion_reason`, `scripts/score_test_like.py`); full dev stays official | Member 1 | *pending: M2, M3, M4* |
| 2026-12-13 | §3.3 / §8.1 (review of Member 1's work): dev predictions use `Franco_clean` as input, not the raw `Franco` (949 dev rows differed, so models saw copied words that their references no longer had). M1 full dev 0.1296 → 0.1221 CER with the same model. All dev scores made from raw `Franco` must be re-run before comparing models | Member 1 | *pending: M2, M3, M4* |
| 2026-12-13 | §8.1 / §8.3: the training callback (`DevSmallEvaluator`) also reads `Franco_clean` (59 of 188 dev_small rows differed); results files record `dev_input`, and the comparison ranks only `Franco_clean` runs. Test-like number check compares values (a second number on a line no longer hides a spelled-out one) | Member 1 | *pending: M2, M3, M4* |
| 2026-12-13 | §8.1: matched-structure dev view (1,713 rows) added after the TA's answers (line-by-line content, exact blank lines, digit words exist); row-ID manifest per view | Member 1 | *pending: M2, M3, M4* |

---

## 12. Member Obligations and Sign-Off

| Member | Contract sections owned | Must deliver | Deadline |
| :--- | :--- | :--- | :--- |
| **Member 1** | §3 data · §3.4 chunking · §4 cleaning | Chunks from 50,000 rows for early training | W10 Day 2 |
| | | CSV → Parquet · splits · chunker with alignment statistics · shared Kaggle dataset | W10 Day 3 |
| | | M1 baseline with a first full-dev CER | W10 Day 7 |
| | | Lowercasing ablation · chunking statistics | W12 mid-week |
| **Member 2** | §5 vocabulary · §6 batches · §8.1 metrics | Vocabulary · data loader · fast metrics with tests | W10 Day 3 |
| | | M2 (BiLSTM + CTC) trained on full data | End of W11 |
| | | Char-level vs word-level feature study | W12 mid-week |
| **Member 3** | Trainer · callbacks · decoding (§7.1) · comparison (§8) | Shared trainer with early stopping, checkpointing and **resuming** | W10 Day 4 |
| | | M3 (Seq2Seq + attention) with beam search, trained on full data | End of W11 |
| | | Attention plots · comparison table of all runs | W12 mid-week |
| **Member 4** | §9 config, seed, logger · §10 prediction · §8.4 error analysis | Config loader, seed, logger | W10 Day 2 |
| | | M4 (Transformer) trained on full data · `predict.py` checked **and timed** on the full dev split | End of W11 |
| | | Error analysis + working demo | End of W12 |
| **Everyone** | §7 model contract · §8.3 results files | Own report sections | End of W12 |

By signing, each member agrees to follow this contract in their code and reviews.

| Member | Name | Signature | Date |
| :--- | :--- | :--- | :--- |
| Member 1 | | | |
| Member 2 | | | |
| Member 3 | | | |
| Member 4 | | | |
