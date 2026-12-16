# Egyptian Arabizi → Arabic Script Transliteration

**NLP Project, Fall 2026 · Computer Engineering Department, Cairo University**

**Team 24**

| Member | Area | Features | Model |
| :-- | :-- | :-- | :-- |
| Mostafa Samir | Data pipeline, baseline, ensemble and word selector | F1 character n-grams | M1 word dictionary + n-gram fallback |
| Adam Amr | Character representations, CTC, metrics | F2 one-hot, F3 trainable character embeddings | M2 character BiLSTM + CTC |
| Ali Osama | Word representations, training loop, decoding, model comparison | F4 word features, F5 character-to-word encoder | M3 sequence-to-sequence LSTM + attention |
| Amira El Sayed | Transformer, inference pipeline, error analysis, demo | F6 self-trained word embeddings | M4 character Transformer |

**Result.** The final system combines all four models with a weighted character vote and then a
learned word selector. On the development split it reaches **9.11% CER, 16.37% WER** (selector
scored on dev rows it never saw), against 9.56% CER for the best single model. Its public
leaderboard score is **0.02424**.

---

## 1. Project pipeline

The system takes only the Franco text as input. It has six phases; one shared code path serves
training, evaluation, test day and the demo.

```
dataset.csv ─► 1. Preprocessing ─► 2. Features ─► 3. Models M1–M4 ─► 4. Weighted vote ─► 5. Word selector ─► 6. Submission
              clean, split,        F1–F6          train on train      character level     word level         checks, CSV
              chunk                               chunks; select       (M3 counts twice)   (trained on dev)
                                                  on dev_small
```

1. **Preprocessing** (Mostafa): read the 3.25 GB CSV, clean both sides with one shared function,
   split by document into train and dev, and cut training documents into aligned chunks of at most
   256 characters (section 2).
2. **Feature extraction** (all): six representations, from character n-grams to self-trained word
   embeddings, compared on the same data (section 3).
3. **Models** (one per member): a statistical baseline and three neural sequence models, trained
   on the training split and selected on the development split (section 4).
4. **Weighted vote** (Mostafa): the four outputs are aligned character by character and an edit is
   accepted only when enough models agree (section 5.1).
5. **Word selector** (Mostafa): where the models disagree on a word, a classifier decides whether to
   keep the vote's word or take another model's (section 5.2).
6. **Test day** (Amira, Mostafa): `scripts/predict.py` runs phases 1 and 3–5 on `test.csv`, joins
   each document into one line and validates the CSV before writing it (section 7).

**Ground rules we kept.**
- Only `dataset.csv` was used. No external dataset, lexicon or pretrained model; the word
  embeddings (F6) were trained from scratch on the training split.
- The test set is only ever input to prediction. No training, tuning or analysis on it, and every
  model choice was made on the development split.

---

## 2. Data preprocessing

### 2.1 The data

`dataset.csv` holds 542,947 rows. Each row is a **whole document**: the median Franco side has
1,993 characters, 322 words and 13 lines, and 97% of rows contain line breaks. Three facts shaped
the pipeline:
- **Words don't line up.** Only 3.6% of rows have the same number of words on both sides, because
  Arabic attaches prefixes that Franco writes apart (`w t7weel` → `وتحويل`, `l gsm` → `لجسم`).
- **Lines usually do.** 88% of rows have the same number of non-empty lines on both sides, and 99%
  of those line pairs have the same number of sentences.
- **The data is noisy.** Some answers rewrite instead of transliterate (`NASA` → `وكالة ناسا`);
  17% of Franco rows contain Arabic-script words, and 33% of Arabic rows contain Latin letters (names, units, English terms).

### 2.2 Cleaning rules and why

One function (`clean_franco`, `src/preprocessing/`) is used by training, evaluation, test
prediction and the demo, so every model sees the same input.

| Rule | What it does | Why |
| :-- | :-- | :-- |
| P1 | Removes invisible characters (zero-width spaces, direction marks, the byte-order mark) | They carry no sound and confuse character models |
| P2 | Maps apostrophe variants (`’` `‘` `` ` `` `´`) to `'` | The same symbol typed on different keyboards |
| P3 | Normalises every space and line-break form, collapses repeated spaces, trims line ends | CER counts spaces and line breaks, so layout must be predictable |
| P4 | **Changes nothing else:** no lowercasing, no digit removal, no punctuation splitting, no diacritic or alef/yaa normalisation | Franco digits are letters (`3` = ع, `7` = ح, `2` = ء or ق); the answers keep every letter form |
| P5 | Removes emoji, with their joiners and modifiers, on both sides | The answers never carry them; arrows and stars stay |
| P6 | Writes digits as Arabic-Indic and `, ? ; %` as `، ؟ ؛ ٪` in outputs and references | The test answers are written that way (Project FAQ Q5, Q6) |
| P7 | Removes a foreign word copied unchanged on both sides (an Arabic word in the Franco, a Latin word in the Arabic); drops a row whose Franco side is more than 20% Arabic script | The test set has neither (FAQ Q1, Q2) |

**Tokenisation.** Character models read one Unicode character at a time. Word-level code (M1, F4,
F6) splits punctuation and the clitics `w`, `l`, `b`, `el` inside its own tokenizer, but always
returns text with the original spacing.

**Lowercasing ablation.** The team agreed to lowercase only if it lowered dev CER by more than
0.002. With M1 it gained 0.0012 on the tuning subset and 0.0003 with the full training pool, so case
is kept. (M1 looks words up in lowercase internally.)

**Removed from every row:**

| What | How many |
| :-- | --: |
| Rows whose Franco side is mostly Arabic script | 18,446 (3.4%) |
| Rows with empty text / exact duplicates | 13 / 16 |
| Copied foreign words removed from both sides | 7.16M words in 189,052 rows |
| Rows kept | 524,472 |

### 2.3 Development split

Split by **document** before chunking, so no document appears on both sides (seed 42). Dev is
3,000 document IDs drawn evenly from four length buckets (Franco under 1,400 / 1,400–2,000 /
2,000–3,100 / over 3,100 characters); after cleaning, **2,901 dev documents** remain. `dev_small`
(188 documents, a subset of dev) is used to choose checkpoints during training. A fixed subset of
200,000 training chunks (`train_tune`) is used for fast experiments. The splits were frozen early
and never changed.

**Dev protocol.** Models predict from `Franco_clean`, the cleaned text paired with the reference,
because the test set comes already cleaned of copied words. Next to the official full-dev score we
report two diagnostic views: **test-like** rows (2,227) that match the FAQ's description of the
test set, and **matched-structure** rows (1,713) whose two sides correspond line by line.

### 2.4 Chunking for training

Neural models train on pieces of at most 256 characters (`src/preprocessing/chunker.py`). The
Franco side is split at line breaks, then sentences, then commas, and packed back up to 256
characters; a chunk never crosses a line. For training, the n-th non-empty Franco line is paired
with the n-th Arabic line, and sentences inside a line pair are paired when their counts match.
Predictions are joined back into whole documents with the original spacing and empty lines before
scoring (FAQ Q4).

From 521,571 training documents this gives **6,523,898 aligned chunks**. Left out of training only:

| Left out | How many |
| :-- | --: |
| Documents whose sides have different numbers of non-empty lines | 60,398 |
| Pieces with a foreign word still present | 150,935 |
| Pieces where a Franco number is written as Arabic words | 31,308 |
| Pieces still over 256 characters | 33,505 |
| Chunks with an Arabic ÷ Franco length ratio outside 0.6–1.2 | 17,027 |

---

## 3. Feature extraction

Six representations were built and tried; every vocabulary and table is learned from the training
split only.

| Feature | Owner | What it represents | Used in |
| :-- | :-- | :-- | :-- |
| **F1** character n-grams | Mostafa | Mappings from Franco character sequences (up to 6 characters) to Arabic, learned from 240,000 aligned word pairs, decoded with Viterbi | M1 (fallback for unknown words) |
| **F2** one-hot characters | Adam | A 257-value vector with one `1` per Franco character | M2 (tuning run) |
| **F3** trainable character embeddings | Adam | A learned 128-value vector per character; 257 Franco and 258 Arabic symbols (characters seen at least 50 times) | M2, M3, M4 (final runs) |
| **F4** word features | Ali | Every character gets its word's features: word identity (164,124 words seen at least 50 times, covering 88.4% of occurrences), length, digit and vowel shares, clitic flags (`el`, `w`, `l`, `b`), position in word and chunk | M3 (final) |
| **F5** character-to-word encoder | Ali | A small character CNN (widths 2–4, 64 filters each) builds a 64-value vector for every word, trained with M3 | M3 (tuning run) |
| **F6** self-trained word embeddings | Amira | Word2Vec and FastText (skip-gram, 100 dimensions) trained from scratch on the Franco side of 500,000 training chunks (167,131 words) | Analysis of word-level variation |

**Character versus word level.** Two controlled studies answer the assignment's question:

| Study (tuning subset, full dev) | CER | WER | Training time |
| :-- | --: | --: | --: |
| M2 with F2 one-hot | 11.27% | 23.31% | 116 min |
| M2 with F3 embeddings | 11.22% | 23.15% | 225 min |
| M3 with F3 (characters only) | 11.76% | 22.21% | 24 min |
| M3 with F3 + F4 (word features) | **11.65%** | **22.01%** | 47 min |
| M3 with F3 + F4 + F5 (character-CNN word vector) | 11.79% | 22.17% | 66 min |

(These runs were scored before the dev-input protocol fix, so they compare with each other, not with
the later tables. The F2 run's results file was not kept, so its exact-match count is from Adam's
notes: 2 rows.)

- **Characters carry almost all of the information.** Characters-only M3 is within 0.11 points of
  the best variant; F2 and F3 are within 0.05 points.
- **Word features (F4) give a small, consistent gain:** about 6,000 fewer character errors, at twice
  the training time. F3 + F4 is used in the final M3.
- **F5 does not help:** its word vector is built from the same characters the encoder already reads.
- **F6 shows why pure word models struggle.** One word has many spellings (`7aga`/`haga`,
  `3ayz`/`3ayez`, `ana`/`Ana`). Word2Vec groups words by meaning (`3ayz` ≈ `m7tag`, "need"), while
  FastText groups them by spelling (`3ayz` ≈ `3ayzny`, `3ayzha`).
- **Word knowledge still matters, as context.** M1's dictionary, context rules and word bigram
  model, and the final word selector, all use word-level information on top of character-level
  models.

---

## 4. Models

### 4.1 M1: word dictionary with a character n-gram fallback (Mostafa)

A statistical model: it is built by counting over the training chunks, with no gradient training
(build 12–16 minutes on a laptop CPU, full-dev prediction under a minute).

1. **Dictionary.** Each Franco word (lowercased) maps to its most frequent Arabic word, learned by
   pairing words by position in aligned chunks. **Prefix alignment** also uses chunks that line up
   once standalone prefix words join the next word (`el nas` ↔ `الناس`). This raised the learned
   word pairs from 28.2M to 91.0M and the dictionary from 861k to 1.63M words.
2. **Numbers** are copied as numbers. **Digit-only words** with a strong word reading (`72` = حق)
   are read as words only in clear word contexts.
3. **Hyphens.** `el-nas` uses the dictionary's whole word if known, else is split into `el` + `nas`.
4. **Context rules.** About 6,000 ambiguous words (`ba3d` = بعد "after" or بعض "some") get rules
   from the previous or next Franco word: about 80,000 rules.
5. **F1 fallback.** Unknown words (5.0% of dev tokens) are transliterated by the character n-gram
   mappings.
6. **Word bigram model.** For words with several common spellings, a Viterbi pass over each line
   picks the spelling that fits the previous word best, using counts from the Egyptian training
   answers (174M words).

The settings of steps 3 and 5 were chosen on held-out training rows, not on dev.

### 4.2 M2: character BiLSTM with CTC (Adam)

A two-layer bidirectional LSTM (256 units per direction, dropout 0.2) over F3 character embeddings.
Each input time step is repeated twice so there are enough frames for the output, and a linear
layer scores the Arabic characters at every frame.

The two sides have no character alignment and different lengths, so M2 is trained with **CTC**
(Connectionist Temporal Classification). CTC adds a blank symbol, sums the probabilities of every
frame sequence that collapses to the target, and minimises the negative log of that sum. The blank
also separates repeated letters (`س, blank, س` → `سس`).

**Decoding.** Greedy decoding takes the best label per frame and collapses repeats and blanks.
**Prefix beam search** (width 4, top 16 characters per frame) keeps several partial outputs and
merges frame paths that give the same text; it is used in the final system. Size: 2.5M parameters.

### 4.3 M3: sequence-to-sequence LSTM with attention (Ali)

An encoder–decoder over characters:
- **Encoder:** F3 + F4 vectors of each Franco character into a two-layer bidirectional LSTM (256
  units per direction).
- **Decoder:** a one-layer LSTM (512 units) reads the previous Arabic character; at each step,
  "general" attention scores it against all encoder states, and the combined vector is projected to
  the 258 Arabic characters.
- **Size:** 15.9M parameters, 10.5M of them the F4 word table.

Unlike CTC, an encoder–decoder conditions on what it has already written, so it produces whole
correct words more often. Its attention learned a sharp, almost diagonal alignment on its own: two
Franco characters share one Arabic letter (`gh` → `غ`, `e2` → `ق`), and silent Franco vowels get
almost no attention.

**Decoding.** Beam search with beam 5 and length penalty `((5 + L) / 6)^0.6`; the final system uses
**bounded stopping**, which ends the search only when no unfinished hypothesis can still beat the
best finished one. Output length is capped at `1.3 × chunk length + 10`.

### 4.4 M4: character Transformer (Amira)

An encoder–decoder Transformer: 3 encoder and 3 decoder layers, 4 attention heads, size 256,
feed-forward 1,024, dropout 0.1, F3 embeddings plus learned position embeddings, label smoothing
0.1; 6.0M parameters. Self-attention lets each character look at the whole chunk at once, which
helps with symbols whose meaning depends on their neighbours (`2` can be ء, أ or ق). Decoding caches
each decoder layer, so only the newest position is computed (checked by a test to give identical
scores). Beam 5 with length penalty 0.6 is used in the final system.

### 4.5 Training procedure

M2, M3 and M4 are trained by one shared loop (`src/training/trainer.py`), so they are comparable:

| Setting | Value |
| :-- | :-- |
| Data | Aligned chunks of at most 256 characters; tuning runs on the 200,000-chunk subset; final runs one pass over all 6,523,898 training chunks; batches of 64 chunks of similar length |
| Optimiser | Adam, learning rate 1e-3 (M2, M3); AdamW, 5e-4 (M4); gradient clipping at 1.0; mixed precision |
| Schedule | Linear warm-up (1,000 steps; 4,000 for M4), then halved after two `dev_small` checks without improvement |
| Checkpoint selection | Every 5,000 steps the model predicts the 188 `dev_small` documents as full documents, exactly as at test time, and is scored with the official metric; the checkpoint with the lowest `dev_small` CER is kept |
| Early stopping | After 4 checks without improvement |
| Resuming | A full checkpoint every 1,000 steps (weights, optimiser, schedule, random state, data position), so long runs continue across 12-hour Kaggle sessions; a test checks that a resumed run gives identical weights |
| Hardware | Kaggle notebooks, one T4 GPU |

**First full runs** (one epoch each): M2 204 minutes, best at step 100,000; M3 160 minutes, best at
its last step (101,939); M4 182 minutes, best at step 100,000.

**Continued training.** Each neural model was then trained further from its full-run checkpoint, on
the training chunks, with a lower learning rate, keeping the checkpoint with the lowest `dev_small`
CER:

| Model | Starting point | Learning rate | Best step | Checkpoint |
| :-- | :-- | --: | --: | :-- |
| M2 | `m2_f3_2026-12-12_full` | 1e-4 (15,000 steps, fresh optimiser) | 10,000 | `m2_f3_2026-12-15_finetune15k` |
| M3 | `m3_f3f4_2026-12-12_full` | 8e-5 | 15,000 | `m3_finetuned` |
| M4 | `m4_f3_2026-12-12_full` | 6.25e-5 | 155,000 | `m4_continued` |

All continued training used the training chunks only; the development split was used only to
choose checkpoints, and the test set was never used.

### 4.6 How the development split was used

- **Full dev (2,901 documents):** the official score of every model, decoder and combination; all
  final choices are made on it.
- **dev_small (188 documents, inside dev):** checkpoint selection during training.
- **Held-out training rows:** M1's settings (hyphen mode, n-gram size, digit words), so dev stayed
  a clean check for M1.
- **Dev halves:** the word selector is trained on one half of dev and scored on the other, then the
  other way round (section 5.2).

---

## 5. Combining the models

The four models make different mistakes, so combining them beats each one.

### 5.1 Weighted character vote (Mostafa)

1. M2's output is the **anchor**. M3's, M4's and M1's outputs are aligned to it line by line
   (Levenshtein edit operations).
2. Each model votes for the edits it implies: M3 has **two votes** (the strongest single model), the
   others one each, five in total. An edit is applied when **at least three votes** agree.
3. **Guard:** if the vote would change 5% or more of M2's document, M2's own document is kept.
   Every document keeps the source's line layout.

The vote never reads the reference. It improved step by step as the models improved:

| Vote | CER | WER | Exact |
| :-- | --: | --: | --: |
| M1 + M2 + M4, guarded majority (first version) | 9.8760% | 19.9957% | 4 |
| M1 + M2 + M3 + M4, weighted | 9.5288% | 18.4464% | 3 |
| … with M1's word bigram model | 9.4868% | 18.2901% | 3 |
| … with continued-training M2 | 9.4760% | 18.2374% | 3 |
| … with continued-training M3 and M4 (final vote) | **9.4307%** | **18.0838%** | **4** |

### 5.2 Learned word selector (Mostafa)

An analysis of the final vote (section 6.4) showed that about a fifth of its errors on
matched-structure documents are words that at least one model had right. A plain word-level
majority vote could not recover them, because counting votes cannot tell when a lone model is
right. A small classifier can.

1. Every vote word is aligned 1:1 with each model's output, line by line. A **slot** is any word
   where some model offers a different word; each distinct word there is a **candidate**.
2. Each candidate gets 32 features: which models wrote it and their vote weights; M1's spelling
   share for the aligned Franco word; training-split counts of the word and of its pairs with the
   previous and next words; and its shape (length, edit distance to the vote's word, prefix `و` or
   `ال`, final ة / ه / ي / ى, hamza).
3. A gradient-boosted tree classifier (scikit-learn `HistGradientBoostingClassifier`) predicts
   whether a candidate is the answer word.
4. A slot switches only if the best candidate beats the vote's word by more than a margin of 0.05.
   Spacing, layout and all other words stay as voted.

**Honest evaluation.** The classifier learns from dev, because only dev has the four models'
outputs together with answers. To keep the score honest, dev is split into two halves by a hash of
the document ID. Each half trains the classifier and picks the margin, and the other half is scored.
So every reported number comes from documents neither saw. Checks that the gain is real:
- **Shuffled labels:** trained on shuffled labels, it makes almost no switches, and dev stays at
  9.4306%.
- **No overlap:** only 2 of about 28,700 answer lines appear in both halves.
- **No dev words as features:** every count comes from the training split.

The saved selector is then trained on all of dev (198,636 labelled candidates, under a minute on a
CPU).

---

## 6. Evaluation

### 6.1 Metrics

All scores come from one module (`src/evaluation/metrics.py`) and are corpus-level: the edits are
summed over all documents, not averaged per document.
- **CER** = character edits (insertions, deletions, substitutions) ÷ reference characters. Spaces
  and line breaks count (FAQ Q9).
- **WER** = word edits ÷ reference words, with words split on whitespace.
- **Exact match** = documents predicted exactly right ÷ documents.

Before scoring, references and predictions get the same formatting: P3 whitespace cleanup and P6
digits and punctuation. Nothing else is normalised: diacritics, hamza forms and Latin letters all
count. Full dev has 5,740,989 reference characters and 979,201 words in 2,901 documents. Whole
documents average about 2,000 characters, so exact match stays near zero for every system.

### 6.2 Results on the full development split

| System | CER | WER | Exact | Matched-structure CER |
| :-- | --: | --: | --: | --: |
| M1 (E7: dictionary + F1) | 10.80% | 21.04% | 4 | 5.36% |
| M1 + word bigram model | 10.61% | 20.23% | 5 | 5.17% |
| M2, greedy | 10.15% | 21.42% | 2 | — |
| M2, prefix beam 4 | 10.10% | 21.23% | 2 | 4.77% |
| M2, continued training, prefix beam 4 | 9.97% | 20.73% | 2 | 4.65% |
| M3, beam 5, bounded | 9.64% | 17.93% | 2 | 4.33% |
| M3, continued training | 9.56% | 17.72% | 2 | 4.23% |
| M4, greedy / beam 3 / beam 5 | 10.72% / 10.62% / 10.59% | 21.06% (beam 5) | 2 | 5.21% |
| M4, continued training, beam 5 | 10.46% | 20.61% | 1 | 5.08% |
| Weighted vote, final models | 9.43% | 18.08% | 4 | 4.11% |
| **Weighted vote + word selector (held-out)** | **9.11%** | **16.37%** | **7** | **3.79%** |

**Decoding cost** (full dev, T4): M2 greedy 46 seconds, prefix beam 25 minutes; M3 greedy 2.1
minutes, beam 28 minutes; M4 greedy 15 minutes, beam 5 81 minutes; M1 under a minute.

### 6.3 M1 experiments

Each row adds one change to the row above:

| M1 version | CER | WER | Matched |
| :-- | --: | --: | --: |
| First full-pool M1, reading the raw `Franco` column | 12.96% | 25.29% | — |
| Dev input `Franco_clean` (protocol fix, no model change) | 12.21% | 24.65% | 6.75% |
| Keep word-final tanween (`جداً`) | 12.16% | 24.19% | 6.68% |
| Hyphens `auto` | 11.93% | 23.94% | 6.52% |
| Prefix alignment of the dictionary | 11.20% | 21.99% | 5.76% |
| Context rules | 11.03% | 21.35% | 5.57% |
| F1 tuned (n ≤ 6, 240k pairs) = E7 | 10.80% | 21.04% | 5.36% |
| + word bigram model | **10.61%** | **20.23%** | **5.17%** |

Exact matches were recorded for the last two versions only (4 and 5 of 2,901 documents).

### 6.4 Error analysis

**Single model (M4, Amira).** Errors were sorted by type with a character alignment
(`src/evaluation/error_analysis.py`):
- **About half of all errors come from references that do not follow their input.** 228 documents
  (7.9%) hold 49% of M4's character errors: their reference has extra paragraphs or a different text.
  No output line was cut short, so the model writes exactly the lines it was given. Long documents
  have 15.7% CER against 5–7% for the others.
- **Latin words are always wrong:** the references keep English as written (`PM2.5`), the model
  transliterates it.
- **Diacritics (42.5% error) and hamza forms (17.2%) are the hardest characters,** since nothing in
  the Franco marks them. The Arabizi digits are mostly learned: ع (`3`) 8.8%, ح (`7`) 9.3%.
- **Spelling variants matter little:** normalising ى/ي, the alef forms and diacritics would lower
  M4's CER only from 10.6% to 10.2% (diagnostic only).

**Final vote (Mostafa).** Each output was aligned word by word with the answer:
- The vote gets 82.3% of words right; M3 alone 82.7%.
- On matched documents, about **21% of the vote's error characters are words at least one model had
  right** (M1 alone on 5,971 such words, M3 alone on 4,151). This led to the word selector.
- The other **79% are wrong in all four models:**

| Shared error (matched documents) | Share of error characters |
| :-- | --: |
| A different word (`يمكن` → `ممكن`, singular vs plural, `و` added or dropped) | 45% |
| Missing words | 17% |
| Vowel letters (ا و ي ء) | 6% |
| Extra words | 5% |
| One other letter, mostly consonants Franco doesn't distinguish (ص/س, ض/د, ط/ت, ق/ك) | 5% |
| Hamza, ة/ه, ى/ي | 3% |
| Numbers, Latin letters, punctuation | 1% |

- Voting fixes wrong letters but cannot restore text that is not in the input: it removed about a
  fifth of the substitutions and insertions but none of the deletions.

---

## 7. Final model selection

**Final system: the weighted M1–M4 vote followed by the learned word selector,** with the
continued-training models: `m1_f1_2026-12-15_wordlm`, `m2_f3_2026-12-15_finetune15k` (prefix beam
4), `m3_finetuned` (beam 5, bounded) and `m4_continued` (beam 5), plus `word_selector_v1`.

**Why this system:**
1. **Lowest CER,** the ranking metric, and the lowest WER on the development split: 9.11% against
   9.56% for the best single model (M3) and 9.43% for the vote alone. The selector's number comes
   from documents it was not trained on.
2. **Every step was verified.** Each vote version is a frozen control
   (`experiments/*_control.json`) that `scripts/verify_ensemble_control.py` rebuilds exactly. The
   selector passed the shuffled-label check, and `scripts/train_word_selector.py --check`
   reproduces its result.
3. **It runs from one command and fits the time limit.** A full four-model run took about 209
   minutes on a Kaggle T4 (measured for an earlier version of the same pipeline); the selector adds
   seconds. Each model's results are cached in blocks of 128 documents, so an interrupted run resumes
   where it stopped. If time ran short, `--m2-decode greedy` switches only M2 to greedy decoding
   (tested on an earlier version of the vote: 9.54% instead of 9.53%).

**The public leaderboard agreed.** Every choice was made on dev first; these systems were submitted
after they were chosen:

| Submission | Public score |
| :-- | --: |
| M1 alone (an earlier M1 version) | 0.03635 |
| M2 continued training, alone | 0.03235 |
| Vote, M1 with word bigram model, earlier M2–M4 | 0.02774 |
| Vote, all final models | 0.02737 |
| **Vote + word selector (final)** | **0.02424** |

**Test-day pipeline** (`scripts/predict.py`). It reads `test.csv`, runs M1–M4 one after another
with a resumable cache, votes, applies the selector, and joins each document into one line (Kaggle
flattens text fields). Then it checks the file before writing it: header, IDs and order, no empty
predictions, single lines, Arabic digits and punctuation, readable UTF-8.

```
python scripts/predict.py --ensemble checkpoints/m1_f1_2026-12-15_wordlm checkpoints/m2_f3_2026-12-15_finetune15k checkpoints/m3_finetuned checkpoints/m4_continued --word-selector checkpoints/word_selector_v1 --input data/raw/test.csv --sample data/raw/sample_submission.csv --output submissions/solution.csv
```

---

## 8. Deliverables

| Deliverable | Where |
| :-- | :-- |
| Solution file | `Solution.csv`: the final system's submission (public score 0.02424) |
| Code | The repository: `scripts/` (preprocess, train, evaluate, predict), `src/` (preprocessing, features, models, training, inference, evaluation), `configs/`, `notebooks/`, `tests/` |
| Final models | Public Kaggle datasets, listed below |
| Demo | `demo/app.py`: a web page (Gradio) where you type Arabizi and see the Arabic, with the model name and time taken |

**Final models (public).**

| Model | Link | Folder used by the final system |
| :-- | :-- | :-- |
| M1 | https://www.kaggle.com/datasets/nlp6664/m1-checkpoint | `m1_f1_2026-12-15_wordlm` |
| M2 | https://www.kaggle.com/datasets/adamamr1/m2-dataset | `M2_finetune_checkpoint/m2_f3_2026-12-15_finetune15k` |
| M3 | https://www.kaggle.com/datasets/ali0sama/arabizi-m3-finetuned | the dataset root (`m3_finetuned`) |
| M4 | https://www.kaggle.com/datasets/amiraelwakeel/arabizi-m4-final | `m4_continued` (rename `weights-2.pt` to `weights.pt` before loading) |
| Word selector | https://www.kaggle.com/datasets/nlp6664/word-selector | `word_selector_v1` (`model.pkl`, `selector.json`; margin 0.05, the selector behind the 0.02424 submission) |

**Demo.** `python demo/app.py --checkpoint checkpoints/<model>` loads one model through the same
predictor as test day, so it shows exactly what that model does (`--greedy` for faster answers).
The demo runs one model at a time, not the full ensemble; the screenshot shows M4 (greedy) on a
laptop CPU turning `ana 3ayza aroo7 el gam3a` into أنا عايزة أروح الجامعة in 0.13 seconds.

![Demo with M4](../figures/demo_m4.png)

**Reproduction.**

```
python scripts/preprocess.py                        # CSV → Parquet → clean → splits → chunks
python scripts/baseline.py                          # build M1 and score full dev
python scripts/add_word_lm.py                       # add M1's word bigram model
python scripts/train.py --config configs/<model>.yaml   # train M2, M3 or M4
python scripts/evaluate.py --checkpoint checkpoints/<run>   # score a checkpoint on full dev
python scripts/verify_ensemble_control.py           # rebuild the final vote from saved predictions
python scripts/train_word_selector.py               # train the word selector on dev
```

---

## 9. Workload division

| Member | Shared components | Report sections |
| :-- | :-- | :-- |
| Mostafa Samir | CSV → Parquet, cleaning, splits, chunker, team Kaggle dataset; M1 and F1; ensemble vote and frozen controls; word selector; test-day pipeline | Data, preprocessing, M1, ensemble, word selector, final selection |
| Adam Amr | Tokenizer, vocabularies, data loader, official metrics; F2, F3; M2 and its decoders | Character features, M2, metrics |
| Ali Osama | Shared trainer with resuming, callbacks, greedy and beam decoding, model comparison; F4, F5; M3 | Word features, M3, training procedure, model comparison |
| Amira El Sayed | Config, seed, logger, predictor, `predict.py`, demo, error analysis; F6; M4 | M4, inference pipeline, error analysis, demo |
