# Report sections — Member 1 (Mostafa Samir)

Data pipeline, the statistical baseline M1 with feature F1, the ensemble of the four models, the
learned word selector, and the final model selection. All numbers are on the **full development
split (2,901 rows)**, scored with the official metric code (`src/evaluation/metrics.py`), unless a
line says otherwise.

---

## 1. Data preprocessing

### What the data looks like

`dataset.csv` holds 542,947 rows (3.25 GB, UTF-8 with a byte-order mark). Each row is a **whole
document**, not a sentence: the median Franco side has 1,993 characters, 322 words and 13 lines, and
97% of rows contain line breaks. Three facts shaped the pipeline (full measurements in
`INTERFACES.md` §1):
- **Words don't line up.** Only 3.6% of rows have the same number of words on both sides, because
  Arabic attaches prefixes that Franco writes apart (`w t7weel` → `وتحويل`, `l gsm` → `لجسم`).
- **Lines usually do.** 88% of rows have the same number of non-empty lines on both sides, and 99%
  of those line pairs have the same number of sentences.
- **The data is noisy.** Some answers rewrite instead of transliterate (`NASA` → `وكالة ناسا`), and
  17% of Franco rows contain Arabic-script words.

### Reading and conversion

`scripts/preprocess.py` reads the CSV in pieces of 50,000 rows (UTF-8 with BOM, quoted fields with
line breaks) and writes Parquet once. Nobody else reads the raw CSV. The conversion found 0 broken
rows.

### Cleaning rules and why

One shared function (`clean_franco`) is used by training, evaluation, test prediction and the demo,
so every model sees the same input.

| Rule | What it does | Why |
| :-- | :-- | :-- |
| P1 | Removes invisible characters (zero-width spaces, direction marks, the BOM) | They carry no sound and confuse character models |
| P2 | Maps apostrophe variants (`’` `‘` `` ` `` `´`) to `'` | Same symbol, different keyboards |
| P3 | Normalises every space and line-break form; collapses repeated spaces; trims line ends | CER counts spaces and line breaks (FAQ Q9), so layout must be predictable |
| P4 | **Changes nothing else:** no lowercasing, no digit removal, no punctuation splitting, no diacritic or alef/yaa normalisation | Franco digits are letters (`3` = ع, `7` = ح, `2` = ء/ق); the answers keep every letter form (FAQ Q8) |
| P5 | Removes emoji (with their joiners and modifiers) on both sides | The answers never carry them; arrows and stars stay |
| P6 | Writes digits as Arabic-Indic and `, ? ; %` as `، ؟ ؛ ٪` | The test answers are written that way (FAQ Q5, Q6) |
| P7 | Removes a foreign word copied unchanged on both sides (an Arabic word in the Franco, a Latin word in the Arabic); drops a row whose Franco is more than 20% Arabic script | The test set has neither (FAQ Q1, Q2) |

**Lowercasing ablation.** P4 keeps letter case. The team agreed to switch only if lowercasing
lowered dev CER by more than 0.002. With M1 it gained 0.0012 on the tuning subset and 0.0003 with
the full training pool, so case is kept in the shared cleaning. (M1 itself looks words up in
lowercase; `docs/lowercase_ablation.md`.)

### What the pipeline removes

From every row (`clean_report.json`, `docs/exclusions_for_ta.md`):

| What | How many |
| :-- | --: |
| Rows dropped: Franco mostly Arabic script | 18,446 (3.4%) |
| Rows dropped: empty text / exact duplicate | 13 / 16 |
| Copied foreign words removed from both sides | 7.16M words, in 189,052 rows |
| Rows kept | 524,472 of 542,947 |

### Development split

Split by **row** before chunking, so no document is on both sides (`src/preprocessing/splitter.py`,
seed 42). Dev is 3,000 IDs drawn evenly from four length buckets (Franco under 1,400 / 1,400–2,000 /
2,000–3,100 / over 3,100 characters); after cleaning, **2,901 rows** remain. `dev_small` (188 rows)
is a subset of dev used for checkpoint selection during training. The splits were frozen in Week 10
and never changed.

**Dev protocol.** Models predict from `Franco_clean`, the text paired with the reference; the test
set comes already cleaned of copied words, so this matches it. Reading the raw column instead had
cost M1 0.0075 CER for no model reason. Next to the official score we report diagnostic views
(`scripts/score_test_like.py`): **test-like** rows (2,227) that could occur in the test per the FAQ,
and **matched-structure** rows (1,713) whose two sides correspond line by line. In our submissions
the public score tracked the matched view best (about 0.67 × matched CER).

### Chunking for training

Neural models train on pieces of at most 256 characters (`src/preprocessing/chunker.py`). The
Franco side is split at line breaks, then sentences, then commas, and packed back to at most 256
characters; a chunk never crosses a line. For training, the n-th non-empty Franco line is paired
with the n-th Arabic line, and sentences inside a line pair are paired when their counts match.
Predictions are joined back into whole rows with the original spacing and empty lines before
scoring.

From 521,571 training rows this gives **6,523,898 chunks**. Left out of training only (dev and test
are always predicted in full):

| Left out | How many |
| :-- | --: |
| Rows whose sides have different numbers of non-empty lines | 60,398 rows |
| Pieces with a foreign word still present | 150,935 |
| Pieces where a Franco number is written as Arabic words | 31,308 |
| Pieces still over 256 characters | 33,505 |
| Chunks with an Arabic ÷ Franco length ratio outside 0.6–1.2 | 17,027 |

---

## 2. M1: word dictionary with a character n-gram fallback (feature F1)

### How M1 works

M1 is a statistical model; it needs no gradient training, only counting over the training chunks
(build about 12–16 minutes on a laptop CPU; full-dev prediction under a minute).

1. **Dictionary.** Each Franco word (lowercased) maps to its most frequent Arabic word, learned by
   pairing words by position in aligned chunks. **Prefix alignment** also uses chunks that line up
   once standalone prefix words are joined to the next word (`el nas` ↔ `الناس`, `w el nas` ↔
   `والناس`). Before, only the 28% of chunks with equal word counts were used; prefix alignment
   raises the learned word pairs from 28.2M to 91.0M and the dictionary from 861k to 1.63M words.
2. **Numbers** are copied as numbers before the dictionary. **Digit-only words** with a strong
   reading (`72` = حق, `76` = حط) are read as words only from clear word contexts.
3. **Hyphens.** `el-nas` uses the dictionary's whole word if known, else splits into `el` + `nas`.
4. **Context rules.** About 6,000 ambiguous words (`ba3d` = بعد or بعض) get a rule when the
   previous or next Franco word decides the spelling (at least 5 occurrences, 60% share); about
   80,000 rules.
5. **F1: character n-grams.** Unknown words (5.0% of dev tokens) are transliterated by character
   n-gram mappings (up to 6 characters, learned from 240,000 word pairs), decoded with Viterbi.
6. **Word bigram model (word_lm).** For words with several common spellings, a Viterbi pass over
   each line picks the spelling that best fits the previous word, using word and word-pair counts
   from the Egyptian training answers (174M words).

Settings for steps 3 and 5 were chosen on **held-out training rows**, not on dev, so dev stayed a
clean check.

### Experiments

Each row adds one change to the row above (full dev, CER / WER; matched-structure CER):

| M1 version | CER | WER | Matched |
| :-- | --: | --: | --: |
| First full-pool M1, reading the raw `Franco` column | 12.96% | 25.29% | — |
| Dev input `Franco_clean` (protocol fix, no model change) | 12.21% | 24.65% | 6.75% |
| Keep word-final tanween (`جداً`) | 12.16% | 24.19% | 6.68% |
| Hyphens `auto` | 11.93% | 23.94% | 6.52% |
| Prefix alignment of the dictionary | 11.20% | 21.99% | 5.76% |
| Context rules | 11.03% | 21.35% | 5.57% |
| F1 tuned (n ≤ 6, 240k pairs) = **E7** `m1_f1_2026-12-14_official` | 10.80% | 21.04% | 5.36% |
| **+ word_lm** `m1_f1_2026-12-15_wordlm` (final M1) | **10.61%** | **20.23%** | **5.17%** |

Digit words changed only 36 edits on held-out training rows and are included from E7 on. Whole
documents are almost never exactly right: the final M1 matches 5 of 2,901 rows exactly.

**What M1 shows about features.** Word-level knowledge (the dictionary, context, word pairs) does
most of the work; the character fallback (F1) only handles the 5% of tokens the dictionary doesn't
know. Even so, the character-level neural models beat M1 alone (section 5), because they handle
unseen and rare words better.

---

## 3. The ensemble: weighted character vote

The four models make different mistakes, so combining them beats each one.

**First control: M1 + M2 + M4, guarded vote** (`m124_guarded_v1`). M2's output is the anchor; M1's
and M4's outputs are aligned to it line by line with edit operations, and an edit is applied only
when both other models propose it. If the vote changes more than 3% of the document, M2's own output
is kept. Full dev CER **9.8760%**.

**Final rule: weighted M1234 vote** (`src/inference/consensus.py`). The candidates are M2, M3, M4 and
M1 with weights 1, 2, 1, 1: M3, the strongest single model, counts twice. An edit to the M2 anchor
needs at least 3 of the 5 votes; at 5% or more document change, M2 is kept if its layout is valid.
Every line keeps the source's layout (lines emptied by cleaning stay empty).

Each improvement was frozen as a control (`experiments/*_control.json`, checked by
`scripts/verify_ensemble_control.py`):

| Control | What changed | CER | WER | Exact |
| :-- | :-- | --: | --: | --: |
| `m124_guarded_v1` | M1 E7 + M2 + M4, guarded vote | 9.8760% | 19.9957% | 4 |
| `m1234_weighted_v1` | + M3, weighted vote | 9.5288% | 18.4464% | 3 |
| `m1234_weighted_wordlm_v1` | M1 with word_lm | 9.4868% | 18.2901% | 3 |
| `m1234_weighted_m2ft_v1` | Adam's fine-tuned M2 | 9.4760% | 18.2374% | 3 |
| `m1234_weighted_newmodels_v1` | Ali's fine-tuned M3, Amira's continued M4 | **9.4307%** | **18.0838%** | 4 |

---

## 4. Error analysis of the final vote

Dev only. Each output was aligned word by word with the answer.

- **The vote gets 82.3% of words right;** M3 alone 82.7%, the other models 79.7–80.3%.
- On matched documents, about **21% of the vote's error characters are words at least one model had
  right.** M1 alone was right on 5,971 such words and M3 alone on 4,151, but the character vote
  outvoted them.
- The other **79% are wrong in all four models:**

| Kind of shared error | Share of all error characters (matched documents) |
| :-- | --: |
| A different word (`يمكن` → `ممكن`, plural vs singular, `و` added or dropped) | 45% |
| Missing words | 17% |
| Vowel letters (ا و ي ء) | 6% |
| Extra words | 5% |
| One other letter, mostly Franco-ambiguous consonants (ص/س, ض/د, ط/ت, ث/ت, ق/ك) | 5% |
| Hamza, ة/ه, ى/ي spelling | 3% |
| Numbers, Latin letters, punctuation | 1% |

- Over the whole of dev, half of the shared errors are missing words, mostly in about 180 documents
  whose Franco side is much shorter than the answer (for example 334 Franco words against 822 answer
  words). No model can produce text the source doesn't contain, so these mark a floor.
- Where a shared one-word error could be traced to its Franco word, about 46% of those Franco words
  are not in M1's dictionary at all, about 38% have an answer spelling that training rarely or never
  pairs with them, and about 16% have a known minority spelling the models passed over.

---

## 5. The learned word selector

The first finding above says the vote throws away right answers. A plain word-level majority vote
over the same outputs did not help (it tied the vote), because counting votes cannot tell when a lone
model is right. A small classifier can (`src/inference/word_selector.py`, `docs/word_selector.md`).

**How it works.**
1. Every vote word is aligned 1:1 with each model's output, line by line. A **slot** is any vote word
   where some model offers a different word; each distinct word there is a **candidate**.
2. Each candidate gets 32 features: which models wrote it and their vote weights; M1's spelling share
   for the aligned Franco word; training-split counts of the word and of its pairs with the previous
   and next words (from M1's word model); and its shape (length, edit distance to the vote's word,
   prefix `و` / `ال`, final ة / ه / ي / ى, hamza).
3. A gradient-boosted tree classifier (scikit-learn `HistGradientBoostingClassifier`) predicts whether
   a candidate is the answer word.
4. A slot switches only if the best candidate beats the vote's word by more than a **margin of 0.05**.
   Spacing, layout and all other words stay as voted.

**Training and honest evaluation (dev only).** The classifier learns from dev, because dev has the
four models' outputs and the answers. To keep the reported number honest, dev is split into two
halves by a hash of the row ID. Each half trains the classifier and picks the margin, and the other
half is scored; every number below comes from rows neither saw:

| View | Vote | Selector | WER (vote → selector) | Exact |
| :-- | --: | --: | --: | --: |
| Full dev | 9.4307% | **9.1116%** | 18.08% → **16.37%** | 4 → 7 |
| Matched structure | 4.1104% | **3.7901%** | 11.63% → 10.06% | |

That is 18,318 fewer character errors (−3.4%) and a 9.5% lower WER. The selector switches about
38,800 of 979,201 dev words. Checks that the gain is real:
- **Shuffled labels:** trained on shuffled labels, it makes almost no switches and dev stays at
  9.4306%.
- **No overlap:** only 2 of about 28,700 answer lines appear in both halves.
- **No dev words as features:** every count comes from the training split.

The saved selector is then trained on all 198,636 labelled dev candidates (under a minute on CPU).
The test set is never used for training, tuning or analysis.

---

## 6. Final model selection

| System (full dev) | CER | WER | Exact |
| :-- | --: | --: | --: |
| M1 dictionary + F1 + word_lm | 10.61% | 20.23% | 5 |
| M4 Transformer, continued | 10.46% | 20.61% | 1 |
| M2 BiLSTM-CTC, fine-tuned, prefix beam 4 | 9.97% | 20.73% | 2 |
| M3 Seq2Seq + attention (F3+F4), fine-tuned | 9.56% | 17.72% | 2 |
| Weighted M1234 vote | 9.43% | 18.08% | 4 |
| **Weighted M1234 vote + word selector** (held-out) | **9.11%** | **16.37%** | **7** |

**Final system: the weighted M1234 vote followed by the learned word selector.** Reasons:
1. **Lowest dev CER,** the ranking metric, and also the lowest WER, on dev rows the selector never
   saw.
2. **Every gain was checked:** each ensemble step is a frozen control, and the selector passed the
   shuffled-label check.
3. **It is reproducible from one command** (`scripts/predict.py --ensemble … --word-selector …`),
   which validates the CSV before writing it.

**After the choice, the public leaderboard agreed.** Every choice was made on dev first; the systems
below were submitted after they were chosen:

| Submission | Public score |
| :-- | --: |
| M1 alone (an earlier M1 version) | 0.03635 |
| M2 fine-tuned alone | 0.03235 |
| M1234 vote, M1 with word_lm, earlier M2/M3/M4 | 0.02774 |
| M1234 vote, all updated models | 0.02737 |
| **M1234 vote + word selector (final)** | **0.02424** |

**Test day.** `scripts/predict.py` reads `test.csv`, runs M1, M2, M3 and M4 one after another with a
resumable cache, votes, applies the selector, joins each prediction into one line (Kaggle flattens
text fields) and checks the file: header, IDs and order, no empty predictions, single lines, Arabic
digits and punctuation, readable UTF-8. A full four-model run took about 209 minutes on a Kaggle GPU
(measured for an earlier M1234 run); the selector adds seconds.

**[TBD: confirm in this section that M3 (Ali) and M4 (Amira) were trained on the training split only,
with checkpoints chosen on dev or dev_small.]**

---

## Reproduction

```powershell
python scripts/preprocess.py                                     # CSV -> Parquet -> clean -> splits -> chunks
python scripts/baseline.py                                       # build M1 (E7) and score full dev
python scripts/add_word_lm.py                                    # add the word bigram model to M1
python scripts/verify_ensemble_control.py                        # rebuild the 9.4307% vote from saved predictions
python scripts/train_word_selector.py --check                    # re-check the selector's held-out result
python scripts/train_word_selector.py                            # train and save checkpoints/word_selector_v1
python scripts/predict.py --ensemble <M1> <M2> <M3> <M4> --word-selector checkpoints/word_selector_v1 --input data/raw/test.csv --output submissions/solution.csv
```
