# Report sections — Member 3 (Ali Osama)

Draft of the four report sections Member 3 owns (`WORKLOAD.md` §2): **word features, M3, training
procedure, model comparison**. Everything marked **[TBD]** is filled in from the final Kaggle runs
(`scripts/compare_models.py` writes the tables and figures referenced here).

---

## Word-level features (F4, F5)

The character models read Franco one letter at a time, but many spelling decisions depend on the word a
letter belongs to: `el` is the article `ال` only at the start of a word, a lone `w` is the conjunction `و`,
and digits such as `3`, `7`, `2` behave differently in short function words and in long content words.
We give the model this word context in two ways, both computed from the Franco text alone, so they are
identical at training and test time.

**F4 — word features (`src/features/word_features.py`).** Every Franco character receives the features of
the whitespace word it sits in:

| Feature | Encoding |
| :--- | :--- |
| Word identity | ID in a word vocabulary built from the **training chunks only**: words seen ≥ 50 times (the same threshold as the character vocabulary). 164,124 of 5,065,637 distinct words are kept; they cover 88.4% of word occurrences, the rest map to `<unk>`. Lookup is lower-cased with outer punctuation removed (`"Ana,"` → `ana`); the model input itself is not changed (cleaning rule P4) |
| Word length | Category 1 … 12, 13+ (learned embedding) |
| Digit / vowel pattern | Word contains a digit; share of digits; share of vowels; the character itself is a digit / vowel |
| Clitic flags | Prefix `el`, `w`, `l`, `b` found by the team tokenizer's conservative heuristic (e.g. `wel7aga` → `w` + `el` + `7aga`; `welcome` is not split); whether the character is inside that prefix |
| Position | First / last character of the word, relative position in the word; first / last word, relative word position in the chunk (chunks never cross a line break) |

Whitespace characters receive a dedicated "not in a word" ID. In M3 the word ID and length are embedded
(64 and 8 dimensions) and concatenated with the 17 numeric features and the character embedding (F3).

**F5 — character-to-word encoder (`src/features/char2word.py`, stretch goal).** F4's word ID is a fixed
lookup, so rare or misspelled words (`3ayzaaa`) fall back to `<unk>`. F5 instead computes a word vector from
the word's own characters with a small char-CNN (32-dim character embeddings, 64 filters each of widths 2,
3 and 4, max-pooling over the word, projection to 64 dimensions), trained jointly with M3. Every spelling
variant therefore gets a vector, and similar spellings get similar vectors. The vector is copied to every
character of the word. It is enabled with `configs/seq2seq_attention_f5.yaml`.

**Result of adding word context.** We trained the same M3 model three times, changing only the input
features. Each run used the same 200,000-chunk tuning subset, 30,000 steps and settings, and was scored with
beam search on the full dev split (2,901 rows):

| M3 input features | CER | WER | Training time (T4) |
| :--- | ---: | ---: | ---: |
| F3: characters only | 11.76% | 22.21% | 24 min |
| F3 + F4: + word features | **11.65%** | **22.01%** | 47 min |
| F3 + F4 + F5: + char-CNN word vector | 11.79% | 22.17% | 66 min |

Greedy decoding gives the same order (12.10% / 12.05% / 12.23% CER).

- **Characters carry almost all of the information.** The characters-only model is within 0.11 points of
  the best one.
- **F4 gives a small, consistent gain:** about 6,000 fewer character errors (−0.9% relative) and 2,000 fewer
  word errors. The cost is twice the training time.
- **F5 does not help.** Its word vector is computed from the same characters the encoder already reads, so
  it adds parameters but little new information.

We therefore use F3 + F4 for the final M3. Our answer to the assignment's question is that character-level
features are the right base for transliteration, and word-level context is a small refinement on top
(see also Member 2's character-vs-word study).

---

## M3: sequence-to-sequence LSTM with attention

M3 (`src/models/seq2seq_attention.py`) is an encoder–decoder over characters (Luong et al., 2015):

- **Encoder:** the concatenated F3 + F4 (+ F5) vectors of each Franco character go through a 2-layer
  bidirectional LSTM (256 units per direction).
- **Bridge:** the final forward and backward states initialise the decoder (linear layer + tanh).
- **Decoder:** a 1-layer LSTM (512 units) reads the previous Arabic character (128-dim embedding). At every
  step, "general" attention scores the decoder state against all encoder states; the context vector and
  the decoder state are combined (tanh layer) and projected to the 258 Arabic characters.
- **Size:** 15.9M parameters, of which 10.5M are the F4 word-embedding table.

*Why an encoder–decoder.* The Arabic side is not a fixed function of the letters: vowels written in Franco
are often dropped (`3ayza` → `عايزة`), digraphs collapse (`sh` → `ش`), and the output is usually shorter.
Attention lets each Arabic character look at the Franco characters it comes from, without a given
alignment. M2 solves the same problem with CTC instead, which forces outputs to follow the input order
strictly; M3 can also learn reordering and context-dependent choices.

*Training.* Full teacher forcing with cross-entropy on the next character (padding ignored). Without input
feeding, the decoder LSTM runs over the whole target in one call and attention is computed for all steps at
once. This is much faster on a GPU than a step-by-step loop, and suits a nearly monotonic task.

*Decoding* (`src/inference/decoding.py`) follows the team contract:

- greedy decoding for the `dev_small` checks during training;
- **beam search with beam 5 and the GNMT length penalty `((5 + L) / 6)^0.6`** for final results;
- at most `1.3 × chunk length + 10` characters per chunk, so decoding always stops;
- control tokens can never be output.

Without the length penalty, beam search prefers short outputs, because every extra character lowers the
log-probability. Inputs are split into chunks of at most 256 characters by the shared chunker, decoded in
batches (longest first, to reduce padding), and joined back into full rows.

**What attention learned** (Figure 3, `attention_<i>.png`, final M3 on `dev_small` chunks):

- **A sharp, almost diagonal band.** The model discovered on its own that transliteration is nearly
  monotonic.
- **One Arabic letter, two Franco characters.** Where one Arabic letter comes from two Franco characters,
  the weight is split between them: `gh` → `غ` (`demagh`), `e2` → `ق` (`manate2`, the Cairene glottal stop
  written for qaf), `ay` → `ي` (`mo3ayana`).
- **Silent vowels get almost no attention.** In `tadafok` → `تدفق` each Arabic letter attends to its
  consonant, and `a` and `o` are skipped.
- Output spaces attend to the Franco spaces, which keeps word boundaries aligned.

**Decoding cost.** On the final checkpoint and the full dev split, beam search gives 10.55% CER / 19.04% WER
in 27.9 minutes. Greedy decoding gives 10.77% / 19.33% in 2.1 minutes. Beam search removes about 12,000
character errors at about 13 times the cost. At 0.58 s per row it fits the 3-hour test-day budget for up to
about 18,000 rows.

---

## Training procedure

All neural models (M2, M3, M4) are trained by one shared loop (`src/training/trainer.py`,
`scripts/train.py`), so their results are comparable:

| Setting | Value |
| :--- | :--- |
| Data | Aligned chunks of ≤ 256 Franco characters; tuning on the frozen 200,000-chunk `train_tune` subset, final ("full") runs on all 6,523,898 training chunks for at most one epoch. Batches of 64 chunks of similar length |
| Optimiser | Adam, learning rate 1e-3 (M2, M3; M4 uses AdamW with 5e-4), gradient clipping at norm 1.0, mixed precision (fp16) on the GPU |
| Learning-rate schedule | Linear warm-up over the first 1,000 steps (4,000 for M4), then halved whenever two `dev_small` evaluations in a row do not improve |
| Model selection | Every 5,000 steps the model predicts the 188 `dev_small` rows **as full rows** (cleaning, chunking, decoding and re-joining, exactly as at test time) and is scored with the official metrics. The checkpoint with the lowest `dev_small` CER is kept |
| Early stopping | After 4 evaluations in a row without improvement |
| Resuming | Every 1,000 steps a "last" checkpoint stores the weights, optimiser, scaler, schedule, random-number state and the exact position in the data. Kaggle sessions end after 12 hours, so long runs continue in a new session from where they stopped. A test checks that a stopped-and-resumed run gives exactly the same weights as an uninterrupted run |
| Final score | The kept checkpoint is scored once on the full dev split (2,901 rows) with `scripts/evaluate.py`. Only these numbers are reported as results |

**M3 runs** (Kaggle T4, from each run's `run_info.json`):

| Run | Data | Steps | Epochs | Train time | Stop reason | Best step |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| `m3_f3_2026-12-12_tune` | tune | 30,000 | 9.6 | 24 min | step budget | 25,000 |
| `m3_f3f4_2026-12-12_tune` | tune | 30,000 | 9.6 | 47 min | step budget | 30,000 |
| `m3_f3f4f5_2026-12-12_tune` | tune | 30,000 | 9.6 | 66 min | step budget | 25,000 |
| `m3_f3f4_2026-12-12_full` | full | 101,939 | 1.0 | 160 min | one epoch | 101,939 |

In total M3 used about 7 GPU hours: 5 h of training, plus about 2 h of beam-search evaluation on the full
dev split.

- In the full run, `dev_small` CER fell from 14.0% at 5,000 steps to 11.5% at 30,000, 10.7% at 65,000 and
  10.4% at the end (Figure 2).
- The learning rate was halved three times (1e-3 → 1.25e-4) as progress slowed.
- The best checkpoint was the last one, so a second epoch could still improve the model slightly. The
  team's contract limits full runs to one epoch so that all models get the same budget.

**M2 and M4 runs** (Kaggle T4, from their `run_info.json` and results files):

| Run | Data | Steps | Epochs | Train time | Stop reason | Best step |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| `m2_f2_2026-12-11_tune` * | tune | 100,000 | 32.0 | 116 min | not recorded | 80,000 |
| `m2_f3_2026-12-12_tune` | tune | 120,000 | 38.3 | 225 min | step budget | 115,000 |
| `m2_f3_2026-12-12_full` | full | 101,939 | 1.0 | 204 min | one epoch | 100,000 |
| `m4_f3_2026-12-12_full` | full | 101,939 | 1.0 | 182 min | one epoch | 100,000 |

\* Reported by Member 2 (`docs/M2_RESULTS.md`; full dev CER 11.27%, WER 23.31%, 2 exact rows). This run's
results file and per-evaluation history were not kept, so it is not in the generated tables or in Figure 2.

The final runs of all three neural models made exactly one pass over the same 6,523,898 chunks
(101,939 batches of 64).

- M2's and M4's best checkpoints were at step 100,000, with the last check (101,939) equal or slightly
  worse, so both had levelled off.
- M3's best was its last step.

---

## Model comparison

All runs are scored on the same full dev split with the same metric code, and collected by
`scripts/compare_models.py`:

- **Table 1:** the best run of each model (below). All runs are listed in `docs/MODEL_COMPARISON.md`.
- **Figure 1** (`docs/figures/comparison_dev_cer.png`, and `comparison_dev_wer.png`): dev CER and WER of
  every run.
- **Figure 2** (`docs/figures/comparison_dev_small_curves.png`): `dev_small` CER during training.
- **Figure 3** (`docs/figures/m3_attention_1.png` … `_3.png`): M3 attention on `dev_small` chunks.

**Table 1 — best run per model (full dev, 2,901 rows)**

| Model | Features | Run | CER | WER | Exact rows |
| :--- | :--- | :--- | ---: | ---: | ---: |
| Rank | Model | Features | Run | CER | WER | Exact rows | Train time | Dev decoding (2,901 rows) |
| ---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | M3 Seq2Seq + attention | F3 + F4 | `m3_f3f4_2026-12-12_full` | **10.55%** | **19.04%** | 1 / 2,901 | 160 min | 27.9 min (beam) |
| 2 | M2 BiLSTM-CTC | F3 | `m2_f3_2026-12-12_full` | 10.97% | 22.42% | 2 / 2,901 | 204 min | greedy CTC |
| 3 | M4 Transformer | F3 | `m4_f3_2026-12-12_full` | 11.42% | 21.93% | 2 / 2,901 | 182 min | 82 min (beam) |
| 4 | M1 dictionary + n-gram fallback | F1 | `m1_f1_2026-12-13_official` | 12.96% | 25.29% | 2 / 2,901 | 1.7 min (no training) | 2.5 s |

- Sources: `docs/M2_RESULTS.md`, `docs/M3_RESULTS.md` and `docs/M4_RESULTS.md`, plus Member 1's results file.
- Model sizes: M2 2.5M parameters, M4 6.0M, M3 15.9M (10.5M of them the F4 word table). M1 is a lookup
  table of 864,466 words plus 26,706 n-gram rules.
- Scoring:
  - M1 was scored after the 2026-12-13 metric update (Project FAQ: `,` `?` `;` `%` in Arabic form on both
    sides). The neural models were scored just before it.
  - Re-scoring the saved M3 predictions with the updated code changes CER by less than 0.0001 (WER
    19.04% → 19.02%), and Member 1 measured about 0.0002 for M1, so the ranking is not affected.

**Discussion**

- **M3 is the best model.** It cuts the CER of full-trained M2 by 0.42 points and its WER by 3.38 points.
  - The WER gap is the larger one: when a seq2seq decoder conditions on what it already wrote, it produces
    whole correct words more often than CTC, which predicts each position independently.
  - Even with greedy decoding, M3 (10.77%) beats full-trained M2 (10.97%).
- **The final runs used the same training data volume (one pass over 6.5M chunks), but took different times.**
  M2 took 203.55 min and M3 took 160 min because their architectures differ. In the M3 tuning runs,
  moving from 30,000 tuning steps to one full-data epoch lowered CER from
  11.65% to 10.55%: more distinct training data mattered more than more passes over the same data.
- **Character vs word level.** For both M2 (F2 vs F3) and M3 (F3 vs F3+F4 vs F3+F4+F5), the character
  representation decides most of the result. Word-level features change CER by about 0.1 point.
- **Beam vs greedy.** For M3, beam search is worth 0.22 CER points on full dev at about 13 times the
  decoding time (27.9 vs 2.1 min). It fits the 3-hour test-day budget for test sets up to about 18,000 rows.
- **Error floor.** Some references are reworded translations rather than transliterations, and spelling
  variants (`إذا`/`اذا`) count as errors because normalization is forbidden. No model can reach 0%, and
  exact whole-row matches stay near zero for every model.
- **M4 against the LSTM models.** The Transformer has a lower WER than M2 (21.93% vs 22.42%) but a higher
  CER (11.42% vs 10.97%), and it is behind M3 on both.
  - It learned slowest: 17.9% `dev_small` CER at 5,000 steps, against about 12–14% for the LSTM models
    (Figure 2).
  - It also levelled off at about 11%.
  - With one epoch of data, the LSTMs' built-in bias toward left-to-right, nearly monotonic reading seems
    to suit this task better than self-attention, which has to learn that order from the data.
  - M4's beam decoding is also about 3 times slower than M3's (82 vs 28 min).
- **All learned models beat the baseline clearly.** M1 (12.96%) is a strong baseline: one dictionary
  lookup per word already fixes most of the text. M3 removes about 19% of M1's character errors and 25% of
  its word errors.
- **Training curves (Figure 2).** M2 learns fastest at the start. M3 passes it after about 45,000 steps.
- **Error analysis** (Member 4, `docs/M4_RESULTS.md`). 7.7% of the dev rows hold 45% of all character
  errors, because their references contain text that is not in the Franco. Latin words, hamza and diacritics
  are the hardest characters for every model.
- **Choice for test day: M3 with beam search** [TBD: confirm the team decision]. It has the lowest CER (the
  ranking metric) and the lowest WER. It decodes the 2,901 dev rows in 28 minutes on a T4, well inside the
  3-hour budget. Greedy decoding (10.77%) is the fallback if the test set is much larger than expected.
