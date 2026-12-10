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

Result of adding word context: **[TBD]** — CER of M3 with F3 only / F3+F4 / F3+F4+F5 on the tuning data at
the same step budget (from the comparison table).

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

Attention plots (`attention_<i>.png`): **[TBD]** — describe the diagonal band, digraphs (`sh`, `kh`, `gh`)
attending to two Franco characters, and silent vowels receiving no attention.

---

## Training procedure

All neural models (M2, M3, M4) are trained by one shared loop (`src/training/trainer.py`,
`scripts/train.py`), so their results are comparable:

| Setting | Value |
| :--- | :--- |
| Data | Aligned chunks of ≤ 256 Franco characters; tuning on the frozen 200,000-chunk `train_tune` subset, final ("full") runs on all 6,523,898 training chunks for at most one epoch. Batches of 64 chunks of similar length |
| Optimiser | Adam, learning rate 1e-3, gradient clipping at norm 1.0, mixed precision (fp16) on the GPU |
| Learning-rate schedule | Linear warm-up over the first 1,000 steps, then halved whenever two `dev_small` evaluations in a row do not improve |
| Model selection | Every 5,000 steps the model predicts the 188 `dev_small` rows **as full rows** (cleaning, chunking, decoding and re-joining, exactly as at test time) and is scored with the official metrics. The checkpoint with the lowest `dev_small` CER is kept |
| Early stopping | After 4 evaluations in a row without improvement |
| Resuming | Every 1,000 steps a "last" checkpoint stores the weights, optimiser, scaler, schedule, random-number state and the exact position in the data. Kaggle sessions end after 12 hours, so long runs continue in a new session from where they stopped. A test checks that a stopped-and-resumed run gives exactly the same weights as an uninterrupted run |
| Final score | The kept checkpoint is scored once on the full dev split (2,901 rows) with `scripts/evaluate.py`. Only these numbers are reported as results |

Runs per model and GPU time: **[TBD]** (from `run_info.json`: steps, epochs, minutes, stop reason).

---

## Model comparison

All runs are scored on the same full dev split with the same metric code, and collected by
`scripts/compare_models.py`:

- **Table 1** (`best_per_model.md`): the best run of each model; full table in `comparison.md`.
- **Figure 1** (`dev_cer.png`): dev CER of every run.
- **Figure 2** (`dev_small_curves.png`): `dev_small` CER during training.

**[TBD] Table 1 — best run per model (full dev, 2,901 rows)**

| Model | Features | CER | WER | Exact match |
| :--- | :--- | :--- | :--- | :--- |
| M1 n-gram baseline | F1 | [TBD] | [TBD] | [TBD] |
| M2 BiLSTM-CTC | F2 / F3 | [TBD] | [TBD] | [TBD] |
| M3 Seq2Seq + attention | F3 + F4 (+ F5) | [TBD] | [TBD] | [TBD] |
| M4 Transformer | [TBD] | [TBD] | [TBD] | [TBD] |

Points to discuss once the numbers are in: **[TBD]**

- which model wins, and by how much over the M1 baseline;
- character-level against word-level information (with Member 2's study);
- beam search against greedy decoding: the CER gained and the extra decoding time (`04_model_comparison.ipynb` §6), and whether the 3-hour test-day budget forces greedy;
- the cost of each model in GPU hours.
