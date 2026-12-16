# Adam's project worklog: Arabizi transliteration

This document records the project work Adam and Codex discussed and completed,
the M2 model and its results, the Kaggle run sequence, and the final project
status visible on `main` after submission. It distinguishes experiments that
were actually run from code that was prepared but not run.

**Reviewed repository state:** `main` at `1c085e0` on 2026-12-16. The M2
improvement implementation was merged in PR #46; the final M2 continued-training
ensemble control was merged in PR #47. This document is on a documentation
branch and has not been merged into `main`.

## 1. Project in one paragraph

The project converts Egyptian Arabizi written with Latin letters and digits
(for example, `3` can stand for the Arabic letter `ع`) into Egyptian Arabic
script. The team built four systems: M1, a dictionary with character n-gram
fallback; M2, a character BiLSTM with CTC; M3, an LSTM encoder-decoder with
attention and word features; and M4, a character Transformer. Predictions were
compared on the same 2,901-row development set. The submitted solution combined
the four systems and then used a learned word selector.

The hidden test set was used for final predictions only. It was not used to
train models, tune settings, or measure CER/WER, because its correct Arabic
answers were not available to us.

## 2. Dataset and preprocessing context

The shared source data was made available through the private Kaggle dataset
`ali0sama/arabizi-team-data`, mounted in Kaggle at:

```text
/kaggle/input/datasets/ali0sama/arabizi-team-data
```

The team used the reviewed version 2 data. Training used aligned text chunks
from `processed/chunks_train.parquet`; full development scoring used
`processed/rows_dev.parquet`; the quicker training checks used
`processed/rows_dev_small.parquet` (188 rows after cleaning). The frozen
`train_ids.txt`, `dev_ids.txt`, and `dev_small_ids.txt` preserve the original
row split. The 200,000-row chunk-ID tuning list was used for early experiments.

Important preprocessing rules relevant to M2:

- The input to the model is `Franco_clean`, produced by the shared cleaner.
- Emoji and specified noise are removed; copied unchanged foreign words are
  removed from both sides; rows whose Franco side is mostly Arabic script are
  dropped from training and dev.
- Arabic answer digits are Arabic-Indic digits (٠١٢٣٤٥٦٧٨٩). Franco digits
  remain unchanged because digits such as `3`, `7`, and `2` can represent
  Arabic sounds.
- At prediction time M2 calls `clean_franco()`, splits a document into the
  same chunks, joins its chunk predictions with the original separators, and
  formats digits with `to_arabic_digits()`.
- Training chunks are at most 256 Franco characters. A row is a document, so
  official metrics are computed after predictions are joined back into full
  rows, not as an average of chunk scores.

These decisions and the full data contract are in [`INTERFACES.md`](../INTERFACES.md)
and [`docs/report/project_document.md`](report/project_document.md).

## 3. Member 2's model: M2 BiLSTM + CTC

### Character IDs and F2/F3 inputs

The model reads Franco one character at a time. Separate Franco and Arabic
vocabularies are counted from training chunks only. A character must occur at
least 50 times to receive its own vocabulary entry; unseen or rare characters
map to `<unk>`. The first five IDs are reserved: `<pad>` 0, `<sos>` 1,
`<eos>` 2, `<unk>` 3, and `<blank>` 4.

We discussed two input representations:

| Feature | Example for a Franco character | M2 parameters |
|---|---|---:|
| F2 one-hot | For `a`, a 257-number vector with one `1` and the rest `0` | 2,764,034 |
| F3 learned embedding | For `a`, a learned vector of 128 values | 2,532,738 |

The character ID is used for both methods. F2 turns it into a one-hot vector;
F3 uses it to look up a trainable vector. The embedding is learned as part of
M2 training; it is not a pretrained word embedding.

For context, the project used six feature names: F1 character n-grams (M1), F2
one-hot characters (M2), F3 learned character embeddings (M2/M3/M4), F4 word
features (M3), F5 a character-CNN word representation (M3 tuning experiment),
and F6 self-trained word embeddings (M4 analysis). F2 versus F3 is a
character-representation comparison; it is not character-versus-word.

Vocabulary construction also reported an F3 production vocabulary of 257
Franco symbols and 258 Arabic symbols. With minimum frequency 50, the dev
character OOV rates were about 0.625% for Franco and 0.767% for Arabic.

### Architecture and CTC

The submitted M2 is a two-layer bidirectional LSTM, with 256 hidden units in
each direction, dropout 0.2, and a linear layer that gives scores for Arabic
characters at each output frame. Each source-character feature is repeated
twice before the LSTM, as required by the project's CTC interface.

The model has no supplied character-by-character alignment, and the target may
be shorter or longer than the Franco input. CTC (Connectionist Temporal
Classification) handles this by considering many possible frame sequences.
It collapses repeated labels and removes blanks. For example, a path like
`س, blank, س` becomes `سس`; the blank lets two identical neighboring letters
remain separate. CTC loss sums the probability of all paths that form the
correct Arabic text, then minimizes its negative log probability.

The implementation is in `src/models/bilstm_ctc.py`; vocabularies and input
representations are in `src/features/vocab.py`, `one_hot.py`, and
`char_embeddings.py`. Training batches and checkpoint selection use
`src/training/`; global metrics and the evaluation output use
`src/evaluation/metrics.py` and `scripts/evaluate.py`.

### Decoding

- **Greedy CTC:** take the top label at every frame, then collapse repeats and
  remove blanks. It is fast.
- **Prefix beam search:** preserve multiple possible partial texts and combine
  paths that lead to the same text. The selected M2 decoder uses width 4 and
  the top 16 nonblank character labels per frame, plus blank.

These decoders use the same trained weights. Beam search changes how frame
scores are decoded; it does not create a separate checkpoint.

### Metrics explained

- **CER** (Character Error Rate) is total character edit errors divided by
  total reference characters.
- **WER** (Word Error Rate) is total word edit errors divided by total
  reference words.
- **Exact match** is the number of whole documents with no errors.

The project sums errors across all dev documents before dividing. It does not
average each document's percentage. Full dev contains 5,740,989 reference
characters and 979,201 reference words. Since rows are long documents, only two
rows can be exactly correct even when CER is around 10%.

## 4. Experiments we ran, in order

### A. Vocabulary and quick model checks

We inspected the vocabulary build report, verified the vocabulary sizes and
OOV policy, and discussed the reserved IDs and padding. The vocabulary report
was produced from the training split, not dev or test answers.

We ran 2,000-step GPU smoke runs on the 200,000-chunk tuning set to check the
F2 and F3 pipelines before longer training:

| Run | Best dev-small CER | Best dev-small WER | Time |
|---|---:|---:|---:|
| M2 F2 smoke | 14.97% | 38.78% | about 2.42 min |
| M2 F3 smoke | 13.56% | 33.07% | about 2.34 min |

These were pipeline checks, not final model comparisons. They showed that the
commands, data, GPU, and checkpoint saving worked.

### B. Initial F2/F3 tuning runs

The older tuning runs used the fixed 200,000-chunk subset. Their historical
full-dev scores were F2 11.27% CER / 23.31% WER and F3 11.22% / 23.15%.
Those runs predate the later paired-input scoring contract and cannot be
treated as a corrected, fully matched F2-versus-F3 comparison. The old F2
checkpoint was not available for rescoring.

### C. Original full F3 training

We trained `m2_f3_2026-12-12_full` from the full pool of 6,523,898 chunks. It
used batch size 64, Adam, learning rate 0.001, and one pass over the pool. The
best checkpoint was step 100,000; the run took about 203.55 minutes. This is
the source checkpoint later fine-tuned.

The original checkpoint was evaluated on all 2,901 dev rows with two decoders:

| Decoder | CER | WER | Exact rows | Inference time |
|---|---:|---:|---:|---:|
| Greedy | 10.1463% | 21.4222% | 2 / 2,901 | 45.59 sec |
| Beam 4 + Top-16 | 10.1000% | 21.2323% | 2 / 2,901 | 1,485.21 sec |

We also scored test-like, matched-structure, and untouched-by-copy-removal
views of dev. For original Beam 4 + Top-16, those CERs were 7.6126%, 4.7721%,
and 8.505% respectively. They are diagnostics on dev, not results on the
hidden test set.

### D. Decoder screening

We explored CTC decoder choices on `dev_small`: greedy, beam widths 4 and 8,
and top-16 candidate restriction. One early screening command accidentally
used only two rows; we caught that and reran the comparison on all 188
`dev_small` rows.

On 188 rows, greedy took about 3.18 seconds and scored 9.7685% CER. Beam 4 with
Top-16 took about 97.74 seconds and scored 9.7080%; Beam 8 with Top-16 took
about 185.94 seconds and scored 9.7027%. The tiny score change did not justify
Beam 8's additional cost. We used Beam 4 + Top-16 for the full-dev comparison.

### E. M2 implementation improvements

In PR #46, merged into `main`, we added:

1. `--init-from`, which starts a new run from checkpoint weights but creates a
   fresh optimizer and schedule. The original checkpoint is kept intact.
2. A 15,000-step, learning-rate 0.0001 fine-tuning config with dev-small
   checks every 5,000 steps.
3. Separate configs for learned frame-phase embeddings, hidden size 384, and a
   third BiLSTM layer. Expanded models can warm-start compatible weights from
   the original checkpoint.
4. A training-only Arabic character n-gram language model and CTC prefix-beam
   integration, including evaluation and prediction command options.
5. Tests for the new warm-start, decoder, and language-model behavior, plus
   Kaggle instructions in [`kaggle_training.md`](kaggle_training.md).

The branch test suite passed **221 tests, with 1 skipped**. We also loaded the
actual original M2 checkpoint and checked warm starts for all four experiment
configs. PR #46 merged those changes into `main`.

The code supports these architecture and language-model experiments. The
chat-run Kaggle results below only cover fine-tuning and its greedy/Beam 4
decoders; no result was supplied here for the phase-embedding, hidden-384,
three-layer, or character-LM runs. Do not present those as completed model
experiments.

### F. Fine-tuning on Kaggle

We initialized from:

```text
/kaggle/input/notebooks/adamamr1/f2-vs-f3/arabizi-transliteration/checkpoints/m2_f3_2026-12-12_full
```

The Kaggle training log confirmed 6,523,898 available chunks, batch size 64,
GPU `cuda`, mixed precision, and a maximum of 15,000 steps. The run made only
0.147 of an epoch: it processed about 14.7% of a shuffled pass through the
full training pool for the requested 15,000 additional steps. It did **not**
finish a second full epoch.

| Checkpoint evaluation | CER | WER | Exact rows | Result |
|---|---:|---:|---:|---|
| dev-small, step 5,000 | 9.67% | 21.32% | 0 | New best |
| dev-small, step 10,000 | **9.6237%** | 21.0917% | 0 | Best checkpoint |
| dev-small, step 15,000 | 9.63% | 21.07% | 0 | Not a new best |

Training finished in 28.36 minutes. Since step 15,000 did not improve CER over
step 10,000, the saved best model is the checkpoint at step 10,000.

The fine-tuned run's full-dev results were:

| Decoder | CER | WER | Exact rows | Inference time |
|---|---:|---:|---:|---:|
| Greedy | 10.00895% | 20.90664% | 2 / 2,901 | 40.81 sec |
| Beam 4 + Top-16 | **9.97022%** | **20.73354%** | 2 / 2,901 | 1,520.05 sec (25 min 20 sec) |

Compared with the original full F3 checkpoint, fine-tuned Beam 4 reduced full
dev CER by about **0.13 percentage points**, from 10.1000% to 9.9702%. It also
reduced WER from 21.2323% to 20.7335%. The fine-tuned checkpoint is the M2
checkpoint used in the team's later ensemble experiments.

The final report records its diagnostic CERs as 7.481% test-like, 4.650%
matched-structure, and 8.376% untouched-by-copy-removal. The Kaggle notebook's
outer wall-time display once showed 59:59 even though the result JSON reported
40.81 seconds of measured inference. For runtime reporting, use the result
JSON's `inference_seconds`, which measures prediction rather than notebook
wall time.

## 5. Kaggle notebook sequence and what each cell did

The Kaggle work used the GPU T4 notebook, version-2 shared dataset, the
repository at `/kaggle/working/arabizi-transliteration`, and the saved
checkpoint output mounted under `/kaggle/input/notebooks/...`.

### Setup and validation

1. **Select the GPU accelerator.** We confirmed Kaggle reported a Tesla T4 and
   `torch.cuda.is_available()` was true. The notebook showed a weekly GPU quota
   warning; we kept the GPU on during training and long Beam evaluation.
2. **Attach inputs.** We attached `arabizi-team-data` and the earlier
   `f2-vs-f3` notebook output containing the model checkpoints.
3. **Clone or switch to the M2 branch.** The implementation branch was
   `m2/improvements-2026-12-15`, later merged through PR #46.
4. **Check mounted files.** We located the three prior checkpoints and chose
   `m2_f3_2026-12-12_full`, not the `tune` or `lowercase-tune` checkpoint.
   We confirmed `config.yaml`, `weights.pt`, `vocab_franco.json`, and
   `vocab_arabic.json` existed.
5. **Check warm-start output.** The log showed all 19 compatible tensors
   transferred, with no newly initialized tensors for the unchanged F3 model.
   It confirmed 2.53M parameters and vocabulary sizes 257 / 258.

During setup we also resolved Kaggle workflow issues: notebook output had to
be attached as an input to recover checkpoints across sessions; a checkpoint
is a folder of model files, not one file named `checkpoint`; and Windows-only
Kaggle CLI/path attempts were avoided by using the Kaggle notebook's Output
panel and a ZIP archive. The inference checkpoint ZIP kept the four required
filenames in a run-named parent folder so it would not collide with older
checkpoint versions.

### Actual training cell

The run used:

```python
RUN = "m2_f3_2026-12-15_finetune15k"
!python scripts/train.py --config configs/bilstm_ctc_finetune.yaml --run-name {RUN} --train-data full --data-dir {DATA} --vocab-dir {BASE} --init-from {BASE} --max-time-min 690
```

This started the fresh-optimizer fine-tune, checked `dev_small` every 5,000
steps, and saved the best model in:

```text
checkpoints/m2_f3_2026-12-15_finetune15k/
```

The folder has `weights.pt`, `config.yaml`, both vocabularies, `best.json`,
`run_info.json`, `train_log.jsonl`, and `last/` resume state. For inference,
the four model files are required; run metadata is useful to share. `last/` is
for resuming training and is not needed to load the best inference checkpoint.

### Full-dev evaluation cells

The fine-tuned checkpoint was evaluated on all 2,901 dev rows. The greedy cell
used `--split dev --decode greedy`; its result was 10.00895% CER. The Beam 4
cell used `--decode prefix_beam --beam-width 4 --beam-top-k 16`; its result was
9.97022% CER. Both wrote a result JSON and a predictions Parquet under
`experiments/results/`. The parquet contains the source, reference, and
prediction rows required by the later diagnostics and handoff.

The commands were:

```python
!python scripts/evaluate.py --config checkpoints/m2_f3_2026-12-15_finetune15k/config.yaml --checkpoint checkpoints/m2_f3_2026-12-15_finetune15k --data-dir /kaggle/input/datasets/ali0sama/arabizi-team-data --split dev --run-name m2_f3_2026-12-15_finetune15k --owner Adam --model M2 --features f3-finetuned --train-data full --train-steps 10000 --train-time-min 28.36 --decode greedy --batch-size 64
```

```python
!python scripts/evaluate.py --config checkpoints/m2_f3_2026-12-15_finetune15k/config.yaml --checkpoint checkpoints/m2_f3_2026-12-15_finetune15k --data-dir /kaggle/input/datasets/ali0sama/arabizi-team-data --split dev --run-name m2_f3_2026-12-15_finetune15k-beam4top16 --owner Adam --model M2 --features f3-finetuned --train-data full --train-steps 10000 --train-time-min 28.36 --decode prefix_beam --beam-width 4 --beam-top-k 16 --batch-size 64
```

The Beam 4 prediction file was:

```text
experiments/results/m2_f3_2026-12-15_finetune15k-beam4top16_predictions.parquet
```

The intended diagnostics cell used `scripts/score_test_like.py` on that parquet
and the same `processed/rows_dev.parquet`. Those scores are dev subsets, not
hidden-test measurements.

### Packaging and sharing cells

We prepared a Kaggle cell to zip the fine-tuned checkpoint's four required
model files, `best.json`, `run_info.json`, `train_log.jsonl`, and the evaluation
JSON/Parquet. The archive used a distinct parent folder
`m2_f3_2026-12-15_finetune15k/`. The internal filenames must stay as
`weights.pt`, `config.yaml`, `vocab_franco.json`, and `vocab_arabic.json` so the
project loader recognizes them. The fine-tuned checkpoint was uploaded to the
M2 Kaggle dataset and provided to Mostafa; Beam 4 is a decoder setting on those
same model weights, not another checkpoint.

## 6. Work we discussed but did not run in this chat

PR #46 added runnable support and config files for these experiments:

- `configs/bilstm_ctc_framepos.yaml`: learn two phase vectors to distinguish
  the two repeated CTC frames for each source character.
- `configs/bilstm_ctc_hidden384.yaml`: increase each BiLSTM direction from
  256 to 384 hidden units.
- `configs/bilstm_ctc_layers3.yaml`: add a third BiLSTM layer.
- `scripts/build_char_lm.py` and `src/features/char_ngram_lm.py`: build an
  Arabic target-character n-gram model from training targets only and fuse
  its scores into CTC prefix beam search.

These were discussed as the next possible improvement runs. The project was
submitted with the fine-tuned M2 checkpoint and the team ensemble; no outputs
from those extra architecture/LM experiments are recorded in this worklog.

We also did not train on, tune on, or calculate metrics for hidden test
answers. Test-time use is prediction only.

## 7. Final submitted project status from latest `main`

The latest project report says the final full-dev model comparison selected a
weighted M1+M2+M3+M4 ensemble, followed by a learned word selector. The
continued-training ensemble scored 9.4307% full-dev CER / 18.0838% WER; adding
the selector scored 9.1116% held-out dev CER / 16.37% WER. The public Kaggle
score shown in the report is 0.02424. These are team-level final system
results, not M2-alone results.

The submitted M2 checkpoint is `m2_f3_2026-12-15_finetune15k`, using Beam 4
+ Top-16 in the final system. The final report and test-day docs point to the
M2 Kaggle dataset and checkpoint folder. The test-day pipeline combines the
chosen M1, M2, M3, M4 checkpoints and word selector, then validates the
submission CSV.

## 8. Files to consult

- [`docs/report/project_document.md`](report/project_document.md): final
  project narrative, full model comparison, ensemble, test-day protocol, and
  submission status.
- [`docs/M2_RESULTS.md`](M2_RESULTS.md): original M2 feature comparison and
  pre-fine-tuning full-dev results.
- [`docs/ensemble_m3_screen.md`](ensemble_m3_screen.md): continued-M2 results
  and frozen ensemble comparisons.
- [`docs/test_day.md`](test_day.md): exact final inference command and input
  checkpoint requirements.
- [`docs/kaggle_training.md`](kaggle_training.md): training commands and
  Kaggle run guidance.
- [`INTERFACES.md`](../INTERFACES.md): preprocessing, data, model, and metric
  contract.

**Report consistency note:** `docs/M2_RESULTS.md` preserves the original
10.1463% greedy / 10.1000% Beam 4 results. The later fine-tune results are in
`docs/ensemble_m3_screen.md` and the final project document. Use the later
documents for the submitted checkpoint's M2 score.
