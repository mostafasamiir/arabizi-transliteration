# M2 Results: BiLSTM + CTC

The report-ready explanation of the vocabulary, features, architecture, CTC, and global metrics is in [`docs/report/member2_sections.md`](report/member2_sections.md).

## What did we compare?

Both experiments use the same M2 BiLSTM + CTC model. The difference is how each Franco character enters the model:

- **F2 — one-hot:** a character is represented by a vector with one `1` and the rest `0`s.
- **F3 — trainable embedding:** the model learns a small vector for each character while training.

Flow: **Franco characters → F2 or F3 representation → same M2 model → Arabic prediction → score against the reference.**

## Feature sizes

The Franco vocabulary has **257 symbols** and the Arabic target vocabulary has **258 symbols**.

| Feature | Representation for one Franco character | Total M2 parameters |
|---|---|---:|
| F2 | 257 values: one `1`, the other 256 are `0` | 2,764,034 |
| F3 | 128 learned values | 2,532,738 |

The 128-dimensional embedding is set in the configuration. Its values are learned during training and saved in the checkpoint. Parameter count covers the whole model.

## Final full-dev results

The latest evaluation follows the updated M1 evaluation contract: it uses `Franco_clean` as input and scores predictions against the same **2,901 full-dev rows**. Lower CER and WER are better.

| Run | Decoder | CER | WER | Exact rows | Character errors | Word errors | Inference time |
|---|---|---:|---:|---:|---:|---:|---:|
| M2 + F3, full training | Greedy | 10.1463% | 21.4222% | 2 / 2,901 | 582,497 | 209,766 | 45.59 sec |
| M2 + F3, full training | Prefix beam, width 4, top 16 | **10.1000%** | **21.2323%** | 2 / 2,901 | 579,842 | 207,907 | 1,485.21 sec (24 min 45 sec) |

Beam 4 with top 16 reduced errors relative to greedy by **2,655 characters** and **1,859 words**. Its score improvement is small and its inference took much longer, so the decoder choice depends on whether that small gain is worth the extra time.

Both runs use checkpoint `m2_f3_2026-12-12_full`, trained for one pass over **6,523,898 training chunks**. Training stopped at step 101,939; the selected best checkpoint was step 100,000. Training took **203.55 minutes**. The full-dev prediction time is separate from training time.

## Diagnostic views

The diagnostics script also scores designated subsets of the same dev predictions. These are useful for understanding behavior; they are not separate test sets.

| Decoder | Full dev CER | Test-like CER | Matched-structure CER | Untouched-by-copy-removal CER |
|---|---:|---:|---:|---:|
| Greedy | 10.15% | 7.66% | 4.82% | 8.55% |
| Prefix beam, width 4, top 16 | 10.10% | 7.61% | 4.77% | 8.50% |

The test-like view excludes 674 rows with the noted special cases. The matched-structure view contains 1,713 rows, and the untouched-by-copy-removal view contains 1,952 rows. The checks confirmed that the dev data and subset definitions match `dev_views_manifest.json`.

## Earlier F2/F3 tuning comparison

The F2 and F3 tuning-run scores below were recorded before the updated paired-input evaluation. They are **historical results** and should not be compared directly with the corrected full-training results above. The old F2 checkpoint/result is not available to rerun, so there is no corrected F2 result in this report.

| Feature | Historical CER | Historical WER | Exact rows |
|---|---:|---:|---:|
| F2, tuning subset | 11.27% | 23.31% | 2 / 2,901 |
| F3, tuning subset | 11.22% | 23.15% | 3 / 2,901 |

These earlier scores suggested a small F3 advantage for those runs only. They do not establish a fair F2-versus-F3 result under the new evaluation contract.

## What the scores mean

- **CER:** character mistakes divided by the number of reference characters.
- **WER:** word mistakes divided by the number of reference words.
- **Exact row:** the whole predicted row must match; one error makes the row incorrect.

## Run records

- Full-trained F3 greedy: `m2_f3_2026-12-14_paired-greedy`.
- Full-trained F3 prefix beam: `m2_f3_2026-12-14_full-beam4top16`.
- Both use checkpoint `m2_f3_2026-12-12_full`, trained on the full training chunk pool.
- Historical tuning runs: `m2_f2_2026-12-11_tune` and `m2_f3_2026-12-12_tune`.
