# Member 2: Character Features, BiLSTM + CTC, and Evaluation

## Character vocabularies and input features

The model reads Franco text one Unicode character at a time. Before training, separate Franco and Arabic vocabularies are built by counting characters in the training chunks only. A normal character is kept when it occurs at least 50 times; rarer or unseen characters map to `<unk>`. This avoids using development or test answers to build the label set.

The first five IDs are reserved in both vocabularies: `<pad>` = 0, `<sos>` = 1, `<eos>` = 2, `<unk>` = 3, and `<blank>` = 4. The normal characters follow, ordered by frequency, with Unicode order breaking ties. The F3 full-run checkpoint has 257 Franco symbols and 258 Arabic symbols, including these reserved IDs.

We compared two ways to turn each Franco character ID into numbers:

| Feature | What enters the model for one character | M2 parameter count |
|---|---|---:|
| F2, one-hot | A 257-value vector with one `1` and all other values `0` | 2,764,034 |
| F3, learned embedding | A learned 128-value vector | 2,532,738 |

In F2, `a` and `b` have separate one-hot positions. In F3, each character starts with a trainable vector; training adjusts those values to help transliteration. The F3 vectors are learned by the M2 training objective, rather than imported from a word-vector model.

The older tuning comparison used the same 200,000 training chunks for each feature: F2 scored 11.27% CER / 23.31% WER, and F3 scored 11.22% / 23.15%. These were measured before the latest paired-input evaluation was required. The F2 checkpoint is unavailable to rescore, so these figures are historical and do not establish a current, fully matched F2-versus-F3 result.

## M2 architecture and CTC training

M2 is a character-level, two-layer bidirectional LSTM with a linear output layer. Each Franco character is first represented by F2 or F3. The input time steps are repeated twice, then the BiLSTM reads the sequence in both directions. At every output frame, the linear layer gives scores for the Arabic character vocabulary.

The source and target strings do not have a supplied character alignment, and their lengths differ. CTC (Connectionist Temporal Classification) handles this by allowing blank symbols and repeated frame labels. It sums the probabilities of all frame sequences that collapse to the target, then uses the negative log probability as the loss. For example, a path like `س, blank, س` can produce the two-character output `سس`; the blank keeps repeated neighboring letters separate. The model uses CTC blank ID 4. Doubling the input time steps gives CTC more frames to represent the target. Training checks that each target has enough frames, including an extra frame between equal neighboring target labels.

The full F3 run used the Adam optimizer, learning rate 0.001, batches of 64 chunks, and gradient clipping at 1.0. It made one pass over 6,523,898 training chunks, stopping at step 101,939. The best checkpoint was selected by the lowest `dev_small` CER at step 100,000. Training took 203.55 minutes on Kaggle's T4 GPU.

## Decoding: greedy and prefix beam search

Greedy decoding takes the most likely output label at each frame, then removes blanks and collapses repeated labels. It is fast, but it makes each frame's choice without considering the total probability of other paths that could form the same text.

Prefix beam search keeps several likely partial output strings while reading the frames. For the reported M2 beam result, it kept four partial strings at each step and considered the top 16 nonblank character labels plus blank. It combines the probability of different frame paths that lead to the same output. Both methods use the same trained checkpoint; decoding changes how its frame scores are turned into text.

| Decoder on the full F3 checkpoint | CER | WER | Exact rows | Character errors | Word errors | Inference time |
|---|---:|---:|---:|---:|---:|---:|
| Greedy | 10.1463% | 21.4222% | 2 / 2,901 | 582,497 | 209,766 | 45.6 sec |
| Prefix beam, width 4, top 16 | **10.1000%** | **21.2323%** | 2 / 2,901 | 579,842 | 207,907 | 24 min 45 sec |

Beam decoding made 2,655 fewer character errors and 1,859 fewer word errors, but took about 32.6 times longer. The CER gain was 0.0463 percentage points. Greedy is the fast backup; beam is the slightly more accurate option when the time budget allows.

## Official metrics

Evaluation used the same 2,901 full-development documents. The model input was `Franco_clean`, paired with the Arabic reference, and the output and reference were formatted under the project's Arabic digit and punctuation rules. Whitespace cleanup is applied, but Arabic spelling, punctuation beyond the required formatting, and diacritics are not normalized away.

Scores are corpus-level (global), not an average of per-row percentages:

- **CER** = total character edit distance across documents ÷ total reference characters = 582,497 ÷ 5,740,989 for greedy, or 579,842 ÷ 5,740,989 for beam.
- **WER** = total word edit distance across documents ÷ total reference words = 209,766 ÷ 979,201 for greedy, or 207,907 ÷ 979,201 for beam.
- **Exact match** = documents with every character correct ÷ 2,901. M2 had 2 exact rows for each decoder.

Character edit distance counts insertions, deletions, and substitutions. Word edit distance applies the same idea to whitespace-separated words. A long document with one error is not an exact match, even if its CER is low.

## Character-versus-word feature study with Member 3

Member 3's controlled study kept the M3 sequence-to-sequence model and training budget fixed while changing its inputs. Each configuration trained on the same 200,000-chunk tuning subset for 30,000 steps and was scored on full dev. It is useful evidence alongside M2's character-only experiments, but it is an M3 ablation and should not be described as an M2 result.

| M3 input features | CER | WER | Training time |
|---|---:|---:|---:|
| F3 character embeddings | 11.76% | 22.21% | 24 min |
| F3 + F4 word features | **11.65%** | **22.01%** | 47 min |
| F3 + F4 + F5 character-to-word CNN | 11.79% | 22.17% | 66 min |

In this experiment, adding F4 word context improved CER by 0.11 points and WER by 0.20 points, with roughly twice the training time. Adding F5 did not improve the scores. The conclusion is that character features provide the main signal, while word context gave a small gain in this M3 setup. The reported M3 ablation predates the latest paired-input rescoring, so its figures should be labelled as the feature-study results rather than mixed into the latest full-dev ranking. Coordinate the final wording and numbers with Member 3 before merging this section into the shared report.

## Reproduction records

- Full checkpoint: `m2_f3_2026-12-12_full`.
- Greedy result: `m2_f3_2026-12-14_paired-greedy`.
- Beam result: `m2_f3_2026-12-14_full-beam4top16`.
- Feature-study source: `docs/M3_RESULTS.md` (Member 3's controlled M3 feature ablation).
- Implementation: `src/features/vocab.py`, `src/features/one_hot.py`, `src/features/char_embeddings.py`, `src/models/bilstm_ctc.py`, and `src/evaluation/metrics.py`.
