# M2 Results: BiLSTM + CTC (F2 and F3)

## What did we compare?

Both experiments use the same M2 BiLSTM + CTC model. The difference is how each Franco character enters the model:

- **F2 - one-hot:** a character is represented by a vector with one `1` and the rest `0`s.
- **F3 — trainable embedding:** the model learns a small vector for each character while training.

Flow: **Franco characters -> F2 or F3 representation -> same M2 model -> Arabic prediction -> score against the reference.**

## The feature numbers

The Franco vocabulary has **257 symbols** and the Arabic target vocabulary has **258 symbols**. Both runs use these same vocabularies.

| Feature | Numbers given to the model for one Franco character | Total M2 parameters |
|---|---|---:|
| F2 | 257 values: one `1`, the other 256 are `0` | 2,764,034 |
| F3 | 128 learned values (an embedding vector) | 2,532,738 |

For example, F2 represents a character by a 257-position one-hot vector. F3 represents it with 128 learned numbers. The **128** is fixed by the configuration; the actual decimal values are learned during training and are stored in the checkpoint. The total parameter count is for the whole model, not just the character representation.

## Tuning-run comparison

F2 and F3 were trained on the same **200,000-chunk tuning subset**. Both best checkpoints were then scored on the same **2,901 full-dev rows** from Kaggle dataset version 2. Lower CER and WER are better.

| Feature | Character representation | CER | WER | Entire rows exactly correct |
|---|---|---:|---:|---:|
| F2 | One-hot vectors | 11.27% | 23.31% | 2 / 2,901 |
| F3 | Trainable embeddings | 11.22% | 23.15% | 3 / 2,901 |

F3 made **2,761 fewer character errors** and **1,575 fewer word errors** than F2. Its scores are better, but only by a small amount.

## Training details

| Feature | Best checkpoint | Run stopped at | Training time |
|---|---:|---:|---:|
| F2 | 80,000 steps | 100,000 steps | 115.81 min |
| F3 | 115,000 steps | 120,000 steps | 225.42 min |

The runs used the same training configuration and stopping procedure, but they did not use the same number of steps or training time. F3's best checkpoint came later, so present this as a comparison of the runs, not a strict equal-time comparison.

## M2 F3 trained on the full training pool

After the tuning comparison, the F3 setup was trained for one pass over all **6,523,898 training chunks**. Training stopped at 101,939 steps (one epoch); the best checkpoint was step 100,000, selected using `dev_small` CER. It took 203.55 minutes.

| Run | Training time | Full-dev CER | Full-dev WER | Exact rows | Character errors | Word errors |
|---|---:|---:|---:|---:|---:|
| M2 + F3, full training | **203.55 min (about 3 h 24 min)** | **10.9672%** | **22.4178%** | 2 / 2,901 | 629,627 | 219,515 |

Compared with the F3 tuning run, full training lowered CER from 11.2175% to 10.9672% and WER from 23.1468% to 22.4178%. Exact matches stayed low (2 rows for the full-trained model). This full-trained score is the M2 result to use in the final comparison with M3 and M4. Do not compare it as an equal-data training run against the F2 tuning score above.

## Simple explanation

> We tested two ways to represent Franco characters, while keeping the M2 model the same. F2 uses one-hot vectors; F3 learns character embeddings. We scored both best checkpoints on the same 2,901-row development set. F3 was slightly better in CER and WER, but it trained longer, so the result is a small advantage in these runs rather than proof that F3 is always better.

## What the scores mean

- **CER:** character mistakes divided by the number of reference characters.
- **WER:** word mistakes divided by the number of reference words.
- **Exact row:** the entire predicted row must match. A long row counts as wrong if even one part differs, which is why these counts are low.

## Run records

- F2: `m2_f2_2026-12-11_tune`; best checkpoint chosen by `dev_small` CER, then scored on full dev.
- F3: `m2_f3_2026-12-12_tune`; best checkpoint chosen by `dev_small` CER, then scored on full dev.
- Full-trained F3: `m2_f3_2026-12-12_full`; one pass over the full training chunk pool; best checkpoint chosen by `dev_small` CER, then scored on full dev.
- Vocabulary sizes and parameter counts are from the Kaggle training logs and vocabulary-build report.
