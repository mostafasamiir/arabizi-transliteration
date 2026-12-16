# M3 ensemble experiments, 15 December 2026

The best layout-valid candidate on the frozen paired dev split was **2341_favor3_5**.
It made 547,049 errors over 5,740,989 characters, 180,627 errors over 979,201
words, and matched three whole documents exactly. The comparison used saved
outputs and no retraining. It is frozen as the new comparison control,
**m1234_weighted_v1**, replacing M124 for future experiments (see below).
The same rule with the [word_lm M1](m1_word_lm.md) gave
**m1234_weighted_wordlm_v1** at 9.4868%, and adding Adam's fine-tuned M2 gives the
**m1234_weighted_m2ft_v1** at 9.4760%. With Ali's fine-tuned M3 and Amira's continued
M4 as well, the current vote control is **m1234_weighted_newmodels_v1** at 9.4307%.
The [learned word selector](word_selector.md) on top of it gives 9.1008% on held-out dev.

| Candidate | Global CER | WER | Test-like CER | Matched CER | Untouched CER |
|---|---:|---:|---:|---:|---:|
| M124 control | 9.8760% | 19.9957% | 7.3913% | 4.5547% | 8.2868% |
| M3 bounded alone (one invalid layout) | 9.6422% | 17.9314% | 7.1604% | 4.3323% | 8.0598% |
| M123, M2 anchor, 3% guard | 9.5843% | 18.8921% | 7.0911% | 4.2581% | 7.9974% |
| Best equal four-way, M3 anchor, greedy M2 | 9.5767% | 18.1932% | 7.0893% | 4.2456% | 7.9876% |
| M123, M3 anchor, no guard | 9.5671% | 18.4015% | 7.0836% | 4.2310% | 7.9722% |
| M123, both neural models greedy, M3 anchor, no guard | 9.5898% | 18.4981% | 7.1059% | 4.2710% | 8.0125% |
| Weighted four-way, greedy M2, 5% guard | 9.5363% | 18.4678% | 7.0454% | 4.2153% | 7.9566% |
| **Weighted four-way, M2 beam, 5% guard** | **9.5288%** | 18.4464% | **7.0394%** | **4.2078%** | **7.9502%** |

## Winning rule

Use M2 F3 prefix beam 4 with top 16, M3 F3+F4 bounded beam 5 with length
penalty 0.6, M4 F3 beam 5 with length penalty 0.6 and M1 E7, in that order.
If any candidate has the wrong line mask, take the first layout-compatible
document in that order. Stop for inspection if none qualify. On row 23026
only M1 preserved the full layout.

Otherwise align each line to M2 with RapidFuzz 3.14.6. Assign M3 two votes
and each other model one. Apply identical edits with at least three votes.
Keep the anchor line if voting would erase its content. Return the original
M2 document if the proposed document differs by at least 5% of M2's length
in character edit distance. The vote and guard never consult the reference.

Compared with M124, 2,273 documents improved, 368 regressed and 260 tied
on character errors. This saved 19,930 errors. Compared with M3 alone,
the winner saved 6,508 character errors but increased WER. Global CER is
the selection metric. All diagnostics overlap the selection set, so they
do not independently estimate hidden-test performance.

## Frozen control: m1234_weighted_v1

[The manifest](../experiments/ensemble_m1234_control.json) records the dev
fingerprint, a content digest of each input (M2 beam, M3 bounded, M4, M1), the
order, weights (1, 2, 1, 1), the 5% guard, RapidFuzz 3.14.6, a digest of all
2,901 predictions and the official metrics. The rule is production code,
`weighted_guarded_vote` in `src/inference/consensus.py`. The screen script
uses the same `weighted_line`. Check it with:

```powershell
python scripts/verify_ensemble_control.py
```

It rebuilds the vote in memory and stops if any input, prediction or metric
differs. It changes no files. Unlike the screen, a row where no model keeps
the layout is recovered with a warning instead of stopping. That never
happens on dev, so the result is unchanged. Use a separate output directory
for new candidates and compare them against this control.

## Frozen control: m1234_weighted_wordlm_v1

[This manifest](../experiments/ensemble_m1234_wordlm_control.json) keeps the
rule, weights, guard and the M2, M3 and M4 inputs, and replaces only M1 with
`m1_f1_2026-12-15_wordlm`, which picks spellings with a word bigram model
([docs](m1_word_lm.md)). M1 alone drops from 10.80% to 10.61% on full dev.

| Control | Global CER | WER | Test-like CER | Matched CER | Untouched CER | Char errors |
|---|---:|---:|---:|---:|---:|---:|
| m1234_weighted_v1 | 9.5288% | 18.4464% | 7.039% | 4.208% | 7.950% | 547,049 |
| **m1234_weighted_wordlm_v1** | **9.4868%** | **18.2901%** | **6.998%** | **4.168%** | **7.911%** | **544,635** |

## Frozen control: m1234_weighted_m2ft_v1

[This manifest](../experiments/ensemble_m1234_m2ft_control.json) keeps the rule,
weights, guard, the word_lm M1 and the M3 and M4 inputs, and replaces only M2 with
`m2_f3_2026-12-15_finetune15k`: the old M2 `m2_f3_2026-12-12_full` trained for
15,000 more steps on the training chunks (learning rate 1e-4, fresh optimizer),
best at step 10,000 on dev_small. Decoding is unchanged: prefix beam 4, top 16.

| M2 alone (full dev) | Global CER | WER | Test-like CER | Matched CER | Untouched CER |
|---|---:|---:|---:|---:|---:|
| m2_f3_2026-12-14_full-beam4top16 | 10.100% | 21.232% | 7.613% | 4.772% | 8.505% |
| **m2_f3_2026-12-15_finetune15k-beam4top16** | **9.970%** | **20.734%** | **7.481%** | **4.650%** | **8.376%** |

| Control | Global CER | WER | Test-like CER | Matched CER | Untouched CER | Char errors |
|---|---:|---:|---:|---:|---:|---:|
| m1234_weighted_wordlm_v1 | 9.4868% | 18.2901% | 6.998% | 4.168% | 7.911% | 544,635 |
| **m1234_weighted_m2ft_v1** | **9.4760%** | **18.2374%** | **6.990%** | **4.156%** | **7.898%** | **544,016** |

## Frozen control: m1234_weighted_newmodels_v1

[This manifest](../experiments/ensemble_m1234_newmodels_control.json) keeps the rule,
weights, guard, the word_lm M1 and the fine-tuned M2, and replaces M3 and M4:

- M3: Ali's `m3_finetuned`, trained on from `m3_f3f4_2026-12-12_full` (learning rate
  8e-5, best at step 15,000 on dev_small). Decoding unchanged: beam 5, length
  penalty 0.6, bounded stopping.
- M4: Amira's `m4_continued`, trained on from `m4_f3_2026-12-12_full` (learning rate
  6.25e-5, best at step 155,000 on dev_small). Decoding unchanged: beam 5,
  length penalty 0.6.

| Model alone (full dev) | Global CER | Test-like CER | Matched CER | Untouched CER |
|---|---:|---:|---:|---:|
| M3 m3_f3f4_2026-12-12_full | 9.642% | 7.160% | 4.332% | 8.060% |
| **M3 m3_finetuned** | **9.562%** | **7.066%** | **4.234%** | **7.970%** |
| M4 m4_f3_2026-12-12_full | 10.593% | 8.086% | 5.214% | 8.941% |
| **M4 m4_continued** | **10.462%** | **7.962%** | **5.083%** | **8.816%** |

Each new model helps the vote on its own, and both together help most:

| Vote (word_lm M1, fine-tuned M2) | Global CER | WER | Test-like CER | Matched CER | Untouched CER | Char errors |
|---|---:|---:|---:|---:|---:|---:|
| old M3, old M4 (m1234_weighted_m2ft_v1) | 9.4760% | 18.2374% | 6.990% | 4.156% | 7.898% | 544,016 |
| new M3, old M4 | 9.4421% | 18.123% | 6.959% | 4.124% | 7.861% | 542,071 |
| old M3, new M4 | 9.4676% | 18.197% | 6.977% | 4.143% | 7.889% | 543,535 |
| **new M3, new M4 (m1234_weighted_newmodels_v1)** | **9.4307%** | **18.0838%** | **6.944%** | **4.110%** | **7.852%** | **541,415** |

On the public leaderboard this combination scored 0.02737 (from 0.02774 for
m1234_weighted_wordlm_v1).

`python scripts/verify_ensemble_control.py` checks this control; pass
`--control` with `experiments/ensemble_m1234_m2ft_control.json`,
`experiments/ensemble_m1234_wordlm_control.json` or
`experiments/ensemble_m1234_control.json` for the previous ones.

## Reproduction

Run `python scripts/screen_m3_ensembles.py` from the project root with the
private paired handoffs present. The script checks the dev manifest, IDs,
source text and references, and reproduces the frozen M124 digest. It saves
scores, input digests and selected predictions under
`experiments/results/ensemble_m3_grid/`. Keep these outputs private.

The 145 entries include six single decoders, 43 three-model configurations
and 96 four-model configurations. Some voting profiles yield identical
outputs. Thirteen entries failed the layout check on row 23026. Use only
the 132 valid entries for selection. A leading model code identifies the
anchor. G and H mean greedy M2 and greedy M3. Suffixes 1, 3 and 5 denote
percentage guards. Plain disables the guard. Equal gives one vote each,
favor3 doubles M3, and favor23 doubles both M2 and M3. Unsuffixed triples
use the original 3% guard.

Before deployment, integrate bounded M3 decoding and four-model voting,
then rehearse on the target GPU. If time is tight, test the M123 greedy
backup, which skips M4 entirely. Measured single-model runtimes do not
establish end-to-end submission time.
