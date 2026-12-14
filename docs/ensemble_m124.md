# M1 + M2 + M4 ensemble experiments

14 December 2026 · Paired development predictions · M3 pending

**Best observed result** — Keep M2 Beam 4 Top-16 as the base. Align M1 E7 and M4 separately to that base within each line using Levenshtein edit operations. Apply an insertion, deletion or replacement only when both propose the identical edit at the same base position. Insertions are compared as complete strings in a gap. With ambiguous alignments, valid edits can receive different positions and fail to reach agreement. The combiner never reads the reference.

## Results

Percentages use summed edit counts over complete documents. Lower is better. Full dev has 2,901 rows, 5,740,989 reference characters and 979,201 words. Test-like has 2,227 rows and matched structure has 1,713. Both are overlapping diagnostics.

| M2 decoder | Combination | Full CER | Test-like CER | Matched CER | Full WER | Character errors |
|---|---|---:|---:|---:|---:|---:|
| Beam 4 | M2 alone | 10.1000 | 7.6126 | 4.7721 | 21.2323 | 579842 |
| Greedy | M2 alone | 10.1463 | 7.6576 | 4.8173 | 21.4222 | 582497 |
| — | M1 alone | 10.8018 | 8.2844 | 5.3610 | 21.0417 | 620130 |
| — | M4 alone | 10.5930 | 8.0863 | 5.2138 | 21.0617 | 608144 |
| Beam 4 | Whole-line medoid | 10.1858 | 7.6633 | 4.7881 | 20.5687 | 584767 |
| Beam 4 | Aligned characters | 10.0027 | 7.4915 | 4.6237 | 20.1123 | 574253 |
| Beam 4 | Substitutions only | 10.0915 | 7.5885 | 4.7319 | 21.0837 | 579351 |
| Beam 4 | Aligned words | 10.0714 | 7.5513 | 4.6771 | 20.1447 | 578199 |
| Greedy | Whole-line medoid | 10.2031 | 7.6808 | 4.8065 | 20.6122 | 585758 |
| Greedy | Aligned characters | 10.0170 | 7.5041 | 4.6369 | 20.1506 | 575074 |
| Greedy | Substitutions only | 10.1348 | 7.6315 | 4.7744 | 21.2629 | 581837 |
| Greedy | Aligned words | 10.0936 | 7.5729 | 4.6972 | 20.1935 | 579471 |

Each ensemble uses exactly one M2 decoder plus M4 and M1. Whole-line selection minimizes summed distances, breaking ties in the order M2, M4, M1. Word voting aligns space-delimited tokens before voting. If any document's line count or blank-line mask differs from the source, take the first layout-compatible model for the entire document. This happened once per decoder, ID 23026. M1 retained two Arabic-only source lines omitted by M2 and M4. Both character ensembles had zero remaining layout mismatches.

The winning rule saved 5,589 character edits and 10,967 word edits over M2 Beam 4. It improved 1,974 documents, worsened 703 and tied 224. Exact documents rose from 2 to 4. The estimated CER reduction was 0.0974 percentage points, with a paired 95% bootstrap interval of 0.0655–0.1321 points (1,000 document resamples, seed 42). This interval describes variation on dev. It does not account for selecting the best method on these same rows.

The greedy character ensemble costs 821 extra character edits. The supplied M2 timings suggest about 24 minutes saved compared with Beam 4. M4 still takes about 81 minutes. Local combination took under one second per character ensemble with predictions in memory. No combined GPU or test CSV run was timed.

## Diagnostic potential

Choosing the best line with reference access on compatible layouts, falling back to Beam 4 elsewhere, gives the following document scores. These use the answers and cannot be deployed. The selection minimizes line edits, which need not minimize the joined document distance.

| Available candidates | Character errors | Full CER |
|---|---:|---:|
| M2 Beam 4 + M1 | 564,894 | 9.8397% |
| M2 Beam 4 + M4 | 568,850 | 9.9086% |
| M2 Beam 4 + M4 + M1 | 559,112 | 9.7389% |

## Reproduction

Run from the project root with the team environment. Place the four private prediction files under `experiments/results/` using the relative paths in `FILES` in the runner. Each stem takes the suffix `_predictions.parquet`.

- `m1_f1_2026-12-14_official_predictions.parquet`
- `m2_paired_handoff/m2_f3_2026-12-14_full-beam4top16_predictions.parquet`
- `m2_paired_handoff/m2_f3_2026-12-14_paired-greedy_predictions.parquet`
- `m4_paired_handoff/m4_f3_2026-12-14_paired_predictions.parquet`

```powershell
python scripts/ensemble_m124.py
python scripts/score_test_like.py experiments/results/ensemble_m124/beam_vote_predictions.parquet
python -m pytest -q tests/test_consensus.py
```

The runner validates the frozen manifest, IDs, order, Franco_clean and Egyptian before voting. It writes private Parquet results and summary.json including input hashes and the untouched view. An independent corpus_metrics check reproduced both character-vote scores. No model retraining was performed.

Before submission, ensure M2 actually uses prefix_beam, width 4 and token_top_k 16. The shared prediction path currently defaults to greedy for M2. Verify submission output and runtime end to end. When M3 arrives, validate paired input and compare M3 alone and each three-family combination against this fixed result. Do not give two votes to the same architecture.
