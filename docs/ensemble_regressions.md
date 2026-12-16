# E4 · Regression audit of M1 + M2 + M4 character voting

**Result.** On 2,901 paired dev documents, voting with a 3% change limit scored 9.8760% global CER. Plain voting scored 10.0027% and M2 Beam 4 Top-16 alone scored 10.1000%. Keep the original files as controls. M3 is excluded.

## Frozen comparison control

[m124_guarded_v1](../experiments/ensemble_m124_control.json) was the baseline until 15 December. It is superseded as the comparison control by [m1234_weighted_v1](ensemble_m3_screen.md#frozen-control-m1234_weighted_v1) at 9.5288%, then by [m1234_weighted_wordlm_v1](ensemble_m3_screen.md#frozen-control-m1234_weighted_wordlm_v1) at 9.4868%, then by [m1234_weighted_m2ft_v1](ensemble_m3_screen.md#frozen-control-m1234_weighted_m2ft_v1) at 9.4760%, and then by [m1234_weighted_newmodels_v1](ensemble_m3_screen.md#frozen-control-m1234_weighted_newmodels_v1) at 9.4307%. The [learned word selector](word_selector.md) on top of that vote reaches 9.1116% on held-out dev. Keep this manifest unchanged and use a separate output directory for new candidates. The baseline has 566,979 edits over 5,740,989 reference characters, 195,798 word errors over 979,201 words and four exact documents.

With the frozen dev split and the three private prediction files at the paths in the manifest, run `python scripts/verify_ensemble_control.py --control experiments/ensemble_m124_control.json`. The command verifies the dev manifest and a digest of each input's IDs and predictions (content, not file bytes), regenerates the vote in memory, checks a digest of all ordered IDs and raw predictions, then recomputes the official metrics. It does not overwrite any files. If the installed RapidFuzz version differs from the recorded one, it warns and names both versions in any mismatch error, since tied optimal alignments can resolve differently. The greedy prediction file is needed only for the broader experiments.

## What went wrong in the 703 documents?

Compared with Beam 4, the original ensemble saved 16,506 edits across 1,974 documents and added 10,917 across 703. Another 224 tied. The worst 50 regressions accounted for 4,495 added edits (41.2%). The median regression was just five edits.

| Input vs reference layout | Documents | Regressions | Added edits on regressions | Saved edits on gains |
|---|---:|---:|---:|---:|
| Same line counts and blank positions | 1,995 | 451 | 4,715 | 9,648 |
| Different line counts or blank positions | 906 | 252 | 6,202 | 6,858 |

Layout mismatches account for 56.8% of added edits. This is an association. It does not mean all those edits were inevitable. The narrower matched-structure view also checks scripts and still contains 373 regressions costing 3,661 edits. Of the net extra errors across all 703 losses, 7,224 were letter substitutions, 2,200 were inserted letters and 611 were deleted letters. These are changes in aligned counts from reference to hypothesis. Different optimal alignments can shift categories.

Some references use a more formal paraphrase than the Egyptian source. The score can reward that paraphrase even on rows with matching line layout. Audit high-disagreement outputs for fidelity before final selection.

## Inference rule

1. Use the existing aligned character vote in the order M2, M4, M1.
2. Divide Levenshtein distance between the full M2 string and the voted string by max(1, M2 string length). This uses raw predictions, including their spaces and newlines.
3. At or above 0.03 use M2 if its nonempty-line mask matches the source. Otherwise retain the original layout-safe vote. No labels, IDs, thresholds on reference length or diagnostic masks enter inference.

Pass the document ID as `row_id` to identify warnings. If any candidate has the exact source layout, it takes priority over repairing another. If all layouts differ, the default fallback restores the source blank lines around the first candidate with the same number of content lines, preserving their order. If none qualifies, it warns with the row ID and counts and returns the first nonempty prediction. An all-empty set for a nonempty source yields a warning and an empty prediction. These unresolved cases need inspection before submission. The experiment runner uses `combine(..., strict=True)` to reject unmatched layouts before repair.

Of 206 Beam documents switched back, 176 improved, 27 worsened and three tied against the original vote. Removing 8,078 errors and giving up 804 corrections saved 7,274 edits. Compared with Beam alone, the new ensemble improved 1,947 documents, worsened 527 and tied 427. No source line-layout violations remained. That check alone does not guarantee exact whitespace inside each line.

| Candidate | CER | WER | Test-like CER | Matched CER | Character errors |
|---|---:|---:|---:|---:|---:|
| M2 Beam 4 | 10.1000% | 21.2323% | 7.6126% | 4.7721% | 579,842 |
| Plain Beam vote | 10.0027% | 20.1123% | 7.4915% | 4.6237% | 574,253 |
| Guarded Beam vote | 9.8760% | 19.9957% | 7.3913% | 4.5547% | 566,979 |
| Guarded greedy vote | 9.8945% | 20.0549% | 7.4081% | 4.5738% | 568,041 |

## Sensitivity and limits

The 2%, 2.5%, 3%, 3.5% and 4% cutoffs saved 6,747, 7,215, 7,274, 6,992 and 6,300 edits respectively over plain Beam voting. A five-fold check grouped identical cleaned inputs by the splitter key. Each fold used a cutoff chosen on the other four from ten options or no reversion. Four chose 3% and one chose 2.5%. The combined result was 567,207 errors (9.8800% CER), with savings in every fold. The 3% rule also improved the greedy combination by 7,033 edits.

For the fixed 3% rule, a paired document bootstrap (1,000 draws, seed 42) estimated 0.1015–0.1532 percentage points of CER reduction against plain Beam voting. We discovered the rule on this dev set. The folds and bootstrap measure sensitivity only. The hidden test distribution and the final combined inference runtime remain unknown.

## Reproduce

Use the private inputs described in [the E1 report](ensemble_m124.md). From the project root run the following commands. The first command is only needed if the original ensemble outputs are absent.

```powershell
python scripts/ensemble_m124.py
python scripts/ensemble_regressions.py
python scripts/score_test_like.py experiments/results/ensemble_m124/beam_guarded_predictions.parquet
python -m pytest -q tests/test_consensus.py
```

The audit writes `regression_audit.parquet` (sorted by added edits), `regression_summary.json` and both guarded prediction files under `experiments/results/ensemble_m124/`. Use `guarded_vote(source, [m2, m4, m1])` in a future submission integration. This experiment runs on existing predictions and does not load the neural checkpoints.
