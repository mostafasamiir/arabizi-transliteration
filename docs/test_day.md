# Test day: testset.csv → solution.csv → Kaggle

Based on the course's competition notes. Rehearsed on 2026-12-14 with dev data
shaped like the test file (`id,franco` header, raw Franco, 2,901 rows, 2,836 of
them multi-line). All checks passed, and M1 took 9 seconds.

## Rules that change what we do

| Rule | What it means for us |
| :-- | :-- |
| No training on the test set (grade 0) | `testset.csv` is only ever an input to `predict.py`. No fitting, no tuning, no error analysis, and no looking at the rows to pick a model. |
| Leaderboard during the competition = part of the test | Don't chase the public score. Choose the model by **dev** CER, as we always have. Final ranking uses 100% of the test. |
| Same id, same spaces and line formatting per row | `predict.py` checks ids, order, row count, and **the line count and blank-line positions per row against the cleaned test row** (lines that cleaning empties, like emoji-only ones, stay blank). Use it, and don't edit the CSV by hand or in Excel. |
| The email in the doc must be logged in on Kaggle | Each member: open Kaggle in your browser and confirm the account email before the competition starts. |

## Frozen M124 submission

Emoji-only lines become blank under P5. Voting and CSV validation preserve their
positions, including leading and trailing lines. A blank prediction is valid
only when the entire cleaned source is blank and the line count matches.
The file as a whole must still contain readable Arabic. After the header,
both input and sample readers skip blank physical records. Blank lines inside
quoted fields remain part of the document.

Run from the repository root with the team environment. Download the three trained model folders into private storage. M1 needs `config.yaml` and `weights.json`. Both neural folders need `config.yaml`, `weights.pt`, `vocab_franco.json` and `vocab_arabic.json`. Use the exact trained runs below. The loaders check model families and key settings, but cannot certify the training run from its folder name.

Use the real competition sample filename. The CLI checks its ID order and copies its exact two column names. Without a sample use `--columns` with the published header. The independent default remains `ID,Egyptian`.

```powershell
.venv\Scripts\python.exe scripts\predict.py --ensemble checkpoints\m1_f1_2026-12-14_official checkpoints\m2_f3_2026-12-12_full checkpoints\m4_f3_2026-12-12_full --input data\raw\testset.csv --sample data\raw\sample_submission.csv --output submissions\solution.csv
```

The order is **M1, M2, M4**. The ensemble uses M1 E7, M2 prefix beam 4 with top 16 nonblank candidates plus blank, and M4 beam 5 with length penalty 0.6. The final vote is anchored on M2 and uses the [3% document fallback](ensemble_regressions.md). Models run sequentially with one loaded at a time. CUDA is selected when available. Use `--device cpu` for CPU testing.

### Recovery and timing

- Rerun the same command after interruption. Completed blocks of 128 documents are reused from `submissions/cache`. The last partial block may need to run again. `--block-rows` controls the recovery interval and `--batch-size` controls model batches (default 64). Use a persistent, private `--cache-dir` on Kaggle and preserve it across sessions.
- Cache entries depend on checkpoint file contents, source text, IDs, mode, batch size, device and code. Missing or damaged entries are recomputed. Use a fresh cache directory when changing the runtime environment. Never commit cache files.
- If the projected run exceeds the team's time budget, rerun with `--m2-decode greedy` to change only M2. This is the faster measured variant. Use `--greedy` instead to switch **both** neural decoders. The latter combination has no frozen score. Switching modes is explicit to avoid silently mixing decoders. Keep the same cache directory to reuse unaffected blocks.
- A failing CSV check leaves the prior output unchanged and reports the temporary file for inspection. Only use an output from a successful current run. A successful run replaces the destination. No script uploads to Kaggle.
- The time for the complete trained ensemble still needs measurement on the intended GPU. The 9.8760% dev result was reproduced by replaying saved outputs. Block processing can change neural batch composition, so compare the end-to-end dev run against that control.

### Replay existing predictions

For a rehearsal, prepare a two-column CSV containing the frozen dev IDs and `Franco_clean` text in order. Keep it separate from competition input. Use the three corresponding prediction Parquets in M1, M2, M4 order. The reader checks every ID and source string and reads only ID, Franco and Predicted. The caller is responsible for selecting the right models and decoders.

```powershell
.venv\Scripts\python.exe scripts\predict.py --from-parquet experiments\results\m1_f1_2026-12-14_official_predictions.parquet experiments\results\m2_paired_handoff\m2_f3_2026-12-14_full-beam4top16_predictions.parquet experiments\results\m4_paired_handoff\m4_f3_2026-12-14_paired_predictions.parquet --input submissions\dev_rehearsal_m124\paired.csv --output submissions\dev_rehearsal_m124\beam.csv --columns id,arabic
```

## Single-model backup and submission checklist

1. **Download** `testset.csv` from the competition's Data tab into
   `data/raw/testset.csv`. That folder is git-ignored, so never commit it.
2. **Read the expected header** from the sample submission on the Data tab, if
   there is one (e.g. `id,arabic`). It goes into `--columns` exactly as written.
3. **Predict** with the team's chosen checkpoint:

   ```powershell
   .venv\Scripts\python.exe scripts\predict.py --checkpoint checkpoints\<chosen_run> --input data\raw\testset.csv --output submissions\solution.csv --columns id,arabic
   ```

   M1 needs no GPU. Standalone M2 retains its greedy default. Pass
   `--m2-decode prefix_beam` for the evaluated width 4 and top 16.
   M3 and M4 use their checkpoint settings unless given `--greedy`.
4. **Wait for `READY TO SUBMIT`.** If any check says FAIL, don't upload. Fix it first.
5. **Upload** `submissions/solution.csv` on the competition's Submit page.
6. **Backup:** the M1 checkpoint `checkpoints/m1_f1_2026-12-14_official`
   (rehearsal CER 11.56% on raw dev input; 10.80% on the official dev
   protocol). Submit it early, so the team always has a valid entry on the board.
7. **At the end:** check which submissions Kaggle counts for the final ranking
   (the Submissions page). Make sure it's the one chosen by dev CER.

## What the checks cover

- the header equals `--columns`
- the same number of rows as the test file
- the same ids, in the same order
- blank predictions only for sources with no content after cleaning
- the same number of lines and positions of blank lines as the source
- Arabic-Indic digits and the project punctuation conversions
- the Arabic text is readable (UTF-8)

The original M1 rehearsal also confirmed:
- no double spaces, and no leading or trailing spaces on a line
- the FAQ symbols written in Arabic form (`، ؛ ؟ ٪`)

The file is UTF-8 without a BOM. Fields that contain line breaks are quoted.
