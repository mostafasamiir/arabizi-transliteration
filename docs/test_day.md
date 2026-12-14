# Test day: testset.csv → solution.csv → Kaggle

Based on the course's competition notes. Rehearsed on 2026-12-14 with dev data
shaped like the test file (`id,franco` header, raw Franco, 2,901 rows, 2,836 of
them multi-line). All checks passed, and M1 took 9 seconds.

## Rules that change what we do

| Rule | What it means for us |
| :-- | :-- |
| No training on the test set (grade 0) | `testset.csv` is only ever an input to `predict.py`. No fitting, no tuning, no error analysis, and no looking at the rows to pick a model. |
| Leaderboard during the competition = part of the test | Don't chase the public score. Choose the model by **dev** CER, as we always have. Final ranking uses 100% of the test. |
| Same id, same spaces and line formatting per row | `predict.py` checks ids, order, row count, and **line count per row against the raw test row**. Use it, and don't edit the CSV by hand or in Excel. |
| The email in the doc must be logged in on Kaggle | Each member: open Kaggle in your browser and confirm the account email before the competition starts. |

## Steps

1. **Download** `testset.csv` from the competition's Data tab into
   `data/raw/testset.csv`. That folder is git-ignored, so never commit it.
2. **Read the expected header** from the sample submission on the Data tab, if
   there is one (e.g. `id,arabic`). It goes into `--columns` exactly as written.
3. **Predict** with the team's chosen checkpoint:

   ```powershell
   .venv\Scripts\python.exe scripts\predict.py --checkpoint checkpoints\<chosen_run> --input data\raw\testset.csv --output submissions\solution.csv --columns id,arabic
   ```

   M1 needs no GPU. A neural checkpoint can add `--greedy` if beam search is
   too slow.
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
- no empty predictions
- the same number of lines per row as the test row (blank lines included)
- only Arabic-Indic digits
- the Arabic text is readable (UTF-8)

The rehearsal also confirmed:
- no double spaces, and no leading or trailing spaces on a line
- the FAQ symbols written in Arabic form (`، ؛ ؟ ٪`)

The file is UTF-8 without a BOM. Fields that contain line breaks are quoted.
