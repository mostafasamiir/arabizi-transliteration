# Test day: test.csv → solution.csv → Kaggle

The competition supplies `test.csv` with `ID,Franco` and a sample with
`ID,Egyptian`. Use only the supplied project data. Preserve the Egyptian
dialect. Global CER determines ranking. WER and exact matches are diagnostics.

## Rules that change what we do

| Rule | What it means for us |
| :-- | :-- |
| No training on the test set (grade 0) | `test.csv` is only ever an input to `predict.py`. No fitting, no tuning, no error analysis, and no looking at the rows to pick a model. |
| Leaderboard during the competition = part of the test | Don't chase the public score. Choose the model by **dev** CER, as we always have. Final ranking uses 100% of the test. |
| Single-line text | Preserve IDs and order. Join output lines with a space after voting. The final CSV contains one physical line per row. |
| The email in the doc must be logged in on Kaggle | Each member: open Kaggle in your browser and confirm the account email before the competition starts. |

## Frozen M1234 submission

Use `--dev-multiline` only for frozen development comparisons. The dev
control preserves line positions, including lines emptied by emoji removal.
Competition mode flattens predictions after decoding and voting. The cache
and internal predictions retain the original document structure.

Run from the repository root with the team environment. Download the four trained model folders into private storage. M1 needs `config.yaml`, `weights.json` and `word_lm.npz`. All three neural folders need `config.yaml`, `weights.pt`, `vocab_franco.json` and `vocab_arabic.json`. M3 also needs `vocab_words.json` for F4. Use the exact trained runs below. The loaders check model families and key settings, but cannot certify the training run from its folder name.

Use the real competition sample filename. The CLI checks its ID order and copies its exact two column names. Without a sample use `--columns` with the published header. The independent default remains `ID,Egyptian`.

```powershell
.venv\Scripts\python.exe scripts\predict.py --ensemble checkpoints\m1_f1_2026-12-15_wordlm checkpoints\m2_f3_2026-12-15_finetune15k checkpoints\m3_finetuned checkpoints\m4_continued --word-selector checkpoints\word_selector_v1 --input data\raw\test.csv --sample data\raw\sample_submission.csv --output submissions\solution.csv
```

`--word-selector` runs the [learned word selector](word_selector.md) after the vote: held-out dev 9.1116% (matched 3.7901%); its first version scored 0.02423 on the public leaderboard. It needs the folder `checkpoints/word_selector_v1` (`model.pkl`, `selector.json`), built on dev by `scripts/train_word_selector.py` in under a minute, and reads its features from the ensemble's own M1 folder. That folder's files must hash to the M1 the selector was trained with (`m1_f1_2026-12-15_wordlm`), or the run stops. The model is a scikit-learn pickle: on another scikit-learn version, rebuild it there with that script. Leave the flag out to get the plain 9.4307% vote. The selector adds seconds, not minutes.

The CLI order is **M1, M2, M3, M4**. The four inputs select the [9.4307% weighted control](ensemble_m3_screen.md#frozen-control-m1234_weighted_newmodels_v1). M1 is the [word_lm build](m1_word_lm.md): its folder also needs `word_lm.npz`, and the loader refuses it without. M2 is Adam's fine-tuned `m2_f3_2026-12-15_finetune15k` (15,000 more training steps from `m2_f3_2026-12-12_full`, best at step 10,000). M3 is Ali's `m3_finetuned` (from `m3_f3f4_2026-12-12_full`, learning rate 8e-5, best at step 15,000) and M4 is Amira's `m4_continued` (from `m4_f3_2026-12-12_full`, learning rate 6.25e-5, best at step 155,000). The M4 folder must hold `weights.pt`: the copy in her dataset is named `weights-2.pt` and needs renaming. With the older M3 and M4 (`m3_f3f4_2026-12-12_full`, `m4_f3_2026-12-12_full`) the same rule gives the previous 9.4760% control; with the older M2 `m2_f3_2026-12-12_full` as well, 9.4868%; and with the E7 M1 `m1_f1_2026-12-14_official` too, 9.5288%.

| Input | Decoder | Weight |
|---|---|---:|
| M1 E7 + word_lm | Dictionary, character n-grams, word bigram spelling choice | 1 |
| M2 F3, fine-tuned | Prefix beam 4 with top 16 nonblank candidates plus blank | 1 |
| M3 F3+F4, fine-tuned | Beam 5, length penalty 0.6, bounded stopping | 2 |
| M4 F3, continued | Beam 5, length penalty 0.6 | 1 |

Voting uses M2 as the anchor and takes edits supported by at least three votes. At 5% or more document change, it keeps M2 if the layout matches. If any model loses layout, the first valid prediction in M2, M3, M4, M1 order takes priority. The validator catches unresolved layout errors.

For the [legacy 9.8760% control](ensemble_regressions.md), omit M3, pass exactly **M1, M2, M4** to either command and add `--legacy-m124`. This selects the original 3% guard. Without the flag, three inputs are rejected, so a missing M4 can never silently run M124 with M3 in its place.

Models run sequentially with one loaded at a time. CUDA is selected when available. Use `--device cpu` for CPU testing.

### Recovery and timing

- Rerun the same command after interruption. Completed blocks of 128 documents are reused from `submissions/cache`. The last partial block may need to run again. `--block-rows` controls the recovery interval and `--batch-size` controls model batches (default 64). Use a persistent, private `--cache-dir` on Kaggle and preserve it across sessions.
- Cache entries depend on checkpoint file contents, source text, IDs, mode, batch size, device and code. Missing or damaged entries are recomputed. Use a fresh cache directory when changing the runtime environment. Never commit cache files.
- If the projected run exceeds the team's time budget, rerun with `--m2-decode greedy` to change only M2. With four inputs this scored 9.5363% on paired dev. Use `--greedy` instead to switch all neural decoders. The latter combination has no frozen score. Switching modes is explicit to avoid silently mixing decoders. Keep the same cache directory to reuse unaffected blocks.
- A failing CSV check leaves the prior output unchanged and reports the temporary file for inspection. Only use an output from a successful current run. A successful run replaces the destination. No script uploads to Kaggle.
- The time for the complete trained ensemble still needs measurement on the intended GPU. Both dev controls were reproduced by replaying saved outputs. Block processing can change neural batch composition, so compare the end-to-end dev run against that control.

### Kaggle rehearsal with trained checkpoints

Use a private GPU notebook with the repository as the working directory, the
frozen dev data in `data/processed`, and the trained checkpoints mounted as
inputs. Set `folders` to the four actual checkpoint paths in CLI order.
Use an empty cache directory for a cold timing run. The cell below uses dev
data only and compares the CSV against the exact frozen prediction digest.

```python
import csv, json, time
from pathlib import Path
from scripts.predict import main
from scripts.verify_ensemble_control import CURRENT, prediction_digest
from src.evaluation.metrics import corpus_metrics
from scripts.score_test_like import load_dev, fingerprint

dev = load_dev(Path("data/processed/rows_dev.parquet"))
spec = json.loads(CURRENT.read_text())
assert len(folders) == 4 and fingerprint(dev) == spec["dev_sha256"]
run = Path("/kaggle/working/rehearsal")
run.mkdir(parents=True, exist_ok=True)
source, output = run / "paired.csv", run / "dev_predictions.csv"
with source.open("w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["id", "franco"])
    writer.writerows(zip(dev["ID"], dev["Franco_clean"]))
start = time.monotonic()
status = main(["--dev-multiline", "--ensemble", *map(str, folders), "--input", str(source),
               "--output", str(output), "--columns", "id,arabic", "--device", "cuda",
               "--cache-dir", str(run / "cache")])
assert status == 0
print("Elapsed seconds", time.monotonic() - start)
with output.open(encoding="utf-8", newline="") as f:
    predictions = [row["arabic"] for row in csv.DictReader(f)]
exact = prediction_digest(dev["ID"], predictions) == spec["prediction_sha256"]
m = corpus_metrics(dev["Egyptian"], predictions)
print("Exact frozen digest:", exact)
print(f"CER {m['cer']:.4%} (frozen {spec['metrics']['cer']:.4%}), char errors {m['char_errors']:,}")
# GPU and block batching can flip a few beam ties. Fail only on a real gap.
assert m["cer"] <= spec["metrics"]["cer"] + 0.0005, "CER more than 0.05 points above the control"
```

An exact digest is the best outcome, but a few changed rows from GPU batching
are expected. Investigate the decoder settings and checkpoints before using
the pipeline on competition data if CER is more than 0.05 points above
9.4307%. Repeat with the same cache to test resume.

### Replay existing predictions

For a rehearsal, create `submissions/dev_rehearsal_m1234/paired.csv`, a two-column CSV with the header `id,franco`, the frozen dev IDs and `Franco_clean` text in order. The Kaggle cell above writes the same file. Keep it separate from competition input. Use the four corresponding prediction Parquets in M1, M2, M3, M4 order. The reader checks every ID and source string and reads only ID, Franco and Predicted. The caller is responsible for selecting the right models and decoders.

```powershell
.venv\Scripts\python.exe scripts\predict.py --dev-multiline --from-parquet experiments\results\m1_f1_2026-12-15_wordlm_predictions.parquet experiments\results\m2_finetune_handoff\m2_f3_2026-12-15_finetune15k-beam4top16_predictions.parquet experiments\results\m3_finetune_handoff\m3_finetuned-bounded_predictions.parquet experiments\results\m4_continued_handoff\m4_continued_predictions.parquet --input submissions\dev_rehearsal_m1234\paired.csv --output submissions\dev_rehearsal_m1234\m1234.csv --columns id,arabic
```

`--word-selector checkpoints\word_selector_v1` works with `--from-parquet` too; it takes M1's features from `checkpoints\m1_f1_2026-12-15_wordlm` (another location with `--selector-m1`; the files must hash to the trained M1 either way). Don't replay the selector on dev to judge it: it was fitted on all of dev, so that score is in-sample. Its honest dev number comes from `scripts\train_word_selector.py --check`. On test, replaying the four test prediction files of the 0.02737 submission with the first selector reproduced the 0.02423 file byte for byte; the current selector differs from it in 2,934 words (see [word_selector.md](word_selector.md#leaderboard-after-the-fact)).

## Single-model backup and submission checklist

1. **Download** `test.csv` from the competition's Data tab into
   `data/raw/test.csv`. That folder is git-ignored, so never commit it.
2. **Download** `sample_submission.csv` into `data/raw/` to verify ID order and the exact `ID,Egyptian` header.
3. **Predict** with the team's chosen checkpoint:

   ```powershell
   .venv\Scripts\python.exe scripts\predict.py --checkpoint checkpoints\<chosen_run> --input data\raw\test.csv --output submissions\solution.csv --sample data\raw\sample_submission.csv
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
- single-line Egyptian predictions for the competition
- Arabic-Indic digits and the project punctuation conversions
- the Arabic text is readable (UTF-8)

The original M1 rehearsal also confirmed:
- no double spaces, and no leading or trailing spaces on a line
- the FAQ symbols written in Arabic form (`، ؛ ؟ ٪`)

The competition file is UTF-8 without a BOM. Only dev replay retains embedded line breaks.
