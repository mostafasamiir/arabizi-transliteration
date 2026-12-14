# M3 CER plan on Kaggle (Member 3, 2026-12-14)

Two notebooks, both on a **GPU T4**, run with **Save Version → Save & Run All**
(the notebook keeps running when you close the tab; `/kaggle/working` becomes the Output).
They don't depend on each other: run them at the same time if Kaggle lets you, otherwise A first.

| Notebook | What | GPU time |
| :-- | :-- | --: |
| A | Re-score M3 on `Franco_clean` (beam, bounded beam, greedy), decoding study, probes, re-score the 3 tune runs | about 3 h |
| B | Word-ID dropout: 30k tune steps, then beam on full dev | about 1.5 h |

## Before you start (once)

1. Push the branch: `git push -u origin m3/lastt`.
2. Kaggle dataset **`arabizi-m3-final`** (private): new version, or create it, holding these four
   folders from your laptop's `checkpoints\`. Each needs `weights.pt`, `config.yaml`, `vocab_*.json`,
   `best.json` and `run_info.json`; leave out `last/` and `train_log.jsonl`.
   - `m3_f3f4_2026-12-12_full`
   - `m3_f3_2026-12-12_tune`
   - `m3_f3f4_2026-12-12_tune`
   - `m3_f3f4f5_2026-12-12_tune`
3. In each notebook: **Add Input** → `ali0sama/arabizi-team-data` (v2) and `arabizi-m3-final`; Accelerator **GPU T4**.

## Notebook A: evaluation

```python
# Cell 1: code, data, checkpoints
%cd /kaggle/working
!rm -rf arabizi-transliteration
!git clone -q -b m3/lastt https://github.com/mostafasamiir/arabizi-transliteration.git
%cd /kaggle/working/arabizi-transliteration
!git log --oneline -1
import glob, os
DATA = "/kaggle/input/datasets/ali0sama/arabizi-team-data"
CK = {os.path.basename(os.path.dirname(p)): os.path.dirname(p)
      for p in glob.glob("/kaggle/input/**/m3_*_2026-12-12_*/weights.pt", recursive=True)}
print(CK)        # must list the 4 run folders
FULL = CK["m3_f3f4_2026-12-12_full"]
```

```python
# Cell 2: dependencies and tests (expect "... passed" and no failures)
!pip install -q rapidfuzz
!python -m pytest -q 2>&1 | tail -3
```

```python
# Cell 3: the control. Beam 5 / 0.6 / k_finished, the team setting (~28 min)
COMMON = "--owner 'Member 3' --model M3 --train-data full --train-steps 101939 --train-time-min 159.9"
!python scripts/evaluate.py --config {FULL}/config.yaml --checkpoint {FULL} --data-dir {DATA} \
    --run-name m3_f3f4_2026-12-12_full-paired --features f3f4 {COMMON} \
    --notes "beam 5, length penalty 0.6, k_finished; Franco_clean input"
```

```python
# Cell 4: bounded beam stopping on full dev (~30 min): the plan's first priority
!python scripts/evaluate.py --config {FULL}/config.yaml --checkpoint {FULL} --data-dir {DATA} \
    --run-name m3_f3f4_2026-12-12_full-bounded --features f3f4 {COMMON} --beam-stop bounded \
    --notes "beam 5, length penalty 0.6, bounded stopping; Franco_clean input"
```

```python
# Cell 5: greedy on GPU, for the timing table (~2 min)
!python scripts/evaluate.py --config {FULL}/config.yaml --checkpoint {FULL} --data-dir {DATA} \
    --run-name m3_f3f4_2026-12-12_full-greedy --features f3f4 {COMMON} --decode greedy \
    --notes "greedy; Franco_clean input"
```

```python
# Cell 6: decoding study on dev_small (~20 min): 7 decoders + top-5 candidates, oracle, MBR, chunk joins
!python scripts/m3_decode_study.py --checkpoint {FULL} --data-dir {DATA} --split dev_small
!cat experiments/results/m3_decode_study/m3_f3f4_2026-12-12_full_dev_small/summary.md
```

```python
# Cell 7: TA / FAQ probes through the submission path (beam), < 1 min
!python scripts/probe_cases.py --checkpoint {FULL} --out experiments/results/probes_m3_full.json
```

```python
# Cell 8: re-score the three feature-study runs on Franco_clean with beam (~28 min each)
for run, feats, steps, minutes in [("m3_f3_2026-12-12_tune", "f3", 30000, 24),
                                   ("m3_f3f4_2026-12-12_tune", "f3f4", 30000, 47),
                                   ("m3_f3f4f5_2026-12-12_tune", "f3f4f5", 30000, 66)]:
    ck, name = CK[run], run + "-paired"
    !python scripts/evaluate.py --config {ck}/config.yaml --checkpoint {ck} --data-dir {DATA} \
        --run-name {name} --owner "Member 3" --model M3 --features {feats} \
        --train-data tune --train-steps {steps} --train-time-min {minutes} --notes "beam 5 / 0.6; Franco_clean input"
```

```python
# Cell 9: test-like and matched-structure scores of every new file, then one zip to download
!python scripts/score_test_like.py "experiments/results/*-paired_predictions.parquet" \
    "experiments/results/*-bounded_predictions.parquet" "experiments/results/*-greedy_predictions.parquet" \
    --dev {DATA}/processed/rows_dev.parquet --out experiments/results/test_like_scores_m3.json
!cd /kaggle/working/arabizi-transliteration && zip -qr /kaggle/working/m3_cer_plan_A.zip experiments/results
!ls -la /kaggle/working/m3_cer_plan_A.zip
```

## Notebook B: word-ID dropout

```python
# Cell 1: code and data (same as A, plus vocab for training)
%cd /kaggle/working
!rm -rf arabizi-transliteration
!git clone -q -b m3/lastt https://github.com/mostafasamiir/arabizi-transliteration.git
%cd /kaggle/working/arabizi-transliteration
!pip install -q rapidfuzz
DATA = "/kaggle/input/datasets/ali0sama/arabizi-team-data"
!python scripts/build_features.py --data-dir {DATA} --output-dir /kaggle/working/vocab
```

```python
# Cell 2: train 30k tune steps with 10% word-ID dropout (~47 min), same budget as m3_f3f4_2026-12-12_tune
RUN = "m3_f3f4_2026-12-14_wdrop10"
!python scripts/train.py --config configs/seq2seq_attention_wdrop.yaml --run-name {RUN} \
    --train-data tune --data-dir {DATA} --vocab-dir /kaggle/working/vocab --max-steps 30000 --eval-every 5000
```

```python
# Cell 3: beam on full dev (~28 min); --train-time-min = the minutes the training cell printed
import json
info = json.load(open(f"checkpoints/{RUN}/run_info.json"))
print(info["status"], info["stop_reason"], info["best"])
T = round(info["train_time_min"], 1)
!python scripts/evaluate.py --config checkpoints/{RUN}/config.yaml --checkpoint checkpoints/{RUN} \
    --data-dir {DATA} --run-name {RUN} --owner "Member 3" --model M3 --features f3f4-wdrop \
    --train-data tune --train-steps 30000 --train-time-min {T} \
    --notes "word_dropout 0.1; beam 5 / 0.6; Franco_clean input"
!python scripts/score_test_like.py experiments/results/{RUN}_predictions.parquet \
    --dev {DATA}/processed/rows_dev.parquet --out experiments/results/test_like_scores_wdrop.json
```

```python
# Cell 4: one zip to download (results + the run folder without last/)
!cd /kaggle/working/arabizi-transliteration && zip -qr /kaggle/working/m3_cer_plan_B.zip \
    experiments/results checkpoints/{RUN} -x "checkpoints/*/last/*"
!ls -la /kaggle/working/m3_cer_plan_B.zip
```

## What to check in the output

- Cell 1 prints four run folders. If it prints `{}`, the `arabizi-m3-final` input is missing.
- Each `evaluate.py` cell prints a JSON block with `cer`, `wer`, `decoding` and `inference_seconds`.
- Cell 9 prints `Dev data and views match dev_views_manifest.json` and then a table. If it prints
  `STOP`, the Kaggle data version differs from the team's manifest; tell Claude before going on.

## Afterwards

Download `m3_cer_plan_A.zip` and `m3_cer_plan_B.zip` from each version's **Output** tab and unzip them in
the project root (they hold `experiments/results/...` and `checkpoints/...`), then hand them to Claude for
the comparison, the report and the docs.
