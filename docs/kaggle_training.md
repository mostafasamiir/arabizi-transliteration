# Training on Kaggle with the shared trainer

How to train, resume, evaluate, and compare any neural model (M2 now, M3 now, M4 once registered in
`scripts/train.py`) on Kaggle. Written by Member 3; the commands are the same for everyone, only the
config and run name change.

Dataset: `ali0sama/arabizi-team-data` (private; ask Member 3 to add you as a collaborator). It mounts at
`/kaggle/input/datasets/ali0sama/arabizi-team-data`. Below that path is called `DATA`.

Decoder flags on `scripts/evaluate.py` change decoding for one evaluation without touching the checkpoint:
`--decode greedy|beam|prefix_beam`; M2 only: `--beam-width`, `--beam-top-k` (with `prefix_beam`); M3/M4 only:
`--beam-size`, `--length-penalty`, `--beam-stop k_finished|bounded` (M3). The results JSON records what ran
(`decoding`), the prediction time (`inference_seconds`), the device and the peak GPU memory.
The M3 CER-plan notebooks (re-scoring on `Franco_clean`, decoding study, word-ID dropout) are in
[`kaggle_m3_cer_plan.md`](kaggle_m3_cer_plan.md).

---

## 0. Once: vocabulary files

The trainer needs `vocab_franco.json`, `vocab_arabic.json` and, for M3, `vocab_words.json`, all built from
the training chunks only. Either:

- **(recommended) dataset version 3** — whoever has the local data copies the three files into the upload
  folder and publishes a new version, so every member uses identical files:
  ```powershell
  .venv\Scripts\python.exe scripts\build_features.py           # vocab_franco/arabic (~5 min)
  # vocab_words.json: built once by Member 3 (data\processed\vocab_words.json)
  Copy-Item data\processed\vocab_franco.json, data\processed\vocab_arabic.json, data\processed\vocab_words.json kaggle_upload\processed\
  .venv\Scripts\kaggle.exe datasets version -p kaggle_upload --dir-mode zip -t -m "v3: add vocab_franco, vocab_arabic, vocab_words"
  ```
  The whole folder is uploaded again (~2.5 GB, same as v2). After that, `--vocab-dir` is not needed.
- **or build them in each notebook** (cell 3 below, about 5 + 2 minutes).

---

## 1. Notebook settings

New notebook → **Settings**: *Accelerator* = GPU (T4 ×2 or P100 — the trainer uses one GPU), *Internet* = On.
**Add Input** → your datasets → `arabizi-team-data` (latest version).

## 2. Cells

```python
# Cell 1 — code (the branch must be pushed first)
!git clone -q -b feature/memeber-3 https://github.com/mostafasamiir/arabizi-transliteration.git
%cd /kaggle/working/arabizi-transliteration
!git log --oneline -1
DATA = "/kaggle/input/datasets/ali0sama/arabizi-team-data"
```
If the repository is private, store a GitHub token under *Add-ons → Secrets* as `GITHUB_TOKEN` and clone with:
```python
import subprocess
from kaggle_secrets import UserSecretsClient
token = UserSecretsClient().get_secret("GITHUB_TOKEN")
subprocess.run(["git", "clone", "-q", "-b", "feature/memeber-3",
                f"https://{token}@github.com/mostafasamiir/arabizi-transliteration.git"], check=True)
%cd /kaggle/working/arabizi-transliteration
```

```python
# Cell 2 — dependencies and the test suite (expect "104 passed")
!pip install -q rapidfuzz
!python -m pytest -q
```

```python
# Cell 3 — only if the dataset has no vocab files (skip after dataset v3)
!python scripts/build_features.py --data-dir {DATA} --output-dir /kaggle/working/vocab
!python -c "import sys; sys.path.insert(0, '.'); from src.features.word_features import WordVocab; WordVocab.from_train_chunks('{DATA}', log=None).save('/kaggle/working/vocab/vocab_words.json')"
VOCAB = "--vocab-dir /kaggle/working/vocab"      # after dataset v3: VOCAB = ""
```

```python
# Cell 4 — a short test run (M3; for M2 use configs/bilstm_ctc.yaml and a run name m2_f3_...)
!python scripts/train.py --config configs/seq2seq_attention.yaml --run-name m3_f3f4_2026-12-11_gputest \
    --train-data tune --data-dir {DATA} {VOCAB} --max-steps 2000 --eval-every 1000
```

## 3. What you should see

```
[word vocab] loading /kaggle/working/vocab/vocab_words.json          (M3 only)
[data] indexing train_tune chunks under /kaggle/input/... ...          (~15 s; ~2 min for --train-data full)
[model] seq2seq_attention: 15,879,354 parameters; vocab franco=257 arabic=258; dev_small rows=188
[train] m3_f3f4_...: device=cuda amp=True chunks=200,000 batches/epoch=3,130 start step=0 ...
[train] step 100/2000 epoch 0.032 loss <falling> lr 1.00e-04 <N> steps/s elapsed <t> min
...
[eval] step 1000: dev_small cer=0.xxxx wer=0.xxxx exact_match=0.0000 (<s>s) -> NEW BEST, saved
```
(`<...>` = values depend on the run; nothing here is a measured number.)

- `device=cuda amp=True` — if it says `cpu`, the GPU accelerator is off.
- **Loss** starts near 5.5 for M3 (= ln 258, a uniform guess) and near 11 for M2 (CTC), and must go down steadily.
  The learning rate warms up for the first 1,000 steps.
- **dev_small CER** must fall between evaluations. Above 1.0 early on means the decoder does not stop yet (it
  writes up to the length cap); this disappears once it learns `<eos>`. The M1 baseline (≈ 0.149 on dev) is the
  bar to beat.
- Write down **steps/s**: it sets the step budget of the long runs (steps in 11.5 h ≈ steps/s × 41,400).

The run folder is `/kaggle/working/arabizi-transliteration/checkpoints/<run_name>/`:

| File | Meaning |
| :--- | :--- |
| `weights.pt`, `config.yaml`, `vocab_*.json` | the **best** model so far (lowest dev_small CER) — what `evaluate.py` loads |
| `best.json` | the step and scores of that best model |
| `run_info.json` | status (`finished` / `paused` / `interrupted`), stop reason, steps, minutes, every evaluation |
| `train_log.jsonl` | one line per log or evaluation |
| `last/` | resume state, rewritten every 1,000 steps |

## 4. Resume

- **Same session** (e.g. after *Interrupt*, which also saves `last/`):
  `!python scripts/train.py --run-name <run> --resume --max-steps 3000 --data-dir {DATA}`
  It prints `[resume] from .../last: step 2000, epoch 0, batch 2000/3130` and continues.
- **New session:** *Save Version → Save & Run All* keeps `/kaggle/working` as the version's output. In the next
  notebook (or version) *Add Input → Your Work → Notebooks →* that notebook, find the run folder with
  `!ls -R /kaggle/input | grep trainer_state`, then:
  ```python
  !python scripts/train.py --run-name <run> --resume-from /kaggle/input/<...>/checkpoints/<run> \
      --data-dir {DATA} --max-time-min 690
  ```
  The folder is copied to `/kaggle/working/.../checkpoints/<run>` and training continues from its `last/`.

## 5. Long ("full") runs

1. Pick the best settings from the tuning runs (`--train-data tune`).
2. Start the full run as a background job (*Save Version → Save & Run All*), with a time limit so it stops
   cleanly and saves before Kaggle's 12-hour cut:
   ```python
   !python scripts/train.py --config configs/seq2seq_attention.yaml --run-name m3_f3f4_2026-12-14_full \
       --train-data full --data-dir {DATA} {VOCAB} --max-time-min 690
   ```
   `--train-data full` uses all 6,523,898 chunks and stops after one epoch at most. The run ends with
   status `paused` / `time_limit` when time runs out; continue it in the next session with `--resume-from`
   (section 4). It also stops by itself after 4 evaluations without improvement.
3. Never change `batch_size`, `seed` or `--train-data` of a run when resuming — the trainer refuses.

## 6. Score on the full dev split (the official result)

```python
%%time
!python scripts/evaluate.py --config checkpoints/<run>/config.yaml --checkpoint checkpoints/<run> \
    --data-dir {DATA} --split dev --run-name <run> --owner "Member 3" --model M3 --features f3f4 \
    --train-data full --train-steps <best step from best.json> --train-time-min <from run_info.json>
```

It prints CER / WER / exact match and writes `experiments/results/<run>.json` and
`<run>_predictions.parquet`. M3 decodes with beam 5 here; the `%%time` is the decoding time of the 2,901 dev
rows (INTERFACES §10: if the test set would take more than 3 hours, switch the config's `evaluation.decode` to
`greedy` in a new config file).

## 7. Bring results home and compare

Download from the notebook's *Output*:

- `experiments/results/*.json` and `*_predictions.parquet` → the same folder locally;
- `checkpoints/<run>/run_info.json` (training curve) and the best model files
  (`weights.pt`, `config.yaml`, `vocab_*.json` — not `last/`) → `checkpoints/<run>/`.

Then locally:

```powershell
.venv\Scripts\python.exe scripts\compare_models.py --attention-checkpoint checkpoints\<best m3 run>
```

It writes `experiments/results/comparison/` with the tables and figures. Open
`notebooks/04_model_comparison.ipynb` for the full comparison.
