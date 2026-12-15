# Report sections — Member 4 (Amira El Sayed)

Draft of the five report sections Member 4 owns (`WORKLOAD.md` §2): **M4, inference pipeline, error
analysis, final selection, demo**. Numbers come from `docs/M4_RESULTS.md`; **[TBD]** marks what waits for
the other members' prediction files or for test day.

---

## M4: character-level Transformer

**Idea.** M3 reads the Franco left to right with an LSTM. The Transformer (Vaswani et al., 2017) instead lets
every character look at every other character of the chunk at once (self-attention). For Arabizi this helps
with symbols whose meaning depends on their neighbours: `2` can be ء, أ or ق, and `el` can be a separate
word or attached to the next one.

**Architecture** (`src/models/transformer.py`, `configs/transformer.yaml`)

| Part | Setting |
|---|---|
| Input | F3 trainable character embeddings (Member 2's `CharEmbedding`) + learned position embeddings |
| Encoder | 3 layers, 4 attention heads, size 256, feed-forward 1024, dropout 0.1 |
| Decoder | 3 layers, same sizes; a causal mask stops it from looking at characters it has not written yet |
| Output | Linear layer over the 258 Arabic characters, cross-entropy with label smoothing 0.1 |
| Size | 5,990,914 parameters |

It is trained with teacher forcing by the shared trainer (AdamW, learning rate 5e-4, 4,000 warm-up steps,
mixed precision) and decoded with Member 3's greedy / beam search, so it follows the same model contract as
M2 and M3 (`INTERFACES.md` §7).

**Fast decoding.** A Transformer decoder normally reprocesses everything written so far at every step. M4
keeps a cache of each decoder layer's inputs and computes only the newest position, which gives exactly the
same scores (checked by a test) at a fraction of the cost.

**Result.** One epoch over all 6.52M chunks (101,939 steps, 182 min): **CER 10.59%, WER 21.06%** on full dev
(paired `Franco_clean` input, `m4_f3_2026-12-14_paired`); 8.09% on the test-like view and 5.21% on the
matched-structure view. *(Scored from the raw Franco before the §8.1 fix, the same checkpoint gave
11.42% / 21.93%.)* During training, `dev_small` CER fell from 17.9% (5,000 steps) to 12.3% (30,000), 11.5% (50,000) and
11.1% (100,000); the last 50,000 steps gained only 0.4 points, so the model had levelled off.
On the same paired dev, M4 (10.59%) beats M1 E7 (10.80%) and is behind M2 with prefix beam 4 (10.10%); its WER
(21.06%) is close to both. M3 was only scored on the raw Franco (10.55%), so it is not directly comparable.
Likely reasons M4 does not lead: Transformers usually need more data or steps than LSTMs at the same one-epoch
budget, and M4's curve had levelled off (no second epoch was run). M4 still helps the final ensemble.

---

## Inference pipeline

The same code is used for evaluation, test day and the demo (`src/inference/predictor.py`):

1. **Load** — `Predictor.load(folder)` reads the checkpoint folder, recognises the model (M1 by its
   `weights.json`, M2–M4 by `model.name` in `config.yaml`) and loads it on the GPU if there is one.
2. **Clean** — the same cleaning as training (Member 1, `INTERFACES.md` §4).
3. **Chunk** — each row is cut into chunks of at most 256 characters along line and sentence boundaries.
4. **Predict in batches** — chunks from all rows are sorted by length and decoded 64 at a time.
5. **Join** — chunk outputs go back to their rows in order, with the original line breaks (the competition
   file then joins each row's lines with a space, below); Latin digits
   become Arabic-Indic digits (٠–٩) and `,` `?` `;` `%` become `،` `؟` `؛` `٪` (rule P6, Project FAQ Q5/Q6).

`scripts/predict.py` turns `test.csv` into the submission file and then re-opens it and checks:
columns `ID, Egyptian` (copied from `sample_submission.csv`); same rows and IDs in the same order; a blank
prediction only for a source that is blank after cleaning; **one line per row**, because the competition
flattens every text field and asks for no embedded newlines, so each prediction's lines are joined with a
space after decoding and voting; no 0–9 digits; readable Arabic. It prints PASS/FAIL for each. Dev replays
(`--dev-multiline`) keep the line layout for comparison with the frozen controls and write to a separate
default file, `submissions/dev_replay.csv`.

**Timing (3-hour rule).** Full dev (2,901 rows, about 5.7 million characters) on a T4: M4 beam 5 80.6 min,
M4 beam 3 49.8 min, M4 greedy 15.2 min, M3 beam 27.9 min, M3 greedy 2.1 min, M1 seconds. All fit the limit for
a test set of about the same size.

**Decoder choice for M4** (same weights, paired full dev): beam 5 10.59%, beam 3 10.62%, greedy 10.72% CER.
Beam 5 is kept; greedy is the fast fallback. Errors within 5 characters of a chunk join are *rarer* (9.3%) than
elsewhere (11.4%), so splitting long lines into 256-character chunks costs no accuracy.

**Line layout.** A line of only emoji is emptied by cleaning and would come back blank, which breaks the
test-day layout check. `keep_line_layout()` puts the original text back on such a line (found while reviewing
the test-day pipeline, PR #37).

---

## Error analysis

`src/evaluation/error_analysis.py` lines up each prediction with its reference character by character (the
same edit distance as CER) and puts every replaced or deleted reference character into a category: the
letters behind the Arabizi digits (`2`, `3`, `5`, `6`, `7`, `8/9`), hamza, taa marbuta, alef maqsura,
diacritics, Latin letters, digits, spaces and line breaks. It also reports CER by row length, the most
common confusions and (with the training vocabulary) seen vs unseen words. `notebooks/05_error_analysis.ipynb`
runs it on every model's dev predictions.

**Main findings (M4, paired full dev)**

1. **About half of the errors come from references that do not follow their input.** In 228 rows (7.9%)
   the output is under 90% of the reference length; they hold 49% of all character errors, and the other rows
   have 6.5% CER. Comparing them line by line (`scripts/m4_short_rows.py`): in 214 of them the reference has a
   different number of lines than the Franco (extra paragraphs, or a different text on the same topic, 47.5%
   of all errors), and in 10 more a reference line carries extra text such as an English translation. **No
   output line was cut short** and only 1 of 31,212 lines reached the length limit, so the model is not
   stopping early; it writes exactly the lines it was given. This is also why long rows (≥ 3,100 characters)
   have 15.7% CER against 5–7% for the others, and why the matched-structure view (which contains only 7 of
   these rows) gives 5.2%. These rows stay in every headline score.
2. **Latin words are always wrong (100%).** References keep English as written (`PM2.5`), the model
   transliterates it (`بي إم ٢.٥`).
3. **Diacritics (42.5%) and hamza forms (17.2%) are the hardest Arabic characters**: nothing in the Franco
   marks them.
4. **The Arabizi digits are mostly learned**: ع (`3`) 8.8% and ح (`7`) 9.3% error, close to ordinary letters.
5. **Spelling variants matter little**: normalizing ى/ي, أ/إ/آ/ا and diacritics only lowers CER from 10.6% to
   10.2% (diagnostic only).

**Final ensembles** (`docs/ENSEMBLE_ERROR_ANALYSIS.md`, provisional until the final selection):

| Run | CER | Deletions | Substitutions | Insertions | Errors in mismatch documents | CER of other documents |
|---|---:|---:|---:|---:|---:|---:|
| M4 alone | 10.59% | 365,018 | 163,899 | 79,227 | 70.4% | 5.44% |
| M1 + M2 + M4 | 9.88% | 367,749 | 134,949 | 64,281 | 72.0% | 4.79% |
| M1 + M2 + M3 | 9.58% | 360,314 | 127,993 | 61,928 | 73.0% | 4.49% |

Voting removes about a fifth of the substitutions and insertions but none of the deletions, because it can fix
a wrong letter but cannot restore text that is not in the input. Almost three quarters of the final
ensemble's errors are in the 936 documents whose reference does not follow its Franco line by line; the
genuine transliteration error is about 4.5% CER. What remains is mostly spelling conventions applied
inconsistently in the references (hamza on alef: ايه/إيه, ان/إن; فى/في; ة/ه), emphatic letters Arabizi does
not mark (ص/س, ط/ت, ض/د) and rare names, loanwords and Modern Standard Arabic word choices in the references.

**F6 (word embeddings).** Word2Vec and FastText trained from scratch on 500,000 training chunks (167,131
words) show why character models win: one word has many spellings (`7aga`/`haga`, `3ayz`/`3ayez`,
`ana`/`Ana`). Word2Vec groups words by meaning (`3ayz` ≈ `m7tag` "need"); FastText groups them by spelling
(`3ayz` ≈ `3ayzny`, `3ayzha`).

---

## Final selection

All on the paired full dev (`Franco_clean`, `INTERFACES.md` §8.1, global CER):

| Candidate | CER | WER | Test-like CER | Matched CER |
|---|---:|---:|---:|---:|
| M1 dictionary + n-gram (F1), E7 | 10.80% | 21.04% | 8.28% | 5.36% |
| M2 BiLSTM-CTC (F3), prefix beam 4 | 10.10% | 21.23% | 7.61% | 4.77% |
| M4 Transformer (F3), beam 5 | 10.59% | 21.06% | 8.09% | 5.21% |
| Ensemble M1 + M2 + M4, guarded vote | 9.88% | 20.00% | 7.39% | 4.55% |
| **Ensemble M1 + M2 + M3, guarded vote** | **9.58%** | **18.89%** | **7.09%** | **4.26%** |

**Provisional choice: a guarded three-model ensemble** (Member 1, `docs/ensemble_regressions.md`). The models
are aligned character by character and vote; if the vote changes M2's output by more than 3%, M2's own output
is kept. M1 + M2 + M4 gives 9.88%; with M3's bounded decoder in place of M4, **M1 + M2 + M3 gives 9.58% CER /
18.89% WER** (matched structure 4.26%), the best so far. Member 1 is finishing the last ensemble experiments,
so the final combination is **[TBD]**. Either way the ensemble beats every single model, because different
models make different substitution errors. The test-day pipeline (`scripts/predict.py --ensemble`, PR #37)
runs the models one after another with a resumable cache. **Backup:** M1 alone (seconds to run) is submitted
early so the team always has a valid entry; if time runs short, the neural models run greedy.

**[TBD: test-set size, total ensemble decoding time and the final submission file on test day.]**

---

## Demo

`demo/app.py` is a small web page (Gradio):

```
python demo/app.py --checkpoint checkpoints/<run>            # add --greedy for faster answers
```

The user types Arabizi (one sentence or a paragraph with line breaks) and gets Arabic script, plus the model
name and the time taken. It uses the same `Predictor` as test day, so the demo shows exactly what the
submitted model does. Example inputs are built in (`ana 3ayza aroo7 el gam3a`, `enta 3amel eh?`, …).
![Demo with M4](../figures/demo_m4.png)

*The demo with M4 (greedy) on a laptop CPU: `ana 3ayza aroo7 el gam3a` → أنا عايزة أروح الجامعة in 0.13 s.*
*The demo runs a single model; the final ensemble needs three models loaded, so M4 is used for the live demo.*
