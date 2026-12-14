# M4 Results: Character Transformer, Error Analysis and F6

Owner: Member 4 (Amira El Sayed). All CER/WER numbers are on the **full development split (2,901 rows)**,
scored by `scripts/evaluate.py` with the official metric code, **reading `Franco_clean`** (the paired dev
input, `INTERFACES.md` §8.1). Training and scoring ran on Kaggle (one T4 GPU) with dataset version 2, code at
commit `9caaa7c`. Lower CER and WER are better.

## 1. Final M4 run

| Run (scoring) | Checkpoint | Features | Training data | Steps | Train time | CER | WER | Exact rows |
|---|---|---|---|---:|---:|---:|---:|---:|
| `m4_f3_2026-12-14_paired` | `m4_f3_2026-12-12_full` | F3 | all 6,523,898 chunks, 1 epoch | 101,939 (best 100,000) | 182 min | **10.59%** | **21.06%** | 2 / 2,901 |

- **Edits:** 608,144 character errors over 5,740,989 reference characters (365,018 deletions, 163,899
  substitutions, 79,227 insertions); 206,236 word errors over 979,201 reference words.
- **Diagnostic views** (`scripts/score_test_like.py`, reported next to the official score, never instead):

  | View | Rows | CER | WER |
  |---|---:|---:|---:|
  | Full dev (official) | 2,901 | **10.59%** | 21.06% |
  | Test-like (Project FAQ) | 2,227 | 8.09% | 18.14% |
  | Untouched by copy removal (P7) | 1,952 | 8.94% | 18.71% |
  | Matched structure (TA) | 1,713 | 5.21% | 14.62% |

- **Earlier scoring from raw `Franco`** (`m4_f3_2026-12-12_full`, before the §8.1 fix): 11.42% / 21.93%.
  Same checkpoint, same decoder; only the dev input changed. Not comparable with paired runs.
- **Model:** 3 encoder + 3 decoder layers, d_model 256, 4 heads, feed-forward 1024, dropout 0.1, label
  smoothing 0.1; **5,990,914 parameters**. AdamW, learning rate 5e-4 with 4,000 warm-up steps, seed 42
  (`configs/transformer.yaml`). Vocabulary: `vocab_franco.json` (257) / `vocab_arabic.json` (258), min_freq 50.
- **Training:** about 13.5–14 steps per second with mixed precision. `dev_small` CER (greedy, from
  `run_info.json`): 17.9% at 5,000 steps, 14.4% at 10,000, 12.3% at 30,000, 11.5% at 50,000, 11.3% at 75,000
  and 11.1% at 100,000. Most of the gain came in the first 50,000 steps; the last 50,000 gained only 0.4
  points. The learning rate was halved three times (5e-4 → 6.25e-5). The run stopped after one epoch
  (`stop_reason: max_epochs`). *(These `dev_small` checks read the raw Franco; they only chose the
  checkpoint.)*

## 2. Decoding settings and time (test-day rule)

| Setting | Value |
|---|---|
| Decoder | Beam search, beam 5, length penalty 0.6 (team convention, `INTERFACES.md`) |
| Max output length | 1.3 × chunk length + 10 |
| Batch | 64 chunks, sorted by length |
| Device | Kaggle T4 GPU |
| **Time for 2,901 dev rows** | **80.6 min** (1 h 20 min 38 s, whole `evaluate.py` run incl. loading) |

The test set is about the size of dev, so M4 with beam search fits the 3-hour limit (`INTERFACES.md` §10).
The decoder caches each layer's inputs and computes only the newest position (`tests/test_models.py`
checks that it gives the same scores as the full decoder).

### Other decoder settings on the same weights (Member 1's plan M4.2)

`scripts/m4_decoding.py` decodes the full paired dev with a chosen decoder (same steps as `Predictor`; checked
to give identical output). Kaggle T4, batch 64, 46,896 chunks, code at commit `9492610`.

| Decoder | CER | WER | Test-like | Matched | Untouched | Decode time | Peak GPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| Greedy | 10.72% | 21.30% | 8.22% | 5.35% | 9.07% | **15.2 min** | 0.27 GB |
| Beam 3, length penalty 0.6 | 10.62% | 21.14% | 8.12% | 5.25% | 8.96% | 49.8 min | 0.77 GB |
| **Beam 5, length penalty 0.6** (kept) | **10.59%** | **21.06%** | **8.09%** | **5.21%** | **8.94%** | 80.6 min* | — |

\* whole `evaluate.py` run including loading. Beam 5 stays best on every view; beam 3 is 0.03 points behind,
greedy 0.13 points behind (7,496 more character edits) but 5× faster: the fallback if test-day time runs short.

**Chunk joins.** 2,603 rows have at least one line split across chunks (15,684 joins); no join falls inside a
word, and only 3 of 46,896 chunk outputs were empty. With beam 3 the error rate within 5 characters of a join is
**9.3%**, against **11.4%** everywhere else (greedy: 9.3% vs 11.5%). Errors are *not* concentrated at joins,
so the shared chunker and `join_row` need no change for M4.

## 3. Error analysis of M4 (paired full dev)

From `src/evaluation/error_analysis.py` on `m4_f3_2026-12-14_paired_predictions.parquet`.

**Most errors are deletions** (365k of 608k edits), and they are concentrated in a small set of rows:

| Finding | Number |
|---|---|
| Rows whose output is under 90% of the reference length | 228 of 2,901 (7.9%) |
| Share of all character errors in those rows | **49%** |
| CER of the other 2,673 rows | **6.5%** |

In these rows the reference is longer than the Franco would suggest: reference/Franco length ratio **1.03**
against **0.82** for the other rows, while the model's output/Franco ratio is the same in both groups (0.80 /
0.81). So the model follows its input; the reference contains text that the Franco does not have (for
example a full Arabic paragraph for a short Franco list). They stay in every headline score.

**Why are they short? (Member 1's plan M4.1)** `scripts/m4_short_rows.py` compares each short row line by
line (Franco line ↔ reference line ↔ output line) and puts it into one group. Diagnosis only: it reads the
reference, so nothing in it may change predictions.

| Group | Rows | Share of all errors | What it means |
|---|---:|---:|---|
| A. Reference has a different number of lines than the Franco | 214 | **47.5%** | The reference does not follow the input line by line: extra paragraphs, or a different text altogether |
| B. Lines line up, but a reference line is much longer than its Franco line | 10 | 1.3% | Extra text inside a line, e.g. an English translation in brackets after each Arabic line |
| C. An output line is much shorter than its own Franco line | **0** | **0%** | Would mean the model stopped early or skipped text |
| E. None of these | 4 | 0.4% | Ordinary transliteration errors |

- **No sign of early stopping, skipped text or length-cap hits.** Over all 2,901 rows, no output line is
  under 60% of the length its Franco line predicts, and only 1 of 31,212 output lines reaches the length cap
  (1.3 × input + 10). M4's output always has exactly as many lines as its Franco.
- **The short rows are reference mismatches.** In group A the reference has more lines than the Franco in 145
  rows and fewer in 69. Examples read one by one:
  - ID 262271 and 96776: the Franco is a list (e.g. steps to compute a standard deviation); the reference is a
    different Arabic text on the same topic (an article on confidence intervals).
  - ID 220045: the Franco has the questions of an FAQ; the reference also has full answers under each one.
  - ID 4190: the first lines match closely; the reference then continues with 8 lines the Franco does not have.
  - ID 399870, 410954 (group B): each reference line ends with an English translation in brackets.
- Only 7 of the 228 rows are in the matched-structure view, which is why M4's CER there is 5.2%.
- Nothing here can be fixed by decoding or by the model: the missing text is not in the input, and the
  team's rules forbid adding text that is not in the input. Chunk joins were not checked here (plan M4.2).

**Error rate by character category** (reference characters replaced or deleted; share = part of all errors)

| Category | Error rate | Share of all errors |
|---|---:|---:|
| Other Arabic letters | 8.6% | 38.9% |
| Plain alef ا | 11.5% | 12.3% |
| Space (word boundaries) | 5.6% | 8.7% |
| Alef maqsura / yaa ى ي | 10.4% | 7.1% |
| Taa marbuta / haa ة ه | 11.2% | 4.6% |
| Hamza forms ء أ إ آ ؤ ئ (Arabizi `2`) | 17.2% | 4.0% |
| ع (Arabizi `3`) | 8.8% | 2.2% |
| ق (Arabizi `8` / `9` / `2`) | 14.2% | 2.0% |
| Latin letters | 100% | 1.5% |
| ح (Arabizi `7`) | 9.3% | 1.3% |
| ط (Arabizi `6`) | 15.5% | 1.1% |
| Diacritics (tanween, shadda …) | 42.5% | 0.9% |
| خ (Arabizi `5` / kh) | 10.8% | 0.7% |
| Digits ٠-٩ | 6.6% | 0.5% |
| Line breaks | 4.3% | 0.3% |

- A high rate on a rare symbol is a small share of CER: diacritics are 42.5% wrong but only 0.9% of all
  errors; plain letters and spaces carry most of the errors.
- **Latin words** (8,819 reference characters, in rows where the English word was not copied in the Franco)
  are always wrong: the model transliterates them into Arabic letters.
- **Hamza** is the hardest Arabic letter group (17.2%); the Arabizi digits `3` (ع) and `7` (ح) are learned
  well (under 10%).
- CER after spelling normalization (ى→ي, أإآ→ا, no diacritics) is 10.2% against 10.6%: spelling variants are
  a small part of the error. *(Diagnostic only, never used to choose models.)*

**CER by Franco row length**

| Franco length | Rows | CER |
|---|---:|---:|
| < 1,400 | 730 | 7.3% |
| 1,400–2,000 | 741 | 5.2% |
| 2,000–3,100 | 713 | 6.6% |
| ≥ 3,100 | 717 | **15.7%** |

## 4. F6: word embeddings trained from scratch

`python -m src.features.word_embeddings --max-chunks 500000`: Word2Vec and FastText (skip-gram, 100
dimensions) trained only on the Franco side of 500,000 training chunks. **167,131 words**, 8 min on Kaggle CPU.

| Word | Word2Vec nearest words | FastText nearest words |
|---|---|---|
| `3ayz` (want) | 3ayez, m7tag, nawy, mst3d, 3noh | 3ayzh, 3ayzny, 3ayzneh, 3ayzha, 3ayzenk |
| `7aga` (thing) | haga, 7agat, tfr7, khatwa, tfre7 | k7aga, haga, b7aga, fe7aga, 7agat |
| `ana` (I) | Ana, Wana, wana, hb2a, fana | Ana, Wana, wana, atmana, 2bnny |

- **Word2Vec groups words by meaning** (context): "want" is next to "need" (`m7tag`) and "intending" (`nawy`).
- **FastText groups words by spelling** (character n-grams): the same word with prefixes and suffixes, and it
  gives a vector even to spellings it never saw.
- Both show how many ways Arabizi writes one word (`7aga`/`haga`, `3ayz`/`3ayez`, `ana`/`Ana`). These
  similarity examples alone do not show a transliteration gain; F6 was not used as a model input.

## 5. Freeze checks (submission path and demo)

`scripts/predict.py` run end to end on a small test-style CSV (BOM, quoted multi-line fields): 5 dev rows
plus the TA/FAQ probe cases from Member 1's plan, with the saved checkpoint on a laptop CPU (greedy) and in
the cloud. **All submission checks pass** (columns, row count, ID order, no empty rows, line counts, no 0–9
digits, readable Arabic: READY TO SUBMIT).

| Probe input | M4 output | Result |
|---|---|---|
| `ana 3ayz 7aga mn el 2alb` | أنا عايز حاجة من القلب | Arabizi digits read as letters |
| `lyh 72 fiha` / `72 sa3a`, then the reverse order | ليه ٧٢ فيها / ٧٢ ساعة | same output in both orders (no caching across lines) |
| `3ndk 72 kg w 216 = 3 fe 72, -72` | عندك ٧٢ كجم و٢١٦ = ٣ في ٧٢، -٧٢ | values, sign and order kept |
| `1,250,000` · `50%` · `3.75` · `? ;` | ١،٢٥٠،٠٠٠ · ٥٠٪ · ٣.٧٥ · ؟ ؛ | FAQ formatting |
| blank lines at the start, middle and end | kept | layout kept |
| one sentence repeated 8 times (crosses 256 characters) | joined correctly, but 2 extra repeats | the model loops on very repetitive input |

The last probe was checked chunk by chunk: the join itself is correct (chunk 2 starts cleanly); the first
chunk's output ends with a doubled word (`نفهم نفهم`) and the second adds a few words. This is a known
Transformer weakness on unnaturally repetitive input, not a reconstruction error. One small slip was also
seen: `تمامام` for `tamam` at the very end of a line.

**Demo:** `python demo/app.py --checkpoint checkpoints/m4_f3_2026-12-12_full --greedy` runs on a laptop
(screenshot: `docs/figures/demo_m4.png`; `ana 3ayza aroo7 el gam3a` → أنا عايزة أروح الجامعة in 0.13 s).

**Demo inputs** (M4, beam 5, laptop CPU, each under 1 s):

| Case | Input | Output |
|---|---|---|
| Short | `enta 3amel eh?` | انت عامل ايه؟ |
| Paragraph | `el naharda kan yom gameel. ro7t el shoghl badry w 5alast kol el 7agat …` | النهاردة كان يوم جميل. رحت الشغل بدري وخلصت كل الحاجات … |
| Multiline with a blank line | `ahlan ya Mohamed` / ` ` / `ezayak? 3amel eh?` / `ana gay bokra` | أهلاً يا محمد / ` ` / إزيك؟ عامل إيه؟ / أنا جاي بكرة |
| Numbers | `e7na 25 wa7ed fel fasl w el emte7an 3la 100 daraga` | إحنا ٢٥ واحد في الفصل والامتحان على ١٠٠ درجة |
| Date and time | `el emte7an yom 15/12/2026 el sa3a 9:30 el sob7` | الامتحان يوم ١٥/١٢/٢٠٢٦ الساعة ٩:٣٠ الصبح |
| Date in words | `et2abelna fe 3 yanayer sanat 2020` | اتقابلنا في ٣ يناير سنة ٢٠٢٠ |
| Punctuation | `enta gay? la2! ana mesh fady; ba3deen "tamam" (inshallah)` | إنت جاي؟ لأ! أنا مش فاضي؛ بعدين "تمام" (إنشاله) |
| Percent and decimal | `el as3ar zadet 12.5% el sana di` | الأسعار زادت ١٢.٥٪ السنة دي |
| Emoji-only line | `ana mabsoot gedan` / `😀😀` / `shokran` | أنا مبسوط جداً / 😀😀 / شكراً (with `keep_line_layout`, PR #37 review) |

Only slip: `inshallah` → إنشاله (usual spelling إن شاء الله).

**Emoji-only lines (found in the PR #37 review).** Cleaning removes emoji, so a line of only emoji reaches
the model empty and comes back blank; the test-day check compares line layout with the raw row and then
refuses to write the submission. `keep_line_layout()` in `src/inference/predictor.py` puts the original
text back on such a line (proposed as a fix on PR #37).

