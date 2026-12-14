# M1: Arabizi words written only with digits (Member 1)

**Why.** The TA confirmed that some Franco tokens made only of digits are
words, e.g. `72` = **حق** (7 = ح, 2 = ق). M1 copies every number token as a
number (numbers come before the dictionary), so `lyh 72 fiha` came out
`ليه ٧٢ فيها` instead of `ليه حق فيها`. The hard part is the other direction:
`72` is also an ordinary number (`72 sa3a`, `72%`), and a wrong word reading
corrupts a real value.

**How common.** In 144k line-aligned training rows:
- **`72` is the only strong case:** written حق in 62% of its 649 occurrences,
  and as the number in most of the rest.
- **Every other digit token** is a word in at most ~3.6% of cases, and most
  of those "words" are alignment noise (`من`, `ـ٥`) or numbers spelled out
  (`4` → `أربع`), which the FAQ says never appear in the test.

The training **chunks** hold almost none of this evidence: the chunk stage
drops sentences where a Franco number has no Arabic digit, which is exactly
where `72` = حق appears. So the evidence comes from the line-aligned training
**rows** (`fit_digit_words()`; `scripts/baseline.py` feeds them).

## How it works (`dictionary.digit_words`, M1 only)

1. **Which tokens qualify.** A digit token qualifies only if it was written
   as an Arabic word at least 50 times (`digit_words_min_count`) and one
   word has at least 80% of those readings. On the full training set:
   `72` → حق and `76` → حط. Nothing else.
2. **What is stored.** For each qualifying token: the overall counts (word
   vs number) and the counts by previous / next context word. Context words
   are keyed by their **dictionary translation**, so spelling variants share
   evidence (`sa3a` and `sa3'a` both count as `ساعة`).
3. **Which tokens are eligible at prediction** (`digit_word_candidate`,
   decided on the **original** token): a plain digit token, optionally with
   sentence punctuation, brackets or quotes around it (`72`, `72,`, `(72)`).
   `72%`, `-72`, `+72`, `72.5`, `72-76` are **always numbers**.
4. **Two protections come first, whatever the strategy** (`reading_at()`):
   - **another number within two words** → number (lists, calculations:
     `216 = 3 fe 72` stays `٢١٦ = ٣ في ٧٢`);
   - **the next word usually follows numbers** → number. Learned from the
     training rows: words that come right after a real number (the Arabic
     wrote digits) in at least 30% of their 20+ occurrences, counted per
     dictionary translation so spelling variants pool their evidence (`kg` and
     `kilo` together); about 375 words (units, currencies, months, counted
     nouns: `kg`, `geneh`, `sa3a`).
5. **Which reading wins** (`digit_words_strategy`):

   | Strategy | Default | Reads the word when |
   | :-- | :-- | :-- |
   | `majority` | the more frequent reading (word for `72`) | unless a context chose the number ≥ 80% of ≥ 5 times |
   | **`conservative`** | **number** | a context chose the word ≥ 80% of ≥ 5 times (and none strongly chose the number) |
   | `hybrid` | prior odds × context likelihood ratios (naive Bayes, add-one) | the odds favour the word |

   Only the Franco input is used, applied per position, so both readings
   work in one document, in any order.

## Choosing the strategy (held-out training rows, not dev)

`scripts/m1_digit_word_experiment.py`, with the same protocol as the other M1
experiments (3,000 matched-structure training rows, seed 42). Held-out
tokens of `72` / `76`: 34 candidates and 3 protected numbers (`72%`, `76%`).

| Setting | Edits | Rows better | Rows worse | Read as word |
| :-- | --: | --: | --: | --: |
| off | 275,118 | — | — | 0 |
| majority | 275,086 | 15 | 5 | 26 |
| **conservative** | **275,082** | 12 | **0** | 18 |
| hybrid | 275,078 | 16 | 2 | 24 |

**Conservative is the default.** Hybrid has 4 fewer edits, less than a single
token, so the two are effectively tied. Conservative makes **no** row worse
and can't turn a number in an unseen context into a word, which is exactly
the failure the first version had (`majority`: `72 trosaykel` → `حق تروسيكل`).
That's a deliberate departure from picking strictly by fewest edits.

## Confirmation on dev (once, with the protections)

37 candidate tokens, 1 protected number, 6 read as حق. Character edits
633,185 → **633,173** (−12), word errors 209,057 → 209,051 (−6). M1 stays at
**0.1103 / 0.2135** (CER / WER) and 0.0557 on matched structure. (The
held-out comparison above is unchanged by the protections: its rows contain
no conflicting cases.)

The real model on the cases the review found:

| Franco | Output |
| :-- | :-- |
| `72 trosaykel`, `72 bahth 3elmy`, `72 thaneya`, `72 sa3'a`, `72 sh5's` (dev rows) | `٧٢ تروسيكل`, `٧٢ بحث علمي`, `٧٢ ثانية`, `٧٢ ساعة`, `٧٢ شخص` |
| `72% mn el nas`, `-72 kg` | `٧٢٪ من الناس`, `-٧٢ كجم` |
| `3ndk 72 kg`, `3ndk 72 geneh` (a strong word context before, a unit after) | `عندك ٧٢ كجم`, `عندك ٧٢ جنيه` |
| `216 = 3 fe 72 (Kessa)` (dev 476324, a calculation) | `٢١٦ = ٣ في ٧٢ (قصة)` |
| `lyh 72 fiha`, `3ndk 72 fe kol 7aga` | `ليه حق فيها`, `عندك حق في كل حاجة` |

**Known limit.** The protections **reduce** number corruption a lot but
**can't rule it out**: a word that rarely follows numbers in training, after
a strong word context, still gets the word reading (`3ndk 72 kitab` →
`عندك حق كتاب`). Telling those apart would need knowledge the training data
doesn't give.

**Conclusion.** A **correctness fix with no measurable effect on the score**:
`72` is read as حق where the context clearly says so, and real numbers are
protected in all the common number contexts. `digit_words: false` switches it off. Checkpoints from before
these counts were stored read every digit token as a number.

**Cost:** one extra pass over the training rows, about 3 minutes.
