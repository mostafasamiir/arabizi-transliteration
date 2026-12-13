# M1: Arabizi words written only with digits (Member 1)

**Why.** The TA confirmed that some Franco tokens made only of digits are
words, e.g. `72` = **حق** (7 = ح, 2 = ق). M1 copies every number token as a
number (`docs/m1_alignment.md`, numbers before the dictionary), so
`lyh 72 fiha` came out `ليه ٧٢ فيها` instead of `ليه حق فيها`.

**How common.** In 144k line-aligned training rows:
- **`72` is the only strong case:** written حق in 62% of its 649 occurrences,
  and as the number in most of the rest.
- **Every other digit token** is a word in at most ~3.6% of cases, and most
  of those "words" are alignment noise (`من`, `ـ٥`) or numbers spelled out
  (`4` → `أربع`), which the FAQ says never appear in the test.

The training **chunks** have almost none of this evidence: the chunk stage
drops sentences where a Franco number has no Arabic digit, which is exactly
where `72` = حق appears. So the rules are learned from the line-aligned
training **rows** instead.

**What changed** (`dictionary.digit_words` in both M1 configs, M1 only):

1. `fit_digit_words()` reads the training rows with matching line counts,
   aligns their words like the dictionary does, and counts each digit-only
   token's readings: a number (the Arabic word has a digit) or an Arabic word.
2. A token qualifies only if it was written as a word at least 50 times
   (`digit_words_min_count`) and **one** word has at least 80% of those
   readings. Its default is the majority reading. A previous or next Franco
   word switches it when that context chose the other reading at least 80% of
   at least 5 times.
3. At prediction the rules use only the Franco input, applied per position
   (not through the token cache), so both readings work in one document, in
   any order. Everything that didn't qualify (`1289`, `5881`, dates, decimals,
   percentages) stays a number.

**Learned on the full training set:**
- `72` → حق, default **word**, 39 rules for number contexts (`72 sa3a` → `٧٢ ساعة`)
- `76` → حط, default **number**, 4 rules for word contexts

## Results

Held-out training rows (`scripts/m1_digit_word_experiment.py`, same protocol
as the other M1 experiments; 33 digit-word tokens in 3,000 rows):

| Digit words | CER | WER | Edits |
| :-- | --: | --: | --: |
| off | 0.05636 | 0.14797 | 275,118 |
| on | 0.05635 | 0.14796 | 275,088 (15 rows better, 6 worse) |

Dev (28 tokens of `72` / `76` in 2,901 rows): character edits 633,185 →
633,187 (+2), word errors 209,057 → 209,055 (−2). **No measurable effect on
CER or WER** (0.1103 / 0.2135 either way).

**Conclusion.** This is a **correctness fix, not a score gain**: `72` is now
read as حق where the context says so, and real numbers are never corrupted,
but the case is too rare to move the average. It stays on, because the
held-out comparison chose it and the TA confirmed digit words exist. Set
`digit_words: false` to switch it off; nothing else depends on it.

**Cost:** an extra pass over the training rows, about 3 minutes.
