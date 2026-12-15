# Error analysis of the final ensembles

Owner: Member 4 (Amira El Sayed). **Provisional**: Member 1 is still running ensemble experiments; the
final selection may change. All numbers are on the 2,901 paired full-dev documents (`Franco_clean`), global
CER, from `python scripts/ensemble_error_analysis.py <M4> <M1+M2+M4> <M1+M2+M3>`. Diagnosis only: the
reference is read to measure, never to change predictions.

## 1. Overview

| Run | CER | WER | Exact | Edits | Deletions | Substitutions | Insertions | Matched CER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M4 alone (beam 5) | 10.59% | 21.06% | 2 | 608,144 | 365,018 | 163,899 | 79,227 | 5.21% |
| M1 + M2 + M4, guarded vote | 9.88% | 20.00% | 4 | 566,979 | 367,749 | 134,949 | 64,281 | 4.55% |
| **M1 + M2 + M3, guarded vote** | **9.58%** | **18.89%** | 4 | 550,235 | 360,314 | 127,993 | 61,928 | **4.26%** |

- **The ensembles fix substitutions and insertions, not deletions.** From M4 alone to M1 + M2 + M3,
  substitutions fall by 22% (163,899 → 127,993) and insertions by 22% (79,227 → 61,928), while deletions
  stay at about 360,000. Voting can correct a wrong letter that the other models got right, but it cannot
  bring back text that no model was given.
- Against M4 alone, M1 + M2 + M3 improves 2,697 documents, worsens 161 and ties 43 (M1 + M2 + M4: 2,572 /
  229 / 100).

## 2. Reference mismatches vs genuine errors

A document is a **reference mismatch** when its reference does not follow the Franco line by line: a different
number of lines (group A in `scripts/m4_short_rows.py`) or a reference line much longer than its own Franco
line (group B, e.g. an added English translation). These are 936 of 2,901 documents.

| Run | Share of all errors in mismatch documents | CER of the other 1,965 documents |
|---|---:|---:|
| M4 alone | 70.4% | 5.44% |
| M1 + M2 + M4 | 72.0% | 4.79% |
| M1 + M2 + M3 | **73.0%** | **4.49%** |

**Almost three quarters of the remaining error is in documents whose reference does not match its input.**
Most of it is deletions: extra paragraphs, answers under FAQ questions, or a different text on the same topic
(examples in `docs/M4_RESULTS.md` §3). No model can produce them. The genuine transliteration error is about
**4.5% CER**, close to the matched-structure view (4.26%), which the TA describes as corresponding line by line.

## 3. What the genuine errors are

Error rate per reference-character category (replaced or deleted; all documents):

| Category | M4 alone | M1 + M2 + M4 | M1 + M2 + M3 |
|---|---:|---:|---:|
| Hamza forms ء أ إ آ ؤ ئ (Arabizi `2`) | 17.2% | 15.3% | **14.5%** |
| ط (Arabizi `6`) | 15.5% | 14.1% | 13.5% |
| ق (Arabizi `8` / `9` / `2`) | 14.2% | 13.2% | 12.6% |
| Plain alef ا | 11.5% | 10.9% | 10.4% |
| Taa marbuta / haa ة ه | 11.2% | 10.5% | 10.1% |
| Alef maqsura / yaa ى ي | 10.4% | 10.0% | 9.5% |
| ح (Arabizi `7`) | 9.2% | 8.6% | 8.3% |
| ع (Arabizi `3`) | 8.8% | 8.3% | 8.1% |
| Other Arabic letters | 8.6% | 8.2% | 8.0% |
| Space (word boundaries) | 5.6% | 5.6% | 5.5% |
| Digits ٠-٩ | 6.6% | 6.5% | 6.5% |
| Diacritics | 42.5% | 43.6% | 42.5% |
| Latin letters | 100% | 100% | 100% |

The ensembles gain most on the letters that are ambiguous in Arabizi (hamza, ط, ق: 2–3 points each) and
nothing on spaces, digits, diacritics or Latin words, where all models make the same choice.

**In the matched-structure documents** (M1 + M2 + M3), the most common substitutions and wrong words show
four kinds of genuine error:

1. **Hamza on alef (spelling convention).** The top substitutions are ا→أ (1,635) and ا→إ (1,316), and the
   top wrong words are `eh` → إيه for ايه, `en` → إن for ان, `aw` → أو for او, `ezay` → إزاي for ازاي.
   The references themselves are inconsistent (ايه and إيه both occur), so part of this is not learnable.
2. **ى / ي and ة / ه (spelling convention).** `fe` → في where the reference has فى (749 ى→ي, 442 ه→ة).
3. **Emphatic consonants that Arabizi does not mark.** Franco `s`, `t`, `d` stand for both plain and emphatic
   letters: ص↔س (563 + 425), ط→ت (435), ض↔د (402 + 331), ق→ك (306).
4. **Word choice and rare words.** Some references are partly Modern Standard Arabic rather than a
   transliteration (`elly` → الذي, `3shan` → لأن, `eltalaba` → الطلاب), and loanwords and names vary
   (`Hardenj` → هاردنج for هاردينج, `elprostadah` → البروستادا for البروستاتا, `bwrnamg` → بورنامج).

Representative lines (reference R, ensemble P):

| ID | Franco | R | P | Kind |
|---|---|---|---|---|
| 3661 | `eh howa el etisal el da5ely?` | ايه هو الاتصال الداخلي؟ | إيه هو الاتصال الداخلي؟ | hamza convention |
| 1507 | `Emla el estemara de …` | إملا الاستمارة دي … | املأ الاستمارة دي … | hamza position |
| 3697 | `el beet dah 3agbny, had5ol feh dl2oty.` | البيت ده عاجبني، هادخل فيه دلوقتي. | البيت ده عجبني، هدخل فيه دلوقتي. | vowel length |
| 5351 | `tad5alat eltamarid l2amrad barakinson:` | تدخلات التمريض لمرض باركنسون: | تدخلات التمريض لأمراض باراكنسون: | word form, name |
| 342 | `… fel tab "el ta3amol":` | … في تبويب "التعامل": | … في التب "التعامل": | loanword (tab) |

## 4. Conclusions

- The final ensemble's genuine transliteration error is about 4.5% CER; the rest of its 9.58% comes from
  references that do not follow the input.
- What is left is mostly spelling conventions the references do not apply consistently (hamza, ى/ي, ة/ه),
  letters Arabizi does not distinguish (emphatics), and rare names and loanwords.
- Spelling normalization (ى→ي, أإآ→ا, no diacritics) only lowers the ensemble's CER from 9.58% to 9.23%
  (diagnostic only), so exact spelling matters but is not the main source of error.
