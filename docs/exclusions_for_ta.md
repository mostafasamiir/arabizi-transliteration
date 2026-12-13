# Everything our pipeline removes or leaves out (to check with the TA)

Data: the course `dataset.csv`, 542,947 rows. Counts are from the pipeline
reports; examples are real rows (ID given).

## A. Removed from every row: train AND dev (clean stage)

| # | What | How many | Why | Example |
| :-- | :-- | --: | :-- | :-- |
| A1 | **Whole row dropped:** the Franco column is mostly Arabic script (more than 20% of its words) | 18,446 rows (3.4%) | Note 2 / FAQ Q2 | ID 46: Franco = `لورا إنجالز ويلدر: قصص حياة بنت رائدة …`, written in Arabic, not Arabizi |
| A2 | Whole row dropped: empty text | 13 rows | — | Franco or Arabic cell empty |
| A3 | Whole row dropped: exact duplicate (same Franco and same Arabic) | 16 rows | — | — |
| A4 | **Word removed from BOTH sides:** an Arabic word copied unchanged into the Franco | part of 7.16M word pairs, in 189k rows | Note 2 | ID 298: line `كتبو ستيفن لندمان:` appears in Arabic in both columns |
| A5 | **Word removed from BOTH sides:** an English word copied unchanged into the Arabic (incl. URLs, e-mails, `:D`) | part of the 7.16M pairs | Note 3 / FAQ Q1 | ID 4: `TI-Nspire`; ID 16: `EPISD`; ID 14: `:D` |
| A6 | Emoji removed, both sides | 7,184 rows (1.3%) | Note 4 | ID 400: `wala 7aga! 😅` → `wala 7aga!` |
| A7 | Invisible direction marks removed (Franco) | under 1,000 characters | — | ID 2036: `40‎%‎` → `40%` |

**Kept on purpose:** transliterated English (`meeting` → `ميتينج`, FAQ Q1),
diacritics, tatweel, all alef/yaa/taa-marbuta forms (FAQ Q3, Q8), quotes
(Q7), arrows and stars (`→` `★`, which are not emoji).

**Changed, not removed:**
- Arabic-side digits 0-9 → ٠-٩ (note 5).
- In model outputs and when scoring, `, ? ; %` → `، ؟ ؛ ٪`, including the comma inside a number; the decimal dot stays (FAQ Q5, Q6).
- Curly apostrophes `’` → `'`, tabs and repeated spaces → one space.

## B. Left out of TRAINING only (dev and test are always predicted in full)

| # | What | How many | Why | Example |
| :-- | :-- | --: | :-- | :-- |
| B1 | Row not used: the two sides have a different number of non-empty lines | 60,398 train rows (18.9% of training characters) | Lines cannot be paired safely; usually the Arabic has extra text | ID 2: Franco is a 22-line list, the Arabic has 26 lines and adds paragraphs that aren't in the Franco |
| B2 | Sentence pair dropped: a foreign word is still there after A4/A5 (a broken half-Latin, half-Arabic word, or an English word that wasn't copied exactly) | 150,935 pieces (1.45%) | Notes 2, 3 | ID 4: `felدرس dah` / `في الدرس ده` |
| B3 | Sentence pair dropped: a Franco number is written as Arabic words | 31,308 pieces (0.29%) | Note 6 / FAQ Q5 | ID 8: `4 madakhel` → `أربع مداخل` |
| B4 | Sentence pair dropped: still over 256 characters after splitting at commas | 33,505 pieces (1.07%) | Chunk size | — |
| B5 | Chunk dropped: Arabic length ÷ Franco length outside 0.6–1.2 | 17,027 (0.10%) | Misaligned pair | — |

**Known weakness of B3 (our heuristic, not a TA question):** a Franco token
made only of digits can be an Arabizi *word*. `72` = **حق** (7 = ح, 2 = ق),
e.g. ID 95 `lyh 72 fiha` / `ليه حق فيها`, is wrongly treated as a number.
It costs a few hundred correct training sentences at most.

## C. Left out of the TEST-LIKE dev score only (diagnostic; the official score uses all 2,901 dev rows; 2,228 kept)

| What | Dev rows | FAQ | Example |
| :-- | --: | :-- | :-- |
| An Arabic letter still in the Franco (broken words; Arabic punctuation alone doesn't count) | 290 | Q2 | ID 6530: `fترات` |
| A Latin word still in the answer | 246 | Q1 | ID 4190: `P-٣٩`, `B-١` |
| A Franco number whose value is missing from the answer | 137 | Q5 | ID 11475 |

## Questions for the TA

1. **Rows whose Franco column is in Arabic script** (A1, 3.4% of the data):
   are such rows in the test set, or were they removed/rewritten?
2. **Copied words (A4/A5):** when an English word was removed from the
   Arabic column of the test, was its copy in the Franco column removed too?
   And an Arabic word in the Franco column: removed from both columns?
3. **Broken half-Latin, half-Arabic words** like `khلال`, `felدرس`, `mمكن` in
   the Franco: fixed or removed in the test?
4. **Extra text:** in 12% of dev rows the Arabic has lines or paragraphs that
   are not in the Franco. These rows hold about half of every model's
   errors. Does the test contain rows like this?
5. **Numbers:** FAQ Q5 says every Franco number is in digits in the Arabic.
   Does that mean the test never writes a number as words (`4` → `أربع`)?
6. **Emoji:** removed from both columns of the test?
7. **Blank lines:** when the Franco has an empty line, does the test's
   Arabic always have it too? In our dev, the Arabic drops it in 682 of
   1,575 such rows.
8. **Symbols that are not emoji** (`→`, `★`, `•`): kept as they are in the
   test?
