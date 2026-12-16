# Learned word selector after the M1234 vote

**Result:** on dev rows it never saw, the selector cuts the frozen vote's CER from **9.4307% to
9.1116%**, and matched-structure CER from 4.1104% to 3.7901%. On the public leaderboard it scored
**0.02424**, against 0.02737 for the vote alone (see [Leaderboard](#leaderboard-after-the-fact)).
Frozen as
[`word_selector_v1`](../experiments/word_selector_control.json), on top of
[m1234_weighted_newmodels_v1](ensemble_m3_screen.md#frozen-control-m1234_weighted_newmodels_v1).

## Why

A dev error analysis of the 9.4307% vote (word alignment against the answers) found:

- **About 21% of the vote's error characters on matched documents are words at least one model had
  right.** M1 alone was right on 5,971 of those words and M3 alone on 4,151, but the character vote
  outvoted them.
- **The other ~79% are wrong in all four models.** About 45% of all error characters are whole
  different words, about 11% vowel letters or Franco-ambiguous consonants (ص/س, ض/د, ط/ت), and only
  about 3% hamza, ة/ه or ى/ي spelling.

A plain word-level weighted vote over the same outputs did not help (held-out 9.4533% against
9.4529% with a quick scorer). Counting votes cannot tell when a lone model is right, so the selector
learns that from features instead.

## How it works

[`src/inference/word_selector.py`](../src/inference/word_selector.py):

1. **Slots.** Each word of the vote's output is aligned 1:1, line by line, with each model's
   output. A slot is any vote word where at least one model offers a different word. Rows where a
   model changed the line layout are left as the vote wrote them.
2. **Candidates and features** (32 per candidate). The features are:
   - which models wrote the word, whether it's the vote's word, and its vote-weighted support;
   - M1's dictionary for the aligned Franco word: is it known, the word's share among M1's
     spellings, and whether it's M1's top spelling;
   - training-split counts from M1's word model: the word, the pair with the previous vote word,
     the pair with the next one, and all three relative to the vote's word;
   - the word's shape: length, edit distance to the vote's word, starts with و or ال, ends in
     ة, ه, ي or ى, has hamza, has punctuation attached.

   All counts come from the train split through the M1 checkpoint.
3. **Classifier.** scikit-learn `HistGradientBoostingClassifier` (300 iterations, learning rate
   0.08, 31 leaves, L2 1.0, `random_state=0`). It predicts whether a candidate is the answer word.
4. **Decision.** A slot switches to its best candidate only if that candidate's probability beats
   the vote's word by more than the **margin, 0.05**. Spacing, line layout and every other word stay
   exactly as the vote wrote them.

## Evaluation (dev only)

[`scripts/train_word_selector.py`](../scripts/train_word_selector.py) splits dev in two halves by
`sha256(str(ID)) % 2`. For each half:
- the classifier is trained on that half's labelled candidates;
- the margin is chosen on that same half, from 0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4 and 0.5;
- the words are chosen on the **other** half.

So every number below comes from rows that neither the classifier nor the margin saw.

| View | Vote CER | Selector CER | Char errors | Vote WER | Selector WER |
|---|---:|---:|---:|---:|---:|
| Full dev (2,901) | 9.4307% | **9.1116%** | 541,415 → 523,097 | 18.0838% | **16.3741%** |
| Matched structure | 4.1104% | **3.7901%** | 115,295 → 106,312 | 11.6324% | **10.0606%** |

The selector switches about 38,800 of 979,201 dev words.

**The margin search is the noisiest step.** One half chose margin 0.05 and the other 0.0, by a small
gain measured on the half the classifier was trained on, where its probabilities are too confident.
With 0.05 on both halves, held-out CER is 9.1036%. The saved selector uses 0.05, the margin with the
larger total gain over both tuning halves. The frozen number keeps the protocol as it is, so it
isn't tuned on the held-out result.

**Leakage checks:**
- **Shuffled labels:** trained on shuffled labels (`--shuffle-labels`), each half's margin search
  makes almost no switches (margins 0.05 and 0.15; 466 switches on one half, none on the other), and
  dev stays at 9.4306% against 9.4307%. Without the real labels there is nothing to learn, so the
  gain is not a flaw in the setup.
- **Duplicates:** only 2 of about 28,700 answer lines (five words or more) appear in both halves.
- **No dev words as features:** the features don't include word identities from dev. Every count
  comes from the train split.

The saved selector (`checkpoints/word_selector_v1`, git-ignored like the other checkpoints) is then
fitted on all 198,636 labelled dev candidates with margin 0.05. Fitting a combiner on dev is
allowed; the test set is never read for training, tuning or analysis.

**Inputs match what the models saw.** The dev predictions were decoded from `Franco_clean`, so the
features read `Franco_clean` too. At test time they read the cleaned test Franco, as the models do.
Labels and gains compare words after P6 formatting (`to_arabic_digits`), as the metric does: a
model's `؟` counts as right against an answer's `?`.

## Leaderboard, after the fact

The first version was chosen on dev, then submitted once. It scored **0.02423** against 0.02737, a
drop of 11.5%; its matched dev drop was 7.9%. That version had two data flaws, fixed since:
- **Wrong Franco:** it read the raw dev Franco instead of `Franco_clean`, which differ in 949 of
  2,901 rows.
- **Labels before P6:** it compared words before P6 formatting, which changes 1,348 answer words.

On dev the fixes change little: 9.1036% at the same margin, against 9.1008% for the first version.
On the test predictions, the fixed selector differs from the submitted file in 2,934 words (1,889
rows). Submitted once, it scored **0.02424**, the same as the first version within leaderboard
noise, as dev predicted. This version, built by the code and checkpoint in the repo, is the team's
final selection; the choice rests on dev and on reproducibility, not on the 0.00001 gap.

## Reproduce

```powershell
.venv\Scripts\python.exe scripts\train_word_selector.py --check
.venv\Scripts\python.exe scripts\train_word_selector.py --shuffle-labels --no-save
.venv\Scripts\python.exe scripts\train_word_selector.py
```

1. **`--check`** recomputes the held-out result and checks its digest and metrics against the
   frozen control.
2. **`--shuffle-labels`** runs the leakage control.
3. **No flags** refits the selector on all of dev and saves it to `checkpoints/word_selector_v1`.

All three need the four git-ignored dev prediction files of the 9.4307% control and the M1
checkpoint `m1_f1_2026-12-15_wordlm`. Training takes under a minute on CPU.

The model is a scikit-learn pickle, made with scikit-learn 1.10.0. A different version warns on
load and may fail. If it does, rerun the last command on that machine, which rebuilds the same
selector.
