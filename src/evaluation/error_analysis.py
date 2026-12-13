"""Error analysis: WHICH characters and words do the models get wrong?

Owner: Member 4. Used by notebooks/05_error_analysis.ipynb (INTERFACES §8).

The main idea: line up each prediction with its reference character by
character (the same edit distance as CER), then look at every reference
character that was replaced or deleted and put it in a category:

    reference  أنا عايزة      the edit operations say which reference
    prediction انا عايزه      characters went wrong: أ -> ا, ة -> ه

Categories follow the Arabizi symbols (3 -> ع, 7 -> ح, 2 -> ء/أ/إ ...) and the
spelling traps (hamza, taa marbuta, alef maqsura, diacritics, Latin words,
numbers, spaces between joined words).

Also reported: CER by row length, errors on words seen / unseen in training,
the most common character confusions, and a "diagnostic" CER after spelling
normalization (never used to pick models, INTERFACES §8.1).

Usage:
    from src.evaluation.error_analysis import analyze, load_predictions
    runs = load_predictions("experiments/results")          # {run_name: DataFrame}
    report = analyze(df["Egyptian"], df["Predicted"], franco=df["Franco"])
    pd.DataFrame(report["categories"])
"""

import re
from collections import Counter
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from src.evaluation.metrics import clean_metric_text
from src.preprocessing.cleaner import to_arabic_digits

DIACRITICS = "ًٌٍَُِّْ"   # tanween, fatha, damma, kasra, shadda, sukun

# category name -> the reference characters that belong to it
CATEGORIES = {
    "ع  (Arabizi 3)": "ع",
    "ح  (Arabizi 7)": "ح",
    "hamza forms ء أ إ آ ؤ ئ  (Arabizi 2)": "ءأإآؤئ",
    "خ  (Arabizi 5 / kh)": "خ",
    "ط  (Arabizi 6)": "ط",
    "ق  (Arabizi 8 / 9 / 2)": "ق",
    "taa marbuta / haa  ة ه": "ةه",
    "alef maqsura / yaa  ى ي": "ىي",
    "plain alef  ا": "ا",
    "diacritics (tanween, shadda ...)": DIACRITICS,
    "Latin letters": "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "digits ٠-٩": "٠١٢٣٤٥٦٧٨٩",
    "space (word boundaries)": " ",
    "line break": "\n",
}

# Franco length buckets = the dev split's length buckets (INTERFACES §3.2).
LENGTH_BUCKETS = [(0, 1400, "< 1400"), (1400, 2000, "1400-2000"),
                  (2000, 3100, "2000-3100"), (3100, 10 ** 9, ">= 3100")]


def prepare(text):
    """Same text the official metrics compare: spaces cleaned (P3), Arabic digits (P6)."""
    return clean_metric_text(to_arabic_digits(text or ""))


def category_of(char):
    for name, chars in CATEGORIES.items():
        if char in chars:
            return name
    if "؀" <= char <= "ۿ":
        return "other Arabic letters"
    return "other symbols"


def normalize_spelling(text):
    """Diagnostic only: ى->ي, أ إ آ->ا, no diacritics. Shows how much error is spelling variants."""
    text = re.sub("[أإآ]", "ا", text).replace("ى", "ي")
    return re.sub(f"[{DIACRITICS}]", "", text)


# ----------------------------------------------------------------------
# character level
# ----------------------------------------------------------------------
def character_errors(references, predictions):
    """Per-category totals and errors, the most common confusions, and inserted characters."""
    totals = Counter()        # how many reference characters of each category
    errors = Counter()        # how many of them were replaced or deleted
    confusions = Counter()    # (reference char, predicted char) for replacements
    inserted = Counter()      # extra characters the model wrote

    for ref, pred in zip(references, predictions):
        ref, pred = prepare(ref), prepare(pred)
        for char in ref:
            totals[category_of(char)] += 1
        for op in Levenshtein.editops(ref, pred):
            if op.tag == "insert":
                inserted[pred[op.dest_pos]] += 1
                continue
            ref_char = ref[op.src_pos]
            errors[category_of(ref_char)] += 1
            if op.tag == "replace":
                confusions[(ref_char, pred[op.dest_pos])] += 1
            else:
                confusions[(ref_char, "<deleted>")] += 1

    table = []
    for name in sorted(totals, key=lambda n: -errors[n]):
        table.append({"category": name,
                      "reference_chars": totals[name],
                      "errors": errors[name],
                      "error_rate": round(errors[name] / totals[name], 4),
                      "share_of_all_errors": 0.0})
    all_errors = sum(errors.values()) + sum(inserted.values())
    for row in table:
        row["share_of_all_errors"] = round(row["errors"] / max(all_errors, 1), 4)
    return table, confusions, inserted


# ----------------------------------------------------------------------
# word level and row level
# ----------------------------------------------------------------------
def word_errors(references, predictions, train_words):
    """Word error rate for reference words seen vs unseen in the training data."""
    totals, errors = Counter(), Counter()
    for ref, pred in zip(references, predictions):
        ref_words, pred_words = prepare(ref).split(), prepare(pred).split()
        wrong = set()
        for op in Levenshtein.editops(ref_words, pred_words):
            if op.tag != "insert":
                wrong.add(op.src_pos)
        for i, word in enumerate(ref_words):
            kind = "seen in training" if word in train_words else "unseen in training"
            totals[kind] += 1
            errors[kind] += i in wrong
    return [{"words": kind, "count": totals[kind], "errors": errors[kind],
             "error_rate": round(errors[kind] / totals[kind], 4)} for kind in sorted(totals)]


def cer_by_length(references, predictions, franco):
    """CER of the rows in each Franco length bucket."""
    edits, chars, rows = Counter(), Counter(), Counter()
    for ref, pred, src in zip(references, predictions, franco):
        for low, high, label in LENGTH_BUCKETS:
            if low <= len(src) < high:
                ref, pred = prepare(ref), prepare(pred)
                edits[label] += Levenshtein.distance(ref, pred)
                chars[label] += len(ref)
                rows[label] += 1
    return [{"franco_length": label, "rows": rows[label],
             "cer": round(edits[label] / max(chars[label], 1), 4)}
            for _, _, label in LENGTH_BUCKETS if rows[label]]


def corpus_cer(references, predictions, normalize=False):
    edits = chars = 0
    for ref, pred in zip(references, predictions):
        ref, pred = prepare(ref), prepare(pred)
        if normalize:
            ref, pred = normalize_spelling(ref), normalize_spelling(pred)
        edits += Levenshtein.distance(ref, pred)
        chars += len(ref)
    return edits / max(chars, 1)


# ----------------------------------------------------------------------
# everything together
# ----------------------------------------------------------------------
def analyze(references, predictions, franco=None, train_words=None, top=20):
    """The full error report of one run, as plain lists/dicts (easy to turn into DataFrames)."""
    references, predictions = list(references), list(predictions)
    categories, confusions, inserted = character_errors(references, predictions)
    report = {
        "cer": round(corpus_cer(references, predictions), 4),
        "cer_spelling_normalized": round(corpus_cer(references, predictions, normalize=True), 4),
        "categories": categories,
        "top_confusions": [{"reference": r, "predicted": p, "count": n}
                           for (r, p), n in confusions.most_common(top)],
        "top_insertions": [{"inserted": c, "count": n} for c, n in inserted.most_common(top)],
    }
    if franco is not None:
        report["cer_by_length"] = cer_by_length(references, predictions, list(franco))
    if train_words is not None:
        report["seen_vs_unseen"] = word_errors(references, predictions, train_words)
    return report


def load_predictions(results_dir="experiments/results"):
    """{run_name: DataFrame(ID, Franco, Egyptian, Predicted)} for every *_predictions.parquet."""
    import pandas as pd
    runs = {}
    for path in sorted(Path(results_dir).glob("*_predictions.parquet")):
        runs[path.name.replace("_predictions.parquet", "")] = pd.read_parquet(path)
    return runs


def train_word_set(chunks_path, max_chunks=500_000):
    """Arabic words of the first `max_chunks` training chunks (for seen vs unseen)."""
    import pyarrow.parquet as pq
    words, seen_chunks = set(), 0
    source = pq.ParquetFile(chunks_path)
    for i in range(source.num_row_groups):
        for text in source.read_row_group(i, columns=["Egyptian"])["Egyptian"].to_pylist():
            words.update(prepare(text).split())
            seen_chunks += 1
        if seen_chunks >= max_chunks:
            break
    return words
