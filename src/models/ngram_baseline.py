"""
M1: statistical baseline: word dictionary + character n-gram fallback.

    raw Franco row
        │ clean_franco()                        (the shared cleaning, §4)
        ▼
    line by line, word by word:
        "eh?"  → split punctuation → core "eh", trailing "?"
        core already in Arabic script        → copied
        core in the dictionary ("eh" → "إيه") → dictionary spelling
        core without letters ("2022", "18:32") → copied
        otherwise                            → F1 char n-gram transliteration
        punctuation  ? , ;  →  ؟ ، ؛
        ▼
    lines joined with "\\n" (empty lines kept in place)

The dictionary is learned from training chunks whose Franco and Arabic sides
have the SAME number of words (Arabic often joins words, so only those chunks
can be paired word by word). For each Franco word (lowercased) the most
frequent Arabic spelling is kept.

Why no chunking: M1 works word by word, and lines are kept as they are, so it
never needs the 256-character chunks the neural models use. Line breaks and
empty lines come out exactly as in the input.

Model contract (INTERFACES.md §7): predict(raw rows) → Arabic rows, save(folder),
load(folder). M1 has no training step; fit() builds its lookup tables.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import yaml

from src.features.char_ngrams import PUNCT_MAP, CharNgramMapper
from src.models.word_lm import START, WordLM
from src.preprocessing.cleaner import clean_franco, to_arabic_digits

# A token = leading punctuation + core + trailing punctuation. \w covers Latin
# and Arabic letters and digits; the apostrophe is part of Arabizi words (3').
# Franco tokens: anything that is not a word character or an apostrophe is
# punctuation (3'ali keeps its apostrophe). A stray tanween on a Franco word
# (3adaً) stays outside the core, so the word is still transliterated.
_TOKEN = re.compile(r"^([^\w']*)(.*?)([^\w']*)$", re.S)
# Arabic target tokens: combining marks (tanween, harakat, shadda,
# superscript alef) are not \w in Python, so they are listed explicitly:
# a word-final tanween belongs to the word (جداً), it is not punctuation.
_MARKS = "\u064B-\u065F\u0670"
_LEADING_MARKS = re.compile("[" + _MARKS + "]+")
_TARGET_TOKEN = re.compile(r"^([^\w'" + _MARKS + r"]*)(.*?)([^\w'" + _MARKS + r"]*)$", re.S)
_ARABIC_LETTER = re.compile(r"[؀-ۿ]")
# What counts as a clean word on each side when learning the F1 table.
_FRANCO_WORD = re.compile(r"^[a-z0-9']+$")
# A whole number token: 2026, 3.75, 1,250,000, 12:30, 6/10, 50%. Its value is
# copied (to_arabic_digits formats it), never looked up: the dictionary,
# learned from positional word pairs, maps some numbers to words (1289 -> a
# word for "year") or to other numbers (5881 -> 1881). Digit tokens with an
# apostrophe are Arabizi words (7'2 = haq) and keep the learned path.
_NUMBER = re.compile(r"^\d+(?:[.,:/-]\d+)*%?$")
# A hyphen between two word parts (el-nas, be-shakl, el-3alam). Numbers and
# ranges (10-12, 2020-2021, COVID-19) are never split: every part must
# contain a Latin letter.
_HYPHEN = re.compile(r"(?<=[A-Za-z0-9'])-(?=[A-Za-z0-9'])")
HYPHEN_MODES = ("keep", "split", "auto")
WORD_LM_FILE = "word_lm.npz"      # word bigram model next to weights.json (word_lm)
_ARABIC_WORD = re.compile(r"^[ء-يً-ْ]+$")


def _final_marks(word: str) -> str:
    """The diacritics on a word's final letter (tanween before a final alef counts)."""
    i = len(word)
    while i > 0 and _LEADING_MARKS.fullmatch(word[i - 1]):
        i -= 1
    marks = word[i:]
    if not marks and word[-1:] in ("\u0627", "\u0649") and len(word) >= 2 and word[-2] == "\u064b":
        marks = "\u064b"
    return marks


def split_token(token: str) -> Tuple[str, str, str]:
    """
    Split a token into (leading punctuation, core, trailing punctuation).

    >>> split_token('"eh?"')
    ('"', 'eh', '?"')
    >>> split_token("3'ali,")
    ('', "3'ali", ',')
    >>> split_token("...")
    ('...', '', '')

    Used for Franco input: a stray tanween is not part of the core.

    >>> split_token("3ada\u064b") == ("", "3ada", "\u064b")
    True
    """
    lead, core, trail = _TOKEN.match(token).groups()
    if not core:  # only punctuation: keep it in one piece
        return token, "", ""
    return lead, core, trail


def split_target_token(token: str) -> Tuple[str, str, str]:
    """
    Split an ARABIC target token; a word-final tanween or haraka stays in the
    core (FAQ Q3: tashkeel is scored), so the dictionary learns "jdAF", not "jdA".

    >>> split_target_token("\u062c\u062f\u0627\u064b.") == ("", "\u062c\u062f\u0627\u064b", ".")
    True
    """
    lead, core, trail = _TARGET_TOKEN.match(token).groups()
    if not core:
        return token, "", ""
    return lead, core, trail


def map_punct(text: str) -> str:
    """Latin punctuation that changes form in Arabic script: ? , ; → ؟ ، ؛"""
    return "".join(PUNCT_MAP.get(ch, ch) for ch in text)


# Franco often writes an attached Arabic prefix as its own word ("el nas" for
# AlnAs, "w enta" for wAnt). These are the standalone forms and the Arabic
# prefix each one stands for; chains combine ("w el" = wAl).
PREFIX_WORDS = {
    "el": "ال", "il": "ال",
    "w": "و", "we": "و", "wa": "و",
    "b": "ب", "be": "ب", "bi": "ب",
    "l": "ل", "le": "ل", "li": "ل", "lel": "لل",
    "f": "ف", "fa": "ف",
    "bel": "بال", "wel": "وال", "fel": "فال",
}
ALIGNMENTS = ("equal", "prefix")


def join_prefix(prefix: str, word: str) -> str:
    """
    Attach an Arabic prefix to a word, with the one spelling rule that
    matters here: l + al- is written ll- (l el-shabab -> llshbAb).
    """
    if prefix.endswith("ل") and word.startswith("ال"):
        return prefix + word[1:]
    return prefix + word


def strip_prefix(word: str, prefix: str) -> "str | None":
    """
    The word without its Arabic prefix, or None if it doesn't start with it.
    Diacritics on the prefix letters go with the prefix (waHatY with a
    fatha on the w -> HatY, not an orphan fatha). Accepts the ll- spelling
    of l + al-.
    """
    for p in {prefix, prefix.replace("لال", "لل")}:
        i = 0
        for letter in p:
            if i >= len(word) or word[i] != letter:
                break
            i += 1
            while i < len(word) and _LEADING_MARKS.fullmatch(word[i]):
                i += 1
        else:
            rest = word[i:]
            return rest if rest and not _LEADING_MARKS.fullmatch(rest[0]) else None
    return None


def _merge_prefix_words(words: Sequence[str]) -> List[Tuple[str, str]]:
    """
    (Franco word, Arabic prefix it carries) after joining standalone prefix
    words to the next word: ["w", "el", "nas"] -> [("nas", "wAl")].
    A prefix word at the end of the chunk stays a word of its own.
    """
    units: List[Tuple[str, str]] = []
    prefix, i = "", 0
    while i < len(words):
        w = words[i]
        if w.lower() in PREFIX_WORDS and i + 1 < len(words):
            prefix += PREFIX_WORDS[w.lower()]
            i += 1
            continue
        units.append((w, prefix))
        prefix = ""
        i += 1
    return units


def count_word_pairs(chunks: Iterable[Tuple[str, str]], lower: bool = True,
                     alignment: str = "equal", attached: "Counter | None" = None) -> Counter:
    """
    Count (franco core lowercased, arabic core) pairs from aligned chunks.

    alignment="equal": only chunks whose two sides have the same number of
    words, paired by position (28% of the training chunks).
    alignment="prefix": also chunks that become equal once standalone prefix
    words are joined to the next word ("el nas" ~ AlnAs). The Arabic word must
    start with that prefix; the pair learned is the word without it
    (nas ~ nAs), which the prefix joiner puts back at prediction time. A
    chunk with any prefix that does not match is skipped whole.

    >>> c = count_word_pairs([("ana 3ayza aroo7.", "أنا عايزة أروح."), ("w enta", "وأنت")])
    >>> c[("3ayza", "عايزة")], c[("aroo7", "أروح")], len(c)
    (1, 1, 3)
    >>> c = count_word_pairs([("w el nas gom", "والناس جم")], alignment="prefix")
    >>> c[("nas", "ناس")], c[("gom", "جم")]
    (1, 1)
    """
    if alignment not in ALIGNMENTS:
        raise ValueError(f"alignment must be one of {ALIGNMENTS}, got {alignment!r}")
    counts: Counter = Counter()
    for seq in aligned_sequences(chunks, lower, alignment, attached):
        for f, a in seq:
            if f and a:
                counts[(f, a)] += 1
    return counts


def aligned_sequences(chunks: Iterable[Tuple[str, str]], lower: bool = True,
                      alignment: str = "equal", attached: "Counter | None" = None):
    """
    Yield, per aligned chunk, its list of (franco core, arabic core) pairs in
    order (cores may be "" for punctuation-only tokens). Shared by the
    dictionary counts and the context counts, so both see the same pairs.
    """
    if alignment not in ALIGNMENTS:
        raise ValueError(f"alignment must be one of {ALIGNMENTS}, got {alignment!r}")

    def cores(f: str, a: str) -> Tuple[str, str]:
        f_core = split_token(f)[1]
        return (f_core.lower() if lower else f_core), split_target_token(a)[1]

    for fr, ar in chunks:
        fw, aw = fr.split(), ar.split()
        if len(fw) == len(aw):
            yield [cores(f, a) for f, a in zip(fw, aw)]
            continue
        if alignment != "prefix" or len(fw) < len(aw):
            continue
        units = _merge_prefix_words(fw)
        if len(units) != len(aw):
            continue
        pairs = []
        for (f, prefix), a in zip(units, aw):
            if prefix:
                rest = strip_prefix(split_target_token(a)[1], prefix)
                if rest is None:
                    pairs = None
                    break
                a = rest
            pairs.append(cores(f, a))
        if pairs:
            if attached is not None:
                # Each standalone prefix word that really attached in this chunk.
                attached.update(w.lower() for w in fw[:-1] if w.lower() in PREFIX_WORDS)
            yield pairs


def _neighbours(words: Sequence[str], k: int) -> Tuple[str, str]:
    """Previous and next Franco word of position k, skipping standalone prefix words."""
    i = k - 1
    while i >= 0 and words[i].lower() in PREFIX_WORDS:
        i -= 1
    j = k + 1
    while j < len(words) and words[j].lower() in PREFIX_WORDS:
        j += 1
    return (words[i] if i >= 0 else "<s>"), (words[j] if j < len(words) else "</s>")


# Arabizi words written only with digits (72 = haq; the TA confirmed they
# exist). Learned from line-aligned TRAINING ROWS, because the chunk stage
# dropped most sentences where a Franco number had no Arabic digit.
_DIGITS_ONLY = re.compile(r"^\d+$")
_ANY_ARABIC_DIGIT = re.compile("[0-9\u0660-\u0669\u06F0-\u06F9]")
_ARABIC_LETTER_ONLY = re.compile("[\u0621-\u063A\u0641-\u064A]")
NUMBER_READING = "#"
DIGIT_STRATEGIES = ("majority", "conservative", "hybrid")
# Punctuation that may surround a digit WORD: ordinary sentence punctuation
# and brackets / quotes. Anything else (%, a sign, a currency symbol, a
# decimal or range part) makes the token a number, always.
_WORD_LEAD = set("(\"'\u00ab[")
_WORD_TRAIL = set(".,!?;:)\"'\u00bb]\u060c\u061f\u061b")


def digit_word_candidate(token: str, case_sensitive: bool = False) -> "str | None":
    """
    The digit-only core of a token that may be an Arabizi digit word, or None.
    Decided on the ORIGINAL token, so 72%, -72, +72, 72.5, 72-76 stay numbers.

    >>> [digit_word_candidate(t) for t in ("72", "72,", "(72)", "72%", "-72", "72.5", "72-76", "7a2")]
    ['72', '72', '72', None, None, None, None, None]
    """
    lead, core, trail = split_token(token)
    if not _DIGITS_ONLY.match(core):
        return None
    if any(ch not in _WORD_LEAD for ch in lead) or any(ch not in _WORD_TRAIL for ch in trail):
        return None
    return core


def count_digit_readings(line_pairs: Iterable[Tuple[str, str]], lower: bool = True,
                         alignment: str = "prefix",
                         followers: "Tuple[Counter, Counter] | None" = None) -> "Tuple[Counter, Counter, Counter]":
    """
    How each digit-only Franco token was written in the Arabic: as a number
    ("#": the aligned Arabic word has a digit) or as a word (that word).
    Also by previous / next Franco word. Returns (readings, before, after).

    >>> r, b, a = count_digit_readings([("lyh 72 fiha", "ليه حق فيها"), ("72 sa3a", "٧٢ ساعة")])
    >>> r[("72", "حق")], r[("72", "#")], a[("72", "sa3a", "#")]
    (1, 1, 1)
    """
    readings: Counter = Counter()
    before: Counter = Counter()
    after: Counter = Counter()
    for seq in aligned_sequences(line_pairs, lower, alignment):
        franco = [f for f, _ in seq]
        if followers is not None:
            # (times right after a number, times seen) per Franco word
            after_number, seen = followers
            seen.update(franco)
            # only after a token the Arabic wrote as a number (not 72 = haq)
            after_number.update(franco[k + 1] for k in range(len(franco) - 1)
                                if _NUMBER.match(franco[k]) and _ANY_ARABIC_DIGIT.search(seq[k][1]))
        for k, (f, a) in enumerate(seq):
            if not (_DIGITS_ONLY.match(f) and a):
                continue
            if _ANY_ARABIC_DIGIT.search(a):
                r = NUMBER_READING
            elif _ARABIC_LETTER_ONLY.search(a):
                r = a
            else:
                continue
            p, n = _neighbours(franco, k)
            readings[(f, r)] += 1
            before[(p, f, r)] += 1
            after[(f, n, r)] += 1
    return readings, before, after


def count_context(chunks: Iterable[Tuple[str, str]], words: set, lower: bool = True,
                  alignment: str = "equal") -> "Tuple[Counter, Counter]":
    """
    For the given (ambiguous) Franco words: counts of (previous word, word,
    arabic) and (word, next word, arabic) over the aligned chunks.

    >>> before, after = count_context([("ba3d el nas", "بعض الناس"), ("ba3d kda", "بعد كدا")],
    ...                               {"ba3d"}, alignment="prefix")
    >>> after[("ba3d", "nas", "بعض")], after[("ba3d", "kda", "بعد")]
    (1, 1)
    """
    before: Counter = Counter()
    after: Counter = Counter()
    for seq in aligned_sequences(chunks, lower, alignment):
        franco = [f for f, _ in seq]
        for k, (f, a) in enumerate(seq):
            if f in words and a:
                p, n = _neighbours(franco, k)
                before[(p, f, a)] += 1
                after[(f, n, a)] += 1
    return before, after


class NgramBaseline:
    """
    M1. Build with fit(), then predict(); save()/load() for the checkpoint.

    Example
    -------
    >>> m = NgramBaseline({"dictionary": {"min_count": 1, "min_share": 0.3},
    ...                    "char_ngrams": {"min_count": 1, "decoding": "viterbi"}})
    >>> m.dictionary = {"enta": "أنت", "eh": "إيه"}
    >>> m.predict(["Enta 3amel eh?\\n\\nNASA 2022 مصر"])[0].startswith("أنت ")
    True
    """

    def __init__(self, config: dict):
        self.config = config
        self.dictionary: Dict[str, str] = {}
        self.attach_words: List[str] = []         # learned in fit() (prefix alignment)
        # Context rules (dictionary.context): for an ambiguous Franco word, the
        # Arabic spelling chosen when a given previous / next Franco word is
        # around. Key "<" + prev + TAB + word or ">" + word + TAB + next,
        # value [arabic, share]. Only rules that change the dictionary's
        # answer are kept.
        self.context_rules: Dict[str, list] = {}
        c_cfg = config.get("dictionary", {})
        self.use_context = bool(c_cfg.get("context", False))
        self.context_min_count = int(c_cfg.get("context_min_count", 5))
        self.context_min_share = float(c_cfg.get("context_min_share", 0.6))
        # Digit words (dictionary.digit_words): {token: {"word", "default",
        # "rules"}}; learned by fit_digit_words() from line-aligned train rows.
        self.use_digit_words = bool(c_cfg.get("digit_words", False))
        self.digit_min_count = int(c_cfg.get("digit_words_min_count", 50))
        self.digit_strategy = c_cfg.get("digit_words_strategy", "conservative")
        if self.digit_strategy not in DIGIT_STRATEGIES:
            raise ValueError(f"digit_words_strategy must be one of {DIGIT_STRATEGIES}, got {self.digit_strategy!r}")
        self.digit_words: Dict[str, dict] = {}
        self.number_followers: set = set()        # learned in fit_digit_words()
        # Lowercasing ablation (INTERFACES.md §4): by default Franco words are
        # looked up lowercased ("Ana" and "ana" share one entry);
        # case_sensitive keeps them apart. F1 always works on lowercase letters.
        self.case_sensitive = bool(config.get("dictionary", {}).get("case_sensitive", False))
        # Which chunks the dictionary learns from (count_word_pairs): "equal"
        # word counts only, or also chunks that line up once standalone prefix
        # words (el, w, b, l, f) are joined to the next word.
        self.alignment = config.get("dictionary", {}).get("alignment", "equal")
        if self.alignment not in ALIGNMENTS:
            raise ValueError(f"dictionary.alignment must be one of {ALIGNMENTS}, got {self.alignment!r}")
        ng = config.get("char_ngrams", {})
        self.mapper = self._new_mapper(ng)
        self.decoding = ng.get("decoding", "viterbi")
        # F1 training candidates from the last fit() (kept in memory only), so
        # refit_char_ngrams() can try other F1 settings without re-counting.
        self.f1_candidates: List[Tuple[str, str, int]] = []
        self.attach = set(config.get("output", {}).get("attach_prefixes", []))
        # How a hyphenated Franco word is read: keep = one word (as learned);
        # split = each part is a word ("el-nas" -> "el" + "nas", then the
        # prefix joiner attaches al-); auto = keep it when the dictionary
        # knows the whole word, otherwise split.
        self.hyphens = config.get("output", {}).get("hyphens", "keep")
        if self.hyphens not in HYPHEN_MODES:
            raise ValueError(f"output.hyphens must be one of {HYPHEN_MODES}, got {self.hyphens!r}")
        # Sentence-level spelling choice (word_lm): for a dictionary word with
        # more than one common Arabic spelling, the spellings in
        # self.alternatives compete, scored by their share in training plus
        # weight x a word bigram model (src/models/word_lm.py), decoded with
        # Viterbi per line. Without the section, predict() is unchanged.
        w_cfg = config.get("word_lm") or {}
        self.lm_weight = float(w_cfg.get("weight", 0.0))
        self.lm_smoothing = float(w_cfg.get("smoothing", 100.0))
        self.alt_min_share = float(w_cfg.get("min_share", 0.05))
        self.alt_max = int(w_cfg.get("max_alternatives", 5))
        self.lm_min_pair_count = int(w_cfg.get("min_pair_count", 2))
        self.alternatives: Dict[str, list] = {}   # franco word -> [[arabic, share], ...], best first
        self.word_lm: "WordLM | None" = None

    # ------------------------------------------------------------------ fit

    @staticmethod
    def _new_mapper(ng: dict) -> CharNgramMapper:
        """An F1 mapper from the char_ngrams config section."""
        return CharNgramMapper(
            max_n=ng.get("max_n", 4),
            max_franco_seg=ng.get("max_franco_seg", 2),
            max_arabic_seg=ng.get("max_arabic_seg", 2),
            iterations=ng.get("iterations", 3),
            min_count=ng.get("min_count", 3),
            insertion_penalty=ng.get("insertion_penalty", -12.0),
        )

    def refit_char_ngrams(self, **settings) -> int:
        """
        Rebuild only F1 with other char_ngrams settings (max_n, train_pairs,
        decoding, ...), from the candidate pairs of the last fit(). The
        dictionary, context and digit words are unchanged. Returns the size of
        the new n-gram table.
        """
        if not self.f1_candidates:
            raise ValueError("refit_char_ngrams() needs a fit() in this session (candidates aren't saved)")
        ng = {**self.config.get("char_ngrams", {}), **settings}
        self.config = {**self.config, "char_ngrams": ng}
        self.mapper = self._new_mapper(ng)
        self.decoding = ng.get("decoding", "viterbi")
        self.mapper.fit(self.f1_candidates[:ng.get("train_pairs", 60000)])
        return len(self.mapper.table)

    def fit(self, chunks: Iterable[Tuple[str, str]],
            context_chunks: "Iterable[Tuple[str, str]] | None" = None) -> dict:
        """
        Build the dictionary and the F1 table from (Franco, Arabic) chunks.
        With dictionary.context on, context_chunks (a second pass over the same
        chunks) teaches the context rules for ambiguous words.
        Returns counts for the run report.
        """
        attached: Counter = Counter()
        counts = count_word_pairs(chunks, lower=not self.case_sensitive, alignment=self.alignment,
                                  attached=attached)
        # A standalone prefix word is joined to the next word at prediction
        # time only if training saw it attach more often than stand alone as
        # a word of its own (el, w, il, bi, l, li attach; fel usually means
        # "fy al-", so the data decides) and at least 100 times.
        standalone: Counter = Counter()
        for (f, _), n in counts.items():
            # lowercased like the attached counts, also when the dictionary
            # itself keeps case (Il, IL and il are one prefix word)
            if f.lower() in PREFIX_WORDS:
                standalone[f.lower()] += n
        self.attach_words = sorted(w for w in PREFIX_WORDS
                                   if attached[w] >= 100 and attached[w] > standalone[w])
        by_franco: Dict[str, Counter] = defaultdict(Counter)
        for (f, a), n in counts.items():
            by_franco[f][a] += n

        d_cfg = self.config.get("dictionary", {})
        min_count, min_share = d_cfg.get("min_count", 2), d_cfg.get("min_share", 0.3)
        self.dictionary = {}
        ngram_pairs: List[Tuple[str, str, int]] = []
        for f, options in by_franco.items():
            a, n = options.most_common(1)[0]
            share = n / sum(options.values())
            if n >= min_count and share >= min_share:
                self.dictionary[f] = a
            if (n >= 3 and share >= 0.5 and _FRANCO_WORD.match(f.lower()) and not f.isdigit()
                    and _ARABIC_WORD.match(a)):
                ngram_pairs.append((f, a, n))

        if self.uses_word_lm:
            self.alternatives = self.alternatives_from(by_franco)

        self.context_rules = {}
        if self.use_context:
            if context_chunks is None:
                raise ValueError("dictionary.context is on: fit() needs context_chunks, a second pass "
                                 "over the same chunks (see scripts/baseline.py), or turn context off")
            self.context_rules = self._learn_context(by_franco, context_chunks)

        ngram_pairs.sort(key=lambda x: -x[2])
        self.f1_candidates = ngram_pairs
        n_pairs = self.config.get("char_ngrams", {}).get("train_pairs", 60000)
        self.mapper.fit(ngram_pairs[:n_pairs])
        return {
            "word_pairs_counted": sum(counts.values()),
            "distinct_franco_words": len(by_franco),
            "dictionary_size": len(self.dictionary),
            "context_rules": len(self.context_rules),
            "ngram_training_pairs": min(n_pairs, len(ngram_pairs)),
            "ngram_table_size": len(self.mapper.table),
        }

    # -------------------------------------------------------------- predict

    @property
    def uses_word_lm(self) -> bool:
        """True when the config asks for the sentence-level spelling choice (word_lm.weight > 0)."""
        return self.lm_weight > 0

    def alternatives_from(self, by_franco: "Dict[str, Counter]") -> Dict[str, list]:
        """Dictionary words with at least two spellings of share >= min_share: [[arabic, share], ...]."""
        out = {}
        for f, options in by_franco.items():
            if f not in self.dictionary:
                continue
            total = sum(options.values())
            top = [[a, n / total] for a, n in options.most_common(self.alt_max) if n / total >= self.alt_min_share]
            if len(top) > 1:
                out[f] = top
        return out

    def fit_word_lm(self, answer_lines: Iterable[str]) -> dict:
        """Learn the word bigram model from Arabic answer lines (training rows only)."""
        lines = ([w for w in (split_target_token(t)[1] for t in line.split()) if w] for line in answer_lines)
        self.word_lm = WordLM.build(lines, min_pair_count=self.lm_min_pair_count)
        return {"lm_words": self.word_lm.total, "lm_vocab": self.word_lm.vocab,
                "lm_pairs": len(self.word_lm.pair_keys), "alternatives": len(self.alternatives)}

    def _options(self, keys: Sequence[str], k: int, token: str, out: str) -> list:
        """
        Competing spellings for token k: [(surface, log score)], M1's own choice
        first. Its score is never below the top spelling's, so with no bigram
        model it always wins (and predict() is unchanged).
        """
        key = keys[k]
        alts = self.alternatives.get(key)
        if not alts or _NUMBER.match(key) or len(self.hyphen_parts(token)) > 1:
            return [(out, 0.0)]
        lead, _, trail = split_token(token)
        built = [(map_punct(lead) + a + self._trail(a, trail), share) for a, share in alts]
        mine = [share for surface, share in built if surface == out]
        if not mine:          # a number, digit word or F1 guess: nothing to choose
            return [(out, 0.0)]
        best = max(mine[0], built[0][1])
        return [(out, math.log(best) + 1e-9)] + [(s, math.log(p)) for s, p in built if s != out]

    def _viterbi(self, slots: List[list]) -> List[str]:
        """
        Best word sequence through the options of each slot (ties go to M1's own
        choice). A slot with no word in it (standalone punctuation such as the
        "," in "ana , 3ayz") is kept in the output but skipped when scoring, as
        fit_word_lm() skips it in the training answers.
        """
        keys = [[split_target_token(s)[1] for s, _ in opts] for opts in slots]
        scored = [t for t, k in enumerate(keys) if any(k)]
        chosen = [opts[0][0] for opts in slots]
        if not scored:
            return chosen
        first = scored[0]
        scores = (np.array([e for _, e in slots[first]])
                  + self.lm_weight * self.word_lm.logp([START], keys[first], self.lm_smoothing)[0])
        back = []
        for prev, t in zip(scored, scored[1:]):
            trans = scores[:, None] + self.lm_weight * self.word_lm.logp(keys[prev], keys[t], self.lm_smoothing)
            arg = trans.argmax(axis=0)                       # first maximum = lowest index
            scores = trans[arg, np.arange(len(slots[t]))] + np.array([e for _, e in slots[t]])
            back.append(arg)
        j = int(scores.argmax())
        for t, arg in zip(reversed(scored), back[::-1] + [None]):
            chosen[t] = slots[t][j][0]
            if arg is not None:                              # step back to the previous word
                j = int(arg[j])
        return chosen

    def _line_keys(self, tokens: Sequence[str]) -> List[str]:
        """Dictionary keys of a line's tokens (computed once per line)."""
        return [(c if self.case_sensitive else c.lower()) for c in (split_token(t)[1] for t in tokens)]

    def _in_context(self, words: Sequence[str], k: int, token: str, out: str) -> str:
        """Re-translate token k if a context rule picks another dictionary spelling."""
        key = words[k]
        # Numbers keep their value (translate_word copies them); context rules
        # never touch them, whatever the training data paired them with.
        if not key or _NUMBER.match(key) or key not in self.dictionary or len(self.hyphen_parts(token)) > 1:
            return out
        lead, _, trail = split_token(token)
        prev, nxt = _neighbours(words, k)
        choice = self.context_choice(key, prev, nxt)
        if choice is None:
            return out
        return map_punct(lead) + choice + self._trail(choice, trail)

    def attaches_as_prefix(self, tokens: Sequence[str], k: int) -> bool:
        """
        Is tokens[k] a standalone prefix word that prediction joins to the next
        word (el nas -> AlnAs)? A learned attach word with a following word
        that has a letter or digit. Shared by predict() and the F1 count.
        """
        return (tokens[k].lower() in self.attach_words and k + 1 < len(tokens)
                and re.search("[A-Za-z0-9]", tokens[k + 1]) is not None)

    def f1_parts(self, token: str) -> int:
        """
        How many parts of ONE Franco token go to F1, with the same routing as
        translate_token / translate_word: hyphen split first, then Arabic
        script, numbers, the dictionary and letterless tokens are handled
        without F1; whatever is left is transliterated by F1. Doesn't know
        about the line: use f1_line_counts for that.
        """
        n = 0
        for part in self.hyphen_parts(token):
            core = split_token(part)[1]
            key = core if self.case_sensitive else core.lower()
            if (core and not _ARABIC_LETTER.search(core) and not _NUMBER.match(core)
                    and key not in self.dictionary and any(ch.isalpha() for ch in core)):
                n += 1
        return n

    def f1_line_counts(self, line: str) -> "Tuple[int, int]":
        """
        (tokens that need F1, F1 parts) for one line, exactly as predict()
        routes it: standalone prefix words that attach to the next word never
        reach F1 (el ana), one at the end of a line does.
        """
        tokens = line.split(" ") if line else []
        need = parts = 0
        for k, token in enumerate(tokens):
            if self.attaches_as_prefix(tokens, k):
                continue
            n = self.f1_parts(token)
            need += n > 0
            parts += n
        return need, parts

    def translate_word(self, token: str) -> str:
        """One whitespace-separated Franco token → Arabic."""
        lead, core, trail = split_token(token)
        if not core:
            return map_punct(lead)
        if _ARABIC_LETTER.search(core):
            out = core                                   # already Arabic script
        elif _NUMBER.match(core):
            out = core                                   # a number keeps its value
        elif (core if self.case_sensitive else core.lower()) in self.dictionary:
            out = self.dictionary[core if self.case_sensitive else core.lower()]
        elif not any(ch.isalpha() for ch in core):
            out = core                                   # numbers, times, dates stay as they are
        elif self.decoding == "greedy":
            out = self.mapper.transliterate(core)
        else:
            out = self.mapper.transliterate_viterbi(core)
        # A diacritic typed after the Franco word (tfseelaF) is kept for a word
        # that lacks it (3adaF -> AdpF), but not added again when the word's
        # FINAL letter already carries it (tfSylAF). Tanween fatha is also
        # written on the letter before a final alef or alef maqsura (dA}mFA),
        # so it counts as present there. Marks on earlier letters don't count
        # (katab with fathas on k and t still gets the final fatha).
        return map_punct(lead) + out + self._trail(out, trail)

    @staticmethod
    def _trail(out: str, trail: str) -> str:
        """Trailing punctuation for a translated word, without doubling its final diacritic."""
        marks = _LEADING_MARKS.match(trail)
        if marks and out:
            kept = "".join(ch for ch in marks.group() if ch not in _final_marks(out))
            trail = kept + trail[marks.end():]
        return map_punct(trail)

    def hyphen_parts(self, token: str) -> List[str]:
        """
        The bare word parts a hyphenated Franco token is read as, or [token]
        when it stays one word. Punctuation around the token is not included
        (translate_token puts it back around the joined group).

        Never split: numbers and ranges (a part without a Latin letter:
        10-12, COVID-19), spelled-out letters (every part one character:
        k-t-b), codes (a part mixing capitals and digits: HLA-B27, B2-B3) and
        all-capital tokens (HLA-DR).
        """
        if self.hyphens == "keep" or "-" not in token:
            return [token]
        lead, core, trail = split_token(token)
        parts = _HYPHEN.split(core)
        letters = [ch for ch in core if ch.isalpha()]
        if (len(parts) < 2
                or not all(re.search("[A-Za-z]", p) for p in parts)
                or all(len(p) == 1 for p in parts)
                or any(re.search("[A-Z]", p) and re.search(r"\d", p) for p in parts)
                or (len(letters) >= 2 and all(ch.isupper() for ch in letters))):
            return [token]
        if self.hyphens == "auto" and (core if self.case_sensitive else core.lower()) in self.dictionary:
            return [token]
        return parts

    def translate_token(self, token: str, cache: "Dict[str, str] | None" = None) -> str:
        """
        One Franco token, hyphen mode applied. Split parts are translated and
        joined as one group (so "el" attaches inside it), then the token's
        own punctuation is put back: "(el-rabetet" -> "(" + AlrAbTp.
        """
        cache = {} if cache is None else cache
        parts = self.hyphen_parts(token)
        if len(parts) == 1:
            if token not in cache:
                cache[token] = self.translate_word(token)
            return cache[token]
        lead, _, trail = split_token(token)
        words = []
        for part in parts:
            if part not in cache:
                cache[part] = self.translate_word(part)
            words.append(cache[part])
        group = self.join_words(words)
        return map_punct(lead) + group + self._trail(group, trail)

    def _learn_context(self, by_franco: "Dict[str, Counter]", chunks) -> Dict[str, list]:
        """Rules for words whose runner-up spelling has at least 15% of 20+ occurrences."""
        ambiguous = set()
        for f, options in by_franco.items():
            total = sum(options.values())
            top = options.most_common(2)
            if (f in self.dictionary and not _NUMBER.match(f) and total >= 20 and len(top) > 1
                    and top[1][1] / total >= 0.15):
                ambiguous.add(f)
        before, after = count_context(chunks, ambiguous, lower=not self.case_sensitive,
                                      alignment=self.alignment)
        rules: Dict[str, list] = {}
        for side, counts in (("<", before), (">", after)):
            grouped: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
            for (x, y, a), n in counts.items():
                grouped[(x, y)][a] += n
            for (x, y), options in grouped.items():
                total = sum(options.values())
                a, n = options.most_common(1)[0]
                word = y if side == "<" else x
                if total >= self.context_min_count and n / total >= self.context_min_share \
                        and a != self.dictionary.get(word):
                    rules[f"{side}{x}\t{y}"] = [a, n / total]          # full precision
        return rules

    def context_choice(self, word: str, prev: str, nxt: str) -> "str | None":
        """The Arabic spelling the context rules pick for word, or None."""
        found = [r for r in (self.context_rules.get(f"<{prev}\t{word}"),
                             self.context_rules.get(f">{word}\t{nxt}")) if r]
        if not found:
            return None
        return max(found, key=lambda r: r[1])[0]

    def fit_digit_words(self, line_pairs: Iterable[Tuple[str, str]]) -> int:
        """
        Learn which digit-only tokens can be Arabizi words. A token qualifies
        when it was written as an Arabic word at least digit_words_min_count
        times and one word has >= 80% of those readings (72 -> haq). For each
        qualifying token the counts are kept: overall (word vs number) and by
        previous / next context word. Context words are keyed by their
        dictionary translation, so spelling variants share evidence
        (sa3a and sa3'a both count as the Arabic word for "hour").
        Which reading wins is decided at prediction by digit_words_strategy.
        Returns the number of qualifying tokens.
        """
        after_number, seen = Counter(), Counter()
        readings, before, after = count_digit_readings(
            line_pairs, lower=not self.case_sensitive, alignment=self.alignment,
            followers=(after_number, seen))
        # Words that usually come right after a number (units, currencies,
        # counted nouns): at least 30% of their 20+ occurrences. Keyed like
        # the contexts, so spelling variants share the evidence.
        # Spelling variants are pooled FIRST (kg and kilo both count for their
        # shared translation), then the thresholds apply to the totals.
        after_key, seen_key = Counter(), Counter()
        for w, n in seen.items():
            seen_key[self._context_key(w)] += n
        for w, n in after_number.items():
            after_key[self._context_key(w)] += n
        self.number_followers = {k for k, n in after_key.items()
                                 if seen_key[k] >= 20 and n / seen_key[k] >= 0.3}
        by_token: Dict[str, Counter] = defaultdict(Counter)
        for (d, r), n in readings.items():
            by_token[d][r] += n
        self.digit_words = {}
        for d, opts in by_token.items():
            numbers = opts[NUMBER_READING]
            words = Counter({r: n for r, n in opts.items() if r != NUMBER_READING})
            total_words = sum(words.values())
            if total_words < self.digit_min_count:
                continue
            word, n_word = words.most_common(1)[0]
            if n_word / total_words < 0.8:
                continue
            ctx: Dict[str, List[int]] = {}
            for side, counts in (("<", before), (">", after)):
                for (x, y, r), n in counts.items():
                    if (y if side == "<" else x) != d:
                        continue
                    key = side + self._context_key(x if side == "<" else y)
                    c = ctx.setdefault(key, [0, 0])
                    c[0 if r != NUMBER_READING else 1] += n
            self.digit_words[d] = {"word": word, "prior": [total_words, numbers], "ctx": ctx}
        return len(self.digit_words)

    def _context_key(self, franco_word: str) -> str:
        """A neighbour word as context: its dictionary translation if known, else itself."""
        return self.dictionary.get(franco_word, franco_word)

    def digit_reading(self, d: str, prev: str, nxt: str) -> str:
        """
        "word" or "number" for digit token d between Franco words prev and nxt,
        following digit_words_strategy:
          majority     - the more frequent reading, unless a context chose the
                         other one >= 80% of >= 5 times
          conservative - number, unless a context chose the word >= 80% of
                         >= 5 times (and no context strongly chose the number)
          hybrid       - naive Bayes: prior odds times the likelihood ratio of
                         each context (add-one smoothing); word if odds > 1
        """
        entry = self.digit_words.get(d)
        if not entry or "prior" not in entry:
            return "number"
        n_word, n_num = entry["prior"]
        ctxs = [entry["ctx"].get("<" + self._context_key(prev)), entry["ctx"].get(">" + self._context_key(nxt))]
        strong = set()
        for c in ctxs:
            if c and sum(c) >= 5:
                share_word = c[0] / sum(c)
                if share_word >= 0.8:
                    strong.add("word")
                elif share_word <= 0.2:
                    strong.add("number")
        if self.digit_strategy == "majority":
            default = "word" if n_word >= n_num else "number"
            return strong.pop() if len(strong) == 1 else default
        if self.digit_strategy == "conservative":
            return "word" if strong == {"word"} else "number"
        # hybrid
        n_ctx = max(len(entry["ctx"]), 1)
        odds = (n_word + 1) / (n_num + 1)
        for c in ctxs:
            cw, cn = c if c else (0, 0)
            odds *= ((cw + 1) / (n_word + n_ctx)) / ((cn + 1) / (n_num + n_ctx))
        return "word" if odds > 1 else "number"

    def reading_at(self, words: Sequence[str], k: int, token: str) -> "str | None":
        """
        "word" / "number" for the token at position k of a line (words = the
        line's dictionary keys), or None if it isn't a digit-word candidate.
        Shared by prediction and the experiment's counts. Before the strategy,
        two protections read a number: another number within two words
        (lists, math: "216 = 3 fe 72"), or a next word that usually follows
        numbers (units, currencies, counted nouns: "72 kg", "72 geneh").
        """
        d = digit_word_candidate(token, self.case_sensitive)
        if d is None or d not in self.digit_words:
            return None
        if any(_NUMBER.match(words[j]) for j in range(max(0, k - 2), min(len(words), k + 3)) if j != k):
            return "number"
        prev, nxt = _neighbours(words, k)
        if self._context_key(nxt) in self.number_followers:
            return "number"
        return self.digit_reading(d, prev, nxt)

    def _digit_word(self, words: Sequence[str], k: int, token: str, out: str) -> str:
        """Read a digit-only token as its learned Arabizi word when reading_at says so."""
        if self.reading_at(words, k, token) != "word":
            return out
        d = digit_word_candidate(token, self.case_sensitive)
        lead, _, trail = split_token(token)
        word = self.digit_words[d]["word"]
        return map_punct(lead) + word + self._trail(word, trail)

    @staticmethod
    def _attach(prefix: str, out: str) -> str:
        """Put an Arabic prefix on a translated word, after any opening punctuation."""
        i = 0
        while i < len(out) and not ("\u0621" <= out[i] <= "\u064a"):
            i += 1
        if i == len(out):
            return prefix + out
        return out[:i] + join_prefix(prefix, out[i:])

    def predict(self, rows: Sequence[str]) -> List[str]:
        """
        Raw Franco rows → Arabic rows (same length and order). Always returns
        a string per row; line breaks and empty lines are kept in place.
        Digits come out Arabic-Indic (INTERFACES.md §4 rule P6), also when a
        number token is copied through unchanged.
        """
        cache: Dict[str, str] = {}
        out_rows = []
        for row in rows:
            lines = []
            for line in clean_franco(row).split("\n"):
                words = []
                tokens = line.split(" ") if line else []
                choose = self.uses_word_lm and self.word_lm is not None
                need_keys = (choose or (self.context_rules and self.use_context)
                             or (self.digit_words and self.use_digit_words))
                keys = self._line_keys(tokens) if need_keys else None
                prefix = ""
                for k, token in enumerate(tokens):
                    if self.attaches_as_prefix(tokens, k):
                        # attached to the next word; l + al- contracts to ll- also
                        # when both are standalone words (l el nas -> llnAs)
                        prefix = join_prefix(prefix, PREFIX_WORDS[token.lower()])
                        continue
                    out = self.translate_token(token, cache)
                    if self.context_rules and self.use_context:
                        out = self._in_context(keys, k, token, out)
                    if self.digit_words and self.use_digit_words:
                        out = self._digit_word(keys, k, token, out)
                    options = self._options(keys, k, token, out) if choose else [(out, 0.0)]
                    if prefix:
                        options = [(self._attach(prefix, s), e) for s, e in options]
                        prefix = ""
                    words.append(options)
                if choose and any(len(o) > 1 for o in words):
                    lines.append(self.join_words(self._viterbi(words)))
                else:
                    lines.append(self.join_words([o[0][0] for o in words]))
            out_rows.append(to_arabic_digits("\n".join(lines)))
        return out_rows

    def join_words(self, words: List[str]) -> str:
        """
        Join translated words with spaces, attaching article / conjunction
        prefixes (config output.attach_prefixes) to the next word.

        >>> m = NgramBaseline({"output": {"attach_prefixes": ["ال", "و"]}})
        >>> m.join_words(["و", "ال", "موضوع", "ده"])
        'والموضوع ده'
        >>> m.join_words(["كتاب", "ال"])        # nothing to attach to: kept
        'كتاب ال'
        """
        out: List[str] = []
        pending = ""
        for w in words:
            if w in self.attach:
                pending += w
                continue
            out.append(pending + w)
            pending = ""
        if pending:
            out.append(pending)
        return " ".join(out)

    # ---------------------------------------------------------- save / load

    def save(self, folder: "str | Path") -> None:
        """Checkpoint folder (§7.2): weights.json (lookup tables) + config.yaml."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        weights = {"dictionary": self.dictionary, "char_ngrams": self.mapper.to_dict(),
                   "attach_words": self.attach_words, "context_rules": self.context_rules,
                   "digit_words": self.digit_words, "number_followers": sorted(self.number_followers)}
        if self.alternatives:
            weights["alternatives"] = self.alternatives
        if self.word_lm is not None:
            self.word_lm.save(folder / WORD_LM_FILE)
        (folder / "weights.json").write_text(json.dumps(weights, ensure_ascii=False), encoding="utf-8")
        (folder / "config.yaml").write_text(
            yaml.safe_dump(self.config, allow_unicode=True, sort_keys=False), encoding="utf-8")

    @classmethod
    def load(cls, folder: "str | Path") -> "NgramBaseline":
        folder = Path(folder)
        config = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
        model = cls(config)
        weights = json.loads((folder / "weights.json").read_text(encoding="utf-8"))
        model.dictionary = weights["dictionary"]
        model.attach_words = weights.get("attach_words", [])
        model.context_rules = weights.get("context_rules", {})
        model.digit_words = weights.get("digit_words", {})
        model.number_followers = set(weights.get("number_followers", []))
        model.mapper = CharNgramMapper.from_dict(weights["char_ngrams"])
        model.alternatives = weights.get("alternatives", {})
        if model.uses_word_lm:
            if not (folder / WORD_LM_FILE).is_file():
                raise FileNotFoundError(f"{folder}: config has word_lm but {WORD_LM_FILE} is missing")
            model.word_lm = WordLM.load(folder / WORD_LM_FILE)
        return model
