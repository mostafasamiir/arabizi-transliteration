"""Learned word selector applied after the weighted M1234 vote.

The vote works on characters, so it can produce a word that no model wrote, or
keep a word that only one model got right. Here every vote word with a
different 1:1 aligned word from M1, M2, M3 or M4 becomes a slot; each distinct
candidate gets features and a classifier estimates whether it is the answer
word. A slot switches from the vote's word only when the best candidate beats
the vote's word by more than a margin. Line layout, spacing and every word that
is not switched stay as the vote wrote them.

Features use only the M1 checkpoint (dictionary, spelling alternatives and the
word model, all built from the train split) and the five texts. The classifier
is trained on dev (scripts/train_word_selector.py); test answers are never used.
"""
from __future__ import annotations

import json
import pickle
import re
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np
from rapidfuzz.distance import Levenshtein

from src.models.ngram_baseline import WORD_LM_FILE, split_target_token
from src.models.word_lm import START, WordLM, word_hash
from src.preprocessing.cleaner import clean_franco, to_arabic_digits

MODELS = ("M1", "M2", "M3", "M4")            # predict.py order
WEIGHT = {"M1": 1, "M2": 1, "M3": 2, "M4": 1}  # vote weights, used as a feature
MODEL_FILE, INFO_FILE = "model.pkl", "selector.json"
FEATURES = [f"in_{m}" for m in MODELS] + [
    "is_vote", "n_models", "weighted_support", "n_candidates", "franco_known", "m1_share", "m1_top",
    "length", "length_diff", "edit_to_vote", "starts_w", "starts_al", "ends_ta_marbuta", "ends_ha",
    "ends_ya", "ends_alef_maqsura", "has_hamza", "has_punct",
    "log_count", "log_pair_prev", "log_context_prev", "log_pair_next", "log_context",
    "count_vs_vote", "pair_prev_vs_vote", "pair_next_vs_vote", "logp_prev", "has_next"]
_WORD = re.compile(r"\S+")


def _key(word: str) -> str:
    return split_target_token(word)[1] or word


def _one_to_one(a: Sequence[str], b: Sequence[str]) -> list:
    """Index in b of each word of a when the two align 1:1 (equal or same-size replace)."""
    out = [None] * len(a)
    for op in Levenshtein.opcodes(a, b):
        if op.tag == "equal" or (op.tag == "replace" and op.src_end - op.src_start == op.dest_end - op.dest_start):
            for k in range(op.src_end - op.src_start):
                out[op.src_start + k] = op.dest_start + k
    return out


class Candidates:
    """Feature rows for every candidate word of every slot where the models disagree."""

    def __init__(self, dictionary: dict, alternatives: dict, lm: WordLM):
        self.dictionary, self.alternatives, self.lm = dictionary, alternatives, lm

    @classmethod
    def from_m1(cls, m1_checkpoint) -> "Candidates":
        folder = Path(m1_checkpoint)
        weights = json.loads((folder / "weights.json").read_text(encoding="utf-8"))
        return cls(weights["dictionary"], weights.get("alternatives", {}), WordLM.load(folder / WORD_LM_FILE))

    def build(self, sources, vote, predictions, references=None):
        """Return (X, meta). predictions: four lists in M1 M2 M3 M4 order.

        sources: the Franco text the models were given (raw test Franco, or dev Franco_clean);
        clean_franco() is applied, which leaves already cleaned text unchanged.
        meta[i] = (row, line, word, candidate, is_vote_word, label, gain); label is 1/0 when a
        reference word aligns with the slot (else -1), gain the character edits saved by
        switching to the candidate (0 without a reference). Words are compared after P6
        formatting (to_arabic_digits), as the metric does.
        """
        if len(predictions) != 4 or any(len(p) != len(vote) for p in predictions) or len(sources) != len(vote):
            raise ValueError("Expected the vote and four model predictions for every row")
        rows, meta = [], []
        for d, text in enumerate(vote):
            vl = text.split("\n")
            ml = [p[d].split("\n") for p in predictions]
            fl = clean_franco(sources[d]).split("\n")
            if len({len(vl), len(fl), *map(len, ml)}) != 1:
                continue                        # a model changed the layout: keep the vote text
            rl = to_arabic_digits(references[d]).split("\n") if references is not None else None
            if rl is not None and len(rl) != len(vl):
                rl = None
            for j, line in enumerate(vl):
                a = line.split()
                if not a:
                    continue
                mw = [m[j].split() for m in ml]
                idx = [_one_to_one(a, w) for w in mw]
                fw = fl[j].split()
                m1_franco = fw if len(fw) == len(mw[0]) else None
                rw = rl[j].split() if rl is not None else None
                ridx = _one_to_one(a, rw) if rw is not None else None
                for k, vw in enumerate(a):
                    self._slot(d, j, k, a, vw, mw, idx, m1_franco, rw, ridx, rows, meta)
        return self._matrix(rows), meta

    def _slot(self, d, j, k, a, vw, mw, idx, m1_franco, rw, ridx, rows, meta):
        cands = defaultdict(list)
        cands[vw]                                       # the vote's word is always a candidate
        for m, words, pos in zip(MODELS, mw, idx):
            if pos[k] is not None:
                cands[words[pos[k]]].append(m)
        if len(cands) == 1:
            return
        target = rw[ridx[k]] if ridx is not None and ridx[k] is not None else None
        franco = None
        if m1_franco is not None and idx[0][k] is not None:
            franco = m1_franco[idx[0][k]].lower()
            franco = split_target_token(franco)[1] or franco
        shares = {_key(s): p for s, p in self.alternatives.get(franco, [])} if franco else {}
        top = _key(self.dictionary[franco]) if franco and franco in self.dictionary else None
        prev = _key(a[k - 1]) if k > 0 else START
        nxt = _key(a[k + 1]) if k + 1 < len(a) else None
        vkey = _key(vw)
        for c, who in cands.items():
            ck = _key(c)
            share = (shares.get(ck, 1.0 if (top == ck and not shares) else 0.0)) if franco else -1.0
            f = [float(m in who) for m in MODELS] + [
                float(c == vw), len(who), sum(WEIGHT[m] for m in who), len(cands),
                -1.0 if franco is None else float(franco in self.dictionary), share,
                -1.0 if franco is None else float(top == ck),
                len(c), len(c) - len(vw), Levenshtein.distance(c, vw),
                float(ck.startswith("و")), float(ck.startswith(("ال", "وال"))),
                float(ck.endswith("ة")), float(ck.endswith("ه")), float(ck.endswith("ي")),
                float(ck.endswith("ى")), float(any(ch in ck for ch in "أإآءئؤ")), float(ck != c)]
            rows.append((f, word_hash(ck), word_hash(prev, ck), word_hash(prev),
                         word_hash(ck, nxt) if nxt else None, word_hash(vkey),
                         word_hash(prev, vkey), word_hash(vkey, nxt) if nxt else None))
            label, gain = -1, 0
            if target is not None:                       # target is already P6-formatted
                pc, pv = to_arabic_digits(c), to_arabic_digits(vw)
                label = int(pc == target)
                gain = Levenshtein.distance(pv, target) - Levenshtein.distance(pc, target)
            meta.append((d, j, k, c, c == vw, label, gain))

    def _matrix(self, rows):
        if not rows:
            return np.zeros((0, len(FEATURES)))
        lm = self.lm

        def look(keys, counts, hashes):
            return lm._lookup(keys, counts, np.array(hashes, dtype=np.uint64)).astype(np.float64)

        has_next = np.array([r[4] is not None for r in rows])
        count = look(lm.uni_keys, lm.uni_counts, [r[1] for r in rows])
        pair_prev = look(lm.pair_keys, lm.pair_counts, [r[2] for r in rows])
        ctx_prev = look(lm.ctx_keys, lm.ctx_counts, [r[3] for r in rows])
        pair_next = look(lm.pair_keys, lm.pair_counts, [r[4] or 0 for r in rows]) * has_next
        ctx = look(lm.ctx_keys, lm.ctx_counts, [r[1] for r in rows])
        v_count = look(lm.uni_keys, lm.uni_counts, [r[5] for r in rows])
        v_prev = look(lm.pair_keys, lm.pair_counts, [r[6] for r in rows])
        v_next = look(lm.pair_keys, lm.pair_counts, [r[7] or 0 for r in rows]) * has_next
        lm_part = np.column_stack([
            np.log1p(count), np.log1p(pair_prev), np.log1p(ctx_prev), np.log1p(pair_next), np.log1p(ctx),
            np.log1p(count) - np.log1p(v_count), np.log1p(pair_prev) - np.log1p(v_prev),
            np.log1p(pair_next) - np.log1p(v_next), np.log((pair_prev + 1) / (ctx_prev + 1)),
            has_next.astype(float)])
        return np.hstack([np.array([r[0] for r in rows], dtype=np.float64), lm_part])


def new_classifier():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=0)


def choose(probabilities, meta, margin: float, rows=None) -> dict:
    """(row, line, word) -> replacement, for slots whose best candidate beats the vote by > margin."""
    best, vote_p = {}, {}
    for i in (range(len(meta)) if rows is None else rows):
        slot = meta[i][:3]
        if meta[i][4]:
            vote_p[slot] = probabilities[i]
        if slot not in best or probabilities[i] > probabilities[best[slot]]:
            best[slot] = i
    return {slot: meta[i][3] for slot, i in best.items()
            if not meta[i][4] and probabilities[i] - vote_p.get(slot, 0.0) > margin}


def replace_words(vote, replacements: dict) -> list:
    """Apply the switches; everything else (layout, spacing, other words) is kept verbatim."""
    out = list(vote)
    for d in {slot[0] for slot in replacements}:
        lines = []
        for j, line in enumerate(vote[d].split("\n")):
            counter = iter(range(len(line) + 1))
            lines.append(_WORD.sub(lambda mo: replacements.get((d, j, next(counter)), mo.group(0)), line))
        out[d] = "\n".join(lines)
    return out


class WordSelector:
    def __init__(self, classifier, margin: float, candidates: Candidates, info: dict | None = None):
        self.classifier, self.margin, self.candidates, self.info = classifier, margin, candidates, info or {}

    def apply(self, sources, vote, predictions) -> list:
        X, meta = self.candidates.build(sources, vote, predictions)
        if not meta:
            return list(vote)
        p = self.classifier.predict_proba(X)[:, 1]
        return replace_words(vote, choose(p, meta, self.margin))

    def save(self, folder) -> None:
        import sklearn
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / MODEL_FILE).open("wb") as f:
            pickle.dump(self.classifier, f)
        info = dict(self.info, margin=self.margin, features=FEATURES, sklearn=sklearn.__version__)
        (folder / INFO_FILE).write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, folder, m1_checkpoint) -> "WordSelector":
        import sklearn
        folder = Path(folder)
        info = json.loads((folder / INFO_FILE).read_text(encoding="utf-8"))
        if info.get("features") != FEATURES:
            raise ValueError(f"{folder}: selector was trained with different features")
        if info.get("sklearn") != sklearn.__version__:
            warnings.warn(f"selector trained with scikit-learn {info.get('sklearn')}, running "
                          f"{sklearn.__version__}; rebuild it with scripts/train_word_selector.py if it fails")
        check_m1(info, m1_checkpoint)
        with (folder / MODEL_FILE).open("rb") as f:
            classifier = pickle.load(f)
        return cls(classifier, float(info["margin"]), Candidates.from_m1(m1_checkpoint), info)


def m1_key(m1_checkpoint) -> str:
    """Content hash of the M1 checkpoint (config, weights.json, word_lm.npz), as the ensemble cache uses."""
    from src.inference.submission import checkpoint_key
    return checkpoint_key(Path(m1_checkpoint), "ngram_baseline")


def check_m1(info: dict, m1_checkpoint) -> None:
    """The selector's features must come from the exact M1 it was trained with."""
    if m1_key(m1_checkpoint) != info.get("m1_sha256"):
        raise ValueError(f"{m1_checkpoint}: not the M1 checkpoint this selector was trained with "
                         f"({info.get('m1_checkpoint')}); its files differ")
