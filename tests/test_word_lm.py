"""M1 sentence-level spelling choice (word_lm): src/models/word_lm.py + NgramBaseline."""

from collections import Counter

import numpy as np
import pytest

from src.inference.submission import checkpoint_key
from src.models.ngram_baseline import WORD_LM_FILE, NgramBaseline
from src.models.word_lm import WordLM, word_hash

# "ana" is written انا more often overall, but أنا is what comes before عايز.
ANSWERS = ["أنا عايز اروح"] * 3 + ["انا رايح"] * 5 + ["انا هنا"] * 4


def model(weight=0.5):
    cfg = {"dictionary": {"min_count": 1, "min_share": 0.3},
           "char_ngrams": {"min_count": 1, "max_n": 6, "train_pairs": 240000}}
    if weight is not None:
        cfg["word_lm"] = {"weight": weight, "smoothing": 1.0, "min_pair_count": 1}
    m = NgramBaseline(cfg)
    m.dictionary = {"ana": "انا", "3ayz": "عايز", "ray7": "رايح"}
    m.alternatives = {"ana": [["انا", 0.6], ["أنا", 0.4]]}
    if weight:
        m.word_lm = WordLM.build(ANSWERS, min_pair_count=1)
    return m


def test_word_lm_counts_and_probabilities():
    lm = WordLM.build(ANSWERS, min_pair_count=1)
    assert lm.total == 3 * 3 + 5 * 2 + 4 * 2
    assert lm.count("انا") == 9 and lm.pair_count("أنا", "عايز") == 3
    assert lm.pair_count("<s>", "أنا") == 3                    # line starts are counted
    p = lm.logp(["أنا", "انا"], ["عايز", "رايح"], 1.0)
    assert p.shape == (2, 2) and p[0, 0] > p[1, 0] and p[1, 1] > p[0, 1]
    assert word_hash("a", "b") != word_hash("b", "a") != word_hash("ab")


def test_rare_pairs_are_dropped():
    lm = WordLM.build(["أ ب", "أ ب", "أ ج"], min_pair_count=2)
    assert lm.pair_count("أ", "ب") == 2 and lm.pair_count("أ", "ج") == 0
    assert lm.count("ج") == 1                                  # unigrams are always kept


def test_context_picks_the_spelling():
    assert model().predict(["ana 3ayz", "ana ray7"]) == ["أنا عايز", "انا رايح"]


def test_without_word_lm_output_is_unchanged():
    rows = ["Ana 3ayz!\n\nana ray7 (ana)", "w el ana 3ayz", "ana 72 3ayz"]
    plain = model(weight=None).predict(rows)
    assert model(weight=0.0).predict(rows) == plain           # weight 0: section ignored
    assert plain[0].startswith("انا عايز")


def test_numbers_and_unknown_words_are_not_replaced():
    m = model()
    m.alternatives["72"] = [["حق", 0.6], ["٧٢", 0.4]]
    assert m.predict(["ana 72"])[0].endswith("٧٢")


def test_alternatives_from_counts():
    m = model()
    m.dictionary["el"] = "ال"
    by = {"ana": Counter({"انا": 60, "أنا": 37, "آنا": 3}), "el": Counter({"ال": 99, "إل": 1}),
          "zzz": Counter({"ا": 5, "ب": 5})}
    alts = m.alternatives_from(by)
    assert alts == {"ana": [["انا", 0.6], ["أنا", 0.37]]}      # 3% and 1% too rare; zzz not in dictionary


def test_save_load_and_checkpoint_key(tmp_path):
    m = model()
    m.save(tmp_path / "m1")
    assert (tmp_path / "m1" / WORD_LM_FILE).is_file()
    back = NgramBaseline.load(tmp_path / "m1")
    assert back.alternatives == m.alternatives
    assert back.predict(["ana 3ayz"]) == ["أنا عايز"]

    key = checkpoint_key(tmp_path / "m1", "ngram_baseline")
    WordLM.build(ANSWERS + ["انا عايز"] * 9, min_pair_count=1).save(tmp_path / "m1" / WORD_LM_FILE)
    assert checkpoint_key(tmp_path / "m1", "ngram_baseline") != key   # the bigram file is part of the key
    (tmp_path / "m1" / WORD_LM_FILE).unlink()
    with pytest.raises(FileNotFoundError):
        checkpoint_key(tmp_path / "m1", "ngram_baseline")
    with pytest.raises(FileNotFoundError, match="word_lm"):
        NgramBaseline.load(tmp_path / "m1")


def test_probabilities_stay_normalised_after_pruning():
    lines = ["أ ب", "أ ب", "أ ج", "ب ج", "ب ج", "ج", "أ ب ج"]
    lm = WordLM.build(lines, min_pair_count=2)
    words = ["أ", "ب", "ج"]
    p_uni = lm.unigram(words)
    for v in ["<s>"] + words:
        kept = sum(lm.pair_count(v, w) for w in words)
        assert lm.context_count(v) == kept                  # rare pairs are out of the total too
        total = float(np.exp(lm.logp([v], words, 2.0)).sum())
        assert total == pytest.approx((kept + 2.0 * p_uni.sum()) / (kept + 2.0))
    assert lm.context_count("أ") < lm.count("أ")             # "أ ج" was dropped


def test_standalone_punctuation_keeps_the_context():
    plain = model(weight=None).predict(["ana , 3ayz", "ana . ray7"])
    assert model().predict(["ana , 3ayz", "ana . ray7"]) == [plain[0].replace("انا", "أنا", 1), plain[1]]


def test_tune_builds_read_only_the_tuning_rows(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from scripts.add_word_lm import answer_lines
    path = tmp_path / "rows_train.parquet"
    pq.write_table(pa.table({"ID": [1, 2, 3], "Egyptian": ["أ ب\nج", "د", "ه و"]}), path)
    assert list(answer_lines(path)) == ["أ ب", "ج", "د", "ه و"]
    assert list(answer_lines(path, {1, 3})) == ["أ ب", "ج", "ه و"]
