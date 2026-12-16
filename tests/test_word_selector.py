"""Learned word selector: src/inference/word_selector.py and its predict.py wiring."""
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.inference.submission import combine_predictions
import src.inference.word_selector as word_selector
from src.inference.word_selector import (FEATURES, INFO_FILE, Candidates, WordSelector, choose,
                                         new_classifier, replace_words)
from src.models.word_lm import WordLM

ANSWERS = ["انا عايز اروح", "انا عايز اكل", "هو عايز ينام"] * 4


def candidates():
    dictionary = {"ana": "انا", "3ayz": "عايز", "aro7": "اروح"}
    alternatives = {"3ayz": [["عايز", 0.8], ["عاوز", 0.2]]}
    return Candidates(dictionary, alternatives, WordLM.build(ANSWERS, min_pair_count=1))


def test_replace_words_keeps_layout_spacing_and_other_words():
    vote = ["انا  عاوز،\n\nاروح دلوقتي", "سيبه"]
    out = replace_words(vote, {(0, 0, 1): "عايز،", (0, 2, 1): "حالا"})
    assert out == ["انا  عايز،\n\nاروح حالا", "سيبه"]
    assert replace_words(vote, {}) == vote


def test_choose_needs_the_margin_and_never_picks_the_vote_word():
    # slot (0,0,0): vote 0.4, other 0.5; slot (0,0,1): vote 0.9, other 0.2
    meta = [(0, 0, 0, "a", True, -1, 0), (0, 0, 0, "b", False, -1, 0),
            (0, 0, 1, "c", True, -1, 0), (0, 0, 1, "d", False, -1, 0)]
    p = np.array([0.4, 0.5, 0.9, 0.2])
    assert choose(p, meta, 0.05) == {(0, 0, 0): "b"}
    assert choose(p, meta, 0.1) == {}
    assert choose(p, meta, 0.0, rows=[2, 3]) == {}


def test_candidates_only_where_models_disagree_with_labels_and_gains():
    sources = ["ana 3ayz aro7", "ana\nhena"]
    vote = ["انا عاوز اروح", "انا\nهنا"]
    preds = [["انا عايز اروح", "انا\nهنا"],     # M1
             ["انا عاوز اروح", "انا\nهنا"],     # M2
             ["انا عاوز اروح", "انا\nهنا"],     # M3
             ["انا عايز اروح", "انا هنا"]]      # M4: lost a line, so row 1 is skipped
    refs = ["انا عايز اروح", "انا\nهنا"]
    X, meta = candidates().build(sources, vote, preds, refs)
    assert X.shape == (2, len(FEATURES))
    assert [(m[3], m[4], m[5], m[6]) for m in meta] == [("عاوز", True, 0, 0), ("عايز", False, 1, 1)]
    row = dict(zip(FEATURES, X[1]))
    assert row["in_M1"] == row["in_M4"] == 1 and row["in_M2"] == 0 and row["is_vote"] == 0
    assert row["m1_share"] == pytest.approx(0.8) and row["m1_top"] == 1
    assert row["log_count"] > dict(zip(FEATURES, X[0]))["log_count"]     # عايز seen in training, عاوز not


def test_labels_and_gains_compare_words_after_p6_formatting():
    # The answer writes "?" and "3"; the metric turns them into "؟" and "٣", so the model's words are right.
    sources, refs = ["enta fein? 3"], ["انت فين? 3"]
    vote = ["انت فين؟ ٢"]
    preds = [["انت فين? ٣"], ["انت فين؟ ٢"], ["انت فين؟ ٢"], ["انت فين؟ ٢"]]
    X, meta = candidates().build(sources, vote, preds, refs)
    labels = {(m[2], m[3]): (m[5], m[6]) for m in meta}
    assert labels[(1, "فين؟")] == (1, 0) and labels[(1, "فين?")] == (1, 0)   # equal once formatted
    assert labels[(2, "٣")] == (1, 1) and labels[(2, "٢")] == (0, 0)


def trained_selector():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, len(FEATURES)))
    y = (X[:, FEATURES.index("in_M1")] > 0).astype(int)      # "trust M1" on this toy data
    info = {"name": "toy", "m1_checkpoint": "m1", "m1_sha256": "hash-of-m1"}
    return WordSelector(new_classifier().fit(X, y), 0.05, candidates(), info)


def test_save_load_round_trip_and_feature_guard(tmp_path, monkeypatch):
    sel = trained_selector()
    sel.save(tmp_path)
    monkeypatch.setattr(Candidates, "from_m1", classmethod(lambda cls, folder: candidates()))
    monkeypatch.setattr(word_selector, "m1_key", lambda folder: f"hash-of-{folder}")
    with pytest.raises(ValueError, match="not the M1 checkpoint"):
        WordSelector.load(tmp_path, "other_m1")          # same role, different files
    back = WordSelector.load(tmp_path, "m1")
    X = np.random.default_rng(1).normal(size=(5, len(FEATURES)))
    assert np.allclose(back.classifier.predict_proba(X), sel.classifier.predict_proba(X))
    assert back.margin == 0.05 and back.info["name"] == "toy"
    info = json.loads((tmp_path / INFO_FILE).read_text(encoding="utf-8"))
    (tmp_path / INFO_FILE).write_text(json.dumps(dict(info, features=FEATURES[:-1])), encoding="utf-8")
    with pytest.raises(ValueError, match="different features"):
        WordSelector.load(tmp_path, "m1")


def test_selector_runs_after_the_vote_only_with_four_models():
    ids, rows = ["1"], ["ana 3ayz aro7"]
    preds = [["انا عايز اروح"], ["انا عاوز اروح"], ["انا عاوز اروح"], ["انا عاوز اروح"]]
    voted = combine_predictions(ids, rows, preds)
    assert voted == ["انا عاوز اروح"]
    sel = trained_selector()
    assert combine_predictions(ids, rows, preds, selector=sel) == sel.apply(rows, voted, preds)
    with pytest.raises(ValueError, match="four-model"):
        combine_predictions(ids, rows, preds[:3], selector=sel)


def test_predict_cli_selector_needs_the_four_model_vote(tmp_path):
    from scripts.predict import main
    source = tmp_path / "test.csv"
    source.write_text("ID,Franco\n1,ana\n", encoding="utf-8")
    paths = [tmp_path / f"m{i}.parquet" for i in range(3)]
    for path in paths:
        pq.write_table(pa.table(dict(ID=["1"], Franco=["ana"], Predicted=["انا"])), path)
    with pytest.raises(SystemExit):
        main(["--input", str(source), "--legacy-m124", "--from-parquet", *map(str, paths),
              "--word-selector", str(tmp_path)])
    with pytest.raises(SystemExit):
        main(["--input", str(source), "--checkpoint", str(tmp_path), "--word-selector", str(tmp_path)])
    with pytest.raises(SystemExit):                      # the ensemble's own M1 is the one checked
        main(["--input", str(source), "--ensemble", *[str(tmp_path)] * 4, "--word-selector", str(tmp_path),
              "--selector-m1", str(tmp_path)])
