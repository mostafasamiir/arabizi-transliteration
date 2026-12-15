"""Reference-free screening rules must respect alignment, votes and source layout."""
from scripts.screen_m3_ensembles import guard_options, variants, weighted_line
from src.inference.consensus import guarded_vote


def test_strict_majority_and_weighted_ties():
    lines = ("ab", "axb", "axb", "ab")
    assert weighted_line(lines, (1, 1, 1, 1)) == "ab"
    assert weighted_line(lines, (1, 2, 1, 1)) == "axb"
    assert weighted_line(lines, (2, 2, 1, 1)) == "ab"
    assert weighted_line(("abc", "ac", "ac", "ac"), (1, 1, 1, 1)) == "ac"
    assert weighted_line(("abc", "", "", ""), (1, 1, 1, 1)) == "abc"


def test_screen_matches_production_guard():
    outputs = dict(zip("1234GH", ["ax", "ab", "ax", "ay", "ab", "ax"]))
    raw = dict(variants("ab", outputs, 7))
    opts = guard_options("231", raw["231"], outputs, [True])
    assert opts["231_plain"] == "ax"
    assert opts["231_3"] == guarded_vote("ab", ["ab", "ax", "ax"]) == "ab"
    assert raw["2341_favor3"] == "ax"
    assert raw["2341_equal"] == "ab"
    assert raw["GH41_favor3"] == "ax"
    assert guard_options("241", raw["241"], outputs, [True]) == {"241": raw["241"]}


def test_invalid_anchor_cannot_override_valid_layout():
    outputs = dict.fromkeys("1234GH", "a\n\nb")
    outputs["2"] = "ab"
    raw = dict(variants("a\n\nb", outputs, 7))
    for key in ("231", "2341_favor3"):
        opts = guard_options(key, raw[key], outputs, [True, False, True])
        assert set(opts.values()) == {"a\n\nb"}
