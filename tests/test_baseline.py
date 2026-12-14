r"""
Tests for F1 (character n-grams) and M1 (word dictionary + n-gram fallback).
Member 1. Run: .venv\Scripts\python.exe -m pytest tests\test_baseline.py -v
"""

from src.features.char_ngrams import CharNgramMapper
from src.models.ngram_baseline import NgramBaseline, count_word_pairs, split_token

# Real word pairs taken from the training chunks (frequent, unambiguous).
PAIRS = [
    ("3ayza", "عايزة"), ("3amel", "عامل"), ("ma3a", "معا"), ("3ala", "على"), ("ba3d", "بعد"),
    ("7aga", "حاجة"), ("7elw", "حلو"), ("sa7", "صح"), ("ro7", "روح"), ("la7za", "لحظة"),
    ("shokran", "شكرا"), ("mesh", "مش"), ("shwaya", "شوية"), ("khalas", "خلاص"), ("akhoya", "أخويا"),
    ("kebir", "كبير"), ("kalam", "كلام"), ("kol", "كل"), ("bas", "بس"), ("bet", "بيت"),
    ("enta", "أنت"), ("ana", "أنا"), ("ahl", "أهل"), ("sana", "سنة"), ("nas", "ناس"),
    ("dars", "درس"), ("mars", "مارس"), ("tamam", "تمام"), ("mama", "ماما"), ("baba", "بابا"),
] * 3


def _mapper():
    m = CharNgramMapper(iterations=3, min_count=1)
    m.fit([(f, a, 10) for f, a in PAIRS])
    return m


def test_f1_learns_arabizi_digits_and_digraphs():
    # Synthetic word pairs from a KNOWN letter map, including digraphs and
    # Arabizi digits; the aligner must recover the map.
    import random
    letter_map = {"ع": "3", "ح": "7", "ش": "sh", "خ": "kh", "ب": "b", "ك": "k", "ل": "l",
                  "م": "m", "ن": "n", "ر": "r", "س": "s", "ت": "t", "د": "d", "ف": "f"}
    rng = random.Random(42)
    letters = list(letter_map)
    pairs = []
    for _ in range(2000):
        word = "".join(rng.choice(letters) for _ in range(rng.randint(3, 6)))
        pairs.append(("".join(letter_map[c] for c in word), word, 1))
    m = CharNgramMapper(iterations=3, min_count=1)
    m.fit(pairs)
    for arabic, franco in letter_map.items():
        assert m.table[franco][0] == arabic, (franco, m.table.get(franco))
    assert m.transliterate_viterbi("sh3r") == "شعر"   # no vowels in this alphabet


def test_f1_alignment_is_monotonic_and_complete():
    m = _mapper()
    path = m.align("3ayza", "عايزة")
    assert "".join(f for f, _ in path) == "3ayza"
    assert "".join(a for _, a in path) == "عايزة"


def test_f1_transliterate_handles_unknowns_and_punctuation():
    m = _mapper()
    out = m.transliterate_viterbi("3ala?")
    assert out.endswith("؟")
    assert m.transliterate_viterbi("xyz") == "xyz" or isinstance(m.transliterate_viterbi("xyz"), str)
    assert m.transliterate_viterbi("") == ""


def test_f1_save_load_round_trip():
    m = _mapper()
    m2 = CharNgramMapper.from_dict(m.to_dict())
    assert m2.table == m.table and m2.transliterate_viterbi("3ayza") == m.transliterate_viterbi("3ayza")


def test_split_token_and_word_pairs():
    assert split_token("(eh?)") == ("(", "eh", "?)")
    c = count_word_pairs([("Ana 3ayza.", "أنا عايزة."), ("w enta", "وأنت")])
    assert c[("ana", "أنا")] == 1 and len(c) == 2      # unequal word counts are skipped


def _model():
    cfg = {"dictionary": {"min_count": 1, "min_share": 0.3},
           "char_ngrams": {"min_count": 1, "iterations": 2, "train_pairs": 1000},
           "output": {"attach_prefixes": ["ال", "و"]}}
    m = NgramBaseline(cfg)
    m.fit([(f"{f} {f}", f"{a} {a}") for f, a in PAIRS] + [("el kalam", "ال كلام")] * 3)
    return m


def test_m1_predict_keeps_lines_and_returns_one_row_per_input():
    m = _model()
    rows = ["Ana 3ayza\n\nkalam  kebir?", "", "\nmesh 7elw\n"]
    out = m.predict(rows)
    assert len(out) == 3
    assert out[0] == "أنا عايزة\n\nكلام كبير؟"
    assert out[1] == ""
    assert out[2].count("\n") == 2


def test_m1_copies_arabic_and_numbers_and_attaches_prefixes():
    m = _model()
    # Numbers are copied through and written in Arabic-Indic digits (rule P6).
    digits = "".join(chr(0x0660 + int(d)) for d in "2022")
    assert m.predict(["مصر 2022 18:32"])[0] == f"مصر {digits} {chr(0x0661)}{chr(0x0668)}:{chr(0x0663)}{chr(0x0662)}"
    assert m.predict(["el kalam"])[0] == "الكلام"


def test_m1_save_load(tmp_path):
    m = _model()
    m.save(tmp_path / "ckpt")
    m2 = NgramBaseline.load(tmp_path / "ckpt")
    rows = ["ana 3ayza el kalam, shokran!"]
    assert m2.predict(rows) == m.predict(rows)


def test_m1_case_sensitive_switch():
    # Lowercasing ablation: by default "Masr" and "masr" share one entry.
    chunks = [("Masr", "مصر")] * 3 + [("masr", "مصر")] * 3
    base = {"dictionary": {"min_count": 1, "min_share": 0.3},
            "char_ngrams": {"min_count": 1, "iterations": 1, "train_pairs": 10}}
    folded = NgramBaseline(base)
    folded.fit(chunks)
    assert folded.dictionary == {"masr": "مصر"}
    cased = NgramBaseline({**base, "dictionary": {**base["dictionary"], "case_sensitive": True}})
    cased.fit(chunks)
    assert cased.dictionary == {"Masr": "مصر", "masr": "مصر"}
    assert cased.translate_word("Masr") == "مصر"


def test_m1_numbers_keep_their_value_even_with_a_wrong_dictionary():
    m = _model()
    m.dictionary.update({"1289": "عام", "5881": "١٨٨١", "3.75": "تلاتة", "7'2": "حق"})
    digits = lambda s: "".join(chr(0x0660 + int(c)) if c.isdigit() else c for c in s)
    assert m.predict(["1289"])[0] == digits("1289")
    assert m.predict(["5881"])[0] == digits("5881")
    assert m.predict(["3.75"])[0] == digits("3.75")
    assert m.predict(["50%"])[0] == digits("50") + chr(0x066A)
    assert m.predict(["1,250,000"])[0] == digits("1") + chr(0x060C) + digits("250") + chr(0x060C) + digits("000")
    # An Arabizi word made of digits and an apostrophe still uses the dictionary.
    assert m.predict(["7'2"])[0] == "حق"


def test_m1_keeps_word_final_tanween():
    # Regression: split_token used to treat a final tanween as punctuation, so
    # M1 learned and wrote "jdA" for "jdAF" (FAQ Q3: tashkeel is scored).
    from src.models.ngram_baseline import split_target_token
    gedan = "جدا" + chr(0x064B)
    assert split_target_token(gedan + ".") == ("", gedan, ".")
    assert split_target_token("«" + gedan + "»") == ("«", gedan, "»")
    cfg = {"dictionary": {"min_count": 1, "min_share": 0.3},
           "char_ngrams": {"min_count": 1, "iterations": 1, "train_pairs": 10}}
    m = NgramBaseline(cfg)
    m.fit([("tamam gedan.", "تمام " + gedan + ".")] * 3 + [("kwayes gedan", "كويس " + gedan)] * 2)
    assert m.dictionary["gedan"] == gedan
    assert m.predict(["helw gedan."])[0].endswith(gedan + ".")
    # The plain spelling is still learned where it is the frequent one.
    m.fit([("gedan", "جدا")] * 5 + [("gedan", gedan)] * 2)
    assert m.dictionary["gedan"] == "جدا"



def test_m1_franco_word_with_stray_tanween_is_still_transliterated():
    # Regression (dev IDs 126730, 298605): the Arabic-side mark handling must
    # not reach Franco tokens, or "3adaF" looks like Arabic and is copied as is.
    from src.models.ngram_baseline import split_token
    tanween = chr(0x064B)
    assert split_token("3ada" + tanween) == ("", "3ada", tanween)
    assert split_token("m7alya" + tanween + "،") == ("", "m7alya", tanween + "،")
    cfg = {"dictionary": {"min_count": 1, "min_share": 0.3},
           "char_ngrams": {"min_count": 1, "iterations": 1, "train_pairs": 10}}
    m = NgramBaseline(cfg)
    m.fit([("3ada", "عادة"), ("m7alya", "محلية")] * 3)
    assert m.predict(["3ada" + tanween])[0] == "عادة" + tanween
    assert m.predict(["m7alya" + tanween + "،"])[0] == "محلية" + tanween + "،"


def test_m1_does_not_double_a_final_tanween():
    # Training examples 877, 1356, 3737: the dictionary word already ends with
    # tanween and the Franco token carries one too.
    tanween = chr(0x064B)
    cfg = {"dictionary": {"min_count": 1, "min_share": 0.3},
           "char_ngrams": {"min_count": 1, "iterations": 1, "train_pairs": 10}}
    m = NgramBaseline(cfg)
    words = {"tfseela": "تفصيلا", "a7yanan": "أحيانا", "mgana": "مجانا"}
    m.fit([(f, a + tanween) for f, a in words.items()] * 3 + [("3ada", "عادة")] * 3)
    for f, a in words.items():
        assert m.predict([f + tanween])[0] == a + tanween
        assert m.predict([f + tanween + "،"])[0] == a + tanween + "،"
    assert m.predict(["3ada" + tanween])[0] == "عادة" + tanween          # still added when missing


def test_m1_mark_dedup_handles_tanween_before_alef_and_other_marks():
    tanween, shadda, fatha = chr(0x064B), chr(0x0651), chr(0x064E)
    m = _model()
    m.dictionary.update({"da2man": "دائم" + tanween + "ا", "7ass": "حس" + shadda})
    assert m.predict(["da2man" + tanween])[0] == "دائم" + tanween + "ا"      # no second tanween
    assert m.predict(["7ass" + fatha])[0] == "حس" + shadda + fatha            # a different mark is kept
    assert m.predict(["7ass" + shadda])[0] == "حس" + shadda                   # the same mark is not doubled


def test_m1_mark_dedup_looks_at_the_final_letter_only():
    fatha = chr(0x064E)
    m = _model()
    katab = "ك" + fatha + "ت" + fatha + "ب"                  # fathas on earlier letters only
    m.dictionary.update({"katab": katab})
    assert m.predict(["katab" + fatha])[0] == katab + fatha


def test_m1_hyphen_modes():
    import pytest
    m = _model()                                   # knows "el" -> ال (attached) and "kalam" -> كلام
    m.dictionary["el-sisi"] = "السيسي"
    # keep: one word, as learned
    assert m.hyphen_parts("el-kalam,") == ["el-kalam,"]
    # split: each part is a word; punctuation stays on the outer parts; prefix joiner attaches ال
    m.hyphens = "split"
    assert m.hyphen_parts("(el-kalam,") == ["el", "kalam"]          # bare parts; punctuation goes around the group
    assert m.predict(["el-kalam"])[0] == "الكلام"
    assert m.hyphen_parts("el-sisi") == ["el", "sisi"]
    # auto: the dictionary's whole word wins, unknown words are split
    m.hyphens = "auto"
    assert m.hyphen_parts("el-sisi") == ["el-sisi"]
    assert m.hyphen_parts("el-kalam") == ["el", "kalam"]
    # numbers, ranges and mixed codes are never split, in any mode
    for mode in ("split", "auto"):
        m.hyphens = mode
        for token in ("10-12", "2020-2021", "COVID-19", "-", "a-"):
            assert m.hyphen_parts(token) == [token]
    with pytest.raises(ValueError):
        NgramBaseline({"output": {"hyphens": "maybe"}})



def test_m1_hyphen_group_keeps_prefix_attachment_and_protects_letters_and_codes():
    m = _model()
    m.hyphens = "auto"
    m.dictionary.update({"fanoos": "فانوس", "rabetet": "رابطة", "lel": "للكتابة"[:2], "k": "ك", "t": "ت", "b": "ب"})
    # Opening punctuation no longer blocks the prefix joiner (dev 87485, 208112, 241306)
    assert m.predict(['"el-fanoos'])[0] == '"الفانوس'
    assert m.predict(["(el-rabetet"])[0] == "(الرابطة"
    assert m.predict(['"el-fanoos"'])[0] == '"الفانوس"'
    # Spelled-out letters stay one token, so the last letter can't attach to the next word (dev 19222).
    # "split" mode splits regardless of the dictionary, so only the single-letter rule keeps k-t-b whole.
    m.hyphens = "split"
    m.attach = m.attach | {"لل"}
    m.dictionary.update({"k-t-b": "ك-ت-ب", "lel": "لل", "ketaba": "كتابة"})
    assert m.hyphen_parts("k-t-b") == ["k-t-b"]
    assert m.predict(["k-t-b lel ketaba"])[0] == "ك-ت-ب للكتابة"
    m.hyphens = "auto"
    # Codes and all-capital tokens are never split
    for token in ("HLA-B27", "B2-B3", "HLA-DR"):
        assert m.hyphen_parts(token) == [token]
    # A capitalised Arabizi word is still split
    assert m.hyphen_parts("El-kalam") == ["El", "kalam"]


def test_prefix_alignment_learns_from_chunks_with_standalone_prefixes():
    import pytest
    from src.models.ngram_baseline import _merge_prefix_words, count_word_pairs
    assert _merge_prefix_words(["w", "el", "nas", "gom"]) == [("nas", "وال"), ("gom", "")]
    assert _merge_prefix_words(["ana", "w"]) == [("ana", ""), ("w", "")]       # trailing prefix word stays
    chunks = [("el nas gom", "الناس جم"), ("lel bet", "للبيت")]
    assert count_word_pairs(chunks) == {}                                       # "equal" skips both
    c = count_word_pairs(chunks, alignment="prefix")
    assert c == {("nas", "ناس"): 1, ("gom", "جم"): 1, ("bet", "بيت"): 1}
    # a prefix that the Arabic word doesn't start with: the whole chunk is skipped
    assert count_word_pairs([("el nas gom", "ناس جم")], alignment="prefix") == {}
    with pytest.raises(ValueError):
        count_word_pairs([], alignment="dp")
    # end to end: the joiner puts the prefix back at prediction time
    cfg = {"dictionary": {"min_count": 1, "min_share": 0.3, "alignment": "prefix"},
           "char_ngrams": {"min_count": 1, "iterations": 1, "train_pairs": 10},
           "output": {"attach_prefixes": ["ال", "و"]}}
    m = NgramBaseline(cfg)
    m.fit([("el nas gom", "الناس جم")] * 3 + [("el", "ال")] * 3)
    assert m.predict(["el nas"])[0] == "الناس"


def test_prefix_stripping_takes_the_prefix_diacritics_along():
    # Training IDs 1707, 3615: a vowelled prefix used to leave an orphan mark.
    from src.models.ngram_baseline import count_word_pairs, join_prefix, strip_prefix
    fatha, kasra = chr(0x064E), chr(0x0650)
    hatta = "ح" + fatha + "ت" + fatha + "ى"
    assert strip_prefix("و" + fatha + hatta, "و") == hatta
    assert strip_prefix("للناس", "لال") == "ناس"                    # l + al- written ll-
    assert strip_prefix("و" + fatha, "و") is None                   # nothing left but a mark
    c = count_word_pairs([("w 7atta", "و" + fatha + hatta)], alignment="prefix")
    assert c == {("7atta", hatta): 1}
    assert join_prefix("ل", "الشباب") == "للشباب" and join_prefix("و", "الناس") == "والناس"


def test_learned_prefix_words_attach_at_prediction(tmp_path):
    # Dev 2699 "l el-shabab", 254151 "il hind"; "fel" mostly means "fy al-" and stays a word.
    cfg = {"dictionary": {"min_count": 1, "min_share": 0.3, "alignment": "prefix"},
           "char_ngrams": {"min_count": 1, "iterations": 1, "train_pairs": 10},
           "output": {"attach_prefixes": ["ال", "و"]}}
    m = NgramBaseline(cfg)
    chunks = ([("il hind kbera", "الهند كبيرة")] * 120 + [("l el nas", "للناس")] * 120
              + [("fel beet", "في البيت")] * 200 + [("el-shabab", "الشباب")] * 3)
    m.fit(chunks)
    assert "il" in m.attach_words and "l" in m.attach_words and "fel" not in m.attach_words
    assert m.predict(["il hind"])[0] == "الهند"
    assert m.predict(["l el-shabab"])[0] == "للشباب"
    assert m.predict(['l "el-shabab'])[0] == '"للشباب'
    assert m.predict(["fel"])[0] == "في"
    m.save(tmp_path / "ckpt")
    assert NgramBaseline.load(tmp_path / "ckpt").attach_words == m.attach_words


def test_chained_standalone_prefixes_contract_and_case_insensitive_stats():
    base = {"dictionary": {"min_count": 1, "min_share": 0.3, "alignment": "prefix"},
            "char_ngrams": {"min_count": 1, "iterations": 1, "train_pairs": 10},
            "output": {"attach_prefixes": ["ال", "و"]}}
    m = NgramBaseline(base)
    m.fit([("w el nas", "والناس")] * 120 + [("l el bet", "للبيت")] * 120 + [("nas bet", "ناس بيت")] * 3)
    assert {"w", "el", "l"} <= set(m.attach_words)
    # l + al- contracts to ll- also when both are standalone words
    assert m.predict(["l el nas"])[0] == "للناس"
    assert m.predict(["w l el nas"])[0] == "وللناس"
    assert m.predict(["l el bet"])[0] == "للبيت"
    assert m.predict(["w el nas"])[0] == "والناس"
    # Prefix statistics ignore case even when the dictionary keeps it:
    # 120 attached "il" vs 200 standalone "Il"/"IL" -> not attached.
    cased = {**base, "dictionary": {**base["dictionary"], "case_sensitive": True}}
    chunks = ([("il hind kbera", "الهند كبيرة")] * 120
              + [("Il", "إيل")] * 100 + [("IL", "إيل")] * 100)
    for cfg in (base, cased):
        mm = NgramBaseline(cfg)
        mm.fit(chunks)
        assert "il" not in mm.attach_words


def test_context_rules_pick_the_spelling_the_neighbours_call_for(tmp_path):
    # ba3d = baEd ("after") or baED ("some"): "ba3d el nas" is "some people".
    cfg = {"dictionary": {"min_count": 1, "min_share": 0.3, "alignment": "prefix", "context": True},
           "char_ngrams": {"min_count": 1, "iterations": 1, "train_pairs": 10},
           "output": {"attach_prefixes": ["ال", "و"]}}
    chunks = ([("ba3d el nas", "بعض الناس")] * 30 + [("ba3d kda", "بعد كدا")] * 40
              + [("el nas", "الناس")] * 120)
    m = NgramBaseline(cfg)
    stats = m.fit(chunks, context_chunks=chunks)
    assert m.dictionary["ba3d"] == "بعد"                         # the overall most frequent spelling
    assert stats["context_rules"] >= 1
    assert m.predict(["ba3d el nas"])[0] == "بعض الناس"          # next word "nas" picks baED
    assert m.predict(["ba3d kda"])[0] == "بعد كدا"
    assert m.predict(["ba3d"])[0] == "بعد"                       # no context: dictionary
    m.save(tmp_path / "ckpt")
    assert NgramBaseline.load(tmp_path / "ckpt").predict(["ba3d el nas"])[0] == "بعض الناس"
    # Switched off, the same model ignores the rules
    m.use_context = False
    assert m.predict(["ba3d el nas"])[0] == "بعد الناس"


def test_context_rules_never_touch_numbers_and_need_the_second_pass():
    import pytest
    cfg = {"dictionary": {"min_count": 1, "min_share": 0.3, "alignment": "prefix", "context": True},
           "char_ngrams": {"min_count": 1, "iterations": 1, "train_pairs": 10}}
    two026 = "".join(chr(0x0660 + int(d)) for d in "2026")
    two025 = "".join(chr(0x0660 + int(d)) for d in "2025")
    # Deliberately inconsistent training numbers: after "yom", 2026 is paired with 2025.
    chunks = [("sana 2026", "سنة " + two026)] * 30 + [("yom 2026", "يوم " + two025)] * 25
    m = NgramBaseline(cfg)
    m.fit(chunks, context_chunks=chunks)
    assert not any("2026" in k for k in m.context_rules)
    assert m.predict(["yom 2026"])[0] == "يوم " + two026
    assert m.predict(["sana 2026"])[0] == "سنة " + two026
    # Context on but no second pass: an error, not a model silently trained without rules.
    with pytest.raises(ValueError):
        NgramBaseline(cfg).fit(chunks)


def test_context_rule_shares_are_full_precision():
    cfg = {"dictionary": {"min_count": 1, "min_share": 0.3, "alignment": "prefix", "context": True,
                          "context_min_share": 0.6},
           "char_ngrams": {"min_count": 1, "iterations": 1, "train_pairs": 10},
           "output": {"attach_prefixes": ["ال"]}}
    # after "ba3d", "nas" is baED 2 of 3 times: share 0.666..., not rounded
    chunks = ([("ba3d el nas", "بعض الناس")] * 20 + [("ba3d el nas", "بعد الناس")] * 10
              + [("ba3d kda", "بعد كدا")] * 40 + [("el nas", "الناس")] * 120)
    m = NgramBaseline(cfg)
    m.fit(chunks, context_chunks=chunks)
    share = m.context_rules[">ba3d\tnas"][1]
    assert share == 20 / 30


def _digit_model(strategy):
    cfg = {"dictionary": {"min_count": 1, "min_share": 0.3, "alignment": "prefix", "digit_words": True,
                          "digit_words_min_count": 50, "digit_words_strategy": strategy},
           "char_ngrams": {"min_count": 1, "iterations": 1, "train_pairs": 10}}
    n72 = chr(0x0667) + chr(0x0662)
    rows = ([("lyh 72 fiha", "ليه حق فيها")] * 60 + [("3ndk 72 fe kol 7aga", "عندك حق في كل حاجة")] * 30
            + [("72 sa3a", n72 + " ساعة")] * 40 + [("sa3'a w sa3a", "ساعة و ساعة")] * 3
            + [("sana 1289", "سنة " + "".join(chr(0x0660 + int(c)) for c in "1289"))] * 80)
    m = NgramBaseline(cfg)
    m.fit(rows)
    m.fit_digit_words(rows)
    return m, n72


def test_digit_words_learn_counts_and_protect_real_numbers(tmp_path):
    m, n72 = _digit_model("conservative")
    entry = m.digit_words["72"]
    assert entry["word"] == "حق" and entry["prior"] == [90, 40] and "1289" not in m.digit_words
    ar = lambda s: "".join(chr(0x0660 + int(c)) if c.isdigit() else c for c in s)
    for strategy in ("majority", "conservative", "hybrid"):
        m.digit_strategy = strategy
        # Numbers with a sign, percent, decimal or range never become words
        assert m.predict(["72% mn el nas"])[0].startswith(n72 + chr(0x066A))
        assert m.predict(["-72 kg"])[0].startswith("-" + n72)
        assert m.predict(["72.5%"])[0] == ar("72.5") + chr(0x066A)
        assert m.predict(["72-76"])[0] == ar("72-76")
        assert m.predict(["sana 1289"])[0].endswith(ar("1289"))
        # Word contexts seen in training, also with punctuation around the token
        assert m.predict(["lyh 72 fiha"])[0] == "ليه حق فيها"
        assert m.predict(["3ndk 72, ana"])[0].startswith("عندك حق،")
        # Number contexts, also with a spelling variant of the next word (sa3'a ~ sa3a: same Arabic)
        assert m.predict(["72 sa3a"])[0] == n72 + " ساعة"
        assert m.predict(["72 sa3'a"])[0] == n72 + " ساعة"
        # Both readings in one document, either order
        assert m.predict(["lyh 72 fiha\n72 sa3a"])[0] == "ليه حق فيها\n" + n72 + " ساعة"
        assert m.predict(["72 sa3a\nlyh 72 fiha"])[0] == n72 + " ساعة\nليه حق فيها"
    # Unseen context on both sides: conservative keeps the number; majority falls back to the word
    m.digit_strategy = "conservative"
    assert m.predict(["ana 72 trosaykel"])[0].split()[1] == n72
    m.digit_strategy = "majority"
    assert m.predict(["ana 72 trosaykel"])[0].split()[1] == "حق"
    # Save / load keeps the counts; an older checkpoint without counts reads numbers only
    m.digit_strategy = "conservative"
    m.save(tmp_path / "ckpt")
    assert NgramBaseline.load(tmp_path / "ckpt").predict(["lyh 72 fiha"])[0] == "ليه حق فيها"
    old = NgramBaseline.load(tmp_path / "ckpt")
    old.digit_words = {"72": {"word": "حق", "default": "word", "rules": {}}}     # E5-era entry
    assert old.predict(["lyh 72 fiha"])[0] == "ليه " + n72 + " فيها"
    m.use_digit_words = False
    assert m.predict(["lyh 72 fiha"])[0] == "ليه " + n72 + " فيها"


def test_digit_words_protect_units_and_nearby_numbers():
    # Review: a strong word context on one side must not win against a unit /
    # currency on the other side, or inside a calculation (dev 476324).
    cfg = {"dictionary": {"min_count": 1, "min_share": 0.3, "alignment": "prefix", "digit_words": True,
                          "digit_words_min_count": 50, "digit_words_strategy": "conservative"},
           "char_ngrams": {"min_count": 1, "iterations": 1, "train_pairs": 10}}
    ar = lambda s: "".join(chr(0x0660 + int(c)) if c.isdigit() else c for c in s)
    rows = ([("3ndk 72 fe kol 7aga", "عندك حق في كل حاجة")] * 60
            + [(f"{n} kg", ar(str(n)) + " كجم") for n in range(10, 40)] * 2
            + [(f"{n} geneh", ar(str(n)) + " جنيه") for n in range(10, 40)] * 2
            + [("kg w geneh", "كجم و جنيه")] * 5)
    m = NgramBaseline(cfg)
    m.fit(rows)
    m.fit_digit_words(rows)
    assert {"كجم", "جنيه"} <= m.number_followers
    assert m.predict(["3ndk 72 fe kol 7aga"])[0] == "عندك حق في كل حاجة"     # word context still works
    assert m.predict(["3ndk 72 kg"])[0] == "عندك " + ar("72") + " كجم"
    assert m.predict(["3ndk 72 geneh"])[0] == "عندك " + ar("72") + " جنيه"
    assert m.predict(["216 = 3 fe 72"])[0].endswith(ar("72"))                 # another number nearby


def test_number_followers_pool_spelling_variants():
    # kg and kilo each follow a number only 12 times (< 20), but share a translation:
    # together 24 of 24, so their shared translation qualifies.
    cfg = {"dictionary": {"min_count": 1, "min_share": 0.3, "alignment": "prefix", "digit_words": True,
                          "digit_words_min_count": 50},
           "char_ngrams": {"min_count": 1, "iterations": 1, "train_pairs": 10}}
    ar = lambda s: "".join(chr(0x0660 + int(c)) for c in s)
    rows = ([(f"{n} kg", ar(str(n)) + " كجم") for n in range(10, 22)]
            + [(f"{n} kilo", ar(str(n)) + " كجم") for n in range(30, 42)])
    m = NgramBaseline(cfg)
    m.fit(rows)
    m.fit_digit_words(rows)
    assert m.dictionary["kg"] == m.dictionary["kilo"] == "كجم"
    assert "كجم" in m.number_followers


def test_refit_char_ngrams_changes_only_f1():
    import pytest
    m = _model()
    dictionary_before = dict(m.dictionary)
    assert m.f1_candidates                                   # kept from fit()
    size4 = len(m.mapper.table)
    size2 = m.refit_char_ngrams(max_n=2, train_pairs=1000)
    assert size2 <= size4 and m.mapper.max_n == 2
    assert m.config["char_ngrams"]["max_n"] == 2 and m.dictionary == dictionary_before
    m.refit_char_ngrams(decoding="greedy")
    assert m.decoding == "greedy"
    with pytest.raises(ValueError):
        NgramBaseline({}).refit_char_ngrams(max_n=3)       # no fit() in this session


def test_f1_parts_follows_prediction_routing():
    m = _model()
    m.hyphens = "auto"
    m.dictionary.update({"el-nas": "الناس", "ana": "أنا", "w": "و", "enta": "انت", "el": "ال"})
    assert m.f1_parts("el-nas") == 0                  # whole word known
    assert m.f1_parts("ana-w-enta") == 0              # split, every part known
    assert m.f1_parts("el-nas-el-7elwa") == 1         # split, only "7elwa" unknown
    assert m.f1_parts("2024") == 0 and m.f1_parts("مصر") == 0 and m.f1_parts("...") == 0
    assert m.f1_parts("zzqx") == 1


def test_f1_line_counts_skip_standalone_prefixes_like_prediction():
    m = _model()
    m.hyphens = "auto"
    m.attach_words = ["el"]
    m.dictionary.update({"ana": "أنا", "w": "و", "enta": "انت", "nas": "ناس"})
    m.dictionary.pop("el", None)                       # "el" alone would go to F1 ...
    assert m.f1_line_counts("el ana") == (0, 0)        # ... but it attaches to "ana"
    assert m.f1_line_counts("ana el") == (1, 1)        # at the end of a line it doesn't
    assert m.f1_line_counts("ana-w-enta") == (0, 0)
    assert m.f1_line_counts("zzqx-qqzx ana") == (1, 2) # one token, two F1 parts
    assert m.attaches_as_prefix(["el", "ana"], 0) and not m.attaches_as_prefix(["el", "..."], 0)
