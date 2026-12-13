"""Tests for F4 word features (Member 3): shapes, edge cases, vocabulary rules."""

from __future__ import annotations

import pytest

from src.features.word_features import (DENSE_FEATURES, LENGTH_NONE, NUM_DENSE, NUM_LENGTH_IDS, WORD_PAD,
                                        WORD_SPACE, WORD_UNK, WordVocab, batch_word_features, word_features,
                                        word_key)


def feat(dense_row, name):
    return dense_row[DENSE_FEATURES.index(name)]


def test_word_key_lowercases_and_strips_outer_punctuation_only():
    assert word_key("Ana,") == "ana"
    assert word_key('"7abibi!!"') == "7abibi"
    assert word_key("el-bet") == "el-bet"            # inner punctuation kept
    assert word_key("...") == "..."                  # all punctuation: kept as is


def test_word_vocab_min_freq_specials_order_and_roundtrip(tmp_path):
    v = WordVocab.from_texts(["ana w enta", "ana W", "Ana bet"], min_freq=2)
    assert v.words[:3] == ["<pad>", "<unk>", "<space>"]
    assert v.words[3:] == ["ana", "w"]               # frequency first (3 > 2), then spelling
    assert v.encode("ANA") == 3 and v.encode("bet") == WORD_UNK
    v.save(tmp_path / "vocab_words.json")
    back = WordVocab.load(tmp_path / "vocab_words.json")
    assert back.words == v.words and back.min_freq == 2
    with pytest.raises(ValueError):
        WordVocab({}, min_freq=0)


def test_word_vocab_from_train_chunks_streams_parquet(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    (tmp_path / "processed").mkdir()
    table = pa.table({"chunk_id": ["1_0", "1_1", "2_0"], "ID": [1, 1, 2], "k": [0, 1, 0],
                      "Franco_clean": ["ana mesh", "ana", "ana mesh 3arfa"], "Egyptian": ["x", "y", "z"]})
    pq.write_table(table, tmp_path / "processed" / "chunks_train.parquet", row_group_size=2)
    v = WordVocab.from_train_chunks(tmp_path, min_freq=2, log=None)
    assert v.words[3:] == ["ana", "mesh"] and v.metadata["texts"] == 3


def test_features_align_one_to_one_with_characters():
    v = WordVocab.from_texts(["ana ana"], min_freq=1)
    text = "ana  w 7aga?"
    ids, lengths, dense = word_features(text, v)
    assert len(ids) == len(lengths) == len(dense) == len(text)
    assert all(len(row) == NUM_DENSE for row in dense)
    assert ids[:3] == [3, 3, 3] and ids[3] == ids[4] == WORD_SPACE        # spaces are not in a word
    assert lengths[3] == LENGTH_NONE and feat(dense[3], "in_word") == 0.0
    seven = text.index("7")
    assert feat(dense[seven], "word_start") == 1.0 and feat(dense[seven], "char_is_digit") == 1.0
    assert feat(dense[seven], "word_has_digit") == 1.0
    assert feat(dense[seven], "word_digit_ratio") == pytest.approx(1 / 5)  # "7aga?" has 5 chars
    assert feat(dense[-1], "word_end") == 1.0 and feat(dense[-1], "last_word") == 1.0
    assert feat(dense[0], "first_word") == 1.0 and feat(dense[0], "word_pos_in_chunk") == 0.0
    assert feat(dense[-1], "word_pos_in_chunk") == 1.0
    assert all(0.0 <= x <= 1.0 for row in dense for x in row)


def test_clitic_flags_follow_member2_tokenizer_heuristic():
    v = WordVocab.from_texts([], min_freq=1)
    _, _, dense = word_features("wel7aga elbet welcome", v)
    w = dense[0]                                   # "wel7aga" -> w + el + 7aga
    assert feat(w, "clitic_w") == 1.0 and feat(w, "clitic_el") == 1.0
    assert [feat(dense[i], "char_in_clitic") for i in range(4)] == [1.0, 1.0, 1.0, 0.0]
    elbet = dense[len("wel7aga ")]
    assert feat(elbet, "clitic_el") == 1.0 and feat(elbet, "clitic_w") == 0.0
    welcome = dense[len("wel7aga elbet ")]          # English word: no false split
    assert feat(welcome, "clitic_w") == 0.0 and feat(welcome, "clitic_el") == 0.0


def test_edge_cases_empty_spaces_and_one_256_char_word():
    v = WordVocab.from_texts([], min_freq=1)
    assert word_features("", v) == ([], [], [])
    ids, lengths, _ = word_features("   ", v)
    assert ids == [WORD_SPACE] * 3 and lengths == [LENGTH_NONE] * 3
    word = "a" * 256
    ids, lengths, dense = word_features(word, v)
    assert set(ids) == {WORD_UNK} and set(lengths) == {NUM_LENGTH_IDS - 1}     # 13+ bucket
    assert feat(dense[0], "pos_in_word") == 0.0 and feat(dense[-1], "pos_in_word") == 1.0
    _, short, _ = word_features("w ana", v)
    assert short[0] == 2 and short[2] == 4          # lengths 1 and 3 -> IDs 2 and 4


def test_batch_features_pad_to_source_width():
    torch = pytest.importorskip("torch")
    v = WordVocab.from_texts(["ana"], min_freq=1)
    word_ids, length_ids, dense = batch_word_features(["ana", "ana bet"], v, width=9)
    assert word_ids.shape == (2, 9) and dense.shape == (2, 9, NUM_DENSE) and dense.dtype == torch.float32
    assert word_ids[0, 3:].tolist() == [WORD_PAD] * 6 and length_ids[0, 3:].tolist() == [0] * 6
    assert word_ids[1, :3].tolist() == [3, 3, 3] and word_ids[1, 4:7].tolist() == [WORD_UNK] * 3
    with pytest.raises(ValueError, match="does not fit"):
        batch_word_features(["toolong"], v, width=3)


# ---------------------------------------------------------------------------
# F5 char-to-word encoder
# ---------------------------------------------------------------------------

def test_char2word_word_map_and_vectors_shared_inside_a_word():
    torch = pytest.importorskip("torch")
    from src.features.char2word import Char2WordEncoder, word_index_map

    starts, lengths, positions = word_index_map(["ana  7aga", "w"], 10, max_word_len=3)
    assert starts.tolist() == [[0, 0], [0, 5], [1, 0]] and lengths.tolist() == [3, 3, 1]   # 7aga cut to 3
    assert positions[0].tolist() == [1, 1, 1, 0, 0, 2, 2, 2, 2, 0] and positions[1, 1:].sum() == 0
    torch.manual_seed(0)
    enc = Char2WordEncoder(20, char_dim=4, filters=5, output_dim=6)
    src = torch.tensor([[5, 6, 5, 3, 3, 7, 5, 8, 5, 0], [9, 0, 0, 0, 0, 0, 0, 0, 0, 0]])
    out = enc(src, ["ana  7aga", "w"])
    assert out.shape == (2, 10, 6)
    assert torch.equal(out[0, 0], out[0, 2]) and torch.equal(out[0, 5], out[0, 8])   # one vector per word
    assert out[0, 3].abs().sum() == 0 and out[1, 1:].abs().sum() == 0                # spaces / padding
    assert not torch.equal(out[0, 0], out[0, 5])
    out.sum().backward()
    assert enc.embedding.weight.grad is not None and enc.convs[0].weight.grad is not None


def test_char2word_ignores_padding_and_handles_no_words():
    torch = pytest.importorskip("torch")
    from src.features.char2word import Char2WordEncoder

    torch.manual_seed(0)
    enc = Char2WordEncoder(20, char_dim=4, filters=5, output_dim=6).eval()
    short = enc(torch.tensor([[5, 6, 0, 0]]), ["ab"])[0, 0]
    in_longer_batch = enc(torch.tensor([[5, 6, 0, 0, 0, 0], [5, 6, 7, 8, 9, 10]]), ["ab", "abcdef"])[0, 0]
    assert torch.allclose(short, in_longer_batch, atol=1e-6)        # padding never changes a word's vector
    assert enc(torch.tensor([[3, 3]]), ["  "]).abs().sum() == 0
