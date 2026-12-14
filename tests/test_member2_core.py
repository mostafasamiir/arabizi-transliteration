from pathlib import Path
import csv
import json

import pytest

from src.features.vocab import CharVocab, SPECIAL_TOKENS
from src.preprocessing.tokenizer import (
    detokenize_chars,
    tokenize_chars,
    tokenize_word_spans,
    tokenize_words,
)


def test_character_tokenizer_is_lossless_for_transliteration_symbols():
    text = "Ana 3ayza 7aga?\nأَ 😊 e\u0301"
    assert detokenize_chars(tokenize_chars(text)) == text
    assert tokenize_chars("😊") == ["😊"]
    with pytest.raises(TypeError):
        tokenize_chars(None)


def test_word_tokenizer_preserves_offsets_and_optional_clitics():
    text = "wel2amar, welcome b2estekhdam"
    plain = tokenize_word_spans(text)
    assert [word.text for word in plain] == ["wel2amar,", "welcome", "b2estekhdam"]
    assert all(text[word.start:word.end] == word.text for word in plain)
    split = tokenize_word_spans(text, split_clitics=True)
    assert [word.text for word in split] == ["w", "el", "2amar,", "welcome", "b", "2estekhdam"]
    assert tokenize_words("ana enta") == ["ana", "enta"]


def test_multiline_sample_fixture_alignment_and_row_reconstruction(tmp_path):
    from src.preprocessing.chunker import align_row, join_row, split_row
    from src.preprocessing.reader import read_batches

    # Short verbatim-style excerpts from the supplied sample, kept strictly
    # as a parser/alignment fixture (never used to fit features or train).
    sample_rows = [
        (1, "n2l w t7weel el ta2a\nby7sl n2l el ta2a",
         "نقل وتحويل الطاقة\nبيحصل نقل الطاقة"),
        (2, "- Entesal Elshabkeya\n- Tamazok Elshabkeya",
         "اعتلال الشبكية السكري الانتشاري"),
        (3, "kayyas el-gowa el-dawaweya el-sakna\n\nkayyas el-gowa el-dawaweya el-mot7araka",
         "قياس القوى الداوراية الساكنة\nقياس القوى الداوراية المتحركة"),
    ]
    path = tmp_path / "sample.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ID", "Franco", "Egyptian"])
        writer.writerows(sample_rows)
    batches = list(read_batches(path))
    assert len(batches) == 1 and batches[0].ids == [1, 2, 3]
    assert batches[0].franco[0] == sample_rows[0][1]  # quoted multiline field survived
    assert align_row(*sample_rows[1][1:]).row_dropped  # mismatched nonempty line counts
    row3 = batches[0].franco[2]
    plan = split_row(row3)
    assert plan.n_lines == 3 and [chunk.line for chunk in plan.chunks] == [0, 2]
    assert join_row(plan, [chunk.text for chunk in plan.chunks]) == row3


def test_vocab_reserved_ids_threshold_unknown_and_independence(tmp_path):
    counts = {"a": 50, "b": 49, "c": 50, " ": 1, "😊": 3}
    franco = CharVocab(counts, min_freq=50, side="franco")
    arabic = CharVocab({"ا": 50, "a": 50}, min_freq=50, side="arabic")
    assert franco.tokens[:5] == list(SPECIAL_TOKENS)
    assert [franco.special_id(t) for t in SPECIAL_TOKENS] == [0, 1, 2, 3, 4]
    assert franco.encode("ab?") == [franco.token_to_id["a"], franco.unk_id, franco.unk_id]
    assert franco.decode([franco.token_to_id["a"], franco.unk_id, franco.pad_id]) == "a"
    assert franco.tokens[5:] == ["a", "c"]  # frequency tie breaks by Unicode order
    assert arabic.token_to_id["a"] != franco.token_to_id["a"] or arabic.side != franco.side
    path = tmp_path / "vocab.json"
    franco.save(path)
    loaded = CharVocab.load(path)
    assert loaded.to_dict() == franco.to_dict()
    assert json.loads(path.read_text(encoding="utf-8"))["tokens"][:5] == list(SPECIAL_TOKENS)


def test_vocab_from_texts_is_deterministic_and_rejects_bad_reserved_layout():
    texts = ["baba", "a 3", "é😊"]
    first = CharVocab.from_texts(texts, min_freq=1, side="franco")
    second = CharVocab.from_texts(texts, min_freq=1, side="franco")
    assert first.to_dict() == second.to_dict()
    assert first.decode(first.encode("a😊")) == "a😊"
    with pytest.raises(ValueError, match="fixed tokens"):
        CharVocab(tokens=["<sos>", "<pad>", "<eos>", "<unk>", "<blank>"])


def test_feature_build_fixture_is_explicit_and_safe(tmp_path):
    from scripts.build_features import build_fixture

    report = build_fixture(tmp_path / "fixtures" / "features")
    assert report["mode"] == "fixture_only"
    assert report["training_allowed"] is False
    assert CharVocab.load(tmp_path / "fixtures" / "features" / "vocab_franco.json").min_freq == 1
    with pytest.raises(ValueError, match="may not overwrite production"):
        build_fixture(Path(__file__).resolve().parents[1] / "data" / "processed")


def test_production_vocab_builder_streams_train_and_reports_dev_oov(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from scripts.build_features import build_production

    data_dir = tmp_path / "official-fixture"
    processed = data_dir / "processed"
    splits = data_dir / "splits"
    processed.mkdir(parents=True)
    splits.mkdir(parents=True)
    (splits / "train_ids.txt").write_text("1\n2\n", encoding="utf-8")
    chunk_table = pa.Table.from_pydict({
        "chunk_id": ["1_0", "2_0"], "ID": [1, 2], "k": [0, 0],
        "Franco_clean": ["a" * 50, "b" * 50],
        "Egyptian": ["ا" * 50, "ب" * 50],
    }, schema=pa.schema([("chunk_id", pa.string()), ("ID", pa.int64()), ("k", pa.int32()),
                         ("Franco_clean", pa.string()), ("Egyptian", pa.string())]))
    pq.write_table(chunk_table, processed / "chunks_train.parquet", row_group_size=1)
    dev_table = pa.Table.from_pydict({
        "ID": [3], "Franco": ["ac"], "Franco_clean": ["ac"], "Egyptian": ["ا؟"],
    }, schema=pa.schema([("ID", pa.int64()), ("Franco", pa.string()),
                         ("Franco_clean", pa.string()), ("Egyptian", pa.string())]))
    pq.write_table(dev_table, processed / "rows_dev.parquet")
    output_dir = tmp_path / "writable" / "processed"
    report = build_production(data_dir, output_dir)
    src = CharVocab.load(output_dir / "vocab_franco.json")
    tgt = CharVocab.load(output_dir / "vocab_arabic.json")
    assert report["rows"] == 2 and report["min_freq"] == 50
    assert src.encode("a")[0] != src.unk_id and src.encode("b")[0] != src.unk_id
    assert src.encode("c")[0] == src.unk_id
    assert report["dev_oov"]["franco"]["oov_characters"] == 1
    assert report["dev_oov"]["arabic"]["oov_characters"] == 1
    assert tgt.side == "arabic" and src.side == "franco"


def test_timestep_repeat_and_ctc_collapse():
    torch = pytest.importorskip("torch")
    from src.models.bilstm_ctc import (
        collapse_ctc_path,
        ctc_is_feasible,
        ctc_minimum_frames,
        repeat_each_timestep,
    )

    values = torch.tensor([[[1.0], [2.0], [3.0]]])
    assert repeat_each_timestep(values).flatten().tolist() == [1.0, 1.0, 2.0, 2.0, 3.0, 3.0]
    assert ctc_minimum_frames([7, 7, 8]) == 4
    assert ctc_is_feasible(2, [7, 7])
    assert not ctc_is_feasible(1, [7, 7])
    assert collapse_ctc_path([6, 6, 4, 6, 7, 7], blank_id=4) == [6, 6, 7]


def test_one_hot_embedding_shapes_padding_and_gradients():
    torch = pytest.importorskip("torch")
    from src.features.char_embeddings import CharEmbedding
    from src.features.one_hot import OneHotCharacters

    ids = torch.tensor([[5, 6, 0], [6, 0, 0]], dtype=torch.long)
    onehot = OneHotCharacters(8, pad_id=0)(ids)
    assert onehot.shape == (2, 3, 8)
    assert onehot.dtype == torch.float32
    assert torch.count_nonzero(onehot[:, 2]) == 0
    embedding = CharEmbedding(8, 4, pad_id=0)
    values = embedding(ids)
    assert values.shape == (2, 3, 4)
    values.sum().backward()
    assert embedding.weight.grad is not None
    assert torch.count_nonzero(embedding.weight.grad[0]) == 0


def test_ctc_model_f2_f3_forward_loss_and_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    from src.models.bilstm_ctc import BiLSTMCTC

    src_vocab = CharVocab.from_texts(["ab", "ba"], min_freq=1, side="franco")
    tgt_vocab = CharVocab.from_texts(["xy", "yx"], min_freq=1, side="arabic")
    batch = {
        "src": torch.tensor([[src_vocab.encode("ab")[0], src_vocab.encode("ab")[1], 0],
                             [src_vocab.encode("ba")[0], src_vocab.encode("ba")[1], 0]]),
        "src_len": torch.tensor([2, 2]),
        "tgt": torch.tensor([[tgt_vocab.encode("xy")[0], tgt_vocab.encode("xy")[1]],
                             [tgt_vocab.encode("yx")[0], tgt_vocab.encode("yx")[1]]]),
        "tgt_len": torch.tensor([2, 2]),
        "ids": ["1_0", "2_0"],
    }
    for feature in ("one_hot", "embedding"):
        config = {"model": {"feature": feature, "embedding_dim": 8,
                            "hidden_size": 8, "num_layers": 1, "dropout": 0.0}}
        model = BiLSTMCTC(src_vocab, tgt_vocab, config)
        observed = []
        handle = model.encoder.register_forward_pre_hook(
            lambda _module, args: observed.append(args[0].data.detach().clone()))
        log_probs, lengths = model(batch["src"], batch["src_len"])
        handle.remove()
        expected_features = model.feature(batch["src"])
        repeated = expected_features.repeat_interleave(2, dim=1)[:, :4, :]
        expected_packed = repeated.transpose(0, 1).reshape(-1, repeated.shape[-1])
        assert torch.allclose(observed[0], expected_packed)
        assert log_probs.shape == (6, 2, len(tgt_vocab))
        assert lengths.tolist() == [4, 4]
        loss = model.training_step(batch)
        assert torch.isfinite(loss)
        loss.backward()
        model.eval()
        expected = model.predict(["ab", "ba"])
        saved = tmp_path / feature
        model.save(saved)
        restored = BiLSTMCTC.load(saved)
        restored.eval()
        assert restored.predict(["ab", "ba"]) == expected


def test_ctc_predict_converts_decoded_ascii_digits():
    pytest.importorskip("torch")
    from src.models.bilstm_ctc import BiLSTMCTC

    src_vocab = CharVocab.from_texts(["a"], min_freq=1, side="franco")
    tgt_vocab = CharVocab.from_texts(["123"], min_freq=1, side="arabic")
    model = BiLSTMCTC(src_vocab, tgt_vocab, {"model": {
        "hidden_size": 4, "num_layers": 1, "embedding_dim": 4, "dropout": 0.0,
    }})
    model.predict_ids = lambda _src, _lengths: [tgt_vocab.encode("123")]
    assert model.predict(["a"]) == ["\u0661\u0662\u0663"]


def test_ctc_prefix_beam_matches_exhaustive_path_marginalization():
    import itertools
    import math
    torch = pytest.importorskip("torch")
    from src.models.bilstm_ctc import collapse_ctc_path, ctc_prefix_beam_search

    probabilities = torch.tensor([
        [0.55, 0.35, 0.10],
        [0.50, 0.10, 0.40],
        [0.20, 0.60, 0.20],
    ], dtype=torch.float64)
    log_probs = probabilities.log()
    collapsed_mass = {}
    for path in itertools.product(range(3), repeat=3):
        output = tuple(collapse_ctc_path(path, blank_id=2))
        path_probability = math.prod(float(probabilities[t, token])
                                     for t, token in enumerate(path))
        collapsed_mass[output] = collapsed_mass.get(output, 0.0) + path_probability
    expected = max(collapsed_mass, key=collapsed_mass.get)
    # In this tiny vocabulary IDs 0 and 1 are ordinary labels, not reserved
    # project control tokens, so explicitly allow them in the decoder.
    actual = tuple(ctc_prefix_beam_search(log_probs, 3, blank_id=2, beam_width=100,
                                         suppressed_ids=()))
    assert actual == expected


def test_ctc_prefix_beam_handles_repeats_and_blank_separators():
    torch = pytest.importorskip("torch")
    from src.models.bilstm_ctc import ctc_prefix_beam_search

    a, blank = 3, 4  # 0, 1, 2 are reserved control tokens.
    probabilities = torch.tensor([
        [0.001, 0.001, 0.001, 0.996, 0.001],
        [0.001, 0.001, 0.001, 0.001, 0.996],
        [0.001, 0.001, 0.001, 0.996, 0.001],
    ], dtype=torch.float32)
    decoded = ctc_prefix_beam_search(probabilities.log(), 3, blank, beam_width=4)
    assert decoded == [a, a]

    adjacent = probabilities[[0, 2]].log()
    assert ctc_prefix_beam_search(adjacent, 2, blank, beam_width=4) == [a]


def test_evaluation_assembly_rejects_empty_or_misaligned_rows():
    from scripts.evaluate import assemble_results

    scores, table = assemble_results([1], ["ana"], ["أنا"], ["أنا"])
    assert table["ID"] == [1] and scores["exact_match"] == 1.0
    _, digit_table = assemble_results([2], ["sana"], ["\u0633\u0646\u0629 \u0662\u0660\u0662\u0664"], ["\u0633\u0646\u0629 2024"])
    assert digit_table["Egyptian"] == ["\u0633\u0646\u0629 \u0662\u0660\u0662\u0664"]
    assert digit_table["Predicted"] == ["\u0633\u0646\u0629 \u0662\u0660\u0662\u0664"]
    with pytest.raises(ValueError, match="equal row counts"):
        assemble_results([1], ["ana"], ["أنا"], [])
    with pytest.raises(ValueError, match="empty prediction"):
        assemble_results([1], ["ana"], ["أنا"], [""])


def test_inference_chunk_dataset_ignores_reference_alignment(tmp_path):
    pytest.importorskip("torch")
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from src.training.dataset import InferenceChunkDataset, collate_chunks

    data_dir = tmp_path / "dataset"
    (data_dir / "processed").mkdir(parents=True)
    table = pa.Table.from_pydict({
        "ID": [14], "Franco": ["3ayz ta3mel eh?\n\nana"],
        "Franco_clean": ["3ayz ta3mel eh?\n\nana"], "Egyptian": ["a completely different number of lines"],
    }, schema=pa.schema([("ID", pa.int64()), ("Franco", pa.string()),
                         ("Franco_clean", pa.string()), ("Egyptian", pa.string())]))
    pq.write_table(table, data_dir / "processed" / "rows_dev.parquet")
    src_vocab = CharVocab.from_texts(["3ayz ta3mel eh?", "ana"], min_freq=1)
    tgt_vocab = CharVocab.from_texts(["x"], min_freq=1)
    dataset = InferenceChunkDataset(data_dir, "dev", src_vocab)
    assert [dataset[i]["id"] for i in range(len(dataset))] == ["14_0", "14_1"]
    batch = collate_chunks([dataset[0], dataset[1]], src_vocab, tgt_vocab, inference=True)
    assert batch["tgt_len"].tolist() == [0, 0]
    assert batch["raw_arabic"] == ["", ""]
    assert batch["chunk_meta"][0]["n_lines"] == 3
    row_ids, rebuilt = dataset.reconstruct({"14_0": "x", "14_1": "y"})
    assert row_ids == [14] and rebuilt == ["x\n\ny"]


def test_training_chunk_dataset_tune_subset_buckets_and_collation(tmp_path):
    torch = pytest.importorskip("torch")
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from src.training.dataset import ChunkDataset, LengthBucketBatchSampler, collate_chunks

    data_dir = tmp_path / "dataset"
    processed = data_dir / "processed"
    splits = data_dir / "splits"
    processed.mkdir(parents=True)
    splits.mkdir(parents=True)
    (splits / "train_ids.txt").write_text("1\n2\n", encoding="utf-8")
    (splits / "train_tune_chunk_ids.txt").write_text("1_0\n2_1\n", encoding="utf-8")
    rows = [
        ("1_0", 1, 0, "a", "ا"),
        ("1_1", 1, 1, "abcd", "اب"),
        ("2_0", 2, 0, "xy", "ت"),
        ("2_1", 2, 1, "xyz", "ثج"),
    ]
    table = pa.Table.from_pydict({
        "chunk_id": [r[0] for r in rows], "ID": [r[1] for r in rows],
        "k": [r[2] for r in rows], "Franco_clean": [r[3] for r in rows],
        "Egyptian": [r[4] for r in rows],
    }, schema=pa.schema([("chunk_id", pa.string()), ("ID", pa.int64()), ("k", pa.int32()),
                         ("Franco_clean", pa.string()), ("Egyptian", pa.string())]))
    pq.write_table(table, processed / "chunks_train.parquet", row_group_size=2)
    src_vocab = CharVocab.from_texts([r[3] for r in rows], min_freq=1, side="franco")
    tgt_vocab = CharVocab.from_texts([r[4] for r in rows], min_freq=1, side="arabic")

    train = ChunkDataset(data_dir, "train", src_vocab, tgt_vocab)
    tune = ChunkDataset(data_dir, "train_tune", src_vocab, tgt_vocab)
    assert len(train) == 4 and len(tune) == 2
    assert {tune[i]["id"] for i in range(len(tune))} == {"1_0", "2_1"}
    sampler = LengthBucketBatchSampler(train, batch_size=1, seed=42, shuffle=True)
    first = [i for batch in sampler for i in batch]
    second = [i for batch in sampler for i in batch]
    assert sorted(first) == list(range(4)) and first == second
    sample_batch = collate_chunks([train[0], train[1]], src_vocab, tgt_vocab, ctc=True)
    assert sample_batch["src"].shape[0] == 2 and sample_batch["src"].dtype == torch.long
    assert sample_batch["tgt_len"].tolist() == [1, 2]
    seq_batch = collate_chunks([train[0]], src_vocab, tgt_vocab, ctc=False)
    assert seq_batch["tgt_len"].tolist() == [3]
    assert seq_batch["tgt"][0, :3].tolist() == [tgt_vocab.sos_id, tgt_vocab.encode("ا")[0], tgt_vocab.eos_id]
