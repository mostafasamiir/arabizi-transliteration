"""Submission tests use synthetic input only."""
import csv
from unittest.mock import Mock

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.predict import check_submission, main, read_test, sample_header
from src.inference.predictor import Predictor
from src.inference.submission import combine_predictions, from_checkpoints, from_parquet
from src.models.ngram_baseline import NgramBaseline


def test_emoji_only_lines_keep_their_positions(tmp_path):
    from scripts.predict import write_submission

    source = "😀\r\nana😀\r\n  😀😀  \r\n\r\nenta\r\n😀"
    expected = "\nأنا\n\n\nانت\n"
    rows = combine_predictions(["7"], [source], [[expected], [expected], [source]])
    assert rows == [expected]
    path = tmp_path / "out.csv"
    write_submission(path, ["7"], rows)
    assert check_submission(path, ["7"], [source])
    for invalid in [expected[1:], expected.replace("أنا", ""), source, ""]:
        write_submission(path, ["7"], [invalid])
        assert not check_submission(path, ["7"], [source])


def input_file(path):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows([["id", "franco"], ["007", "ana,\n\nenta"], ["2", "sana 2026"]])
    return path


@pytest.mark.parametrize("contents", ["", "id,franco\n1,a\n1,b", "id,franco\n1,a\nbad",
                                      'id,franco\n1,"unterminated', "id,franco,egyptian\n1,a,b"])
def test_invalid_csv_rejected(tmp_path, contents):
    path = tmp_path / "bad.csv"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises((ValueError, csv.Error)):
        read_test(path)


def test_replay_and_atomic_validation(tmp_path):
    source = input_file(tmp_path / "test.csv")
    ids, rows = read_test(source)
    assert ids == ["007", "2"]
    paths = [tmp_path / f"{model}.parquet" for model in ("m1", "m2", "m4")]
    output = tmp_path / "answer.csv"
    args = ["--input", str(source), "--output", str(output), "--columns", "id,arabic",
            "--dev-multiline", "--legacy-m124", "--from-parquet", *map(str, paths)]

    def save(pred):
        for path in paths:
            pq.write_table(pa.table(dict(ID=ids, Franco=rows, Predicted=pred)), path)

    save(["أنا،\n\nانت", "سنة ٢٠٢٦"])
    assert main(args) == 0
    assert check_submission(output, ids, rows, ["id", "arabic"])
    before = output.read_bytes()
    save(["أنا\n\n", "سنة 2026"])
    with pytest.warns(UserWarning, match="007"):
        assert main(args) == 1
    assert output.read_bytes() == before
    with pytest.raises(ValueError, match="Franco"):
        from_parquet(paths, ids, rows[::-1])


def test_invalid_blank_positions_even_with_equal_line_count(tmp_path):
    path = tmp_path / "result.csv"
    path.write_text('ID,Egyptian\n1,"أ\nب\n"\n', encoding="utf-8")
    assert not check_submission(path, [1], ["a\n\nb"])


def test_competition_csv_flattens_only_after_prediction(tmp_path, monkeypatch):
    from scripts.predict import write_submission
    source = tmp_path / "test.csv"
    source.write_text("ID,Franco\n007,ana enta\n", encoding="utf-8")
    sample = tmp_path / "sample_submission.csv"
    sample.write_text("ID,Egyptian\n007,placeholder\n", encoding="utf-8")
    out = tmp_path / "solution.csv"
    prediction = "أنا\r\n\n انت\u2028تمام\r"
    predictor = Mock()
    predictor.predict.return_value = [prediction]
    monkeypatch.setattr(Predictor, "load", lambda *args, **kwargs: predictor)
    args = ["--checkpoint", "m1", "--input", str(source), "--sample", str(sample),
            "--output", str(out)]
    assert main(args) == 0
    assert out.read_text(encoding="utf-8").splitlines() == ["ID,Egyptian", "007,أنا انت تمام"]
    write_submission(out, ["007"], [prediction])
    assert not check_submission(out, ["007"], ["ana enta"], single_line=True)
    sample.write_text("id,arabic\n007,placeholder\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        main(args)


def test_sample_header_checks_exact_ids(tmp_path):
    sample = tmp_path / "sample.csv"
    sample.write_text("id,arabic\n007,\n2,\n", encoding="utf-8-sig")
    assert sample_header(sample, ["007", "2"]) == ["id", "arabic"]
    for invalid in (["7", "2"], ["007"], ["2", "007"]):
        with pytest.raises(ValueError):
            sample_header(sample, invalid)


def test_prefix_beam_parameters():
    model = Mock()
    model.predict.return_value = ["سنة 2026"]
    p = Predictor(model, "bilstm_ctc", decode="prefix_beam")
    assert p.predict(["sana 2026"], batch_size=8) == ["سنة ٢٠٢٦"]
    model.predict.assert_called_once_with(["sana 2026"], batch_size=8, decode="prefix_beam",
                                          beam_width=4, token_top_k=16)


def test_resume_and_cache_invalidation(tmp_path, monkeypatch):
    import src.inference.submission as s
    keys = {name: name for name in s.NAMES}
    monkeypatch.setattr(s, "checkpoint_key", lambda folder, name: keys[name])
    calls = []
    def load(folder, device, decode):
        p = Mock()
        def predict(rows, batch_size):
            calls.append((folder, decode, rows))
            if len(calls) == 4:
                raise RuntimeError("interrupted")
            return ["أنا"] * len(rows)
        p.predict = predict
        return p
    monkeypatch.setattr(Predictor, "load", load)
    def run(rows=("ana", "ana"), **kwargs):
        return from_checkpoints(s.NAMES, ["1", "2"], list(rows), block_rows=1, device="cpu",
                                cache=tmp_path, **kwargs)
    with pytest.raises(RuntimeError, match="interrupted"):
        run()
    assert run() == ["أنا", "أنا"]
    assert len(calls) == 7  # resumed at M2 block two
    run()
    assert len(calls) == 7
    run(m2_decode="greedy")
    assert [x[:2] for x in calls[7:]] == [("bilstm_ctc", "greedy")] * 2
    keys["transformer"] = "second checkpoint"
    run()
    assert len(calls) == 11
    run(("ana", "enta"))
    assert len(calls) == 14
    next((tmp_path / "ngram_baseline").glob("000000-*.json")).write_text("{")
    run()
    assert len(calls) == 15


def test_weighted_replay_order_guard_and_layout(tmp_path):
    source = tmp_path / "input.csv"
    source.write_text("id,franco\n007,ana\n008,ana\n009,ana\n", encoding="utf-8")
    ids, rows = read_test(source)
    base = "ا" * 100
    small = "ب" + base[1:]
    large = "ب" * 5 + base[5:]
    paths = []
    for i, values in enumerate(([base, base, base], [base, base, ""],
                                [small, large, small], [small, large, large])):
        path = tmp_path / f"{i}.parquet"
        pq.write_table(pa.table(dict(ID=ids, Franco=rows, Predicted=values)), path)
        paths.append(str(path))
    out = tmp_path / "out.csv"
    args = ["--input", str(source), "--output", str(out), "--from-parquet"]
    assert main(args + paths) == 0
    with out.open(encoding="utf-8", newline="") as f:
        assert list(csv.reader(f))[1:] == [["007", small], ["008", base], ["009", small]]
    with pytest.raises(SystemExit):
        main(args + paths[:2])
    with pytest.raises(SystemExit):              # M1 M2 M3 without M4: never a silent M124
        main(args + paths[:3])
    assert main(args + paths[:3] + ["--legacy-m124"]) == 0
    with pytest.raises(SystemExit):
        main(args + paths + ["--legacy-m124"])


def test_four_model_cache_and_bounded_decode(tmp_path, monkeypatch):
    import src.inference.submission as s
    monkeypatch.setattr(s, "checkpoint_key", lambda folder, name: name)
    loaded = {}
    def load(folder, device, decode):
        p = Mock()
        p.predict.return_value = ["أنا"]
        loaded[folder] = (p, decode)
        return p
    monkeypatch.setattr(Predictor, "load", load)
    def run(**kwargs):
        return from_checkpoints(s.WEIGHTED_NAMES, ["1"], ["ana"], cache=tmp_path,
                                device="cpu", **kwargs)
    assert run() == ["أنا"]
    m3, mode = loaded["seq2seq_attention"]
    assert (mode, m3.model.beam_size, m3.model.length_penalty, m3.model.beam_stop) == (
        "beam", 5, 0.6, "bounded")
    loaded.clear()
    run(m2_decode="greedy")
    assert list(loaded) == ["bilstm_ctc"]
    loaded.clear()
    run(greedy=True)
    assert {k: mode for k, (_, mode) in loaded.items()} == {
        "seq2seq_attention": "greedy", "transformer": "greedy"}


def test_real_checkpoint_loaders(tmp_path, data_dir):
    torch = pytest.importorskip("torch")
    from src.features.vocab import CharVocab
    from src.models.bilstm_ctc import BiLSTMCTC
    from src.models.transformer import CharTransformer

    torch.manual_seed(42)
    fr = CharVocab.load(data_dir / "processed/vocab_franco.json")
    ar = CharVocab.load(data_dir / "processed/vocab_arabic.json")
    folders = [tmp_path / name for name in ("m1", "m2", "m4")]
    one = NgramBaseline({"char_ngrams": {"max_n": 6, "train_pairs": 240000}})
    one.dictionary = {"ana": "أنا"}
    one.save(folders[0])
    two = BiLSTMCTC(fr, ar, {"model": {"name": "bilstm_ctc", "hidden_size": 8,
                                        "embedding_dim": 8, "num_layers": 1}})
    two.save(folders[1])
    four = CharTransformer(fr, ar, {"model": {"name": "transformer", "d_model": 8,
                                              "n_heads": 2, "encoder_layers": 1,
                                              "decoder_layers": 1, "feedforward_size": 16}})
    four.save(folders[2])
    for greedy in (False, True):
        result = from_checkpoints(folders, ["1"], ["ana"], device="cpu",
                                  cache=tmp_path / "cache", greedy=greedy)
        assert len(result) == 1 and result[0].strip()
    source = input_file(tmp_path / "test.csv")
    sample = tmp_path / "sample.csv"
    sample.write_text("id,arabic\n007,\n2,\n", encoding="utf-8")
    output = tmp_path / "solution.csv"
    args = ["--ensemble", *map(str, folders), "--input", str(source), "--sample", str(sample),
            "--output", str(output), "--cache-dir", str(tmp_path / "cache"), "--device", "cpu",
            "--dev-multiline"]
    assert main(args + ["--legacy-m124"]) == 0
    assert check_submission(output, *read_test(source), columns=("id", "arabic"))
    with pytest.raises(ValueError, match="expected"):
        from_checkpoints(folders[::-1], ["1"], ["ana"], cache=tmp_path / "cache")

    from src.features.word_features import WordVocab
    from src.inference.submission import checkpoint_key
    from src.models.seq2seq_attention import Seq2SeqAttention
    words = WordVocab.from_train_chunks(data_dir, min_freq=1, log=None)
    three = Seq2SeqAttention(fr, ar, {"model": {"name": "seq2seq_attention", "hidden_size": 8,
        "num_layers": 1, "decoder_hidden_size": 8, "embedding_dim": 8, "target_embedding_dim": 8},
        "evaluation": {"decode": "greedy", "beam_stop": "k_finished"}}, word_vocab=words)
    folder = tmp_path / "m3"
    three.save(folder)
    args.insert(3, str(folder))
    assert main(args) == 0
    assert main(args + ["--greedy"]) == 0
    vocab = folder / "vocab_words.json"
    key = checkpoint_key(folder, "seq2seq_attention")
    with vocab.open("a", encoding="utf-8") as f:
        f.write("\n")
    assert checkpoint_key(folder, "seq2seq_attention") != key
    vocab.rename(folder / "missing.json")
    with pytest.raises(FileNotFoundError, match="vocab_words"):
        main(args)


def test_sample_skips_blank_records_but_keeps_real_rows(tmp_path):
    path = tmp_path / "sample.csv"
    sample = 'id,arabic\n\n007,"a\n\nb"\n\nab-2,\n\n'
    path.write_text(sample, encoding="utf-8")
    assert sample_header(path, ["007", "ab-2"]) == ["id", "arabic"]
    path.write_text(sample + ",\n", encoding="utf-8")
    with pytest.raises(ValueError, match="extra rows"):
        sample_header(path, ["007", "ab-2"])


def test_review_fixes_blank_lines_ids_invisible_marks_and_empty_rows(tmp_path, capsys):
    from scripts.predict import write_submission

    path = tmp_path / "test.csv"
    path.write_text("id,franco\r\nab-1,ana\r\nab-2,\U0001F600\U0001F600\r\n\r\n", encoding="utf-8")
    ids, rows = read_test(path)                      # trailing blank line and text IDs are fine
    assert ids == ["ab-1", "ab-2"]
    out = tmp_path / "out.csv"
    write_submission(out, ids, ["أنا", ""])           # emoji-only source: blank answer is valid
    assert check_submission(out, ids, rows)
    assert "1 for blank cleaned sources, 0 for sources with content" in capsys.readouterr().out
    write_submission(out, ids, ["", ""])              # a source with content still needs text
    assert not check_submission(out, ids, rows)
    assert "1 for blank cleaned sources, 1 for sources with content" in capsys.readouterr().out
    write_submission(out, ids, ["أنا", ""])
    assert not check_submission(out, ids, ["ana", "😀\n😀"])

    source = "ana\n‏\nenta"                     # cleaning empties the invisible-mark line
    write_submission(out, ["1"], ["أنا\n\nانت"])
    assert check_submission(out, ["1"], [source])
    assert combine_predictions(["1"], [source], [["أنا\n\nانت"]] * 3) == ["أنا\n\nانت"]


def test_malformed_csv_reports_its_line(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text('id,franco\n1,a\n2,"ana"enta\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 3"):
        read_test(path)


def test_m3_slot_requires_f3_embedding(tmp_path):
    from src.inference.submission import checkpoint_key
    folder = tmp_path / "m3"
    folder.mkdir()
    (folder / "config.yaml").write_text(
        "model:\n  name: seq2seq_attention\n  feature: onehot\n  word_features: true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="M3 F3"):
        checkpoint_key(folder, "seq2seq_attention")


def test_dev_replay_never_defaults_to_the_competition_file(tmp_path, monkeypatch):
    import scripts.predict as p
    monkeypatch.setattr(p, "ROOT", tmp_path)
    source = input_file(tmp_path / "test.csv")
    ids, rows = read_test(source)
    paths = [tmp_path / f"{m}.parquet" for m in ("m1", "m2", "m3", "m4")]
    for path in paths:
        pq.write_table(pa.table(dict(ID=ids, Franco=rows, Predicted=["أنا،\n\nانت", "سنة ٢٠٢٦"])), path)
    args = ["--input", str(source), "--from-parquet", *map(str, paths)]
    assert main(args + ["--dev-multiline", "--columns", "id,arabic"]) == 0
    assert (tmp_path / "submissions" / "dev_replay.csv").exists()
    assert not (tmp_path / "submissions" / "solution.csv").exists()
    assert main(args) == 0
    assert (tmp_path / "submissions" / "solution.csv").exists()
