import pytest


def _small_vocabs():
    from src.features.vocab import CharVocab

    return (
        CharVocab.from_texts(["abab"], min_freq=1, side="franco"),
        CharVocab.from_texts(["سساا"], min_freq=1, side="arabic"),
    )


def _config(**model_updates):
    model = {
        "name": "bilstm_ctc", "feature": "embedding", "embedding_dim": 8,
        "hidden_size": 8, "num_layers": 2, "dropout": 0.0,
        "repeat_factor": 2, "infeasible_policy": "error",
    }
    model.update(model_updates)
    return {"model": model}


def test_char_ngram_lm_training_scoring_and_round_trip(tmp_path):
    from src.features.char_ngram_lm import CharNgramLM
    from src.features.vocab import SPECIAL_TOKENS

    vocab = list(SPECIAL_TOKENS) + ["س", "ا"]
    lm = CharNgramLM.train([[5, 5, 6], [5, 5, 6], [5, 6]], vocab, order=3, alpha=0.1)
    assert lm.sequences_seen == 3
    assert lm.tokens_seen == 8
    assert lm.score_next((5, 5), 6) > lm.score_next((5, 5), 5)

    path = tmp_path / "arabic_char_lm.json.gz"
    lm.save(path)
    loaded = CharNgramLM.load(path, vocab_tokens=vocab)
    assert loaded.score_next((5, 5), 6) == pytest.approx(lm.score_next((5, 5), 6))
    with pytest.raises(ValueError, match="vocabulary differs"):
        CharNgramLM.load(path, vocab_tokens=vocab[:-1] + ["ة"])


def test_ctc_prefix_beam_language_model_can_change_best_prefix():
    torch = pytest.importorskip("torch")
    from src.models.bilstm_ctc import ctc_prefix_beam_search

    class FavorFirstLabel:
        def score_next(self, prefix, token):
            return 0.0 if token == 0 else -10.0

    probs = torch.tensor([[0.40, 0.59, 0.01]], dtype=torch.float64)
    baseline = ctc_prefix_beam_search(probs.log(), 1, 2, beam_width=3, suppressed_ids=())
    fused = ctc_prefix_beam_search(probs.log(), 1, 2, beam_width=3, suppressed_ids=(),
                                   lm=FavorFirstLabel(), lm_weight=1.0)
    assert baseline == [1]
    assert fused == [0]


def test_ctc_prefix_beam_rejects_weight_without_language_model():
    torch = pytest.importorskip("torch")
    from src.models.bilstm_ctc import ctc_prefix_beam_search

    with pytest.raises(ValueError, match="requires an LM"):
        ctc_prefix_beam_search(torch.zeros((1, 3)), 1, 2, lm_weight=0.5)


def test_warm_start_same_architecture_copies_all_weights(tmp_path):
    torch = pytest.importorskip("torch")
    from src.models.bilstm_ctc import BiLSTMCTC, warm_start_m2

    franco, arabic = _small_vocabs()
    source = BiLSTMCTC(franco, arabic, _config())
    folder = tmp_path / "source"
    source.save(folder)
    target = BiLSTMCTC(franco, arabic, _config())
    info = warm_start_m2(target, folder)
    assert info["transferred_tensors"] == len(source.state_dict())
    assert info["newly_initialized_tensors"] == []
    for key, value in source.state_dict().items():
        assert torch.equal(target.state_dict()[key], value)


def test_warm_start_phase_embeddings_start_as_original_model(tmp_path):
    torch = pytest.importorskip("torch")
    from src.models.bilstm_ctc import BiLSTMCTC, warm_start_m2

    franco, arabic = _small_vocabs()
    source = BiLSTMCTC(franco, arabic, _config()).eval()
    folder = tmp_path / "source"
    source.save(folder)
    target = BiLSTMCTC(franco, arabic, _config(frame_position_embeddings=True)).eval()
    info = warm_start_m2(target, folder)
    assert info["newly_initialized_tensors"] == ["frame_position_embedding.weight"]
    assert torch.count_nonzero(target.frame_position_embedding.weight) == 0
    ids = torch.tensor([[5, 6, 5]], dtype=torch.long)
    lengths = torch.tensor([3])
    assert torch.allclose(source(ids, lengths)[0], target(ids, lengths)[0])


@pytest.mark.parametrize("updates", [{"hidden_size": 12}, {"num_layers": 3}])
def test_warm_start_expanded_architecture_preserves_old_parameters(tmp_path, updates):
    torch = pytest.importorskip("torch")
    from src.models.bilstm_ctc import BiLSTMCTC, warm_start_m2

    franco, arabic = _small_vocabs()
    source = BiLSTMCTC(franco, arabic, _config())
    folder = tmp_path / "source"
    source.save(folder)
    target = BiLSTMCTC(franco, arabic, _config(**updates))
    info = warm_start_m2(target, folder)

    assert torch.equal(target.feature.weight, source.feature.weight)
    if updates.get("hidden_size"):
        old_h, new_h = 8, 12
        for gate in range(4):
            assert torch.equal(
                target.encoder.weight_ih_l0[gate * new_h:gate * new_h + old_h],
                source.encoder.weight_ih_l0[gate * old_h:(gate + 1) * old_h],
            )
            assert torch.equal(
                target.encoder.bias_hh_l0[gate * new_h:gate * new_h + old_h],
                source.encoder.bias_hh_l0[gate * old_h:(gate + 1) * old_h],
            )
            assert torch.equal(
                target.encoder.weight_ih_l1[gate * new_h:gate * new_h + old_h, :old_h],
                source.encoder.weight_ih_l1[gate * old_h:(gate + 1) * old_h, :old_h],
            )
            assert torch.equal(
                target.encoder.weight_ih_l1[gate * new_h:gate * new_h + old_h, new_h:new_h + old_h],
                source.encoder.weight_ih_l1[gate * old_h:(gate + 1) * old_h, old_h:2 * old_h],
            )
        assert torch.equal(target.projection.weight[:, :8], source.projection.weight[:, :8])
        assert torch.equal(target.projection.weight[:, 12:20], source.projection.weight[:, 8:16])
    else:
        assert "encoder.weight_ih_l2" in info["newly_initialized_tensors"]


def test_warm_start_rejects_different_vocabulary(tmp_path):
    pytest.importorskip("torch")
    from src.features.vocab import CharVocab
    from src.models.bilstm_ctc import BiLSTMCTC, warm_start_m2

    franco, arabic = _small_vocabs()
    source = BiLSTMCTC(franco, arabic, _config())
    folder = tmp_path / "source"
    source.save(folder)
    changed = CharVocab.from_texts(["xyxy"], min_freq=1, side="franco")
    target = BiLSTMCTC(changed, arabic, _config())
    with pytest.raises(ValueError, match="vocabularies differ"):
        warm_start_m2(target, folder)
