"""Resumable M1234 weighted inference and legacy M124 replay."""
import hashlib
import json
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

from src.inference.consensus import guarded_vote, weighted_guarded_vote
from src.preprocessing.cleaner import clean_franco
from src.inference.predictor import Predictor, best_device, model_type

NAMES = ("ngram_baseline", "bilstm_ctc", "transformer")
WEIGHTED_NAMES = ("ngram_baseline", "bilstm_ctc", "seq2seq_attention", "transformer")
NEURAL_FILES = ("config.yaml", "weights.pt", "vocab_franco.json", "vocab_arabic.json")


def checkpoint_key(folder, expected):
    """Check all model roles before a long run. Exclude optimizer and training logs."""
    if model_type(folder) != expected:
        raise ValueError(f"{folder}: expected {expected}")
    cfg = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
    files = NEURAL_FILES
    if expected == "ngram_baseline":
        files = ("config.yaml", "weights.json")
        ng = cfg.get("char_ngrams", {})
        if (ng.get("max_n"), ng.get("train_pairs")) != (6, 240000):
            raise ValueError(f"{folder}: expected M1 E7 (6, 240000)")
        if (cfg.get("word_lm") or {}).get("weight", 0) > 0:
            files += ("word_lm.npz",)             # sentence-level spelling choice (docs/m1_word_lm.md)
    elif expected == "bilstm_ctc" and cfg["model"].get("feature", "embedding") != "embedding":
        raise ValueError(f"{folder}: expected the F3 embedding checkpoint")
    elif expected == "seq2seq_attention":
        if (cfg["model"].get("feature", "embedding") != "embedding"
                or cfg["model"].get("word_features", True) is not True or cfg["model"].get("char2word")):
            raise ValueError(f"{folder}: expected M3 F3+F4 (embedding, word features, no char2word)")
        files = NEURAL_FILES + ("vocab_words.json",)
    h = hashlib.sha256()
    for name in files:
        path = folder / name
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
    return h.hexdigest()


def _digest(data):
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _load_cache(path, key, count):
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        texts = record["texts"]
        if (record["key"] == key and isinstance(texts, list) and len(texts) == count
                and all(isinstance(x, str) for x in texts) and record["digest"] == _digest(texts)):
            return texts
    except (ValueError, KeyError, TypeError):
        pass
    print(f"Recomputing invalid cache {path.name}")
    return None


def _save_cache(path, key, texts):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        json.dump(dict(key=key, texts=texts, digest=_digest(texts)), f, ensure_ascii=False)
    os.replace(f.name, path)


def _predict_cached(folder, name, mode, ids, rows, cache, settings, batch_size, block_rows, device,
                    m2_char_lm=None, m2_lm_weight=0.0):
    # Load at most one model at a time. A fully cached run needs no model in memory.
    predictor = None
    answers = []
    start = time.monotonic()
    print(f"{name}: {mode} on {device}", flush=True)
    for i in range(0, len(rows), block_rows):
        chunk = rows[i:i + block_rows]
        key = _digest([settings, ids[i:i + block_rows], chunk])
        path = cache / name / f"{i:06d}-{key}.json"
        texts = _load_cache(path, key, len(chunk))
        cached = texts is not None
        if not cached:
            if predictor is None:
                if name == "bilstm_ctc" and m2_char_lm is not None:
                    predictor = Predictor.load(folder, device=device, decode=mode,
                                               char_lm_path=m2_char_lm, lm_weight=m2_lm_weight)
                else:
                    predictor = Predictor.load(folder, device=device, decode=mode)
                if mode == "beam":
                    predictor.model.beam_size = 5
                    predictor.model.length_penalty = 0.6
                    if name == "seq2seq_attention":
                        predictor.model.beam_stop = "bounded"
            texts = predictor.predict(chunk, batch_size=batch_size)
            if len(texts) != len(chunk) or not all(isinstance(x, str) for x in texts):
                raise ValueError(f"{name}: invalid predictions starting at row {i}")
            _save_cache(path, key, texts)
        answers.extend(texts)
        print(f"  {len(answers)}/{len(rows)} rows, {time.monotonic()-start:.1f}s"
              + (" (cached)" if cached else ""), flush=True)
    return answers


def from_checkpoints(folders, ids, rows, *, cache, batch_size=64, block_rows=128,
                     device=None, m2_decode="prefix_beam", greedy=False,
                     m2_char_lm=None, m2_lm_weight=0.0, selector=None):
    if len(folders) not in (3, 4) or batch_size < 1 or block_rows < 1:
        raise ValueError("Expected three or four checkpoints and positive batch and block sizes")
    if len(ids) != len(rows):
        raise ValueError("Expected one ID per input row")
    if m2_decode not in ("prefix_beam", "greedy"):
        raise ValueError("Invalid M2 decoder")
    if m2_char_lm is not None and (m2_decode != "prefix_beam" or greedy or m2_lm_weight <= 0):
        raise ValueError("M2 character LM requires prefix_beam, non-greedy mode, and positive weight")
    if m2_char_lm is None and m2_lm_weight != 0:
        raise ValueError("m2_lm_weight requires m2_char_lm")
    device = device or best_device()
    names = WEIGHTED_NAMES if len(folders) == 4 else NAMES
    modes = (None, "greedy" if greedy else m2_decode) + ("greedy" if greedy else "beam",) * (len(names) - 2)
    keys = [checkpoint_key(folder, name) for folder, name in zip(folders, names)]
    # Invalidate caches after changes to preprocessing, feature, model or inference code.
    src = Path(__file__).resolve().parents[1]
    code = _digest([hashlib.sha256(p.read_bytes()).hexdigest()
                    for sub in ("preprocessing", "features", "models", "inference")
                    for p in sorted((src / sub).glob("*.py"))])
    predictions = []
    for folder, name, mode, key in zip(folders, names, modes, keys):
        lm_hash = None
        if name == "bilstm_ctc" and m2_char_lm is not None:
            h = hashlib.sha256()
            with Path(m2_char_lm).open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(block)
            lm_hash = h.hexdigest()
        settings = [code, key, mode, batch_size, str(device), lm_hash,
                    m2_lm_weight if name == "bilstm_ctc" else 0.0]
        predictions.append(_predict_cached(folder, name, mode, ids, rows, cache, settings,
                                           batch_size, block_rows, device,
                                           m2_char_lm=m2_char_lm if name == "bilstm_ctc" else None,
                                           m2_lm_weight=m2_lm_weight if name == "bilstm_ctc" else 0.0))
    return combine_predictions(ids, rows, predictions, selector=selector)


def from_parquet(paths, ids, rows, *, selector=None):
    """Replay already decoded predictions without loading any reference column."""
    import pyarrow.parquet as pq

    predictions = []
    for path in paths:
        data = pq.read_table(path, columns=["ID", "Franco", "Predicted"]).to_pydict()
        if list(map(str, data["ID"])) != list(map(str, ids)) or data["Franco"] != rows:
            raise ValueError(f"{path}: IDs, order or Franco input differ from the CSV")
        predictions.append(data["Predicted"])
    return combine_predictions(ids, rows, predictions, selector=selector)


def layout_source(source):
    """The cleaned source, as the models see it: lines emptied by cleaning (emoji,
    invisible marks) stay blank in their positions, so they need no output text."""
    return clean_franco(source)


def combine_predictions(ids, rows, predictions, *, selector=None):
    """Weighted M1234 vote (or legacy M124); with a WordSelector, its word switches on top."""
    if (len(predictions) not in (3, 4) or len(ids) != len(rows)
            or any(len(p) != len(rows) for p in predictions)):
        raise ValueError("M1, M2, optional M3 and M4 must each predict every input row")
    if selector is not None and len(predictions) != 4:
        raise ValueError("The word selector runs on the four-model vote only")
    if len(predictions) == 4:
        m1, m2, m3, m4 = predictions
        voted = [weighted_guarded_vote(layout_source(source), [b, c, d, a], row_id=row_id)
                 for row_id, source, a, b, c, d in zip(ids, rows, m1, m2, m3, m4)]
        return voted if selector is None else selector.apply(rows, voted, predictions)
    m1, m2, m4 = predictions
    return [guarded_vote(layout_source(source), [b, c, a], row_id=row_id)
            for row_id, source, a, b, c in zip(ids, rows, m1, m2, m4)]
