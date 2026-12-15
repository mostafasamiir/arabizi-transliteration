"""Load any team model from its checkpoint folder and predict full rows.

Owner: Member 4. Used by scripts/evaluate.py, scripts/predict.py and demo/app.py.

Every model already does the whole job inside its own predict():
clean -> chunk -> batched decoding -> join chunks back into rows (INTERFACES §7).
The predictor only has to:
  1. look in the checkpoint folder and find out WHICH model it is,
  2. load it with that model's own load(),
  3. call predict() and make sure the answer is safe to submit.

Usage:
    from src.inference.predictor import Predictor
    predictor = Predictor.load("checkpoints/m4_f3_2026-12-12_full")
    arabic_rows = predictor.predict(["ana 3ayza aroo7 el gam3a"])
"""

from pathlib import Path

import yaml

# config model.name -> (Python module, class name). M1 is found by its weights.json.
NEURAL_MODELS = {
    "bilstm_ctc": ("src.models.bilstm_ctc", "BiLSTMCTC"),            # M2 (Member 2)
    "seq2seq_attention": ("src.models.seq2seq_attention", "Seq2SeqAttention"),  # M3 (Member 3)
    "transformer": ("src.models.transformer", "CharTransformer"),     # M4 (Member 4)
}


def model_type(folder):
    """Return the model name saved in a checkpoint folder, e.g. "transformer" or "ngram_baseline"."""
    folder = Path(folder)
    if (folder / "weights.json").is_file():          # M1 saves lookup tables, not PyTorch weights
        return "ngram_baseline"
    config_file = folder / "config.yaml"
    if not config_file.is_file():
        raise FileNotFoundError(f"no config.yaml in {folder}; is this a checkpoint folder?")
    config = yaml.safe_load(config_file.read_text(encoding="utf-8")) or {}
    name = (config.get("model") or {}).get("name")
    if name not in NEURAL_MODELS:
        raise ValueError(f"unknown model.name {name!r} in {config_file}")
    return name


def best_device():
    """'cuda' when a GPU is available (Kaggle), else 'cpu' (laptop)."""
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


class Predictor:
    """A loaded model with one simple method: predict(raw Franco rows) -> Arabic rows."""

    def __init__(self, model, name, *, decode=None, char_lm=None, lm_weight=0.0):
        self.model = model
        self.name = name
        self.decode = decode
        self.char_lm = char_lm
        self.lm_weight = float(lm_weight)

    @classmethod
    def load(cls, folder, config=None, device=None, decode=None, char_lm_path=None, lm_weight=0.0):
        """Load the model saved in `folder`.

        config: accepted for scripts/evaluate.py; the folder's own config.yaml is what counts.
        device: "cpu" or "cuda" (default: the GPU if there is one).
        decode: "greedy" or "beam" for M3/M4, "greedy" or "prefix_beam" for M2.
        """
        import importlib

        folder = Path(folder)
        name = model_type(folder)
        device = device or best_device()
        char_lm = None
        if char_lm_path is not None:
            if name != "bilstm_ctc" or decode != "prefix_beam":
                raise ValueError("a character LM requires M2 prefix-beam decoding")
            if lm_weight <= 0:
                raise ValueError("an M2 character LM requires a positive lm_weight")
            from src.features.char_ngram_lm import CharNgramLM
            from src.features.vocab import CharVocab
            target_vocab = CharVocab.load(folder / "vocab_arabic.json")
            char_lm = CharNgramLM.load(char_lm_path, vocab_tokens=target_vocab.tokens)
        elif lm_weight != 0:
            raise ValueError("lm_weight requires char_lm_path")

        if name == "ngram_baseline":
            from src.models.ngram_baseline import NgramBaseline
            model = NgramBaseline.load(folder)
        else:
            module_name, class_name = NEURAL_MODELS[name]
            model_class = getattr(importlib.import_module(module_name), class_name)
            model = model_class.load(folder, map_location=device)
            model.eval()
            # Switch beam <-> greedy without editing the checkpoint (INTERFACES §10 timing rule).
            if decode is not None and hasattr(model, "decode_mode"):
                model.decode_mode = decode

        return cls(model, name, decode=decode, char_lm=char_lm, lm_weight=lm_weight)

    def predict(self, rows, batch_size=64):
        """Raw Franco rows -> finished Arabic rows (same number, same order)."""
        from src.preprocessing.cleaner import to_arabic_digits

        rows = [row if isinstance(row, str) else "" for row in rows]   # never crash on a bad cell

        if self.name == "ngram_baseline":
            outputs = self.model.predict(rows)                         # M1 has no batch size
        elif self.name == "bilstm_ctc" and self.decode == "prefix_beam":
            options = {}
            if self.char_lm is not None:
                options.update(lm=self.char_lm, lm_weight=self.lm_weight)
            outputs = self.model.predict(rows, batch_size=batch_size, decode="prefix_beam",
                                         beam_width=4, token_top_k=16, **options)
        else:
            outputs = self.model.predict(rows, batch_size=batch_size)

        if len(outputs) != len(rows):
            raise RuntimeError(f"{self.name} returned {len(outputs)} rows for {len(rows)} inputs")
        # P6: Arabic-Indic digits; and always a string, never None.
        return [to_arabic_digits(text or "") for text in outputs]
