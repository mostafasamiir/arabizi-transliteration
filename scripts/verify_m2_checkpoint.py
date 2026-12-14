"""Load the frozen M2 checkpoint and smoke-check its greedy and beam decoders.

Run from the repository root after placing the private checkpoint folder under
``checkpoints/``::

    python scripts/verify_m2_checkpoint.py
    python scripts/verify_m2_checkpoint.py --checkpoint /path/to/m2_f3_2026-12-12_full --device cuda
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REQUIRED_FILES = ("weights.pt", "config.yaml", "vocab_franco.json", "vocab_arabic.json")
SAMPLE_ROWS = (
    "ana 3ayza aroo7 el gam3a",
    "enty fein?\nana gamb el bet",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "checkpoints" / "m2_f3_2026-12-12_full",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    args = parser.parse_args()
    folder = args.checkpoint

    missing = [name for name in REQUIRED_FILES if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{folder} is missing required checkpoint files: {missing}")

    config = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8")) or {}
    model_config = config.get("model", {})
    if model_config.get("name") != "bilstm_ctc":
        raise ValueError(f"Expected an M2 bilstm_ctc checkpoint, found {model_config.get('name')!r}")
    if model_config.get("feature", model_config.get("feature_mode")) != "embedding":
        raise ValueError("Expected the frozen M2 F3 embedding checkpoint")

    import torch
    from src.models.bilstm_ctc import BiLSTMCTC
    from src.preprocessing.noise import line_mask
    from src.preprocessing.normalizer import unify_line_breaks

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    model = BiLSTMCTC.load(folder, map_location=device)
    model.eval()
    if (len(model.franco_vocab), len(model.arabic_vocab)) != (257, 258):
        raise ValueError(
            "Unexpected checkpoint vocabulary sizes: "
            f"Franco={len(model.franco_vocab)}, Arabic={len(model.arabic_vocab)}"
        )

    results = {}
    for decoder, options in (
        ("greedy", {}),
        ("prefix_beam_width4_top16", {
            "decode": "prefix_beam", "beam_width": 4, "token_top_k": 16,
        }),
    ):
        predictions = model.predict(SAMPLE_ROWS, batch_size=2, **options)
        if len(predictions) != len(SAMPLE_ROWS) or not all(isinstance(x, str) for x in predictions):
            raise RuntimeError(f"{decoder} did not return one string for each sample row")
        for source, prediction in zip(SAMPLE_ROWS, predictions):
            if line_mask(unify_line_breaks(source)) != line_mask(unify_line_breaks(prediction)):
                raise RuntimeError(f"{decoder} changed the source line layout")
            if re.search(r"[0-9]", prediction):
                raise RuntimeError(f"{decoder} returned ASCII digits after formatting")
        results[decoder] = predictions

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps({
        "status": "passed",
        "checkpoint": str(folder.resolve()),
        "device": device,
        "feature": model.feature_mode,
        "vocabulary_sizes": {
            "franco": len(model.franco_vocab),
            "arabic": len(model.arabic_vocab),
        },
        "sample_rows": len(SAMPLE_ROWS),
        "decoders": results,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
