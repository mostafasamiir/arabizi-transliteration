"""Rebuild a frozen development control in memory without changing any artifacts.

    python scripts/verify_ensemble_control.py                      # current control (all four models updated)
    python scripts/verify_ensemble_control.py --control experiments/ensemble_m1234_m2ft_control.json
    python scripts/verify_ensemble_control.py --control experiments/ensemble_m1234_wordlm_control.json
    python scripts/verify_ensemble_control.py --control experiments/ensemble_m1234_control.json
    python scripts/verify_ensemble_control.py --control experiments/ensemble_m124_control.json
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import rapidfuzz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.score_test_like import DEFAULT_MANIFEST, check_file, check_manifest, fingerprint, load_dev
from src.evaluation.metrics import corpus_metrics
from src.inference.consensus import guarded_vote, weighted_guarded_vote
from src.preprocessing.noise import line_mask

CONTROL = ROOT / "experiments/ensemble_m124_control.json"     # first control, still verifiable
PREVIOUS = ROOT / "experiments/ensemble_m1234_control.json"   # M1234 with the E7 M1, 9.5288%
WORDLM = ROOT / "experiments/ensemble_m1234_wordlm_control.json"   # M1 with word_lm, 9.4868%
M2FT = ROOT / "experiments/ensemble_m1234_m2ft_control.json"       # + fine-tuned M2, 9.4760%
CURRENT = ROOT / "experiments/ensemble_m1234_newmodels_control.json"  # + fine-tuned M3, continued M4, 9.4307%


def prediction_digest(ids, texts):
    """Stable across Parquet writers. Include row boundaries, layout and order."""
    if len(ids) != len(texts):
        raise ValueError("Missing or extra predictions")
    digest = hashlib.sha256()
    for row_id, text in zip(ids, texts):
        row = json.dumps([row_id, text], ensure_ascii=False, separators=(",", ":"))
        digest.update((row + "\n").encode("utf-8"))
    return digest.hexdigest()


def verify(control=CURRENT):
    spec = json.loads(Path(control).read_text(encoding="utf-8"))
    # Tied optimal alignments may resolve differently in another RapidFuzz version.
    version_note = ("" if rapidfuzz.__version__ == spec["rapidfuzz"] else
                    f" (RapidFuzz {rapidfuzz.__version__} installed, control made with {spec['rapidfuzz']})")
    if version_note:
        print("Warning:" + version_note)
    dev = load_dev(ROOT / "data/processed/rows_dev.parquet")
    problems = check_manifest(dev, DEFAULT_MANIFEST)
    if problems or fingerprint(dev) != spec["dev_sha256"]:
        raise ValueError(f"Development data or views changed: {problems}")

    inputs = []
    for item in spec["inputs"]:
        path = ROOT / "experiments/results" / item["path"]
        table = pq.read_table(path).to_pydict()
        # Content, not file bytes: a re-written file with the same predictions still matches.
        if prediction_digest(table["ID"], table["Predicted"]) != item["prediction_sha256"]:
            raise ValueError(f"Changed control input: {path.name}")
        check_file(table, dev, False)
        inputs.append(table["Predicted"])

    predictions = []
    for row_id, source, candidates in zip(dev["ID"], dev["Franco_clean"], zip(*inputs)):
        if spec.get("rule") == "weighted":     # order and weights come from the manifest
            text = weighted_guarded_vote(source, candidates, tuple(spec["weights"]),
                                         spec["threshold"], row_id=row_id)
        else:                                  # m124_guarded_v1 has no rule field
            text = guarded_vote(source, candidates, threshold=spec["threshold"], row_id=row_id)
        if line_mask(text) != line_mask(source):
            raise ValueError(f"Control lost the source line layout for row {row_id}")
        predictions.append(text)
    if prediction_digest(dev["ID"], predictions) != spec["prediction_sha256"]:
        raise ValueError("Ensemble predictions differ from the frozen control" + version_note)
    metrics = corpus_metrics(dev["Egyptian"], predictions)
    if metrics != spec["metrics"]:
        raise ValueError(f"Control metrics changed: {metrics}{version_note}")
    print(f"Verified {spec['name']}: {metrics['rows']} documents, CER {metrics['cer']:.4%}, WER {metrics['wer']:.4%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--control", type=Path, default=CURRENT, help="frozen control manifest")
    verify(parser.parse_args().control)
