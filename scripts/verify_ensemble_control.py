"""Rebuild the frozen development control in memory without changing any artifacts."""
import hashlib
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.score_test_like import DEFAULT_MANIFEST, check_file, check_manifest, fingerprint, load_dev
from src.evaluation.metrics import corpus_metrics
from src.inference.consensus import guarded_vote
from src.preprocessing.noise import line_mask

CONTROL = ROOT / "experiments/ensemble_m124_control.json"


def prediction_digest(ids, texts):
    """Stable across Parquet writers. Include row boundaries, layout and order."""
    if len(ids) != len(texts):
        raise ValueError("Missing or extra predictions")
    digest = hashlib.sha256()
    for row_id, text in zip(ids, texts):
        row = json.dumps([row_id, text], ensure_ascii=False, separators=(",", ":"))
        digest.update((row + "\n").encode("utf-8"))
    return digest.hexdigest()


def verify():
    spec = json.loads(CONTROL.read_text(encoding="utf-8"))
    dev = load_dev(ROOT / "data/processed/rows_dev.parquet")
    problems = check_manifest(dev, DEFAULT_MANIFEST)
    if problems or fingerprint(dev) != spec["dev_sha256"]:
        raise ValueError(f"Development data or views changed: {problems}")

    inputs = []
    for item in spec["inputs"]:
        path = ROOT / "experiments/results" / item["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Changed control input: {path.name}")
        table = pq.read_table(path).to_pydict()
        check_file(table, dev, False)
        inputs.append(table["Predicted"])

    predictions = []
    for source, candidates in zip(dev["Franco_clean"], zip(*inputs)):
        text = guarded_vote(source, candidates, threshold=spec["threshold"])
        if line_mask(text) != line_mask(source):
            raise ValueError("Control lost the source line layout")
        predictions.append(text)
    if prediction_digest(dev["ID"], predictions) != spec["prediction_sha256"]:
        raise ValueError("Ensemble predictions differ from the frozen control")
    metrics = corpus_metrics(dev["Egyptian"], predictions)
    if metrics != spec["metrics"]:
        raise ValueError(f"Control metrics changed: {metrics}")
    print(f"Verified {metrics['rows']} documents, CER {metrics['cer']:.4%}, WER {metrics['wer']:.4%}")


if __name__ == "__main__":
    verify()
