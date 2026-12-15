"""Screen paired dev predictions without modifying the frozen M124 run."""
import json
import sys
from functools import lru_cache
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import rapidfuzz
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.score_test_like import DEFAULT_MANIFEST, check_file, check_manifest, fingerprint, load_dev, views
from scripts.verify_ensemble_control import CONTROL, prediction_digest
from src.evaluation.metrics import corpus_metrics
from src.inference.consensus import _edits, combine, guarded_vote
from src.inference.consensus import weighted_line as _weighted_line
from src.preprocessing.noise import line_mask

RESULTS = ROOT / "experiments/results"
OUT = RESULTS / "ensemble_m3_grid"
# G = greedy M2, H = greedy M3. No two decoders of one model vote together.
EXTRA = {
    "G": "m2_paired_handoff/*greedy_predictions.parquet",
    "3": "m3_paired_handoff/*bounded_predictions.parquet",
    "H": "m3_paired_handoff/*greedy_predictions.parquet",
}
VOTES = {
    "equal": (1, 1, 1, 1),
    "favor3": (1, 1, 2, 1),
    "favor23": (1, 2, 2, 1),
}
GUARDS = (0.01, 0.03, 0.05, None)


@lru_cache(maxsize=2048)
def edits(base, text):
    return _edits(base, text)


def weighted_line(lines, weights):
    """The production rule (consensus.weighted_line) with cached alignments."""
    return _weighted_line(lines, weights, edits)


def variants(source, outputs, row_id):
    yield from outputs.items()
    mask = line_mask(source)
    for m2, m3 in (("2", "3"), ("G", "3"), ("2", "H"), ("G", "H")):
        for anchor, second in ((m2, m3), (m3, m2)):
            pair = anchor + second
            yield pair + "1", combine(source, [outputs[k] for k in pair + "1"], row_id=row_id)
            yield pair + "4", guarded_vote(source, [outputs[k] for k in pair + "4"], row_id=row_id)
            order = anchor + second + "41"
            candidates = [outputs[k] for k in order]
            valid = [x for x in candidates if line_mask(x) == mask]
            for label, profile in VOTES.items():
                if not valid:
                    raise ValueError(f"No valid layout on row {row_id}")
                if len(valid) < 4:
                    voted = valid[0]
                else:
                    weights = [profile[int(k)-1] for k in order.translate(str.maketrans("GH", "23"))]
                    voted = "\n".join(weighted_line(lines, weights)
                                       for lines in zip(*(x.split("\n") for x in candidates)))
                yield f"{order}_{label}", voted
    for order in ("341", "H41", "241"):
        yield order, guarded_vote(source, [outputs[k] for k in order], row_id=row_id)


def guard_options(name, voted, outputs, mask):
    """Sweep four-way and M123 votes. Other triples use the frozen 3% guard."""
    if "_" not in name and not (len(name) == 3 and name.endswith("1") and "4" not in name):
        return {name: voted}
    base = outputs[name[0]]
    ratio = Levenshtein.distance(base, voted) / max(1, len(base))
    valid = line_mask(base) == mask
    return {f"{name}_{int(g*100) if g else 'plain'}":
            base if g and valid and ratio >= g else voted for g in GUARDS}


def main():
    spec = json.loads(CONTROL.read_text())
    dev = load_dev(ROOT / "data/processed/rows_dev.parquet")
    if check_manifest(dev, DEFAULT_MANIFEST) or fingerprint(dev) != spec["dev_sha256"]:
        raise ValueError("Frozen dev changed")
    paths = {key: RESULTS / item["path"] for key, item in zip("241", spec["inputs"])}
    for key, pattern in EXTRA.items():
        paths[key], = RESULTS.glob(pattern)
    inputs, hashes = {}, {}
    for key, path in paths.items():
        table = pq.read_table(path).to_pydict()
        check_file(table, dev, False)
        inputs[key] = table["Predicted"]
        hashes[key] = prediction_digest(dev["ID"], inputs[key])
    for key, item in zip("241", spec["inputs"]):
        if hashes[key] != item["prediction_sha256"]:
            raise ValueError(f"Changed control input {key}")
    groups = {name: set(ids) for name, ids in views(dev).items()}
    totals, bad, predictions = {}, {}, {}
    fields = ("rows", "char_errors", "reference_characters", "word_errors", "reference_words", "exact_matches")
    for i, (rid, src, ref) in enumerate(zip(dev["ID"], dev["Franco_clean"], dev["Egyptian"])):
        outputs = {k: v[i] for k, v in inputs.items()}
        scores = {}
        mask = line_mask(src)
        for name, voted in variants(src, outputs, rid):
            options = guard_options(name, voted, outputs, mask)
            for key, text in options.items():
                if text not in scores:
                    m = corpus_metrics([ref], [text])
                    scores[text] = ([m[f] for f in fields], line_mask(text) != mask or not text.strip())
                counts, invalid = scores[text]
                if key not in totals:
                    totals[key] = {view: [0]*len(fields) for view in groups}
                    bad[key], predictions[key] = [], []
                predictions[key].append(text)
                if invalid:
                    bad[key].append(rid)
                for view, ids in groups.items():
                    if rid in ids:
                        totals[key][view] = [a+b for a,b in zip(totals[key][view], counts)]
        if (i+1) % 500 == 0:
            print(i+1, flush=True)
    if prediction_digest(dev["ID"], predictions["241"]) != spec["prediction_sha256"]:
        raise ValueError("M124 replay changed")
    OUT.mkdir(parents=True, exist_ok=True)
    ranked = sorted(totals, key=lambda k: (bool(bad[k]), totals[k]["full_dev"][1]))
    report = {}
    for key in ranked:
        report[key] = {"invalid_rows": bad[key]}
        for view, counts in totals[key].items():
            n, ce, nc, we, nw, exact = counts
            report[key][view] = dict(zip(fields, counts), cer=ce/nc, wer=we/nw)
    for key in dict.fromkeys([ranked[0], next(k for k in ranked if "G" in k and "H" in k and "4" not in k),
                              next(k for k in ranked if "4" not in k), "231_3"]):
        y = predictions[key]
        m = corpus_metrics(dev["Egyptian"], y)
        if any(m[f] != report[key]["full_dev"][f] for f in fields):
            raise ValueError("Aggregated metrics disagree")
        t = pa.table(dict(ID=dev["ID"], Franco=dev["Franco_clean"], Egyptian=dev["Egyptian"], Predicted=y))
        pq.write_table(t, OUT / f"{key}_predictions.parquet")
        report[key]["prediction_sha256"] = prediction_digest(dev["ID"], y)
    result = dict(dev=spec["dev_sha256"], rapidfuzz=rapidfuzz.__version__, inputs=hashes, results=report)
    (OUT / "scores.json").write_text(json.dumps(result, indent=2))
    print("Best valid candidates:", ranked[:10])


if __name__ == "__main__":
    main()
