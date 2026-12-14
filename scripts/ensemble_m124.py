"""Compare fixed, reference-free M1/M2/M4 voting rules on the frozen dev split."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.score_test_like import (DEFAULT_MANIFEST, check_file, check_manifest,
                                     fingerprint, load_dev, views)
from src.evaluation.metrics import clean_metric_text, edit_distance
from src.inference.consensus import combine
from src.preprocessing.cleaner import to_arabic_digits
from src.preprocessing.noise import line_mask

FILES = {
    "m1": "m1_f1_2026-12-14_official",
    "beam": "m2_paired_handoff/m2_f3_2026-12-14_full-beam4top16",
    "greedy": "m2_paired_handoff/m2_f3_2026-12-14_paired-greedy",
    "m4": "m4_paired_handoff/m4_f3_2026-12-14_paired",
}


def norm(x):
    return clean_metric_text(to_arabic_digits(x))


def line_oracle(refs, base, alternatives):
    """Diagnostic only. Minimize per-line edits where the reference layout matches."""
    chosen = []
    for ref, primary, *others in zip(refs, base, *alternatives):
        mask = line_mask(ref)
        if any(line_mask(s) != mask for s in [primary, *others]):
            chosen.append(primary)
            continue
        lines = zip(*(s.split("\n") for s in [ref, primary, *others]))
        chosen.append("\n".join(min(opts, key=lambda x: edit_distance(r, x))
                                 for r, *opts in lines))
    return sum(edit_distance(r, p) for r, p in zip(refs, chosen))


def evaluate(refs, pred, subsets, baseline):
    # Same whole-document edit counts as corpus_metrics. Cache per-row counts
    # for overlapping views and paired resampling.
    errors = np.array([edit_distance(r, h) for r, h in zip(refs, pred)])
    words = np.array([edit_distance(r.split(), h.split()) for r, h in zip(refs, pred)])
    lens = np.array(list(map(len, refs)))
    wlens = np.array([len(x.split()) for x in refs])
    stats = {}
    for key, ix in subsets.items():
        stats[key] = dict(rows=len(ix), char_errors=int(errors[ix].sum()),
                          cer=float(errors[ix].sum()/lens[ix].sum()),
                          word_errors=int(words[ix].sum()), wer=float(words[ix].sum()/wlens[ix].sum()),
                          exact=int((errors[ix] == 0).sum()))
    if baseline is not None:
        diff = errors - baseline
        rng = np.random.default_rng(42)
        draws = rng.integers(len(refs), size=(1000, len(refs)))
        delta = 100 * diff[draws].sum(axis=1) / lens[draws].sum(axis=1)
        stats["against_beam"] = dict(better=int((diff < 0).sum()), worse=int((diff > 0).sum()),
                                     saved_edits=int(-diff.sum()),
                                     delta_cer_pp_interval=np.percentile(delta, [2.5, 97.5]).tolist())
    return errors, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT/"experiments/results")
    parser.add_argument("--out", type=Path, default=ROOT/"experiments/results/ensemble_m124")
    args = parser.parse_args()
    d = load_dev(ROOT/"data/processed/rows_dev.parquet")
    problems = check_manifest(d, DEFAULT_MANIFEST)
    if problems:
        raise ValueError(problems)
    sources, ids = d["Franco_clean"], d["ID"]
    refs = list(map(norm, d["Egyptian"]))
    index = {i:k for k,i in enumerate(ids)}
    subsets = {k:np.array([index[i] for i in v]) for k,v in views(d).items()}
    results = dict(dev_sha256=fingerprint(d), inputs={}, runs={}, oracle_char_errors={})
    models = {}
    for model, stem in FILES.items():
        path = args.results / (stem + "_predictions.parquet")
        table = pq.read_table(path).to_pydict()
        check_file(table, d, False)
        models[model] = table["Predicted"]
        results["inputs"][model] = dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    args.out.mkdir(parents=True, exist_ok=True)
    baseline = None

    def record(name, predicted, seconds=None):
        errors, stats = evaluate(refs, list(map(norm, predicted)), subsets, baseline)
        if seconds is not None:
            stats["combination_seconds"] = round(seconds, 2)
            output = pa.table(dict(ID=ids, Franco=sources, Egyptian=d["Egyptian"], Predicted=predicted))
            pq.write_table(output, args.out/(name+"_predictions.parquet"))
        results["runs"][name] = stats
        print(name, *(round(stats[v]["cer"]*100, 4) for v in subsets), stats["full_dev"],
              stats.get("against_beam", {}), flush=True)
        return errors

    for name in ("beam", "greedy", "m1", "m4"):
        e = record(name, models[name])
        if name == "beam":
            baseline = e
    for decoder in ("beam", "greedy"):
        rows = list(zip(models[decoder], models["m4"], models["m1"]))
        results[decoder+"_fallback_rows"] = sum(
            any(line_mask(y) != line_mask(x) for y in options) for x, options in zip(sources, rows))
        for strategy in ("medoid", "vote", "substitutions", "words"):
            start = time.perf_counter()
            predicted = [combine(x, options, strategy, strict=True) for x,options in zip(sources, rows)]
            record(decoder+"_"+strategy, predicted, time.perf_counter()-start)
    normalized = {k:list(map(norm, v)) for k,v in models.items()}
    for alt in [("m1",), ("m4",), ("m4","m1")]:
        results["oracle_char_errors"]["beam+" + "+".join(alt)] = line_oracle(
            refs, normalized["beam"], [normalized[k] for k in alt])
    print(results["oracle_char_errors"])
    (args.out/"summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
