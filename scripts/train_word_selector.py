"""Train the learned word selector on dev and report it on held-out halves (dev only).

    python scripts/train_word_selector.py                 # report held-out, fit on all dev, save
    python scripts/train_word_selector.py --check         # recompute held-out, compare with the frozen control
    python scripts/train_word_selector.py --shuffle-labels --no-save   # leakage control: expect no gain

Dev is split in two halves by a hash of the row ID. For each half, the classifier
is trained on that half's slots, the switching margin is chosen on that same
half, and the result is scored on the other half; every reported number is from
rows the classifier and margin never saw. The saved selector is then fitted on
all of dev. Inputs are the frozen control's four prediction files, and the vote
is rebuilt and checked against that control. The test set is never read.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.score_test_like import DEFAULT_MANIFEST, check_manifest, fingerprint, load_dev, views
from scripts.verify_ensemble_control import CURRENT as BASE_CONTROL, prediction_digest
from src.evaluation.metrics import corpus_metrics
from src.inference.consensus import weighted_guarded_vote
from src.inference.word_selector import (MODELS, Candidates, WordSelector, choose, m1_key, new_classifier,
                                         replace_words)

M1_CHECKPOINT = ROOT / "checkpoints/m1_f1_2026-12-15_wordlm"
OUTPUT = ROOT / "checkpoints/word_selector_v1"
CONTROL = ROOT / "experiments/word_selector_control.json"
MARGINS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)


def fold_of(row_id) -> int:
    return int(hashlib.sha256(str(row_id).encode()).hexdigest(), 16) % 2


def load_inputs(control):
    spec = json.loads(Path(control).read_text(encoding="utf-8"))
    dev = load_dev(ROOT / "data/processed/rows_dev.parquet")
    problems = check_manifest(dev, DEFAULT_MANIFEST)
    if problems or fingerprint(dev) != spec["dev_sha256"]:
        raise ValueError(f"Development data or views changed: {problems}")
    by_model = {}
    for item in spec["inputs"]:
        table = pq.read_table(ROOT / "experiments/results" / item["path"]).to_pydict()
        if list(table["ID"]) != list(dev["ID"]):
            raise ValueError(f"{item['path']}: IDs or order differ from dev")
        if prediction_digest(table["ID"], table["Predicted"]) != item["prediction_sha256"]:
            raise ValueError(f"Changed control input: {item['path']}")
        by_model[item["model"]] = table["Predicted"]
    order = [by_model[m] for m in spec["order"]]
    vote = [weighted_guarded_vote(src, cands, tuple(spec["weights"]), spec["threshold"], row_id=rid)
            for rid, src, cands in zip(dev["ID"], dev["Franco_clean"], zip(*order))]
    if prediction_digest(dev["ID"], vote) != spec["prediction_sha256"]:
        raise ValueError("Rebuilt vote differs from the frozen control")
    return spec, dev, vote, [by_model[m] for m in MODELS]


def held_out(X, meta, folds, shuffle=False):
    """Per half: fit on it, pick the margin on it, choose words on the other half."""
    label = np.array([m[5] for m in meta])
    gain = np.array([m[6] for m in meta])
    row_fold = folds[np.array([m[0] for m in meta])]
    replacements, report = {}, []
    for f in (0, 1):
        tune = row_fold == f
        fit = tune & (label >= 0)
        y = label[fit]
        if shuffle:
            y = np.random.default_rng(0).permutation(y)
        clf = new_classifier().fit(X[fit], y)
        p = clf.predict_proba(X)[:, 1]
        tune_rows, test_rows = np.flatnonzero(tune), np.flatnonzero(~tune)
        gains = {}
        for margin in MARGINS:
            chosen = choose(p, meta, margin, tune_rows)
            gains[margin] = int(sum(gain[i] for i in tune_rows
                                    if meta[i][:3] in chosen and chosen[meta[i][:3]] == meta[i][3] and label[i] >= 0))
        margin = max(MARGINS, key=lambda m: (gains[m], -m))
        chosen = choose(p, meta, margin, test_rows)
        replacements.update(chosen)
        report.append({"tuned_on_half": f, "margin": margin, "switches_on_other_half": len(chosen),
                       "tune_half_gain_by_margin": {str(m): g for m, g in gains.items()}})
    return replacements, report


def summarize(dev, texts, ids_subset=None):
    keep = range(len(dev["ID"])) if ids_subset is None else [i for i, r in enumerate(dev["ID"]) if r in ids_subset]
    m = corpus_metrics([dev["Egyptian"][i] for i in keep], [texts[i] for i in keep])
    return {k: m[k] for k in ("cer", "wer", "char_errors", "reference_characters", "word_errors", "rows")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-control", type=Path, default=BASE_CONTROL, help="vote control whose inputs are used")
    ap.add_argument("--m1-checkpoint", type=Path, default=M1_CHECKPOINT)
    ap.add_argument("--output", type=Path, default=OUTPUT)
    ap.add_argument("--control", type=Path, default=CONTROL, help="frozen selector control")
    ap.add_argument("--check", action="store_true", help="compare the held-out result with --control; save nothing")
    ap.add_argument("--write-control", action="store_true", help="freeze the held-out result into --control")
    ap.add_argument("--shuffle-labels", action="store_true", help="leakage control: train on shuffled labels")
    ap.add_argument("--no-save", action="store_true", help="do not fit and save the final selector")
    args = ap.parse_args(argv)

    spec, dev, vote, predictions = load_inputs(args.base_control)
    print(f"Vote rebuilt and verified: {spec['name']}")
    candidates = Candidates.from_m1(args.m1_checkpoint)
    # The dev predictions were decoded from Franco_clean, so the features read the same text.
    X, meta = candidates.build(dev["Franco_clean"], vote, predictions, dev["Egyptian"])
    label = np.array([m[5] for m in meta])
    print(f"{len(meta):,} candidates in {len({m[:3] for m in meta}):,} slots, {int((label >= 0).sum()):,} labelled")

    folds = np.array([fold_of(r) for r in dev["ID"]])
    replacements, report = held_out(X, meta, folds, args.shuffle_labels)
    selected = replace_words(vote, replacements)
    matched = set(views(dev)["matched_structure"])
    result = {"full": summarize(dev, selected), "matched_structure": summarize(dev, selected, matched)}
    base = {"full": summarize(dev, vote), "matched_structure": summarize(dev, vote, matched)}
    for view in result:
        print(f"Held-out {view}: vote CER {base[view]['cer']:.4%} -> selector {result[view]['cer']:.4%} "
              f"({base[view]['char_errors']:,} -> {result[view]['char_errors']:,} errors), "
              f"WER {base[view]['wer']:.4%} -> {result[view]['wer']:.4%}")
    for r in report:
        print(f"  half {r['tuned_on_half']}: margin {r['margin']}, {r['switches_on_other_half']:,} switches on the other half")
    digest = prediction_digest(dev["ID"], selected)

    if args.check:
        frozen = json.loads(args.control.read_text(encoding="utf-8"))
        if digest != frozen["held_out_sha256"] or result != frozen["held_out_metrics"]:
            raise SystemExit("Held-out selector result differs from the frozen control")
        print(f"Verified {frozen['name']}: held-out CER {result['full']['cer']:.4%}")
        return 0
    if args.shuffle_labels:
        return 0

    margins = {r["margin"] for r in report}
    margin = margins.pop() if len(margins) == 1 else max(
        MARGINS, key=lambda m: sum(r["tune_half_gain_by_margin"][str(m)] for r in report))
    info = {"name": "word_selector_v1", "base_control": spec["name"], "m1_checkpoint": args.m1_checkpoint.name,
            "m1_sha256": m1_key(args.m1_checkpoint),
            "classifier": "HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, "
                          "l2_regularization=1.0, random_state=0)",
            "trained_rows": int((label >= 0).sum()), "held_out_metrics": result}
    if args.write_control:
        import sklearn
        control = dict(info, margin=margin, folds="sha256(str(ID)) % 2", halves=report,
                       base_metrics=base, held_out_sha256=digest, sklearn=sklearn.__version__)
        args.control.write_text(json.dumps(control, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote {args.control}")
    if not args.no_save:
        fit = label >= 0
        selector = WordSelector(new_classifier().fit(X[fit], label[fit]), margin, candidates, info)
        selector.save(args.output)
        print(f"Saved {args.output} (margin {margin}, fitted on all {int(fit.sum()):,} labelled dev candidates)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
