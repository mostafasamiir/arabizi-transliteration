"""Audit E1 regressions, evaluate document abstention, and export private results."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.ensemble_m124 import FILES, evaluate, norm
from scripts.score_test_like import DEFAULT_MANIFEST, check_file, check_manifest, load_dev, views
from src.inference.consensus import guarded_vote
from src.preprocessing.noise import line_mask
from src.preprocessing.splitter import group_key

RESULTS = ROOT / "experiments/results"
OUT = RESULTS / "ensemble_m124"
GRID = (0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.05, 0.06, 0.08)


def read(dev, stem):
    t = pq.read_table(RESULTS / (stem + "_predictions.parquet")).to_pydict()
    check_file(t, dev, False)
    return t["Predicted"]


def breakdown(diff):
    return dict(rows=len(diff), worse=int((diff > 0).sum()), added=int(diff[diff > 0].sum()),
                better=int((diff < 0).sum()), saved=int(-diff[diff < 0].sum()),
                tied=int((diff == 0).sum()), net_saved=int(-diff.sum()))


def category(ch):
    if ch.isspace():
        return "space" if ch != "\n" else "newline"
    if ch.isdigit():
        return "digit"
    if "\u064b" <= ch <= "\u0652":
        return "mark"
    return "letter" if ch.isalpha() else "other"


def changes(refs, base, voted, losses):
    """Differences in aligned error counts, not causal attributions."""
    delta = Counter()
    for i in losses:
        for text, sign in ((voted[i], 1), (base[i], -1)):
            for op, a, b in Levenshtein.editops(refs[i], text):
                unit = text[b] if op == "insert" else refs[i][a]
                delta[op + "_" + category(unit)] += sign
    return dict(delta.most_common())


def crossfit(folds, ratios, diff):
    # Select a threshold without scoring its own fold. Ties favor less intervention;
    # infinity means "revert nothing", so the check can say the guard should be off.
    fallback = np.zeros(len(diff), dtype=bool)
    records = []
    for fold in range(5):
        test = folds == fold
        cap = max(GRID + (float("inf"),), key=lambda x: (diff[~test & (ratios >= x)].sum(), x))
        selected = test & (ratios >= cap)
        fallback |= selected
        records.append(dict(fold=fold, threshold=None if cap == float("inf") else cap, rows=int(test.sum()),
                            saved_vs_vote=int(diff[selected].sum())))
    return fallback, records


def main():
    d = load_dev(ROOT / "data/processed/rows_dev.parquet")
    problems = check_manifest(d, DEFAULT_MANIFEST)
    if problems:
        raise ValueError(problems)
    src, ids = d["Franco_clean"], d["ID"]
    refs = list(map(norm, d["Egyptian"]))
    idx = {i: k for k, i in enumerate(ids)}
    subsets = {k: np.array([idx[i] for i in v]) for k, v in views(d).items()}
    folds = np.array([int.from_bytes(group_key(x), "big") % 5 for x in src])
    layout = np.array([line_mask(x) == line_mask(y) for x, y in zip(src, refs)])
    m4, m1 = read(d, FILES["m4"]), read(d, FILES["m1"])
    summary = {}
    for name in ("beam", "greedy"):
        base = read(d, FILES[name])
        vote = read(d, "ensemble_m124/" + name + "_vote")
        valid = np.array([line_mask(x) == line_mask(y) for x, y in zip(src, base)])
        ratios = np.array([Levenshtein.distance(x, y) / max(1, len(x)) for x, y in zip(base, vote)])
        eligible = np.where(valid, ratios, -1)
        b, v = list(map(norm, base)), list(map(norm, vote))
        def errors(rows):
            return np.array([Levenshtein.distance(x, y) for x, y in zip(refs, rows)])
        before, after = errors(b), errors(v)
        diff = after - before
        guarded = [guarded_vote(x, models, row_id=i)
                   for i, x, models in zip(ids, src, zip(base, m4, m1))]
        use_base = eligible >= 0.03
        if guarded != [x if flag else y for flag, x, y in zip(use_base, base, vote)]:
            raise ValueError("Guarded inference disagrees with cached E1 predictions")
        if any(line_mask(x) != line_mask(y) for x, y in zip(src, guarded)):
            raise ValueError("Invalid document layout")
        e, stats = evaluate(refs, list(map(norm, guarded)), subsets, None)
        summary[name] = dict(original=breakdown(diff), reverted=breakdown(diff[use_base]),
                             retained=breakdown(diff[~use_base]), guarded=stats,
                             against_single=breakdown(e - before))
        pq.write_table(pa.table(dict(ID=ids, Franco=src, Egyptian=d["Egyptian"], Predicted=guarded)),
                       OUT / (name + "_guarded_predictions.parquet"))
        if name == "greedy":
            continue
        if (before.sum(), after.sum(), (diff > 0).sum()) != (579842, 574253, 703):
            raise ValueError("Unexpected M2 or E1 control")
        loss = np.flatnonzero(diff > 0)
        ops = changes(refs, b, v, loss)
        assert sum(ops.values()) == int(diff[loss].sum())
        out = summary[name]
        out["loss_operations"] = ops
        out["layout_match"] = breakdown(diff[layout])
        out["layout_mismatch"] = breakdown(diff[~layout])
        out["matched"] = breakdown(diff[np.array(d["matched"])])
        out["outside_matched"] = breakdown(diff[~np.array(d["matched"])])
        out["top50_added"] = int(np.sort(diff)[-50:].sum())
        out["sweep_saved_vs_vote"] = {str(t): int(diff[eligible >= t].sum()) for t in GRID}
        choose, records = crossfit(folds, eligible, diff)
        oof = np.where(choose, before, after)
        out["selection_check"] = dict(folds=records, errors=int(oof.sum()),
                                      cer=float(oof.sum()/sum(map(len, refs))))
        draw = np.random.default_rng(42).integers(len(ids), size=(1000, len(ids)))
        lengths = np.array(list(map(len, refs)))
        delta = 100 * (after-e)[draw].sum(axis=1) / lengths[draw].sum(axis=1)
        out["saving_pp_interval_vs_vote"] = np.percentile(delta, [2.5, 97.5]).tolist()
        audit = pa.table(dict(ID=ids, matched=d["matched"], layout_match=layout, fold=folds,
                              beam_errors=before, vote_errors=after, added=diff, change_ratio=ratios,
                              use_base=use_base, guarded_errors=e))
        pq.write_table(audit.sort_by([("added", "descending")]), OUT / "regression_audit.parquet")
    print(json.dumps(summary, indent=2))
    (OUT / "regression_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
