"""
M3 decoding study (Member 3): the same trained weights, several decoders.

Why. Only the decoder changes between settings, so any difference in CER
comes from search alone. The questions (Member 1's CER plan, M3.1/M3.2):

1. Does beam search stop too early? The team setting (beam 5, length
   penalty 0.6, ``k_finished``) ends an item once 5 hypotheses have ended;
   ``bounded`` waits until no live path can still win.
2. Which width / length penalty is best for CER, and what does it cost?
3. Would picking another of the top candidates help (oracle gap), and does
   minimum-expected-edit reranking (MBR) get any of it without references?
4. Are errors more frequent near chunk joins than inside chunks?

Every setting is scored on complete documents with ``metrics.py`` (global
CER = summed edits / summed reference characters), on the given split and on
its matched-structure and test-like rows. Each setting is compared with the
control: total edit change, rows improved / worsened, and a paired bootstrap
(whole documents resampled 1,000 times) for the CER change.

Rules. Input is ``Franco_clean`` (INTERFACES §8.1). Screen on ``dev_small``
(188 rows; it overlaps dev and already picked the checkpoint, so it is not an
independent result); confirm finalists on full dev with ``scripts/evaluate.py``.
The oracle uses references and is analysis only, never a decoder choice.

Usage (from the project root)
-----------------------------
    python scripts/m3_decode_study.py --checkpoint checkpoints/m3_f3f4_2026-12-12_full --split dev_small
    python scripts/m3_decode_study.py --checkpoint ... --split dev --settings beam:5:0.6:k_finished beam:5:0.6:bounded --candidates 0
    python scripts/m3_decode_study.py --checkpoint ... --split dev_small --rows 3 --device cpu   # smoke run

Settings are ``greedy`` or ``beam:<width>:<length penalty>:<k_finished|bounded>``.
Writes ``<out-dir>/summary.json``, ``summary.md``, one ``<setting>_predictions.parquet``
per setting and, with ``--candidates N``, ``candidates.parquet`` for the control.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import clean_metric_text, corpus_metrics, edit_distance  # noqa: E402
from src.preprocessing.chunker import join_row  # noqa: E402
from src.preprocessing.cleaner import to_arabic_digits  # noqa: E402

DEFAULT_SETTINGS = ("greedy", "beam:3:0.6:k_finished", "beam:5:0.6:k_finished", "beam:5:0.6:bounded",
                    "beam:3:0.6:bounded", "beam:5:0.4:k_finished", "beam:5:0.8:k_finished")
CONTROL = "beam:5:0.6:k_finished"          # the team setting (INTERFACES §7.1)
JOIN_WINDOW = 5                            # characters on each side of a chunk join
MARK = ""                            # private-use marker for join positions
REPEAT_RE = re.compile(r"(.{2,12}?)\1{3,}", re.DOTALL)   # a span repeated 4+ times in a row


# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------

def parse_setting(text: str) -> dict:
    """``greedy`` or ``beam:K:ALPHA:STOP`` -> dict with a file-safe ``name``.

    >>> parse_setting("beam:5:0.6:bounded")["name"]
    'beam5_a0.6_bounded'
    >>> parse_setting("greedy")
    {'decode': 'greedy', 'name': 'greedy', 'spec': 'greedy'}
    """
    if text == "greedy":
        return {"decode": "greedy", "name": "greedy", "spec": text}
    parts = text.split(":")
    if len(parts) != 4 or parts[0] != "beam" or parts[3] not in ("k_finished", "bounded"):
        raise ValueError(f"bad setting {text!r}; use greedy or beam:<width>:<alpha>:<k_finished|bounded>")
    width, alpha = int(parts[1]), float(parts[2])
    if width < 1 or alpha < 0:
        raise ValueError(f"bad setting {text!r}: width >= 1 and alpha >= 0 needed")
    return {"decode": "beam", "beam_size": width, "length_penalty": alpha, "beam_stop": parts[3],
            "name": f"beam{width}_a{alpha:g}_{parts[3]}", "spec": text}


def apply_setting(model, setting: dict) -> None:
    model.decode_mode = setting["decode"]
    if setting["decode"] == "beam":
        model.beam_size = setting["beam_size"]
        model.length_penalty = setting["length_penalty"]
        model.beam_stop = setting["beam_stop"]


# ---------------------------------------------------------------------------
# scoring helpers
# ---------------------------------------------------------------------------

def metric_text(text: str) -> str:
    """The exact text metrics.py compares (P6 then P3)."""
    return clean_metric_text(to_arabic_digits(text))


def edit_ops(reference: str, prediction: str) -> Counter:
    """Insertions / deletions / substitutions turning the reference into the prediction.

    >>> sorted(edit_ops("abc", "abxd").items())
    [('insertions', 1), ('substitutions', 1)]
    """
    from rapidfuzz.distance import Levenshtein
    names = {"insert": "insertions", "delete": "deletions", "replace": "substitutions"}
    return Counter(names[op.tag] for op in Levenshtein.editops(metric_text(reference), metric_text(prediction)))


def joined_with_marks(plan, outputs: list[str]) -> tuple[str, list[int]] | None:
    """The metric text of a row and the positions of its chunk joins (None if they can't be placed).

    A marker is added after every chunk but the last of its line; after P6/P3
    cleanup the markers' positions are the join positions. If cleanup around
    a marker would change the text (rare: spaces on both sides), the row is
    skipped rather than guessed.
    """
    marked = []
    for i, out in enumerate(outputs):
        nxt_same_line = i + 1 < len(plan.chunks) and plan.chunks[i + 1].line == plan.chunks[i].line
        marked.append(out + MARK if nxt_same_line else out)
    text = metric_text(join_row(plan, marked))
    positions, clean = [], []
    for ch in text:
        if ch == MARK:
            positions.append(len(clean))
        else:
            clean.append(ch)
    clean_text = "".join(clean)
    if clean_text != metric_text(join_row(plan, outputs)):
        return None
    return clean_text, positions


def join_errors(reference: str, plan, outputs: list[str]) -> dict | None:
    """Edits within JOIN_WINDOW characters of a chunk join vs elsewhere (prediction positions)."""
    from rapidfuzz.distance import Levenshtein
    placed = joined_with_marks(plan, outputs)
    if placed is None:
        return None
    hyp, joins = placed
    near_pos = set()
    for j in joins:
        near_pos.update(range(max(0, j - JOIN_WINDOW), min(len(hyp) + 1, j + JOIN_WINDOW)))
    near = sum(1 for op in Levenshtein.editops(metric_text(reference), hyp) if op.dest_pos in near_pos)
    total = edit_distance(metric_text(reference), hyp)
    near_chars = len([p for p in near_pos if p < len(hyp)])
    return {"near_edits": near, "other_edits": total - near, "near_chars": near_chars,
            "other_chars": len(hyp) - near_chars, "joins": len(joins)}


def bootstrap_delta(control_edits, edits, ref_lens, rounds: int = 1000, seed: int = 0) -> dict:
    """Paired bootstrap over whole documents of the global CER change (setting - control)."""
    import numpy as np
    a, b, n = (np.asarray(x, dtype=np.float64) for x in (control_edits, edits, ref_lens))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n), size=(rounds, len(n)))
    deltas = (b[idx].sum(1) - a[idx].sum(1)) / n[idx].sum(1)
    return {"rounds": rounds, "p2.5": float(np.percentile(deltas, 2.5)),
            "p97.5": float(np.percentile(deltas, 97.5)),
            "share_better": float((deltas < 0).mean())}


def view_scores(references, predictions, ids, views: dict) -> dict:
    out = {}
    for name, keep in views.items():
        if not keep:
            continue
        m = corpus_metrics([references[i] for i in keep], [predictions[i] for i in keep],
                           reference_ids=[ids[i] for i in keep], prediction_ids=[ids[i] for i in keep])
        out[name] = {"rows": m["rows"], "cer": m["cer"], "wer": m["wer"], "char_errors": m["char_errors"],
                     "reference_characters": m["reference_characters"]}
    return out


# ---------------------------------------------------------------------------
# candidates: oracle gap and minimum expected edits
# ---------------------------------------------------------------------------

def mbr_pick(cands: list[dict]) -> str:
    """The candidate with the lowest expected edit distance to the others (weights: softmax of log P).

    >>> mbr_pick([{"text": "ab", "log_prob": -1.0}, {"text": "abc", "log_prob": -1.1},
    ...           {"text": "abc", "log_prob": -1.2}])
    'abc'
    """
    import math
    if not cands:
        return ""
    top = max(c["log_prob"] for c in cands)
    w = [math.exp(c["log_prob"] - top) for c in cands]
    z = sum(w)
    w = [x / z for x in w]
    risks = [sum(wj * edit_distance(ci["text"], cj["text"]) for wj, cj in zip(w, cands)) for ci in cands]
    return cands[min(range(len(cands)), key=lambda i: (risks[i], i))]["text"]


def oracle_row(reference: str, plan, cands: list[list[dict]]) -> list[str]:
    """One pass of coordinate search over chunk choices against the reference (analysis only)."""
    choice = [c[0]["text"] if c else "" for c in cands]
    ref = metric_text(reference)
    best = edit_distance(ref, metric_text(join_row(plan, choice)))
    for k, options in enumerate(cands):
        for option in options[1:]:
            trial = choice[:k] + [option["text"]] + choice[k + 1:]
            d = edit_distance(ref, metric_text(join_row(plan, trial)))
            if d < best:
                best, choice = d, trial
    return choice


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def read_split(data_dir: Path, split: str, rows: int | None) -> dict:
    import pyarrow.parquet as pq
    from src.preprocessing.noise import faq_exclusion_reason, structure_matches
    d = pq.read_table(data_dir / "processed" / f"rows_{split}.parquet",
                      columns=["ID", "Franco_clean", "Egyptian"]).to_pydict()
    if rows:
        d = {k: v[:rows] for k, v in d.items()}
    n = len(d["ID"])
    d["views"] = {
        "matched_structure": [i for i in range(n) if structure_matches(d["Franco_clean"][i], d["Egyptian"][i])],
        "test_like": [i for i in range(n) if not faq_exclusion_reason(d["Franco_clean"][i], d["Egyptian"][i])],
    }
    return d


def summarise_stats(stats_rows) -> dict:
    flat = [s for row in stats_rows for s in row if s]
    if not flat:
        return {}
    reasons = Counter(s["reason"] for s in flat)
    return {"chunks": len(flat), "reasons": dict(reasons),
            "could_improve": sum(bool(s.get("could_improve")) for s in flat),
            "best_from_cap": sum(s.get("best_status") == "cap" or s.get("reason") == "cap" for s in flat),
            "mean_steps": sum(s.get("steps", 0) for s in flat) / len(flat)}


def run_setting(model, setting: dict, data: dict, batch_size: int, n_best: int | None, device: str) -> dict:
    import torch
    apply_setting(model, setting)
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    done = model.predict_chunks(data["Franco_clean"], batch_size=batch_size, with_stats=True,
                                n_best=n_best if setting["decode"] == "beam" else None)
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    done["seconds"] = seconds
    done["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if device == "cuda" else None
    done["rows"] = [to_arabic_digits(join_row(p, o)) for p, o in zip(done["plans"], done["outputs"])]
    return done


def score_rows(name: str, data: dict, predictions: list[str], extra: dict | None = None) -> dict:
    refs, ids = data["Egyptian"], data["ID"]
    m = corpus_metrics(refs, predictions, reference_ids=ids, prediction_ids=ids)
    ops = Counter()
    per_row = []
    repeats_pred = repeats_ref = 0
    for r, p in zip(refs, predictions):
        ops.update(edit_ops(r, p))
        per_row.append(edit_distance(metric_text(r), metric_text(p)))
        repeats_pred += len(REPEAT_RE.findall(p))
        repeats_ref += len(REPEAT_RE.findall(r))
    pred_len = sum(len(metric_text(p)) for p in predictions)
    return {"setting": name, "cer": m["cer"], "wer": m["wer"], "exact_match": m["exact_match"],
            "char_errors": m["char_errors"], "reference_characters": m["reference_characters"],
            "word_errors": m["word_errors"], "reference_words": m["reference_words"],
            "insertions": ops["insertions"], "deletions": ops["deletions"], "substitutions": ops["substitutions"],
            "output_to_reference_length": pred_len / max(1, m["reference_characters"]),
            "repeated_spans": {"predictions": repeats_pred, "references": repeats_ref},
            "views": view_scores(refs, predictions, ids, data["views"]),
            "row_edits": per_row, **(extra or {})}


def compare(result: dict, control: dict, ref_lens: list[int], rounds: int) -> dict:
    a, b = control["row_edits"], result["row_edits"]
    return {"edit_change": sum(b) - sum(a), "cer_change": result["cer"] - control["cer"],
            "rows_improved": sum(y < x for x, y in zip(a, b)), "rows_worse": sum(y > x for x, y in zip(a, b)),
            "bootstrap": bootstrap_delta(a, b, ref_lens, rounds)}


def write_markdown(path: Path, summary: dict) -> None:
    lines = [f"# M3 decoding study: `{summary['checkpoint']}` on {summary['split']} "
             f"({summary['rows']} rows, input Franco_clean)", "",
             f"Control: `{summary['control']}`. Device {summary['device']}, batch {summary['batch_size']}. "
             "CER change < 0 is better; the 95% range is a paired bootstrap over whole documents.", "",
             "| Setting | CER | WER | matched CER | ins / del / sub | ΔCER vs control | 95% range | "
             "rows better / worse | time (s) | peak GPU MB | chunks stopped while a live path could still win (bound) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in summary["settings"]:
        c = r.get("vs_control", {})
        boot = c.get("bootstrap", {})
        matched = r["views"].get("matched_structure", {}).get("cer")
        matched_text = "" if matched is None else f"{matched:.4f}"
        boot_text = f"{boot['p2.5']:+.4f} … {boot['p97.5']:+.4f}" if boot else ""
        lines.append(
            f"| {r['setting']} | {r['cer']:.4f} | {r['wer']:.4f} | "
            f"{matched_text} | "
            f"{r['insertions']} / {r['deletions']} / {r['substitutions']} | "
            f"{c.get('cer_change', 0):+.4f} | "
            f"{boot_text} | "
            f"{c.get('rows_improved', '')} / {c.get('rows_worse', '')} | "
            f"{r.get('seconds', 0):.0f} | {r.get('peak_gpu_mb') or ''} | "
            f"{r.get('beam', {}).get('could_improve', '')} |")
    if "joins" in summary:
        j = summary["joins"]
        lines += ["", f"**Chunk joins** (control, {j['rows']} rows, {j['joins']} joins): "
                  f"error rate within {JOIN_WINDOW} chars of a join {j['near_rate']:.4f} "
                  f"vs elsewhere {j['other_rate']:.4f}; {j['skipped']} rows skipped."]
    if "candidates" in summary:
        c = summary["candidates"]
        lines += ["", f"**Candidates** (top {c['n_best']} per chunk of the control): oracle CER "
                  f"{c['oracle_cer']:.4f} (gap {c['oracle_gap']:+.4f}, uses references: analysis only); "
                  f"MBR reranking is a setting above."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--split", choices=("dev_small", "dev"), default="dev_small")
    parser.add_argument("--settings", nargs="+", default=list(DEFAULT_SETTINGS))
    parser.add_argument("--control", default=CONTROL)
    parser.add_argument("--candidates", type=int, default=5, help="top-N per chunk for the control (0: skip)")
    parser.add_argument("--rows", type=int, help="first N rows only (smoke runs)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args(argv)

    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from src.models.seq2seq_attention import Seq2SeqAttention

    settings = [parse_setting(s) for s in args.settings]
    control = parse_setting(args.control)
    if control["name"] not in {s["name"] for s in settings}:
        settings.insert(0, control)
    settings.sort(key=lambda s: s["name"] != control["name"])           # control first
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.out_dir or (PROJECT_ROOT / "experiments" / "results" / "m3_decode_study"
                               / f"{args.checkpoint.name}_{args.split}")
    out_dir.mkdir(parents=True, exist_ok=True)

    data = read_split(args.data_dir, args.split, args.rows)
    model = Seq2SeqAttention.load(args.checkpoint, map_location=device)
    model.eval()
    ref_lens = [len(metric_text(r)) for r in data["Egyptian"]]
    print(f"{args.split}: {len(data['ID'])} rows; matched {len(data['views']['matched_structure'])}, "
          f"test-like {len(data['views']['test_like'])}; device {device}")

    results, control_result, control_run = [], None, None
    for setting in settings:
        is_control = setting["name"] == control["name"]
        n_best = args.candidates if (is_control and args.candidates > 0) else None
        run = run_setting(model, setting, data, args.batch_size, n_best, device)
        extra = {"spec": setting["spec"], "seconds": round(run["seconds"], 1), "peak_gpu_mb": run["peak_gpu_mb"]}
        if setting["decode"] == "beam":
            extra["beam"] = summarise_stats(run["stats"])
        res = score_rows(setting["name"], data, run["rows"], extra)
        if is_control:
            control_result, control_run = res, run
        else:
            res["vs_control"] = compare(res, control_result, ref_lens, args.bootstrap)
        results.append(res)
        pq.write_table(pa.Table.from_pydict({"ID": data["ID"], "Franco": data["Franco_clean"],
                                             "Egyptian": data["Egyptian"], "Predicted": run["rows"],
                                             "edits": res["row_edits"]}),
                       out_dir / f"{setting['name']}_predictions.parquet")
        print(f"  {setting['name']:<26} CER {res['cer']:.4f}  WER {res['wer']:.4f}  "
              f"{run['seconds']:.0f}s" + (f"  ΔCER {res['vs_control']['cer_change']:+.4f}" if not is_control else ""))

    summary = {"checkpoint": str(args.checkpoint), "split": args.split, "rows": len(data["ID"]),
               "input": "Franco_clean", "device": device, "batch_size": args.batch_size,
               "control": control["name"], "settings": results}

    # chunk joins (control outputs; reference alignment is analysis only)
    totals, skipped = Counter(), 0
    for ref, plan, outs in zip(data["Egyptian"], control_run["plans"], control_run["outputs"]):
        j = join_errors(ref, plan, outs)
        if j is None:
            skipped += 1
        else:
            totals.update(j)
    summary["joins"] = {"rows": len(data["ID"]) - skipped, "skipped": skipped, **dict(totals),
                        "near_rate": totals["near_edits"] / max(1, totals["near_chars"]),
                        "other_rate": totals["other_edits"] / max(1, totals["other_chars"])}

    if args.candidates > 0 and "candidates" in control_run:
        cands = control_run["candidates"]
        rows = []
        for r, row in enumerate(cands):
            for k, options in enumerate(row):
                for rank, c in enumerate(options):
                    rows.append({"ID": data["ID"][r], "k": k, "rank": rank, "text": c["text"],
                                 "log_prob": c["log_prob"], "score": c["score"], "status": c["status"]})
        pq.write_table(pa.Table.from_pylist(rows), out_dir / "candidates.parquet")
        mbr_rows = [to_arabic_digits(join_row(plan, [mbr_pick(c) for c in row]))
                    for plan, row in zip(control_run["plans"], cands)]
        mbr = score_rows("mbr_rerank", data, mbr_rows, {"spec": f"MBR over top {args.candidates} of control"})
        mbr["vs_control"] = compare(mbr, control_result, ref_lens, args.bootstrap)
        results.append(mbr)
        oracle_rows = [to_arabic_digits(join_row(plan, oracle_row(ref, plan, row)))
                       for ref, plan, row in zip(data["Egyptian"], control_run["plans"], cands)]
        oracle = corpus_metrics(data["Egyptian"], oracle_rows, reference_ids=data["ID"], prediction_ids=data["ID"])
        summary["candidates"] = {"n_best": args.candidates,
                                 "mean_per_chunk": len(rows) / max(1, sum(len(row) for row in cands)),
                                 "oracle_cer": oracle["cer"], "oracle_gap": oracle["cer"] - control_result["cer"]}
        print(f"  mbr_rerank                 CER {mbr['cer']:.4f}  ΔCER {mbr['vs_control']['cer_change']:+.4f}")
        print(f"  oracle (references)        CER {oracle['cer']:.4f}")

    for r in results:
        r.pop("row_edits", None)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(out_dir / "summary.md", summary)
    print(f"Wrote {out_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
