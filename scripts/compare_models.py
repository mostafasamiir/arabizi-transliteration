"""Collect every results file into one comparison table and plots.

Owner: Member 3. Reads the per-run JSON files written by ``scripts/evaluate.py``
(INTERFACES.md §8.3) and the training histories written by
``scripts/train.py`` (``checkpoints/<run>/run_info.json``), then writes::

    <out-dir>/comparison.csv          one row per run, sorted by dev CER (the table view)
    <out-dir>/comparison.md           the same table in Markdown, 4 decimals (for the report)
    <out-dir>/best_per_model.md       the best run of each model M1..M4
    <out-dir>/dev_cer.png             dev CER per run (lower is better)
    <out-dir>/dev_wer.png             dev WER per run
    <out-dir>/dev_small_curves.png    dev_small CER during training, one line per run
    <out-dir>/attention_<i>.png       M3 attention heatmaps (with --attention-checkpoint)

Only results on the **full dev split** are official (INTERFACES §8.1);
``--include-dev-small`` adds the ``experiments/results/dev_small/`` files,
labelled ``dev_small`` in a ``split`` column, and they never become "best".

Usage::

    python scripts/compare_models.py
    python scripts/compare_models.py --results-dir /kaggle/working/arabizi-transliteration/experiments/results
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REQUIRED = ("run_name", "owner", "model", "features", "train_data", "train_steps", "dev_cer", "dev_wer",
            "dev_exact_match", "train_time_min", "checkpoint_path", "config_path", "notes")
COLUMNS = ("rank", "run_name", "model", "features", "train_data", "train_steps", "train_time_min",
           "dev_cer", "dev_wer", "dev_exact_match", "test_like_cer", "matched_cer", "split", "best_of_model",
           "owner", "notes")
# Diagnostic views from scripts/score_test_like.py (INTERFACES §8.1), shown next to the official score.
VIEW_COLUMNS = {"test_like_cer": "test_like", "matched_cer": "matched_structure"}


def add_view_scores(rows: list[dict], scores_path: Path | None) -> int:
    """Copy test-like / matched-structure CER from score_test_like.py's JSON into the rows; return matches.

    Only scores of files predicted from Franco_clean are used; runs without
    a score keep an empty cell (never ranked on these columns).
    """
    if scores_path is None or not Path(scores_path).is_file():
        return 0
    data = json.loads(Path(scores_path).read_text(encoding="utf-8"))
    by_run = {r["run_name"]: r for r in data.get("runs", []) if str(r.get("input", "")).startswith("paired")}
    found = 0
    for row in rows:
        scores = by_run.get(row["run_name"])
        if scores and row.get("split", "dev") == "dev":
            for column, view in VIEW_COLUMNS.items():
                row[column] = scores[view]["cer"]
            found += 1
    return found

# Dev input protocol (INTERFACES §8.1). Results files without "dev_input" were
# predicted from the raw Franco column (before 2026-12-13) and are not ranked
# against runs that used Franco_clean.
DEV_INPUT = "Franco_clean"
OLD_INPUT = "raw Franco (no dev_input field)"


def split_by_protocol(rows: list[dict]) -> "tuple[list[dict], list[dict]]":
    """(runs that used the current dev input, runs that did not)."""
    current = [r for r in rows if r.get("dev_input", OLD_INPUT) == DEV_INPUT]
    other = [r for r in rows if r.get("dev_input", OLD_INPUT) != DEV_INPUT]
    return current, other


# Reference categorical palette (validated: fixed order, never cycled), light mode.
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e6e6e6"


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def load_results(results_dir: Path, *, include_dev_small: bool = False) -> list[dict]:
    """Read and validate ``<run>.json`` files (dev, plus dev_small if asked)."""
    sources = [("dev", Path(results_dir))]
    if include_dev_small:
        sources.append(("dev_small", Path(results_dir) / "dev_small"))
    rows = []
    for split, folder in sources:
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path} is not valid JSON: {exc}") from exc
            if not isinstance(data, dict) or "run_name" not in data:
                continue                                    # not a results file (e.g. a report)
            missing = [k for k in REQUIRED if k not in data]
            if missing:
                raise ValueError(f"{path} is missing results fields {missing} (INTERFACES §8.3)")
            if data["run_name"] != path.stem:
                raise ValueError(f"{path}: run_name {data['run_name']!r} does not match the file name")
            for key in ("dev_cer", "dev_wer", "dev_exact_match"):
                data[key] = float(data[key])
            rows.append({**data, "split": split, "source": str(path)})
    return rows


def comparison_table(rows: list[dict], *, include_other_protocols: bool = False) -> list[dict]:
    """
    Sort by dev CER (official dev first), rank official runs, mark the best run of each model.

    Only runs that used the current dev input (Franco_clean, INTERFACES §8.1)
    are kept, so the CLI and the notebook rank the same runs; pass
    include_other_protocols=True to see old runs (never for the final choice).
    """
    if not include_other_protocols:
        rows, _ = split_by_protocol(rows)
    official = sorted((r for r in rows if r["split"] == "dev"), key=lambda r: (r["dev_cer"], r["run_name"]))
    diagnostic = sorted((r for r in rows if r["split"] != "dev"), key=lambda r: (r["dev_cer"], r["run_name"]))
    best: set[str] = set()
    seen_models: set[str] = set()
    for row in official:
        if row["model"] not in seen_models:
            seen_models.add(row["model"])
            best.add(row["run_name"])
    table = []
    for i, row in enumerate(official, start=1):
        table.append({**row, "rank": i, "best_of_model": row["run_name"] in best})
    for row in diagnostic:
        table.append({**row, "rank": "", "best_of_model": False})
    return table


def find_run_info(row: dict, checkpoints_root: Path) -> Path | None:
    """``run_info.json`` of a run: at its checkpoint_path, or under ``checkpoints/<run_name>``."""
    candidates = []
    ckpt = str(row.get("checkpoint_path", "")).replace("\\", "/")
    if ckpt:
        p = Path(ckpt)
        candidates += [p, ROOT / p]
        if "checkpoints/" in ckpt:                          # e.g. a Kaggle absolute path
            candidates.append(checkpoints_root / ckpt.split("checkpoints/", 1)[1])
    candidates.append(checkpoints_root / row["run_name"])
    for c in candidates:
        if (c / "run_info.json").is_file():
            return c / "run_info.json"
    return None


def load_curves(table: list[dict], checkpoints_root: Path) -> dict[str, list[tuple[int, float]]]:
    """dev_small CER per evaluation step for each run that has a training history."""
    curves = {}
    for row in table:
        path = find_run_info(row, checkpoints_root)
        if path is None:
            continue
        history = json.loads(path.read_text(encoding="utf-8")).get("eval_history", [])
        points = [(int(e["step"]), float(e["cer"])) for e in history if "cer" in e]
        if points:
            curves[row["run_name"]] = points
    return curves


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def _fmt(value, key: str) -> str:
    if key in {"dev_cer", "dev_wer", "dev_exact_match", "test_like_cer", "matched_cer"}:
        return "" if value in ("", None) else f"{float(value):.4f}"
    if key == "train_time_min":
        return f"{float(value):.0f}"
    if key == "best_of_model":
        return "yes" if value else ""
    return str(value).replace("|", "/").replace("\n", " ")


def write_tables(table: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in table:
            writer.writerow({k: row.get(k, "") for k in COLUMNS})
    md_cols = ("rank", "run_name", "model", "features", "train_data", "train_steps", "train_time_min",
               "dev_cer", "dev_wer", "dev_exact_match", "test_like_cer", "matched_cer", "split")
    lines = ["| " + " | ".join(md_cols) + " |", "|" + "|".join(" :--- " for _ in md_cols) + "|"]
    lines += ["| " + " | ".join(_fmt(r.get(k, ""), k) for k in md_cols) + " |" for r in table]
    (out_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    best_cols = ("model", "run_name", "features", "train_data", "dev_cer", "dev_wer", "dev_exact_match",
                 "test_like_cer", "matched_cer")
    best = sorted((r for r in table if r["best_of_model"]), key=lambda r: r["model"])
    lines = ["| " + " | ".join(best_cols) + " |", "|" + "|".join(" :--- " for _ in best_cols) + "|"]
    lines += ["| " + " | ".join(_fmt(r.get(k, ""), k) for k in best_cols) + " |" for r in best]
    (out_dir / "best_per_model.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# plots (static PNG for the report; the CSV/Markdown tables are the table view)
# ---------------------------------------------------------------------------

def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.xaxis.label.set_color(TEXT_SECONDARY)
    ax.yaxis.label.set_color(TEXT_SECONDARY)
    ax.title.set_color(TEXT_PRIMARY)


def plot_metric(table: list[dict], metric: str, path: Path, *, title: str) -> bool:
    """Horizontal bars of one metric for the official runs, best (lowest) on top."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = [r for r in table if r["split"] == "dev"]
    if not runs:
        return False
    runs = sorted(runs, key=lambda r: r[metric])
    labels = [f"{r['run_name']}" for r in runs]
    values = [r[metric] for r in runs]
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(runs) + 1.4), dpi=150)
    y = range(len(runs))[::-1]
    ax.barh(list(y), values, height=0.6, color=SERIES[0], edgecolor="white", linewidth=2)
    ax.set_yticks(list(y), labels)
    ax.set_xlabel(f"{metric.replace('dev_', 'dev ').upper()} (lower is better)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(values) * 1.15 or 1)
    # Selective labels: the best run always; every run only when there are few.
    for i, (yy, v) in enumerate(zip(y, values)):
        if i == 0 or len(runs) <= 8:
            ax.text(v, yy, f"  {v:.4f}", va="center", ha="left", fontsize=8,
                    color=TEXT_PRIMARY if i == 0 else TEXT_SECONDARY)
    ax.set_title(title, loc="left", fontsize=11)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def plot_curves(curves: dict[str, list[tuple[int, float]]], path: Path) -> bool:
    """dev_small CER against training step; at most 8 runs (fixed palette order, never cycled)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not curves:
        return False
    names = sorted(curves)
    if len(names) > len(SERIES):
        # Keep the 8 runs with the lowest final CER; a 9th colour would be a generated hue.
        names = sorted(names, key=lambda n: min(c for _, c in curves[n]))[:len(SERIES)]
        names.sort()
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    for slot, name in enumerate(names):
        steps, cers = zip(*curves[name])
        ax.plot(steps, cers, color=SERIES[slot], linewidth=2, marker="o", markersize=4,
                markeredgecolor="white", markeredgewidth=1, label=name)
        if len(names) <= 4:
            ax.annotate(name, (steps[-1], cers[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8, color=TEXT_SECONDARY)
    ax.set_xlabel("training step")
    ax.set_ylabel("dev_small CER")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(bottom=0)
    if len(names) >= 2:
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_SECONDARY)
    ax.set_title("dev_small CER during training (diagnostic, not official)", loc="left", fontsize=11)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def plot_attention(source: str, output: str, weights: list[list[float]], path: Path, *, title: str) -> None:
    """Heatmap of M3 attention: Franco characters (x) against produced Arabic characters (y).

    Sequential single-hue scale (light = little attention, dark blue = most).
    A good model shows a near-diagonal band: transliteration is monotonic.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import LinearSegmentedColormap

    names = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Segoe UI", "Arial", "Tahoma", "DejaVu Sans") if f in names), None)
    cmap = LinearSegmentedColormap.from_list("blue_seq", ["#ffffff", "#c6dcf7", "#257de0", "#0b3d78"])
    rows = max(len(output), 1)
    fig, ax = plt.subplots(figsize=(max(4, 0.22 * len(source) + 1.5), max(3, 0.22 * rows + 1.5)), dpi=150)
    image = ax.imshow(weights or [[0.0] * len(source)], aspect="auto", cmap=cmap, vmin=0, vmax=1,
                      interpolation="nearest")
    ax.set_xticks(range(len(source)), [c if c != " " else "␣" for c in source], fontsize=8)
    ax.set_yticks(range(len(output)), [c if c != " " else "␣" for c in output], fontsize=9)
    # Arabic letters need an Arabic-capable font, but those fonts lack the "␣" glyph
    # (it was drawn as a box), so the space marker keeps matplotlib's default font.
    if font:
        for label in ax.get_yticklabels():
            if label.get_text() != "␣":
                label.set_fontname(font)
    ax.set_xlabel("Franco input character")
    ax.set_ylabel("Arabic output character (top = first)")
    bar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02)
    bar.set_label("attention weight", color=TEXT_SECONDARY, fontsize=8)
    bar.ax.tick_params(labelsize=7, colors=TEXT_SECONDARY)
    ax.set_title(title, loc="left", fontsize=10)
    _style(ax)
    import warnings
    with warnings.catch_warnings():               # rare symbols (emoji, CJK) may lack a glyph: drawn as boxes
        warnings.filterwarnings("ignore", message="Glyph .* missing from font")
        fig.tight_layout()
        fig.savefig(path)
    plt.close(fig)


def attention_figures(checkpoint: Path, rows_path: Path, out_dir: Path, *, count: int = 3,
                      max_chars: int = 60) -> list[Path]:
    """Attention plots for the first ``count`` short dev_small chunks, using a saved M3 checkpoint."""
    from src.models.seq2seq_attention import Seq2SeqAttention
    from src.preprocessing.chunker import split_row
    from src.preprocessing.cleaner import clean_franco
    from src.training.callbacks import read_dev_rows

    model = Seq2SeqAttention.load(checkpoint)
    _, franco, _ = read_dev_rows(rows_path)
    chunks = [c.text for row in franco for c in split_row(clean_franco(row)).chunks
              if 15 <= len(c.text) <= max_chars]
    paths = []
    for i, chunk in enumerate(chunks[:count], start=1):
        output, weights = model.attention_map(chunk)
        path = out_dir / f"attention_{i}.png"
        plot_attention(chunk, output, weights, path, title=f"M3 attention, dev_small chunk {i} ({checkpoint.name})")
        paths.append(path)
    return paths


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", type=Path, default=ROOT / "experiments" / "results")
    p.add_argument("--out-dir", type=Path, help="default: <results-dir>/comparison")
    p.add_argument("--checkpoints-root", type=Path, default=ROOT / "checkpoints",
                   help="where run folders (with run_info.json) are looked up")
    p.add_argument("--include-dev-small", action="store_true", help="also list dev_small diagnostic results")
    p.add_argument("--test-like-scores", type=Path, default=ROOT / "experiments" / "test_like_scores.json",
                   help="scripts/score_test_like.py --out JSON; adds test-like and matched-structure CER columns")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--attention-checkpoint", type=Path,
                   help="an M3 checkpoint folder: also draw attention heatmaps for dev_small chunks")
    p.add_argument("--attention-count", type=int, default=3)
    p.add_argument("--dev-small-rows", type=Path, default=ROOT / "data" / "processed" / "rows_dev_small.parquet")
    return p


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    rows = load_results(args.results_dir, include_dev_small=args.include_dev_small)
    if not rows:
        raise FileNotFoundError(f"no results files found in {args.results_dir} "
                                "(run scripts/evaluate.py first)")
    current, other = split_by_protocol(rows)
    if other:
        print(f"Not ranked ({len(other)} run(s) with another dev input; re-run scripts/evaluate.py): "
              + ", ".join(f"{r['run_name']} [{r.get('dev_input', OLD_INPUT)}]" for r in other))
    if not current:
        raise ValueError("no results files use the current dev input (Franco_clean); "
                         "re-run scripts/evaluate.py before comparing")
    table = comparison_table(current)
    matched = add_view_scores(table, args.test_like_scores)
    print(f"test-like / matched-structure scores found for {matched} of {len(table)} runs"
          + ("" if matched else f" (run scripts/score_test_like.py --out {args.test_like_scores})"))
    out_dir = args.out_dir or (args.results_dir / "comparison")
    write_tables(table, out_dir)
    written = ["comparison.csv", "comparison.md", "best_per_model.md"]
    if not args.no_plots:
        if plot_metric(table, "dev_cer", out_dir / "dev_cer.png", title="Character error rate on the full dev split"):
            written.append("dev_cer.png")
        if plot_metric(table, "dev_wer", out_dir / "dev_wer.png", title="Word error rate on the full dev split"):
            written.append("dev_wer.png")
        if plot_curves(load_curves(table, args.checkpoints_root), out_dir / "dev_small_curves.png"):
            written.append("dev_small_curves.png")
        if args.attention_checkpoint is not None:
            written += [p.name for p in attention_figures(args.attention_checkpoint, args.dev_small_rows, out_dir,
                                                          count=args.attention_count)]
    print((out_dir / "comparison.md").read_text(encoding="utf-8"))
    print(f"wrote {', '.join(written)} to {out_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"compare_models: error: {exc}") from exc
