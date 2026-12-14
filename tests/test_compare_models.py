"""Tests for scripts/compare_models.py (Member 3): table, ranking, plots, run histories."""

from __future__ import annotations

import json

import pytest

from scripts.compare_models import comparison_table, load_results, main


def result(run, model, cer, wer=0.3, em=0.0, ckpt=None):
    return {"run_name": run, "owner": "Member 3", "model": model, "features": "F3", "train_data": "tune",
            "train_steps": 100, "dev_cer": cer, "dev_wer": wer, "dev_exact_match": em, "train_time_min": 5,
            "checkpoint_path": ckpt or f"checkpoints/{run}", "config_path": "configs/x.yaml", "notes": "a | b",
            "dev_input": "Franco_clean"}


def write(folder, data):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{data['run_name']}.json").write_text(json.dumps(data), encoding="utf-8")


def test_table_ranks_official_runs_and_marks_best_per_model(tmp_path):
    res = tmp_path / "results"
    write(res, result("m2_f3_2026-12-10_a", "M2", 0.20))
    write(res, result("m2_f3_2026-12-10_b", "M2", 0.10))
    write(res, result("m1_f1_2026-12-10_base", "M1", 0.15))
    write(res / "dev_small", result("m3_f3f4_2026-12-10_x", "M3", 0.01))      # diagnostic only
    (res / "other.json").write_text("[1, 2]", encoding="utf-8")               # not a results file: skipped
    table = comparison_table(load_results(res, include_dev_small=True))
    assert [r["run_name"] for r in table] == ["m2_f3_2026-12-10_b", "m1_f1_2026-12-10_base",
                                              "m2_f3_2026-12-10_a", "m3_f3f4_2026-12-10_x"]
    assert [r["rank"] for r in table] == [1, 2, 3, ""]
    assert [r["best_of_model"] for r in table] == [True, True, False, False]   # dev_small is never "best"


def test_bad_results_files_are_rejected(tmp_path):
    bad = result("m2_f3_2026-12-10_a", "M2", 0.2)
    del bad["dev_wer"]
    write(tmp_path, bad)
    with pytest.raises(ValueError, match="missing results fields"):
        load_results(tmp_path)
    (tmp_path / "m2_f3_2026-12-10_a.json").write_text(json.dumps(result("other_name_2026-12-10_x", "M2", .2)),
                                                      encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        load_results(tmp_path)


def test_cli_writes_tables_plots_and_training_curves(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    res, ck = tmp_path / "results", tmp_path / "checkpoints"
    write(res, result("m2_f3_2026-12-10_a", "M2", 0.2, ckpt="/kaggle/working/repo/checkpoints/m2_f3_2026-12-10_a"))
    write(res, result("m3_f3f4_2026-12-10_b", "M3", 0.1))
    (ck / "m2_f3_2026-12-10_a").mkdir(parents=True)
    (ck / "m2_f3_2026-12-10_a" / "run_info.json").write_text(json.dumps(
        {"eval_history": [{"step": 5000, "cer": 0.5}, {"step": 10000, "cer": 0.3}]}), encoding="utf-8")
    out = tmp_path / "out"
    assert main(["--results-dir", str(res), "--out-dir", str(out), "--checkpoints-root", str(ck)]) == 0
    for name in ("comparison.csv", "comparison.md", "best_per_model.md", "dev_cer.png", "dev_wer.png",
                 "dev_small_curves.png"):
        assert (out / name).is_file(), name
    md = (out / "comparison.md").read_text(encoding="utf-8")
    assert "| 1 | m3_f3f4_2026-12-10_b | M3 |" in md and "0.1000" in md
    assert "m3_f3f4_2026-12-10_b" in capsys.readouterr().out
    with pytest.raises(FileNotFoundError):
        main(["--results-dir", str(tmp_path / "empty")])


def test_runs_from_another_dev_input_are_not_ranked(tmp_path, capsys):
    from scripts.compare_models import split_by_protocol
    res = tmp_path / "results"
    old = result("m1_f1_2026-12-08_old", "M1", 0.05)
    del old["dev_input"]                                   # predicted from raw Franco
    write(res, old)
    write(res, result("m1_f1_2026-12-13_new", "M1", 0.12))
    current, other = split_by_protocol(load_results(res))
    assert [r["run_name"] for r in current] == ["m1_f1_2026-12-13_new"]
    assert [r["run_name"] for r in other] == ["m1_f1_2026-12-08_old"]
    assert main(["--results-dir", str(res), "--out-dir", str(tmp_path / "out"), "--no-plots"]) == 0
    table = (tmp_path / "out" / "comparison.md").read_text(encoding="utf-8")
    assert "m1_f1_2026-12-13_new" in table and "m1_f1_2026-12-08_old" not in table
    assert "Not ranked" in capsys.readouterr().out
    only_old = tmp_path / "only_old"
    write(only_old, old)
    with pytest.raises(ValueError):
        main(["--results-dir", str(only_old), "--out-dir", str(tmp_path / "out2"), "--no-plots"])


def test_comparison_table_itself_filters_protocol():
    # The notebook calls comparison_table() directly; it must rank the same runs as the CLI.
    old = result("m1_f1_2026-12-08_old", "M1", 0.05)
    del old["dev_input"]
    rows = [{**old, "split": "dev"}, {**result("m1_f1_2026-12-13_new", "M1", 0.12), "split": "dev"}]
    assert [r["run_name"] for r in comparison_table(rows)] == ["m1_f1_2026-12-13_new"]
    assert len(comparison_table(rows, include_other_protocols=True)) == 2


def test_test_like_and_matched_scores_are_added_as_columns(tmp_path):
    from scripts.compare_models import add_view_scores, comparison_table, write_tables

    rows = [dict(result("m3_f3f4_2026-12-12_full-paired", "M3", 0.10), split="dev"),
            dict(result("m2_f3_2026-12-12_full-paired", "M2", 0.11), split="dev")]
    table = comparison_table(rows)
    scores = {"runs": [
        {"run_name": "m3_f3f4_2026-12-12_full-paired", "input": "paired (Franco_clean)",
         "test_like": {"cer": 0.08}, "matched_structure": {"cer": 0.05}},
        {"run_name": "m2_f3_2026-12-12_full-paired", "input": "raw input",
         "test_like": {"cer": 0.09}, "matched_structure": {"cer": 0.06}}]}
    path = tmp_path / "scores.json"
    path.write_text(json.dumps(scores), encoding="utf-8")
    assert add_view_scores(table, path) == 1                            # raw-input scores are ignored
    m3 = next(r for r in table if r["model"] == "M3")
    assert m3["matched_cer"] == 0.05 and "matched_cer" not in next(r for r in table if r["model"] == "M2")
    write_tables(table, tmp_path / "out")
    md = (tmp_path / "out" / "comparison.md").read_text(encoding="utf-8")
    assert "matched_cer" in md and "0.0500" in md
    assert add_view_scores(table, tmp_path / "missing.json") == 0
