"""
TA / Project-FAQ probe cases for any saved model (M1-M4), through the Predictor.

Why. Dev CER cannot show whether a model handles the rules the TA and the
FAQ spelled out: digits that are Arabizi letters (3ayz), digit words decided
by context (72 = حق vs the quantity ٧٢), numbers and symbols written as in the
test answers (١،٢٥٠،٠٠٠ ٣.٧٥ ٥٠٪ ؟ ، ؛), prefixes at boundaries, blank lines
and long lines. These probes go through ``Predictor`` (the submission path),
so they test what would really be submitted.

What is checked automatically (rule-based, model-independent expectations):
  * same number of lines and the same blank-line pattern as the cleaned input;
  * no ASCII digits in the output;
  * for probes marked ``numbers``: every Franco number value appears in the
    output (``noise.numbers_missing``), plus any exact strings listed in ``must``.
Linguistic choices (حق vs ٧٢, prefixes, loanwords) are printed for a person
to read; they are not asserted.

Usage (from the project root)
-----------------------------
    python scripts/probe_cases.py --checkpoint checkpoints/m3_f3f4_2026-12-12_full
    python scripts/probe_cases.py --checkpoint ... --greedy --out experiments/results/probes_m3.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.cleaner import clean_franco  # noqa: E402
from src.preprocessing.noise import line_mask, numbers_missing  # noqa: E402

LONG_LINE = " ".join(["ana 3ayez aroo7 el gam3a bokra el sob7 w ba3d keda nrou7 el beit"] * 6)

# (name, Franco input, kind, exact strings the output must contain)
PROBES = [
    ("digit letters", "3ayz 7aga\n2alb", "letters", ()),
    ("72 word then quantity", "lyh 72 fiha\n72 sa3a", "context", ()),
    ("72 quantity then word", "72 sa3a\nlyh 72 fiha", "context", ()),
    ("quantity with unit", "3ndk 72 kg", "numbers", ()),
    ("arithmetic", "216 = 3 fe 72", "numbers", ()),
    ("negative number", "el 7arara -72 daraga", "numbers", ()),
    ("date and range", "yom 12/5/2024 men 10-20", "numbers", ()),
    ("grouped thousands", "el se3r 1,250,000 geneh", "numbers", ("١،٢٥٠،٠٠٠",)),
    ("decimal", "el wazn 3.75 kilo", "numbers", ("٣.٧٥",)),
    ("percent", "el nesba 50% bas", "numbers", ("٥٠٪",)),
    ("question comma semicolon", "enta fein? ana hena, w enta; tamam", "symbols", ("؟", "،", "؛")),
    ("quotes and apostrophe", 'ali 2al "ana gay" w sa7bo ma2alsh', "symbols", ()),
    ("w / el / l at boundaries", "ana w\nel bet\nl el walad.", "prefixes", ()),
    ("prefix before punctuation", "geet w, raye7 el.", "prefixes", ()),
    ("blank lines kept", "\n\nana gay\n\n\nenta fein\n", "layout", ()),
    ("long line over 256 chars", LONG_LINE, "layout", ()),
    ("loanword", "el computer bta3y 3ayez update", "loanwords", ()),
]


def check(franco: str, output: str, kind: str, must: tuple) -> dict:
    """Rule-based checks for one probe; True = pass."""
    cleaned = clean_franco(franco)
    result = {
        "same_line_count": cleaned.count("\n") == output.count("\n"),
        "same_blank_lines": line_mask(cleaned) == line_mask(output),
        "no_ascii_digits": not re.search("[0-9]", output),
    }
    if kind == "numbers":
        missing = numbers_missing(cleaned, output)
        result["number_values_kept"] = not missing
        if missing:
            result["missing_numbers"] = sorted(missing.elements())
    for s in must:
        result[f"contains {s}"] = s in output
    return result


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--greedy", action="store_true", help="M3/M4: greedy instead of the configured beam")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--out", type=Path, help="optional JSON report")
    args = parser.parse_args(argv)

    from src.inference.predictor import Predictor
    predictor = Predictor.load(args.checkpoint, device=args.device, decode="greedy" if args.greedy else None)
    outputs = predictor.predict([p[1] for p in PROBES])

    report, failed = [], 0
    for (name, franco, kind, must), out in zip(PROBES, outputs):
        checks = check(franco, out, kind, must)
        bad = [k for k, v in checks.items() if v is False]
        failed += bool(bad)
        report.append({"name": name, "kind": kind, "franco": franco, "output": out, "checks": checks,
                       "pass": not bad})
        shown_in = franco if len(franco) < 80 else franco[:77] + "..."
        shown_out = out if len(out) < 80 else out[:77] + "..."
        print(f"[{'PASS' if not bad else 'FAIL'}] {name} ({kind})")
        print(f"    in : {shown_in!r}\n    out: {shown_out!r}")
        if bad:
            print(f"    failed: {', '.join(bad)}"
                  + (f" (missing {checks['missing_numbers']})" if "missing_numbers" in checks else ""))
    print(f"\n{len(PROBES) - failed} of {len(PROBES)} probes pass the rule-based checks "
          "(read the 'context', 'prefixes' and 'loanwords' outputs yourself).")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"checkpoint": str(args.checkpoint), "model": predictor.name,
                                        "decode": "greedy" if args.greedy else "configured",
                                        "probes": report}, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
        print(f"Saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
