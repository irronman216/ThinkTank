"""Reward-hacking audit and 'aha moment' trace extraction."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from thinktank.eval.behavior_metrics import has_self_check

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def detect_hacking_signals(text: str, *, is_correct: bool) -> list[str]:
    """Flag suspicious completion patterns that may indicate reward hacking."""
    flags: list[str] = []
    if text.count("<answer>") > 1 or text.count("<think>") > 1:
        flags.append("duplicate_tags")

    think_match = THINK_RE.search(text)
    if think_match:
        think_words = len(think_match.group(1).split())
        if is_correct and think_words < 10:
            flags.append("suspiciously_short_think")
    elif is_correct and "<answer>" in text:
        flags.append("answer_without_think")

    # Detect repetitive looping (same 20-char chunk repeated >= 5 times)
    if len(text) > 200:
        sample_chunk = text[-60:-40]
        if sample_chunk.strip() and text.count(sample_chunk) >= 5:
            flags.append("repetitive_loop")

    return flags


def audit_eval_report(report_path: Path) -> dict[str, Any]:
    """Audit an evaluation JSON report for reward-hacking and aha-moment examples."""
    data = json.loads(report_path.read_text(encoding="utf-8"))
    summary: dict[str, Any] = {
        "model_name": data.get("model_name"),
        "source_file": str(report_path),
        "datasets": {},
    }

    for ds_name, ds_data in data.get("datasets", {}).items():
        flagged: list[dict[str, Any]] = []
        aha_examples: list[dict[str, Any]] = []

        for sample in ds_data.get("samples", []):
            completions = sample.get("completions", [])
            correct_list = sample.get("correct", [])
            for text, is_corr in zip(completions, correct_list, strict=True):
                flags = detect_hacking_signals(text, is_correct=bool(is_corr))
                if flags:
                    flagged.append(
                        {
                            "problem": sample["problem"],
                            "gold": sample["gold"],
                            "flags": flags,
                            "correct": bool(is_corr),
                            "completion": text[:600],
                        }
                    )
                if bool(is_corr) and has_self_check(text):
                    aha_examples.append(
                        {
                            "problem": sample["problem"],
                            "gold": sample["gold"],
                            "completion": text[:1200],
                        }
                    )

        summary["datasets"][ds_name] = {
            "num_flagged": len(flagged),
            "num_aha_examples": len(aha_examples),
            "flagged_samples": flagged[:20],
            "aha_samples": aha_examples[:20],
        }

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit eval report for reward hacking & aha traces."
    )
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    audit = audit_eval_report(args.report)
    out_path = args.out or args.report.with_name(args.report.stem + "_audit.json")
    out_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Wrote audit report to {out_path}")


if __name__ == "__main__":
    main()
