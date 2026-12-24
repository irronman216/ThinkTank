"""Statistical analysis: Wilson 95% CIs, paired McNemar tests, and failure audits."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from thinktank.rewards.math_verifier import extract_answer, extract_last_boxed, verify_math_answer


def wilson_ci(num_correct: int, num_total: int, z: float = 1.96) -> tuple[float, float, float]:
    """Return (mean, lower, upper) using the 95% Wilson score interval."""
    if num_total <= 0:
        return 0.0, 0.0, 0.0
    p = num_correct / num_total
    denom = 1.0 + (z * z) / num_total
    center = (p + (z * z) / (2.0 * num_total)) / denom
    half_width = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * num_total)) / num_total)) / denom
    return p, max(0.0, center - half_width), min(1.0, center + half_width)


def mcnemar_exact_p(base_correct: list[bool], other_correct: list[bool]) -> dict[str, Any]:
    """Compute exact two-sided McNemar binomial p-value for paired binary outcomes."""
    if len(base_correct) != len(other_correct):
        raise ValueError("Paired lists must have identical length.")

    b = 0  # base=True, other=False
    c = 0  # base=False, other=True
    for x, y in zip(base_correct, other_correct, strict=True):
        if x and not y:
            b += 1
        elif (not x) and y:
            c += 1

    n = b + c
    if n == 0:
        return {"base_only": b, "other_only": c, "p_value": 1.0}

    k = min(b, c)
    # Two-sided exact binomial sum P(X <= k) * 2 for X ~ Binomial(n, 0.5)
    prob = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    p_value = min(1.0, 2.0 * prob)
    return {"base_only": b, "other_only": c, "p_value": p_value}


def audit_extraction_failures(samples: list[dict[str, Any]]) -> dict[str, int]:
    """Count formatting/extraction/truncation patterns in eval samples."""
    total = len(samples)
    has_boxed = 0
    has_answer_tag = 0
    empty_extract = 0
    likely_truncated = 0

    for sample in samples:
        comp = sample["completions"][0] if sample.get("completions") else ""
        if extract_last_boxed(comp) is not None:
            has_boxed += 1
        if "<answer>" in comp and "</answer>" in comp:
            has_answer_tag += 1
        if not extract_answer(comp).strip():
            empty_extract += 1
        if len(comp) >= 3500 and not comp.rstrip().endswith((".", "}", "$", ">")):
            likely_truncated += 1

    return {
        "total": total,
        "has_boxed": has_boxed,
        "has_answer_tag": has_answer_tag,
        "empty_extract": empty_extract,
        "likely_truncated": likely_truncated,
    }


def load_rescaled_correct_flags(report_path: Path) -> dict[str, dict[str, Any]]:
    """Re-score an eval JSON with the Phase 1 verifier and return flags + audits."""
    data = json.loads(report_path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for ds_name, ds_data in data.get("datasets", {}).items():
        samples = ds_data.get("samples", [])
        flags = [
            verify_math_answer(extract_answer(s["completions"][0]), s["gold"]) for s in samples
        ]
        mean, lo, hi = wilson_ci(sum(flags), len(flags))
        out[ds_name] = {
            "n": len(flags),
            "correct": sum(flags),
            "acc": mean,
            "ci_low": lo,
            "ci_high": hi,
            "flags": flags,
            "audit": audit_extraction_failures(samples),
        }
    return out


def trailing_moving_average(metrics_path: Path, window: int = 4) -> dict[str, float]:
    """Compute moving average over the last `window` logged entries of a metrics.jsonl."""
    rows = [
        json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line
    ]
    tail = rows[-window:] if len(rows) >= window else rows
    if not tail:
        return {}
    return {
        "steps_range": f"{tail[0]['step']}..{tail[-1]['step']}",
        "correct_rate_ma": sum(r.get("correct_rate", 0.0) for r in tail) / len(tail),
        "mean_reward_ma": sum(r.get("mean_reward", 0.0) for r in tail) / len(tail),
        "kl_ma": sum(r.get("kl", 0.0) for r in tail) / len(tail),
        "length_ma": sum(r.get("avg_completion_tokens", 0.0) for r in tail) / len(tail),
    }


def main() -> None:
    """Print paired McNemar tests, 95% Wilson CIs, audits, and 20-step MAs."""
    evals = {
        "base": Path("results/baselines/Qwen_Qwen2.5-0.5B-Instruct_20261202_172244.json"),
        "grpo": Path("results/evals/Qwen_Qwen2.5-0.5B-Instruct_20261211_050548.json"),
        "dr_grpo": Path("results/evals/dr_grpo/Qwen_Qwen2.5-0.5B-Instruct_20261213_134029.json"),
        "no_fmt": Path(
            "results/evals/no_format_reward/Qwen_Qwen2.5-0.5B-Instruct_20261225_090350.json"
        ),
        "g4": Path("results/evals/group_size_4/Qwen_Qwen2.5-0.5B-Instruct_20261225_115837.json"),
        "no_kl": Path("results/evals/no_kl/Qwen_Qwen2.5-0.5B-Instruct_20261225_062357.json"),
    }
    loaded = {k: load_rescaled_correct_flags(v) for k, v in evals.items() if v.exists()}
    for ds in ("gsm8k", "math500"):
        print(f"\n=== {ds} (n=100) ===")
        base_flags = loaded["base"][ds]["flags"]
        for name, res in loaded.items():
            d = res[ds]
            mc = mcnemar_exact_p(base_flags, d["flags"]) if name != "base" else None
            print(
                f"{name:8s}: {d['acc']*100:5.1f}% "
                f"[{d['ci_low']*100:4.1f}%, {d['ci_high']*100:4.1f}%] | "
                f"audit={d['audit']} | mcnemar={mc}"
            )

    print("\n=== Trailing 20-step MAs (steps 285..300) ===")
    for name, p in [
        ("grpo", Path("results/gsm8k_grpo_0.5b/metrics.jsonl")),
        ("dr_grpo", Path("results/dr_grpo_0.5b/metrics.jsonl")),
        ("no_fmt", Path("results/no_format_reward_0.5b/metrics.jsonl")),
        ("g4", Path("results/group_size_4_0.5b/metrics.jsonl")),
        ("no_kl", Path("results/no_kl_0.5b/metrics.jsonl")),
    ]:
        if p.exists():
            print(f"{name:8s}: {trailing_moving_average(p, window=4)}")


if __name__ == "__main__":
    main()
