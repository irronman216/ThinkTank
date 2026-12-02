"""Behavioral metrics for tracking reasoning emergence over training."""

from __future__ import annotations

import re

TAG_PATTERN = re.compile(
    r"<think>(?P<think>.*?)</think>\s*<answer>(?P<answer>.*?)</answer>",
    re.DOTALL,
)

SELF_CHECK_PHRASES = (
    "wait",
    "let me check",
    "let's check",
    "recheck",
    "double check",
    "double-check",
    "alternatively",
    "actually,",
    "hold on",
    "verify",
)


def extract_answer_tag(text: str) -> str | None:
    """Return the content inside <answer>...</answer> if present, else None."""
    match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None


def has_valid_format(text: str) -> bool:
    """Check whether output contains <think>...</think> followed by <answer>...</answer>."""
    return TAG_PATTERN.search(text) is not None


def has_self_check(text: str) -> bool:
    """Detect whether the reasoning trace contains self-verification phrasing."""
    lowered = text.lower()
    return any(phrase in lowered for phrase in SELF_CHECK_PHRASES)


def compute_behavior_metrics(outputs: list[str]) -> dict[str, float]:
    """Compute aggregate length, format compliance, and self-check rates."""
    if not outputs:
        return {
            "count": 0,
            "avg_char_length": 0.0,
            "avg_word_length": 0.0,
            "format_compliance_rate": 0.0,
            "self_check_rate": 0.0,
        }
    n = len(outputs)
    return {
        "count": n,
        "avg_char_length": sum(len(o) for o in outputs) / n,
        "avg_word_length": sum(len(o.split()) for o in outputs) / n,
        "format_compliance_rate": sum(has_valid_format(o) for o in outputs) / n,
        "self_check_rate": sum(has_self_check(o) for o in outputs) / n,
    }
