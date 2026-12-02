"""Format reward checking <think>...</think><answer>...</answer> compliance."""

from __future__ import annotations

import re

STRICT_FORMAT_RE = re.compile(
    r"^\s*<think>(?P<think>.+?)</think>\s*<answer>(?P<answer>.+?)</answer>\s*$",
    re.DOTALL,
)


def has_strict_format(text: str) -> bool:
    """Return True iff text has a single <think>...</think><answer>...</answer> pair."""
    if not text:
        return False
    if text.count("<think>") != 1 or text.count("</think>") != 1:
        return False
    if text.count("<answer>") != 1 or text.count("</answer>") != 1:
        return False
    match = STRICT_FORMAT_RE.match(text)
    if match is None:
        return False
    return bool(match.group("think").strip()) and bool(match.group("answer").strip())


def format_reward(text: str, weight: float = 1.0) -> float:
    """Return `weight` if output strictly follows the think/answer tag format, else 0.0."""
    return weight if has_strict_format(text) else 0.0
