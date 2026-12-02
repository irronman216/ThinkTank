"""Math answer extraction and equivalence checking with math-verify + fallbacks."""

from __future__ import annotations

import re
import sys
from collections.abc import Iterable

ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
UNIT_SUFFIX_RE = re.compile(
    r"\s*(?:dollars?|cents?|cm|mm|km|m|kg|g|mg|lb|lbs|oz|hrs?|hours?|mins?|minutes?|secs?|seconds?|degrees?|units?)\.?$",
    re.IGNORECASE,
)


def extract_last_boxed(text: str) -> str | None:
    """Extract the last \\boxed{...} expression, handling nested braces."""
    idx = text.rfind(r"\boxed{")
    if idx == -1:
        return None
    start = idx + len(r"\boxed{")
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        return None
    return text[start : pos - 1].strip()


def extract_answer(text: str) -> str:
    """Extract final answer from <answer> tags, \\boxed{...}, or last line."""
    if not text or not text.strip():
        return ""
    tag_matches = ANSWER_TAG_RE.findall(text)
    if tag_matches:
        candidate = tag_matches[-1].strip()
        boxed_in_tag = extract_last_boxed(candidate)
        return boxed_in_tag if boxed_in_tag is not None else candidate

    boxed = extract_last_boxed(text)
    if boxed is not None:
        return boxed

    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    return lines[-1] if lines else ""


def _clean_text(expr: str) -> str:
    """Normalize common formatting noise (currency, commas, trailing units/periods)."""
    s = expr.strip().rstrip(".")
    s = s.replace(",", "")
    if s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()
    elif s.startswith("$"):
        s = s[1:].strip()
    s = UNIT_SUFFIX_RE.sub("", s).strip()
    return s


def _wrap_for_math_verify(expr: str) -> str:
    """Ensure bare expressions like '1/2' or '-42' are wrapped in $...$ for math_verify."""
    s = expr.strip()
    if not s:
        return s
    if "$" in s or "\\" in s:
        return s
    return f"${s}$"


def verify_math_answer(prediction: str, gold: str) -> bool:
    """Check mathematical equivalence between prediction and gold answer."""
    pred_clean = _clean_text(prediction)
    gold_clean = _clean_text(gold)
    if not pred_clean or not gold_clean:
        return False

    if pred_clean.lower() == gold_clean.lower():
        return True

    # On Windows, subprocess-based timeouts in math_verify can fail with WinError 6.
    timeout = None if sys.platform == "win32" else 5

    try:
        from math_verify import parse, verify

        parsed_gold = parse(_wrap_for_math_verify(gold_clean), parsing_timeout=timeout)
        parsed_pred = parse(_wrap_for_math_verify(pred_clean), parsing_timeout=timeout)
        if (
            parsed_gold
            and parsed_pred
            and verify(parsed_gold, parsed_pred, timeout_seconds=timeout)
        ):
            return True
    except Exception:
        pass

    # Numeric fallback for simple fractions / floats
    try:
        from sympy import sympify

        diff = sympify(pred_clean) - sympify(gold_clean)
        if abs(complex(diff.evalf())) < 1e-6:
            return True
    except Exception:
        pass

    return False


def math_correctness_reward(completion: str, gold: str) -> float:
    """Return 1.0 if extracted answer from completion matches gold, else 0.0."""
    pred = extract_answer(completion)
    return 1.0 if verify_math_answer(pred, gold) else 0.0


def score_math_batch(completions: Iterable[str], golds: Iterable[str]) -> list[float]:
    """Score a batch of completions against ground-truth answers."""
    return [math_correctness_reward(c, g) for c, g in zip(completions, golds, strict=True)]
