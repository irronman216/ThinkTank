"""Unit tests for Phase 1 verifiers, rewards, and Countdown generator."""

import pytest

from thinktank.data.build_countdown import generate_countdown_puzzles
from thinktank.rewards.countdown_verifier import (
    countdown_correctness_reward,
    verify_countdown_equation,
)
from thinktank.rewards.format_reward import format_reward, has_strict_format, partial_format_reward
from thinktank.rewards.math_verifier import (
    extract_answer,
    math_correctness_reward,
    verify_math_answer,
)


def test_format_reward_cases() -> None:
    assert has_strict_format("<think>step 1</think><answer>42</answer>")
    assert format_reward("<think>step 1</think>\n<answer>42</answer>", weight=0.2) == pytest.approx(
        0.2
    )

    bad_cases = [
        "",
        "   ",
        "<think></think><answer>42</answer>",
        "<think>reasoning</think><answer>   </answer>",
        "<answer>42</answer><think>reasoning</think>",
        "<think>a</think><think>b</think><answer>42</answer>",
        "<think>a</think><answer>1</answer><answer>2</answer>",
        "Prefix <think>a</think><answer>1</answer>",
        "<think>a</think><answer>1</answer> Suffix",
    ]
    for case in bad_cases:
        assert not has_strict_format(case), f"Expected invalid format for: {case!r}"
        assert format_reward(case) == 0.0

    assert partial_format_reward(
        "<think>step</think><answer>42</answer>", weight=0.4
    ) == pytest.approx(0.4)
    assert partial_format_reward("Here: <think>step</think> ok", weight=0.4) == pytest.approx(0.1)
    assert partial_format_reward("Answer: <answer>42</answer>", weight=0.4) == pytest.approx(0.1)


def test_math_extraction_tricky_cases() -> None:
    assert extract_answer("") == ""
    assert (
        extract_answer("<think>x</think><answer>\\boxed{\\frac{1}{2}}</answer>")
        == r"\frac{1}{2}"
    )
    assert extract_answer("First \\boxed{3}, wait actually \\boxed{\\frac{3}{4}}") == r"\frac{3}{4}"
    assert extract_answer("<answer>1</answer>\n<answer>2</answer>") == "2"
    assert extract_answer("Line 1\n42") == "42"


@pytest.mark.parametrize(
    ("pred", "gold", "expected"),
    [
        ("1/2", "0.5", True),
        (r"\frac{1}{2}", "0.5", True),
        (r"-\frac{1}{4}", "-0.25", True),
        ("-42", "-42", True),
        ("$1,250", "1250", True),
        ("42 cm", "42", True),
        ("42.0", "42", True),
        ("3/4", "0.74", False),
        ("", "42", False),
        ("42", "", False),
        ("42", "-42", False),
    ],
)
def test_math_equivalence_edge_cases(pred: str, gold: str, expected: bool) -> None:
    assert verify_math_answer(pred, gold) is expected


def test_math_verifier_100_plus_cases() -> None:
    """Verify agreement on 100+ positive and negative fraction/integer cases."""
    cases_checked = 0
    for num in range(-25, 26):
        if num == 0:
            continue
        assert math_correctness_reward(f"<think>ok</think><answer>{num}</answer>", str(num)) == 1.0
        assert (
            math_correctness_reward(f"<think>ok</think><answer>{num + 1}</answer>", str(num)) == 0.0
        )
        cases_checked += 2

    for denom in (2, 4, 5, 8, 10):
        for numer in range(1, denom):
            frac = f"\\frac{{{numer}}}{{{denom}}}"
            dec = str(numer / denom)
            assert verify_math_answer(frac, dec)
            cases_checked += 1

    assert cases_checked >= 100


def test_countdown_verifier_and_safety() -> None:
    assert verify_countdown_equation("(25 + 5) * 2", [25, 5, 2], 60)
    assert verify_countdown_equation("(25 + 5) * 2 = 60", [25, 5, 2], 60)
    # Exact rational arithmetic: 8 / (3 - 8 / 3) = 24
    assert verify_countdown_equation("8 / (3 - 8 / 3)", [8, 3, 8, 3], 24)

    # Disallowed / cheating cases
    assert not verify_countdown_equation("25 + 25 + 10", [25, 5, 2], 60)  # wrong numbers
    assert not verify_countdown_equation("25 + 5", [25, 5, 2], 30)  # unused number
    assert not verify_countdown_equation("1 / 0", [1, 0], 0)  # zero division
    assert not verify_countdown_equation("__import__('os').system('echo hi')", [1], 1)
    assert not verify_countdown_equation("60.0", [60], 60)  # float literal disallowed
    assert not verify_countdown_equation("25 + 5 = 30 = 30", [25, 5], 30)

    assert (
        countdown_correctness_reward(
            "<think>try</think><answer>(25 + 5) * 2</answer>", [25, 5, 2], 60
        )
        == 1.0
    )


def test_countdown_generator() -> None:
    puzzles = generate_countdown_puzzles(50, num_operands=4, seed=123)
    assert len(puzzles) == 50
    for p in puzzles:
        assert verify_countdown_equation(p["solution"], p["numbers"], p["target"])
