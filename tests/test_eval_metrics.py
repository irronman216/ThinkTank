"""Unit tests for Phase 0 evaluation metrics and answer extraction."""

import pytest

from thinktank.eval.behavior_metrics import (
    compute_behavior_metrics,
    extract_answer_tag,
    has_self_check,
    has_valid_format,
)
from thinktank.eval.pass_at_k import estimate_pass_at_k, mean_pass_at_k
from thinktank.eval.run_eval import extract_gsm8k_gold, extract_prediction


def test_pass_at_k_bounds() -> None:
    assert estimate_pass_at_k(10, 0, 1) == 0.0
    assert estimate_pass_at_k(10, 10, 1) == 1.0
    assert estimate_pass_at_k(10, 5, 1) == pytest.approx(0.5)
    assert estimate_pass_at_k(4, 2, 2) == pytest.approx(1.0 - 1 / 6)


def test_mean_pass_at_k() -> None:
    assert mean_pass_at_k([], 1) == 0.0
    assert mean_pass_at_k([(4, 4), (4, 0)], 1) == pytest.approx(0.5)


def test_behavior_metrics() -> None:
    valid = "<think>2+2=4. Wait, let me check: yes, 4.</think>\n<answer>4</answer>"
    invalid = "The answer is 4."

    assert has_valid_format(valid)
    assert not has_valid_format(invalid)
    assert extract_answer_tag(valid) == "4"
    assert extract_answer_tag(invalid) is None
    assert has_self_check(valid)
    assert not has_self_check(invalid)

    summary = compute_behavior_metrics([valid, invalid])
    assert summary["count"] == 2
    assert summary["format_compliance_rate"] == pytest.approx(0.5)
    assert summary["self_check_rate"] == pytest.approx(0.5)


def test_extractors() -> None:
    assert extract_gsm8k_gold("Step 1\n#### 42") == "42"
    assert extract_prediction("<think>x</think><answer>1/2</answer>") == "1/2"
    assert extract_prediction("So the result is \\boxed{99}.") == "99"
