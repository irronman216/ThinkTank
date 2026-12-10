"""Unit tests for Phase 3 data preparation and TRL reward wrappers."""

from pathlib import Path

import pytest
import yaml

from thinktank.data.prepare_math import extract_gsm8k_gold, format_math_record
from thinktank.training.run_trl_grpo import (
    build_grpo_config_kwargs,
    make_correctness_reward_func,
    make_format_reward_func,
)


def test_format_math_record_and_gsm8k_gold() -> None:
    assert extract_gsm8k_gold("Total is 5+5.\n#### 10") == "10"
    rec = format_math_record("What is 2+2?", "4")
    assert rec["answer"] == "4"
    assert len(rec["prompt"]) == 2
    assert rec["prompt"][0]["role"] == "system"
    assert rec["prompt"][1]["content"] == "What is 2+2?"


def test_trl_reward_wrappers() -> None:
    corr_fn = make_correctness_reward_func()
    fmt_fn = make_format_reward_func(weight=0.2, partial=True)

    completions = [
        [{"role": "assistant", "content": "<think>2+2=4</think><answer>4</answer>"}],
        [{"role": "assistant", "content": "<think>guess</think><answer>5</answer>"}],
        "4",
    ]
    golds = ["4", "4", "4"]

    assert corr_fn(completions, golds) == [1.0, 0.0, 1.0]
    fmt_scores = fmt_fn(completions)
    assert fmt_scores[0] == pytest.approx(0.2)
    assert fmt_scores[1] == pytest.approx(0.2)
    assert fmt_scores[2] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "cfg_path",
    [
        Path("configs/gsm8k_grpo_0.5b.yaml"),
        Path("configs/math_grpo_1.5b.yaml"),
    ],
)
def test_phase3_configs_valid_yaml(cfg_path: Path) -> None:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert "model_name" in cfg
    assert "trl" in cfg
    assert "dataset" in cfg


def test_build_grpo_config_kwargs_filters_unsupported() -> None:
    cfg = yaml.safe_load(Path("configs/gsm8k_grpo_0.5b.yaml").read_text(encoding="utf-8"))
    filtered = build_grpo_config_kwargs(cfg, supported_params={"output_dir", "learning_rate"})
    assert filtered == {"output_dir": "outputs/gsm8k_grpo_0.5b", "learning_rate": 1e-5}
