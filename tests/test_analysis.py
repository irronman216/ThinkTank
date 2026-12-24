"""Unit tests for Phase 4 analysis, ablation configs, and hacking audit."""

import json
from pathlib import Path

import pytest
import yaml

from thinktank.analysis.hacking_audit import audit_eval_report, detect_hacking_signals
from thinktank.analysis.plots import export_training_lab_json, load_metrics_jsonl
from thinktank.analysis.stats import audit_extraction_failures, mcnemar_exact_p, wilson_ci


def test_detect_hacking_signals() -> None:
    assert "duplicate_tags" in detect_hacking_signals(
        "<think>a</think><answer>1</answer><answer>2</answer>", is_correct=True
    )
    assert "suspiciously_short_think" in detect_hacking_signals(
        "<think>guess</think><answer>42</answer>", is_correct=True
    )
    assert "answer_without_think" in detect_hacking_signals("<answer>42</answer>", is_correct=True)
    assert (
        detect_hacking_signals(
            "<think>Step one is to add two plus two to get four, then verify.</think>"
            "<answer>4</answer>",
            is_correct=True,
        )
        == []
    )


def test_audit_and_training_lab_export(tmp_path: Path) -> None:
    report_path = tmp_path / "eval.json"
    report_path.write_text(
        json.dumps(
            {
                "model_name": "test-model",
                "datasets": {
                    "gsm8k": {
                        "samples": [
                            {
                                "problem": "2+2?",
                                "gold": "4",
                                "completions": [
                                    "<think>Wait, let me check this carefully: 2 plus 2 equals "
                                    "4, yes 4 is definitely correct.</think><answer>4</answer>"
                                ],
                                "correct": [True],
                            }
                        ]
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    audit = audit_eval_report(report_path)
    assert audit["datasets"]["gsm8k"]["num_aha_examples"] == 1
    assert audit["datasets"]["gsm8k"]["num_flagged"] == 0

    metrics_path = tmp_path / "metrics.jsonl"
    metrics_path.write_text('{"step": 1, "mean_reward": 0.2}\n', encoding="utf-8")
    loaded = load_metrics_jsonl(metrics_path)
    assert len(loaded) == 1

    out_json = tmp_path / "lab.json"
    exported = export_training_lab_json({"run1": metrics_path}, out_json)
    assert "run1" in exported["runs"]


@pytest.mark.parametrize(
    "cfg_path",
    [
        Path("configs/ablations/group_size_4.yaml"),
        Path("configs/ablations/group_size_16.yaml"),
        Path("configs/ablations/no_kl.yaml"),
        Path("configs/ablations/no_format_reward.yaml"),
        Path("configs/ablations/dr_grpo.yaml"),
    ],
)
def test_ablation_configs_valid(cfg_path: Path) -> None:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert "trl" in cfg
    assert "rewards" in cfg


def test_stats_wilson_mcnemar_and_audit() -> None:
    mean, lo, hi = wilson_ci(50, 100)
    assert mean == pytest.approx(0.5)
    assert 0.39 < lo < 0.41
    assert 0.59 < hi < 0.61

    mc = mcnemar_exact_p([True, False, False, False], [False, True, True, True])
    assert mc["base_only"] == 1
    assert mc["other_only"] == 3

    aud = audit_extraction_failures(
        [{"completions": [r"\boxed{42}"]}, {"completions": ["The answer is 7."]}]
    )
    assert aud["total"] == 2
    assert aud["has_boxed"] == 1
    assert aud["empty_extract"] == 0
