"""Dataset preparation for GSM8K and MATH GRPO training."""

from __future__ import annotations

from typing import Any

from thinktank.prompts import build_messages
from thinktank.rewards.math_verifier import extract_last_boxed


def extract_gsm8k_gold(answer_text: str) -> str:
    """Extract final numeric answer after '####' in GSM8K."""
    if "####" in answer_text:
        return answer_text.split("####")[-1].strip()
    return answer_text.strip()


def format_math_record(problem: str, gold_answer: str) -> dict[str, Any]:
    """Format a single math problem into TRL GRPOTrainer's conversational format."""
    return {
        "prompt": build_messages(problem),
        "answer": gold_answer.strip(),
    }


def load_math_train_dataset(
    dataset_name: str,
    *,
    split: str = "train",
    max_samples: int | None = None,
    seed: int = 42,
):
    """Load GSM8K or MATH training split formatted for TRL GRPOTrainer."""
    from datasets import load_dataset

    key = dataset_name.lower()
    if key == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split=split)
        ds = ds.map(
            lambda row: format_math_record(row["question"], extract_gsm8k_gold(row["answer"])),
            remove_columns=ds.column_names,
        )
    elif key == "math":
        ds = load_dataset("DigitalLearningGmbH/MATH-lighteval", split=split)

        def _map_math(row: dict[str, Any]) -> dict[str, Any]:
            sol = str(row.get("solution", ""))
            gold = extract_last_boxed(sol) or sol.strip()
            return format_math_record(row["problem"], gold)

        ds = ds.map(_map_math, remove_columns=ds.column_names)
    else:
        raise ValueError(f"Unsupported training dataset: {dataset_name}")

    ds = ds.shuffle(seed=seed)
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))
    return ds
