"""Scaled GRPO training pipeline using Hugging Face TRL + vLLM."""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path
from typing import Any

import yaml

from thinktank.data.prepare_math import load_math_train_dataset
from thinktank.rewards.format_reward import format_reward, partial_format_reward
from thinktank.rewards.math_verifier import math_correctness_reward


def _completion_to_text(completion: Any) -> str:
    """Normalize TRL completion (string or chat-message list) into plain text."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
    return str(completion)


def make_correctness_reward_func():
    """Build a TRL-compatible correctness reward function."""

    def correctness_reward_func(
        completions: list[Any], answer: list[str], **kwargs: Any
    ) -> list[float]:
        return [
            math_correctness_reward(_completion_to_text(comp), gold)
            for comp, gold in zip(completions, answer, strict=True)
        ]

    return correctness_reward_func


def make_format_reward_func(*, weight: float = 0.1, partial: bool = True):
    """Build a TRL-compatible format reward function."""

    def format_reward_func(completions: list[Any], **kwargs: Any) -> list[float]:
        fn = partial_format_reward if partial else format_reward
        return [fn(_completion_to_text(comp), weight=weight) for comp in completions]

    return format_reward_func


def build_grpo_config_kwargs(
    config: dict[str, Any],
    supported_params: set[str] | None = None,
) -> dict[str, Any]:
    """Build GRPOConfig kwargs, filtering to parameters supported by installed TRL."""
    trl_cfg = config["trl"]
    raw_kwargs: dict[str, Any] = {
        "output_dir": config["output_dir"],
        "run_name": config.get("run_name", "thinktank_trl"),
        "learning_rate": float(trl_cfg.get("learning_rate", 1e-5)),
        "per_device_train_batch_size": int(trl_cfg.get("per_device_train_batch_size", 2)),
        "gradient_accumulation_steps": int(trl_cfg.get("gradient_accumulation_steps", 4)),
        "num_generations": int(trl_cfg.get("num_generations", 8)),
        "max_prompt_length": int(trl_cfg.get("max_prompt_length", 512)),
        "max_completion_length": int(trl_cfg.get("max_completion_length", 1024)),
        "num_train_epochs": float(trl_cfg.get("num_train_epochs", 1)),
        "max_steps": int(trl_cfg.get("max_steps", -1)),
        "beta": float(trl_cfg.get("beta", 0.04)),
        "scale_rewards": bool(trl_cfg.get("scale_rewards", True)),
        "loss_type": str(trl_cfg.get("loss_type", "grpo")),
        "bf16": bool(trl_cfg.get("bf16", True)),
        "fp16": bool(trl_cfg.get("fp16", False)),
        "gradient_checkpointing": bool(trl_cfg.get("gradient_checkpointing", True)),
        "logging_steps": int(trl_cfg.get("logging_steps", 5)),
        "save_steps": int(trl_cfg.get("save_steps", 50)),
        "use_vllm": bool(trl_cfg.get("use_vllm", False)),
        "report_to": trl_cfg.get("report_to", "wandb"),
        "seed": int(config.get("seed", 42)),
    }
    if supported_params is None:
        return raw_kwargs
    return {k: v for k, v in raw_kwargs.items() if k in supported_params}


def train_trl(config: dict[str, Any]) -> None:
    """Launch TRL GRPOTrainer from YAML configuration."""
    import torch
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    # Pre-Ampere GPUs (e.g. T4, compute capability 7.5) lack hardware bf16 gemm.
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] < 8:
        config.setdefault("trl", {})["bf16"] = False
        config["trl"]["fp16"] = True

    ds_cfg = config["dataset"]
    train_ds = load_math_train_dataset(
        ds_cfg["name"],
        split=ds_cfg.get("split", "train"),
        max_samples=ds_cfg.get("max_samples"),
        seed=int(config.get("seed", 42)),
    )

    reward_cfg = config.get("rewards", {})
    reward_funcs = [make_correctness_reward_func()]
    if reward_cfg.get("use_format_reward", True):
        reward_funcs.append(
            make_format_reward_func(
                weight=float(reward_cfg.get("format_weight", 0.1)),
                partial=bool(reward_cfg.get("partial_format", True)),
            )
        )

    supported = set(inspect.signature(GRPOConfig.__init__).parameters.keys())
    grpo_args = GRPOConfig(**build_grpo_config_kwargs(config, supported))

    peft_config = None
    if config.get("use_lora", True):
        lora_cfg = config.get("lora", {})
        peft_config = LoraConfig(
            r=int(lora_cfg.get("r", 16)),
            lora_alpha=int(lora_cfg.get("alpha", 32)),
            lora_dropout=float(lora_cfg.get("dropout", 0.05)),
            target_modules=lora_cfg.get(
                "target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]
            ),
            task_type="CAUSAL_LM",
        )

    trainer = GRPOTrainer(
        model=config["model_name"],
        reward_funcs=reward_funcs,
        args=grpo_args,
        train_dataset=train_ds,
        peft_config=peft_config,
    )
    trainer.train(resume_from_checkpoint=config.get("resume_from_checkpoint"))
    trainer.save_model(config["output_dir"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run scaled TRL GRPO training.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    train_trl(cfg)


if __name__ == "__main__":
    main()
