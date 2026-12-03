"""Group-relative advantage computation for GRPO and Dr. GRPO."""

from __future__ import annotations

import torch


def compute_group_advantages(
    rewards: torch.Tensor,
    group_size: int,
    *,
    normalize_std: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute within-group normalized advantages.

    Args:
        rewards: 1D tensor of shape (num_prompts * group_size,) or 2D (num_prompts, group_size).
        group_size: Number of sampled completions G per prompt.
        normalize_std: If True, divide by group std (standard GRPO). If False, Dr. GRPO.
        eps: Numerical stability constant.
    """
    original_shape = rewards.shape
    if rewards.ndim == 1:
        if rewards.numel() % group_size != 0:
            raise ValueError(
                f"rewards length ({rewards.numel()}) must be divisible by group_size ({group_size})"
            )
        grouped = rewards.view(-1, group_size)
    elif rewards.ndim == 2:
        if rewards.shape[1] != group_size:
            raise ValueError(f"Expected group_size={group_size}, got {rewards.shape[1]}")
        grouped = rewards
    else:
        raise ValueError(f"Expected 1D or 2D rewards tensor, got shape {original_shape}")

    mean = grouped.mean(dim=-1, keepdim=True)
    centered = grouped - mean
    if normalize_std:
        std = grouped.std(dim=-1, unbiased=False, keepdim=True)
        advantages = centered / (std + eps)
    else:
        advantages = centered

    return advantages.view(original_shape)
