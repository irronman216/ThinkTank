"""Clipped GRPO policy loss and KL penalty against a frozen reference model."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def compute_token_logprobs(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    """Compute per-token log probabilities for next-token prediction.

    Args:
        logits: Model logits of shape (batch, seq_len, vocab_size).
        input_ids: Token IDs of shape (batch, seq_len).

    Returns:
        Tensor of shape (batch, seq_len - 1) where index t is log P(x_{t+1} | x_{<=t}).
    """
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]
    log_probs = F.log_softmax(shift_logits.float(), dim=-1)
    return torch.gather(log_probs, dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)


def approx_kl_divergence(
    policy_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
) -> torch.Tensor:
    """Unbiased non-negative KL estimator: exp(ref - pi) - (ref - pi) - 1."""
    log_ratio = ref_logprobs - policy_logprobs
    return torch.exp(log_ratio) - log_ratio - 1.0


def grpo_loss(
    policy_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    *,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
    length_normalize: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute the clipped GRPO objective + KL penalty over completion tokens only.

    Args:
        policy_logprobs: (batch, seq_len - 1) current policy log-probs.
        old_logprobs: (batch, seq_len - 1) sampling policy log-probs (detached).
        ref_logprobs: (batch, seq_len - 1) frozen reference log-probs (detached).
        advantages: (batch,) group-relative advantages.
        completion_mask: (batch, seq_len - 1) 1.0 for completion tokens, 0.0 for prompt/pad.
    """
    mask = completion_mask.float()
    adv = advantages.unsqueeze(-1).float()

    log_ratio = policy_logprobs - old_logprobs
    ratio = torch.exp(log_ratio)

    surr1 = ratio * adv
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    surr2 = clipped_ratio * adv

    per_token_pg = -torch.min(surr1, surr2)
    per_token_kl = approx_kl_divergence(policy_logprobs, ref_logprobs)
    per_token_loss = per_token_pg + kl_beta * per_token_kl

    if length_normalize:
        seq_lengths = mask.sum(dim=-1).clamp(min=1.0)
        loss = ((per_token_loss * mask).sum(dim=-1) / seq_lengths).mean()
        pg_loss = ((per_token_pg * mask).sum(dim=-1) / seq_lengths).mean()
        kl_mean = ((per_token_kl * mask).sum(dim=-1) / seq_lengths).mean()
    else:
        total_tokens = mask.sum().clamp(min=1.0)
        loss = (per_token_loss * mask).sum() / total_tokens
        pg_loss = (per_token_pg * mask).sum() / total_tokens
        kl_mean = (per_token_kl * mask).sum() / total_tokens

    with torch.no_grad():
        total_tokens = mask.sum().clamp(min=1.0)
        is_clipped = ((ratio - 1.0).abs() > clip_eps).float() * mask
        clip_frac = (is_clipped.sum() / total_tokens).item()
        mean_ratio = ((ratio * mask).sum() / total_tokens).item()

    metrics = {
        "loss": float(loss.detach().item()),
        "pg_loss": float(pg_loss.detach().item()),
        "kl": float(kl_mean.detach().item()),
        "clip_frac": clip_frac,
        "mean_ratio": mean_ratio,
    }
    return loss, metrics
