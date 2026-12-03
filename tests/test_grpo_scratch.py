"""Unit tests and sanity checks for Phase 2 from-scratch GRPO."""

import pytest
import torch

from thinktank.grpo_scratch.advantage import compute_group_advantages
from thinktank.grpo_scratch.loss import (
    approx_kl_divergence,
    compute_token_logprobs,
    grpo_loss,
)
from thinktank.grpo_scratch.sampler import build_completion_mask


def test_group_advantages_sum_to_zero() -> None:
    rewards = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.1, 1.1, 0.1, 0.1])
    adv = compute_group_advantages(rewards, group_size=4, normalize_std=True)
    grouped = adv.view(2, 4)
    assert torch.allclose(grouped.sum(dim=-1), torch.zeros(2), atol=1e-6)

    # Identical rewards in a group -> zero advantages, no NaNs
    flat_same = torch.tensor([1.0, 1.0, 1.0, 1.0])
    adv_same = compute_group_advantages(flat_same, group_size=4, normalize_std=True)
    assert torch.allclose(adv_same, torch.zeros(4))
    assert not torch.isnan(adv_same).any()

    # Dr. GRPO (no std normalization)
    adv_dr = compute_group_advantages(torch.tensor([1.0, 0.0]), group_size=2, normalize_std=False)
    assert torch.allclose(adv_dr, torch.tensor([0.5, -0.5]))


def test_completion_mask_excludes_prompt_and_post_eos() -> None:
    eos = 2
    # prompt_len = 3, completion = [10, 11, EOS, 99, 99]
    seq = torch.tensor([[1, 5, 6, 10, 11, eos, 99, 99]])
    comp_attn, comp_mask, lengths = build_completion_mask(seq, prompt_len=3, eos_token_id=eos)

    assert lengths == [3]  # 10, 11, EOS
    assert comp_attn.tolist() == [[1, 1, 1, 0, 0]]
    # Shifted by 1: index 0..1 are prompt predictions (0.0), index 2 predicts token 3 (10)
    assert comp_mask.tolist() == [[0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0]]


def test_grpo_loss_kl_clipping_and_gradient_flow() -> None:
    torch.manual_seed(0)
    logits = torch.randn(2, 6, 10, requires_grad=True)
    input_ids = torch.randint(0, 10, (2, 6))
    policy_lp = compute_token_logprobs(logits, input_ids)
    old_lp = policy_lp.detach().clone()
    ref_lp = policy_lp.detach().clone()

    # Mask: first 2 positions are prompt (0), last 3 are completion (1)
    mask = torch.tensor([[0.0, 0.0, 1.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0, 1.0]])
    advantages = torch.tensor([1.0, -1.0])

    loss, metrics = grpo_loss(policy_lp, old_lp, ref_lp, advantages, mask, kl_beta=0.04)
    assert torch.isfinite(loss)
    assert metrics["kl"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["mean_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert metrics["clip_frac"] == 0.0

    loss.backward()
    assert logits.grad is not None
    # Prompt prediction positions (0, 1) must have zero gradient
    assert torch.allclose(logits.grad[:, :2, :], torch.zeros_like(logits.grad[:, :2, :]))
    assert logits.grad[:, 2:5, :].abs().sum().item() > 0.0


def test_approx_kl_non_negative() -> None:
    p = torch.tensor([-1.0, -2.0, -0.5])
    q = torch.tensor([-1.5, -1.0, -0.5])
    kl = approx_kl_divergence(p, q)
    assert (kl >= -1e-7).all()
    assert kl[2].item() == pytest.approx(0.0, abs=1e-7)


def test_grpo_toy_overfit_increases_good_action_prob() -> None:
    """Overfit a tiny logits table to verify GRPO increases positive-advantage logprobs."""
    logits = torch.zeros(2, 4, 5, requires_grad=True)
    input_ids = torch.tensor([[0, 1, 2, 3], [0, 1, 4, 3]])
    mask = torch.tensor([[0.0, 1.0, 1.0], [0.0, 1.0, 1.0]])
    advantages = torch.tensor([1.0, -1.0])

    with torch.no_grad():
        old_lp = compute_token_logprobs(logits, input_ids)
        ref_lp = old_lp.clone()

    opt = torch.optim.SGD([logits], lr=0.5)
    before_good = old_lp[0, 1:].sum().item()

    for _ in range(10):
        opt.zero_grad()
        policy_lp = compute_token_logprobs(logits, input_ids)
        loss, _ = grpo_loss(policy_lp, old_lp, ref_lp, advantages, mask, kl_beta=0.01)
        loss.backward()
        opt.step()

    with torch.no_grad():
        after_good = compute_token_logprobs(logits, input_ids)[0, 1:].sum().item()
    assert after_good > before_good
