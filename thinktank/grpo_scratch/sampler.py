"""Group sampling with KV cache and completion mask construction for GRPO."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase


@dataclass
class RolloutBatch:
    """Container for a sampled group of completions and aligned token masks."""

    input_ids: torch.Tensor          # (B * G, T_total)
    attention_mask: torch.Tensor     # (B * G, T_total)
    completion_mask: torch.Tensor    # (B * G, T_total - 1), 1 on completion tokens only
    completion_texts: list[str]      # length B * G
    completion_lengths: list[int]    # token lengths per completion


def build_completion_mask(
    sequences: torch.Tensor,
    prompt_len: int,
    eos_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Build attention_mask and shifted completion_mask (masking prompt & post-EOS pads).

    Args:
        sequences: Full token IDs (N, T_total) = [left-padded prompt | completion].
        prompt_len: Padded prompt length in tokens.
        eos_token_id: EOS token ID used to stop each completion.

    Returns:
        attention_mask: (N, T_total) 1 for non-pad tokens (prompt pad handled by input mask).
        completion_mask: (N, T_total - 1) aligned with logits[:, :-1] -> labels[:, 1:].
        lengths: Number of active completion tokens per sequence.
    """
    batch_size, total_len = sequences.shape
    comp_ids = sequences[:, prompt_len:]
    comp_len = comp_ids.shape[1]

    # Mask everything up to and including the first EOS in the completion.
    is_eos = comp_ids == eos_token_id
    eos_cumsum = torch.cumsum(is_eos.int(), dim=-1)
    # Keep tokens before first EOS, plus the first EOS token itself.
    valid_comp = (eos_cumsum == 0) | ((eos_cumsum == 1) & is_eos)

    # Shift to align with next-token prediction targets (index t predicts token t+1).
    completion_mask = torch.zeros(
        (batch_size, total_len - 1), dtype=torch.float32, device=sequences.device
    )
    if comp_len > 0:
        completion_mask[:, prompt_len - 1 :] = valid_comp.float()

    comp_attn = valid_comp.long()
    lengths = valid_comp.sum(dim=-1).tolist()
    return comp_attn, completion_mask, [int(x) for x in lengths]


@torch.no_grad()
def sample_group_rollouts(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[str],
    *,
    group_size: int,
    max_new_tokens: int,
    temperature: float = 0.8,
    top_p: float = 0.95,
) -> RolloutBatch:
    """Sample `group_size` completions per prompt using KV-cached generation."""
    was_training = model.training
    model.eval()

    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    encoded = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    tokenizer.padding_side = orig_padding_side

    prompt_len = encoded["input_ids"].shape[1]
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    sequences = model.generate(
        **encoded,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        num_return_sequences=group_size,
        pad_token_id=pad_id,
        eos_token_id=eos_id,
        use_cache=True,
    )

    # Repeat prompt attention_mask G times to match num_return_sequences ordering.
    prompt_attn = encoded["attention_mask"].repeat_interleave(group_size, dim=0)
    comp_attn, completion_mask, lengths = build_completion_mask(sequences, prompt_len, eos_id)
    attention_mask = torch.cat([prompt_attn, comp_attn], dim=1)

    completion_tokens = sequences[:, prompt_len:]
    completion_texts = tokenizer.batch_decode(completion_tokens, skip_special_tokens=True)

    if was_training:
        model.train()

    return RolloutBatch(
        input_ids=sequences,
        attention_mask=attention_mask,
        completion_mask=completion_mask,
        completion_texts=completion_texts,
        completion_lengths=lengths,
    )
