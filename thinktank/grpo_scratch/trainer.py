"""From-scratch GRPO training loop validated on Countdown."""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import yaml
from peft import LoraConfig, PeftModel, get_peft_model
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from thinktank.data.build_countdown import generate_countdown_puzzles, save_jsonl
from thinktank.eval.behavior_metrics import has_self_check
from thinktank.grpo_scratch.advantage import compute_group_advantages
from thinktank.grpo_scratch.loss import compute_token_logprobs, grpo_loss
from thinktank.grpo_scratch.sampler import sample_group_rollouts
from thinktank.prompts import build_messages, format_plain_prompt
from thinktank.rewards.countdown_verifier import countdown_correctness_reward
from thinktank.rewards.format_reward import format_reward, partial_format_reward


def format_prompt_for_model(tokenizer: Any, problem: str) -> str:
    """Format a problem using the model's chat template or plain fallback."""
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            build_messages(problem),
            tokenize=False,
            add_generation_prompt=True,
        )
    return format_plain_prompt(problem)


def load_or_create_countdown(
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load Countdown train/test JSONL files, generating them if missing."""
    data_dir = Path(cfg.get("data_dir", "data/countdown"))
    train_path = data_dir / "train.jsonl"
    test_path = data_dir / "test.jsonl"

    if not train_path.exists() or not test_path.exists():
        train_size = int(cfg.get("train_size", 1000))
        test_size = int(cfg.get("test_size", 100))
        puzzles = generate_countdown_puzzles(
            train_size + test_size,
            num_operands=int(cfg.get("num_operands", 4)),
            seed=int(cfg.get("seed", 42)),
        )
        save_jsonl(puzzles[:train_size], train_path)
        save_jsonl(puzzles[train_size:], test_path)

    def _read(p: Path) -> list[dict[str, Any]]:
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line]

    return _read(train_path), _read(test_path)


@torch.no_grad()
def compute_logprobs_in_microbatches(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    micro_batch_size: int,
    *,
    disable_lora: bool = False,
) -> torch.Tensor:
    """Compute per-token logprobs in micro-batches to stay within VRAM budget."""
    ctx = (
        model.disable_adapter()
        if (disable_lora and isinstance(model, PeftModel))
        else nullcontext()
    )
    chunks: list[torch.Tensor] = []
    was_training = model.training
    model.eval()
    with ctx:
        for start in range(0, input_ids.shape[0], micro_batch_size):
            end = start + micro_batch_size
            logits = model(
                input_ids=input_ids[start:end],
                attention_mask=attention_mask[start:end],
                use_cache=False,
            ).logits
            chunks.append(compute_token_logprobs(logits, input_ids[start:end]))
    if was_training:
        model.train()
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def evaluate_countdown(
    model: Any,
    tokenizer: Any,
    test_items: list[dict[str, Any]],
    *,
    max_new_tokens: int,
    batch_size: int = 8,
) -> dict[str, float]:
    """Evaluate greedy pass@1 accuracy and format rate on Countdown test split."""
    was_training = model.training
    model.eval()
    orig_padding = tokenizer.padding_side
    tokenizer.padding_side = "left"

    correct = 0
    formatted = 0
    total_len = 0
    for start in range(0, len(test_items), batch_size):
        batch = test_items[start : start + batch_size]
        prompts = [format_prompt_for_model(tokenizer, item["problem"]) for item in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        prompt_len = enc["input_ids"].shape[1]
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            use_cache=True,
        )
        texts = tokenizer.batch_decode(out[:, prompt_len:], skip_special_tokens=True)
        for item, text in zip(batch, texts, strict=True):
            correct += int(
                countdown_correctness_reward(text, item["numbers"], item["target"]) > 0.0
            )
            formatted += int(format_reward(text) > 0.0)
            total_len += len(text.split())

    tokenizer.padding_side = orig_padding
    if was_training:
        model.train()

    n = max(len(test_items), 1)
    return {
        "eval_accuracy": correct / n,
        "eval_format_rate": formatted / n,
        "eval_avg_words": total_len / n,
    }


def save_checkpoint(
    model: Any,
    optimizer: torch.optim.Optimizer,
    step: int,
    out_dir: Path,
) -> None:
    """Save model/adapter weights and optimizer state for resuming."""
    ckpt_dir = out_dir / f"step_{step:05d}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    torch.save({"step": step, "optimizer": optimizer.state_dict()}, ckpt_dir / "trainer_state.pt")


def train(config: dict[str, Any], resume_dir: Path | None = None) -> None:
    """Run the from-scratch GRPO training loop."""
    seed = int(config.get("seed", 42))
    torch.manual_seed(seed)

    model_name = config["model_name"]
    out_dir = Path(config.get("output_dir", "results/scratch_countdown"))
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
        device_map="auto",
        use_kernels=False,
    )
    base_model.config.use_cache = False

    use_lora = bool(config.get("use_lora", True))
    if resume_dir is not None and use_lora:
        model: Any = PeftModel.from_pretrained(base_model, resume_dir, is_trainable=True)
        ref_model = None
    elif use_lora:
        lora_cfg = LoraConfig(
            r=int(config.get("lora_r", 16)),
            lora_alpha=int(config.get("lora_alpha", 32)),
            lora_dropout=float(config.get("lora_dropout", 0.05)),
            target_modules=config.get(
                "lora_target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]
            ),
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base_model, lora_cfg)
        ref_model = None
    else:
        model = base_model
        ref_model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=dtype, device_map="auto", use_kernels=False
        )
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    if config.get("gradient_checkpointing", True):
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(config.get("learning_rate", 1e-5)),
        weight_decay=float(config.get("weight_decay", 0.0)),
    )

    start_step = 0
    if resume_dir is not None and (resume_dir / "trainer_state.pt").exists():
        state = torch.load(resume_dir / "trainer_state.pt", map_location="cpu")
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["step"])

    train_items, test_items = load_or_create_countdown(config.get("dataset", {}))
    total_steps = int(config.get("total_steps", 200))
    prompts_per_step = int(config.get("prompts_per_step", 4))
    group_size = int(config.get("group_size", 8))
    micro_batch_size = int(config.get("micro_batch_size", 4))
    max_new_tokens = int(config.get("max_new_tokens", 384))
    format_weight = float(config.get("format_weight", 0.1))
    use_partial_format = bool(config.get("partial_format", True))
    clip_eps = float(config.get("clip_eps", 0.2))
    kl_beta = float(config.get("kl_beta", 0.04))
    normalize_std = bool(config.get("normalize_std", True))
    length_normalize = bool(config.get("length_normalize", True))
    num_ppo_epochs = int(config.get("num_ppo_epochs", 1))
    eval_every = int(config.get("eval_every", 25))
    save_every = int(config.get("save_every", 50))
    max_grad_norm = float(config.get("max_grad_norm", 1.0))

    wandb_run = None
    if config.get("use_wandb", False):
        import wandb

        wandb_run = wandb.init(
            project=config.get("wandb_project", "thinktank"),
            name=config.get("run_name", "scratch_countdown"),
            config=config,
        )

    for step in tqdm(range(start_step + 1, total_steps + 1), desc="GRPO Scratch"):
        batch_indices = [
            ((step - 1) * prompts_per_step + i) % len(train_items) for i in range(prompts_per_step)
        ]
        batch_items = [train_items[i] for i in batch_indices]
        prompts = [format_prompt_for_model(tokenizer, item["problem"]) for item in batch_items]

        rollout = sample_group_rollouts(
            model,
            tokenizer,
            prompts,
            group_size=group_size,
            max_new_tokens=max_new_tokens,
            temperature=float(config.get("temperature", 0.8)),
            top_p=float(config.get("top_p", 0.95)),
        )

        # Score completions with Countdown + format verifiers.
        rewards_list: list[float] = []
        correct_count = 0
        format_count = 0
        self_check_count = 0
        for p_idx, item in enumerate(batch_items):
            for g_idx in range(group_size):
                text = rollout.completion_texts[p_idx * group_size + g_idx]
                c_rew = countdown_correctness_reward(text, item["numbers"], item["target"])
                f_rew = (
                    partial_format_reward(text, weight=format_weight)
                    if use_partial_format
                    else format_reward(text, weight=format_weight)
                )
                rewards_list.append(c_rew + f_rew)
                correct_count += int(c_rew > 0.0)
                format_count += int(f_rew > 0.0)
                self_check_count += int(has_self_check(text))

        rewards = torch.tensor(rewards_list, dtype=torch.float32, device=model.device)
        advantages = compute_group_advantages(
            rewards, group_size=group_size, normalize_std=normalize_std
        )

        old_logprobs = compute_logprobs_in_microbatches(
            model, rollout.input_ids, rollout.attention_mask, micro_batch_size
        )
        if use_lora:
            ref_logprobs = compute_logprobs_in_microbatches(
                model,
                rollout.input_ids,
                rollout.attention_mask,
                micro_batch_size,
                disable_lora=True,
            )
        else:
            ref_logprobs = compute_logprobs_in_microbatches(
                ref_model, rollout.input_ids, rollout.attention_mask, micro_batch_size
            )

        model.train()
        total_samples = rollout.input_ids.shape[0]
        last_loss_metrics: dict[str, float] = {}

        for _epoch in range(num_ppo_epochs):
            optimizer.zero_grad(set_to_none=True)
            num_micro = (total_samples + micro_batch_size - 1) // micro_batch_size
            for start in range(0, total_samples, micro_batch_size):
                end = start + micro_batch_size
                logits = model(
                    input_ids=rollout.input_ids[start:end],
                    attention_mask=rollout.attention_mask[start:end],
                    use_cache=False,
                ).logits
                policy_lp = compute_token_logprobs(logits, rollout.input_ids[start:end])
                mb_loss, last_loss_metrics = grpo_loss(
                    policy_lp,
                    old_logprobs[start:end],
                    ref_logprobs[start:end],
                    advantages[start:end],
                    rollout.completion_mask[start:end],
                    clip_eps=clip_eps,
                    kl_beta=kl_beta,
                    length_normalize=length_normalize,
                )
                (mb_loss / num_micro).backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

        log_row: dict[str, Any] = {
            "step": step,
            "mean_reward": float(rewards.mean().item()),
            "correct_rate": correct_count / max(total_samples, 1),
            "format_rate": format_count / max(total_samples, 1),
            "self_check_rate": self_check_count / max(total_samples, 1),
            "avg_completion_tokens": sum(rollout.completion_lengths) / max(total_samples, 1),
            **last_loss_metrics,
        }

        if step % eval_every == 0 or step == 1:
            eval_metrics = evaluate_countdown(
                model, tokenizer, test_items[:50], max_new_tokens=max_new_tokens
            )
            log_row.update(eval_metrics)
            print(f"[step {step}] {json.dumps(log_row)}")

        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(log_row) + "\n")

        if wandb_run is not None:
            wandb_run.log(log_row, step=step)

        if step % save_every == 0:
            save_checkpoint(model, optimizer, step, out_dir)

    save_checkpoint(model, optimizer, total_steps, out_dir)
    if wandb_run is not None:
        wandb_run.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run from-scratch GRPO on Countdown.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    train(cfg, resume_dir=args.resume)


if __name__ == "__main__":
    main()
