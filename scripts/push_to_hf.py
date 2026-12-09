"""Merge LoRA adapter (optional) and push ThinkTank checkpoint + model card to HF Hub."""

from __future__ import annotations

import argparse
from pathlib import Path

MODEL_CARD_TEMPLATE = """---
library_name: transformers
base_model: {base_model}
tags:
  - grpo
  - rlvr
  - reasoning
  - thinktank
license: apache-2.0
---

# {repo_id}

Trained with **ThinkTank** using GRPO (Group Relative Policy Optimization) and verifiable
right-or-wrong rewards.

## Prompt Template
```
System: You are a helpful assistant. Think through the problem step by step inside
<think> </think> tags, then give only the final answer inside <answer> </answer> tags.
User: {{problem}}
```

## Limitations
- Small-parameter model ({base_model}); may still make arithmetic or logical errors
  on out-of-distribution problems.
- Trained for research on reasoning emergence and reward hacking; not intended for
  production use.
"""


def push_checkpoint(
    base_model: str,
    checkpoint_dir: Path,
    repo_id: str,
    *,
    merge_lora: bool = True,
    private: bool = False,
) -> None:
    """Load checkpoint, optionally merge LoRA into base weights, and upload to HF Hub."""
    import torch
    from huggingface_hub import HfApi
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    base = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype, use_kernels=False)
    model = PeftModel.from_pretrained(base, checkpoint_dir)

    if merge_lora:
        model = model.merge_and_unload()

    model.push_to_hub(repo_id, private=private)
    tokenizer.push_to_hub(repo_id, private=private)

    api = HfApi()
    card = MODEL_CARD_TEMPLATE.format(base_model=base_model, repo_id=repo_id)
    api.upload_file(
        path_or_fileobj=card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
    )
    print(f"Pushed model and model card to https://huggingface.co/{repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Push ThinkTank checkpoint to Hugging Face Hub.")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--no-merge", action="store_true")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    push_checkpoint(
        args.base_model,
        args.checkpoint,
        args.repo_id,
        merge_lora=not args.no_merge,
        private=args.private,
    )


if __name__ == "__main__":
    main()
