"""Evaluation harness for recording base-model and checkpoint baselines."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from thinktank.eval.behavior_metrics import compute_behavior_metrics
from thinktank.eval.pass_at_k import mean_pass_at_k
from thinktank.prompts import build_messages, format_plain_prompt
from thinktank.rewards.math_verifier import extract_answer, verify_math_answer


def extract_gsm8k_gold(answer_text: str) -> str:
    """Extract final numeric answer after '####' in GSM8K ground truth."""
    if "####" in answer_text:
        return answer_text.split("####")[-1].strip()
    return answer_text.strip()


def extract_prediction(output_text: str) -> str:
    """Extract predicted answer using the shared Phase 1 verifier."""
    return extract_answer(output_text)


def is_answer_correct(prediction: str, gold: str) -> bool:
    """Verify prediction against gold answer using the shared Phase 1 verifier."""
    return verify_math_answer(prediction, gold)


def load_eval_dataset(name: str, split: str, max_samples: int | None) -> list[dict[str, str]]:
    """Load GSM8K or MATH-500 into a uniform list of {problem, gold} dicts."""
    from datasets import load_dataset

    key = name.lower()
    if key == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split=split)
        items = [
            {"problem": row["question"], "gold": extract_gsm8k_gold(row["answer"])}
            for row in ds
        ]
    elif key in {"math500", "math-500"}:
        ds = load_dataset("HuggingFaceH4/MATH-500", split=split)
        items = [{"problem": row["problem"], "gold": str(row["answer"])} for row in ds]
    else:
        raise ValueError(f"Unsupported dataset: {name}")

    if max_samples is not None:
        items = items[:max_samples]
    return items


def generate_transformers(
    model_name: str,
    prompts: list[str],
    gen_cfg: dict[str, Any],
    adapter_path: str | None = None,
) -> list[list[str]]:
    """Generate num_samples completions per prompt using Hugging Face transformers."""
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
        device_map="auto",
        use_kernels=False,
    )
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    num_samples = int(gen_cfg.get("num_samples", 1))
    temperature = float(gen_cfg.get("temperature", 0.0))
    top_p = float(gen_cfg.get("top_p", 1.0))
    max_new_tokens = int(gen_cfg.get("max_new_tokens", 1024))
    batch_size = int(gen_cfg.get("batch_size", 8))
    do_sample = temperature > 0.0

    all_outputs: list[list[str]] = []
    for start in tqdm(range(0, len(prompts), batch_size), desc="Generating"):
        batch_prompts = prompts[start : start + batch_size]
        inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(model.device)
        prompt_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
                top_p=top_p if do_sample else None,
                num_return_sequences=num_samples,
                pad_token_id=tokenizer.pad_token_id,
            )

        completions = tokenizer.batch_decode(generated[:, prompt_len:], skip_special_tokens=True)
        for i in range(len(batch_prompts)):
            all_outputs.append(completions[i * num_samples : (i + 1) * num_samples])

    return all_outputs


def generate_vllm(
    model_name: str,
    prompts: list[str],
    gen_cfg: dict[str, Any],
    adapter_path: str | None = None,
) -> list[list[str]]:
    """Generate num_samples completions per prompt using vLLM (Linux/WSL2)."""
    import torch
    from vllm import LLM, SamplingParams

    dtype = (
        "float16"
        if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] < 8)
        else "bfloat16"
    )
    llm = LLM(model=model_name, dtype=dtype, enable_lora=bool(adapter_path))
    params = SamplingParams(
        n=int(gen_cfg.get("num_samples", 1)),
        temperature=float(gen_cfg.get("temperature", 0.0)),
        top_p=float(gen_cfg.get("top_p", 1.0)),
        max_tokens=int(gen_cfg.get("max_new_tokens", 1024)),
    )
    lora_req = None
    if adapter_path:
        from vllm.lora.request import LoRARequest

        lora_req = LoRARequest("thinktank_adapter", 1, adapter_path)
    outputs = llm.generate(prompts, params, lora_request=lora_req)
    return [[candidate.text for candidate in req.outputs] for req in outputs]


def format_prompts(model_name: str, problems: list[str]) -> list[str]:
    """Apply the model's chat template when available, else use plain-text prompt."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    formatted: list[str] = []
    for problem in problems:
        if getattr(tokenizer, "chat_template", None):
            formatted.append(
                tokenizer.apply_chat_template(
                    build_messages(problem),
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        else:
            formatted.append(format_plain_prompt(problem))
    return formatted


def run_evaluation(config: dict[str, Any]) -> dict[str, Any]:
    """Run evaluation across all configured datasets and write a JSON report."""
    model_name = config["model_name"]
    backend = config.get("backend", "transformers")
    gen_cfg = config.get("generation", {})
    num_samples = int(gen_cfg.get("num_samples", 1))

    report: dict[str, Any] = {
        "model_name": model_name,
        "backend": backend,
        "generation": gen_cfg,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "datasets": {},
    }

    for ds_cfg in config["datasets"]:
        ds_name = ds_cfg["name"]
        items = load_eval_dataset(
            name=ds_name,
            split=ds_cfg.get("split", "test"),
            max_samples=ds_cfg.get("max_samples"),
        )
        prompts = format_prompts(model_name, [item["problem"] for item in items])

        if backend == "vllm":
            completions_per_item = generate_vllm(
                model_name, prompts, gen_cfg, adapter_path=config.get("adapter_path")
            )
        elif backend == "transformers":
            completions_per_item = generate_transformers(
                model_name, prompts, gen_cfg, adapter_path=config.get("adapter_path")
            )
        else:
            raise ValueError(f"Unknown backend: {backend}")

        per_problem_counts: list[tuple[int, int]] = []
        flat_outputs: list[str] = []
        samples_log: list[dict[str, Any]] = []

        for item, completions in zip(items, completions_per_item, strict=True):
            correct_flags = [
                is_answer_correct(extract_prediction(c), item["gold"]) for c in completions
            ]
            per_problem_counts.append((len(completions), sum(correct_flags)))
            flat_outputs.extend(completions)
            samples_log.append(
                {
                    "problem": item["problem"],
                    "gold": item["gold"],
                    "completions": completions,
                    "correct": correct_flags,
                }
            )

        ks = [k for k in (1, 4, 16, 64) if k <= num_samples]
        pass_at_k = {f"pass@{k}": mean_pass_at_k(per_problem_counts, k) for k in ks}
        behavior = compute_behavior_metrics(flat_outputs)

        report["datasets"][ds_name] = {
            "num_problems": len(items),
            "metrics": {**pass_at_k, **behavior},
            "samples": samples_log,
        }

    out_dir = Path(config.get("output_dir", "results/baselines"))
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = model_name.replace("/", "_")
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"{slug}_{ts}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved evaluation report to {out_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ThinkTank evaluation harness.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run_evaluation(config)


if __name__ == "__main__":
    main()
