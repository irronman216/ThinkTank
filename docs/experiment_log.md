# ThinkTank Experiment Log

Running log of all baselines, training runs, and audits. Updated after every experiment so all metrics and findings stay reproducible.

---

## Run 0: Phase 0 Baseline (`Qwen/Qwen2.5-0.5B-Instruct`)
- **Date:** 2026-12-02
- **Hardware:** Local NVIDIA GeForce RTX 5070 Laptop GPU (8 GB VRAM)
- **Config:** `configs/eval_baseline.yaml` (`max_samples: 100`, `temperature: 0.0`, `backend: transformers`)
- **Command:** `python -m thinktank.eval.run_eval --config configs/eval_baseline.yaml`
- **Artifacts:**
  - `results/baselines/Qwen_Qwen2.5-0.5B-Instruct_20261202_172244.json`
  - `results/baselines/Qwen_Qwen2.5-0.5B-Instruct_20261202_172244_audit.json`
- **Metrics (re-scored with Phase 1 `math-verify` fix):**
  - **GSM8K (test[:100]):** `pass@1 = 36.0%`, `avg_word_length = 167.8`, `format_compliance_rate = 0.0%`, `self_check_rate = 0.0%`
  - **MATH-500 (test[:100]):** `pass@1 = 35.0%`, `avg_word_length = 245.0`, `format_compliance_rate = 0.0%`, `self_check_rate = 8.0%`
- **Notes:** Untouched instruct model ignores `<think>`/`<answer>` tags and uses `\boxed{...}` / prose. Fixed Windows `math-verify` `WinError 6` by disabling subprocess timeouts on `win32`.

---

## Run 1: Phase 2 Scratch GRPO — 4-Operand Countdown (Cold-Start Baseline)
- **Date:** 2026-12-05
- **Hardware:** Local RTX 5070 (8 GB VRAM), LoRA `r=16`, `bf16`, gradient checkpointing
- **Config:** `num_operands: 4`, `total_steps: 100`, `group_size: 8`, `prompts_per_step: 2`, strict `format_reward`
- **Duration:** `1h00m46s`
- **Artifacts:** `results/scratch_countdown/metrics.jsonl` (lines 1–100)
- **Metrics:**
  - `eval_accuracy`: `0.0%` (steps 1, 25, 50, 75, 100)
  - `format_rate`: `0.0%` across all 100 steps
  - Non-zero reward steps: `2 / 100` (steps 13 and 52)
- **Finding:** 4-operand Countdown + strict all-or-nothing format reward is too sparse for `0.5B` cold start (98% of groups had zero reward variance -> zero gradient).

---

## Run 2: Phase 2 Scratch GRPO — 3-Operand Countdown + Partial Format Reward
- **Date:** 2026-12-05
- **Hardware:** Local RTX 5070 (8 GB VRAM), LoRA `r=16`, `bf16`, gradient checkpointing
- **Config:** `configs/countdown_scratch.yaml` (`num_operands: 3`, `partial_format: true`, `format_weight: 0.1`, `total_steps: 100`)
- **Command:** `python -m thinktank.grpo_scratch.trainer --config configs/countdown_scratch.yaml`
- **Duration:** `25m37s`
- **Artifacts:**
  - `results/scratch_countdown/metrics.jsonl` (lines 101–200)
  - `results/training_lab.json`
- **Metrics:**
  - `format_rate`: `0.0%` (step 1) → `18.8%` (step 25) → `81.3%` (step 50) → `93.8%` (step 75) → **`100.0%`** (step 100)
  - `eval_accuracy`: `0.0%` (step 1) → **`2.0%`** (step 100)
  - `avg_completion_tokens`: `270.3` (step 1) → `75.6` (step 100)
  - `kl`: `0.000` → `0.063` (bounded)
- **Finding:** Scratch GRPO loop learns cleanly (`format_rate` → 100%), and `avg_completion_tokens` shrank due to dense format reward + length normalization—motivating dense-accuracy math runs (GSM8K/MATH) and the Dr. GRPO ablation in Phase 3–4.
