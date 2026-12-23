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

---

## Run 3: Phase 3 Scaled TRL + vLLM — GSM8K (`Qwen/Qwen2.5-0.5B-Instruct`)
- **Date:** 2026-12-11
- **Hardware:** Google Colab Tesla T4 (16 GB VRAM), `fp16` (auto-switched from `bf16` for SM 7.5), LoRA `r=16`, `use_vllm: true`
- **Config:** `configs/gsm8k_grpo_0.5b.yaml` (`max_steps: 300`, `num_generations: 8`, `beta: 0.04`)
- **Command:** `python -m thinktank.training.run_trl_grpo --config configs/colab_active.yaml`
- **Artifacts:**
  - `results/gsm8k_grpo_0.5b/metrics.jsonl`
  - `results/evals/Qwen_Qwen2.5-0.5B-Instruct_20261211_050548.json`
  - `results/evals/Qwen_Qwen2.5-0.5B-Instruct_20261211_050548_audit.json`
- **Training Curve:**
  - Correctness reward: `22.5%` (step 5) → **`45.0%`** (step 300)
  - Mean completion length: `187.5` (step 5) → **`284.2`** tokens (step 300)
  - KL: `0.00003` → `0.0109` | Entropy: `0.517` → `0.252`
- **Held-out Eval (`test[:100]`, exact same harness as Run 0):**
  - **GSM8K:** `36.0%` → **`45.0%`** (**+9.0 pts**), `avg_word_length: 167.8 → 178.4`, `self_check_rate: 0.0% → 3.0%`
  - **MATH-500 (OOD):** `35.0%` → `32.0%` (`avg_word_length: 245.0 → 257.8`, `self_check_rate: 8.0% → 9.0%`)
- **Finding:** Training on GSM8K with dense baseline accuracy (+36%) doubled training reward and boosted held-out GSM8K accuracy by +9%, with longer responses and emerging self-checks—without the length collapse seen on sparse Countdown. Slight -3% on OOD MATH-500 highlights domain specificity of 0.5B GSM8K RL.

---

## Run 4: Phase 4 Ablation — Dr. GRPO on GSM8K (`Qwen/Qwen2.5-0.5B-Instruct`)
- **Date:** 2026-12-13
- **Hardware:** Google Colab Tesla T4 (16 GB VRAM), `fp16`, LoRA `r=16`, `use_vllm: true`
- **Config:** `configs/ablations/dr_grpo.yaml` (`scale_rewards: false`, `loss_type: dr_grpo`, `max_steps: 300`)
- **Artifacts:**
  - `results/dr_grpo_0.5b/metrics.jsonl`
  - `results/evals/dr_grpo/Qwen_Qwen2.5-0.5B-Instruct_20261213_134029.json`
  - `results/evals/dr_grpo/Qwen_Qwen2.5-0.5B-Instruct_20261213_134029_audit.json`
- **Training Curve:**
  - Correctness reward: `27.5%` (step 5) → **`45.0%`** (step 300)
  - Mean completion length: `185.2` (step 5) → **`268.9`** tokens (step 300)
  - KL: `0.00008` → **`0.0054`** (half of standard GRPO's `0.0109`) | Entropy: `0.509` → `0.283`
- **Held-out Eval (`test[:100]`, exact same harness as Run 0 & Run 3):**
  - **GSM8K:** `36.0%` → **`41.0%`** (**+5.0 pts** vs base, -4.0 pts vs standard GRPO), `avg_word_length: 168.8`, `self_check_rate: 0.0%`
  - **MATH-500 (OOD):** `35.0%` → **`35.0%`** (**preserved OOD accuracy**, vs `32.0%` for standard GRPO)
- **Finding:** Removing std/length normalization (`Dr. GRPO`) halved KL drift (`0.0054` vs `0.0109`) and preserved out-of-distribution MATH-500 accuracy (`35%`), while standard GRPO achieved higher in-domain GSM8K accuracy (`45%` vs `41%`).

---

## Run 5: Phase 4 Ablation — No KL Penalty (`beta = 0.0`) on GSM8K (`Qwen/Qwen2.5-0.5B-Instruct`)
- **Date:** 2026-12-25
- **Hardware:** Google Colab Tesla T4 (16 GB VRAM), `fp16`, LoRA `r=16`, `use_vllm: true`
- **Config:** `configs/ablations/no_kl.yaml` (`beta: 0.0`, `max_steps: 300`)
- **Artifacts:**
  - `results/no_kl_0.5b/metrics.jsonl`
  - `results/evals/no_kl/Qwen_Qwen2.5-0.5B-Instruct_20261225_062357.json`
  - `results/evals/no_kl/Qwen_Qwen2.5-0.5B-Instruct_20261225_062357_audit.json`
- **Training Curve:**
  - Correctness reward: `22.5%` (step 5) → **`62.5%`** (step 300)
  - Mean completion length: `189.8` → **`277.5`** tokens | Entropy: `0.518` → `0.229`
- **Held-out Eval (`test[:100]`, exact same harness as Runs 0, 3, 4):**
  - **GSM8K:** `36.0%` → **`50.0%`** (**+14.0 pts** vs base, best run so far!), `avg_word_length: 177.4`
  - **MATH-500 (OOD):** `35.0%` → **`35.0%`** (`avg_word_length: 266.8`, `self_check_rate: 7.0%`)
- **Finding:** With LoRA + PPO ratio clipping, removing the KL penalty (`beta = 0.0`) did not collapse over 300 steps and produced the strongest GSM8K accuracy (**50.0%**) while preserving MATH-500 OOD accuracy (**35.0%**).

---

## Run 6: Phase 4 Ablation — No Format Reward on GSM8K (`Qwen/Qwen2.5-0.5B-Instruct`)
- **Date:** 2026-12-25
- **Hardware:** Google Colab Tesla T4 (16 GB VRAM), `fp16`, LoRA `r=16`, `use_vllm: true`
- **Config:** `configs/ablations/no_format_reward.yaml` (`use_format_reward: false`, `max_steps: 300`)
- **Artifacts:**
  - `results/no_format_reward_0.5b/metrics.jsonl`
  - `results/evals/no_format_reward/Qwen_Qwen2.5-0.5B-Instruct_20261225_090350.json`
  - `results/evals/no_format_reward/Qwen_Qwen2.5-0.5B-Instruct_20261225_090350_audit.json`
- **Training Curve:**
  - Correctness reward: `27.5%` (step 5) → `42.5%` (step 300)
  - Mean completion length: `186.8` → **`287.1`** tokens | KL: `0.0092` | Entropy: `0.508` → `0.245`
- **Held-out Eval (`test[:100]`):**
  - **GSM8K:** `36.0%` → **`46.0%`** (**+10.0 pts** vs base, +1.0 pt vs Standard GRPO), `avg_word_length: 178.4`
  - **MATH-500 (OOD):** `35.0%` → `33.0%` (`avg_word_length: 267.7`, `self_check_rate: 6.0%`)
- **Finding:** Removing the format bonus slightly improved both GSM8K (`46%` vs `45%`) and MATH-500 (`33%` vs `32%`) on an instruct model that already formats answers with `\boxed{}`.

---

## Run 7: Phase 4 Ablation — Group Size `G = 4` on GSM8K (`Qwen/Qwen2.5-0.5B-Instruct`)
- **Date:** 2026-12-25
- **Hardware:** Google Colab Tesla T4 (16 GB VRAM), `fp16`, LoRA `r=16`, `use_vllm: true`
- **Config:** `configs/ablations/group_size_4.yaml` (`num_generations: 4`, `max_steps: 300`)
- **Artifacts:**
  - `results/group_size_4_0.5b/metrics.jsonl`
  - `results/evals/group_size_4/Qwen_Qwen2.5-0.5B-Instruct_20261225_115837.json`
  - `results/evals/group_size_4/Qwen_Qwen2.5-0.5B-Instruct_20261225_115837_audit.json`
- **Training Curve:**
  - Correctness reward: `40.0%` (step 5) → `35.0%` (step 300)
  - Mean completion length: `201.8` → **`341.7`** tokens | KL: `0.0040` | Entropy: `0.341` → **`0.403`**
- **Held-out Eval (`test[:100]`):**
  - **GSM8K:** `36.0%` → **`45.0%`** (+9.0 pts vs base, tied with `G=8`)
  - **MATH-500 (OOD):** `35.0%` → **`29.0%`** (-6.0 pts, largest OOD drop across all runs)
- **Finding:** Smaller group size (`G=4`) matched `G=8` on in-domain GSM8K (`45%`), but produced noisier advantage estimates (entropy rose `0.341 → 0.403`) and hurt OOD MATH-500 generalization (`29%`).
