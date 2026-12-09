# ThinkTank Technical Report (Working Draft)

## 1. Abstract
Can a 0.5B–1.5B parameter language model learn structured reasoning using only verifiable right-or-wrong feedback? This report documents our end-to-end implementation of GRPO from scratch in PyTorch, scaled runs with TRL + vLLM, and empirical findings on format emergence, length collapse, and reward hacking.

## 2. Experimental Setup
- **Fixed Prompt:** `<think>...</think><answer>...</answer>`
- **Base Model (Local Debugging):** `Qwen/Qwen2.5-0.5B-Instruct`
- **Scaled Target Models:** `Qwen/Qwen2.5-1.5B` / `Qwen/Qwen2.5-Math-1.5B`
- **Verifiers:** `math-verify` (with Windows in-process timeout handling and `sympy` fallback) and an AST-based exact-`Fraction` Countdown verifier.

## 3. Baseline & Early Findings
### 3.1 Verifier Precision Matters
Fixing `math-verify` subprocess handling on Windows and handling nested `\boxed{...}` / `$...$` expressions shifted measured `Qwen2.5-0.5B-Instruct` baselines from `25.0%` to **36.0%** on GSM8K (`test[:100]`) and **35.0%** on MATH-500 (`test[:100]`).

### 3.2 Cold-Start Sparsity & Length Collapse on Countdown
- **4-Operand Countdown + Strict Format:** Only `2/100` training steps produced non-zero reward (`0%` format compliance), starving GRPO of advantage variance.
- **3-Operand Countdown + Partial Format Shaping:** `format_rate` climbed from `0% → 100%` over 100 steps and `eval_accuracy` reached `2.0%`. However, `avg_completion_tokens` dropped from `270.3 → 75.6`: with dense format reward and sparse correctness, sequence-length normalization incentivized emitting minimal valid tags as quickly as possible.

## 4. Next Experiments (Phase 3–4 Cloud Runs)
- Run `configs/gsm8k_grpo_0.5b.yaml` (where base accuracy is 36.0%, providing dense correctness gradients from step 1).
- Compare `configs/ablations/dr_grpo.yaml` (no std/length normalization) against standard GRPO to test whether length collapse disappears.
- Measure `pass@1` vs `pass@k` (`k=4, 16, 64`) before and after RL.
