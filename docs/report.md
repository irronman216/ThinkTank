# ThinkTank Technical Report

## 1. Abstract
Can a small (`0.5B`-parameter) language model learn structured mathematical reasoning using only verifiable right-or-wrong feedback? ThinkTank implements **Group Relative Policy Optimization (GRPO)** from scratch in PyTorch and scales it with **Hugging Face TRL + vLLM** on `Qwen/Qwen2.5-0.5B-Instruct`, paired with 4 controlled ablations and an interactive Next.js research website.

Our best configuration (**No-KL GRPO**, `β = 0.0`) improves held-out **GSM8K `pass@1` from `36.0%` to `50.0%` (+14.0 pts)** in 300 steps (~25 minutes on a free Colab T4) without degrading out-of-distribution **MATH-500 (`35.0%`)**.

---

## 2. Experimental Setup
- **Base Model:** `Qwen/Qwen2.5-0.5B-Instruct`
- **Prompt Template:** Fixed system prompt requesting `<think>...</think><answer>...</answer>`.
- **Verifiers:**
  - `math_verifier.py`: `math-verify` (with in-process timeout handling on Windows and `sympy` fallback) + balanced-brace `\boxed{...}` extraction.
  - `countdown_verifier.py`: Safe `ast`-based exact-`Fraction` evaluator.
- **Training:** LoRA (`r=16, α=32`), `num_generations=8`, `lr=1e-5`, `max_steps=300`, `fp16` on Colab T4 (`use_vllm=true`).
- **Evaluation:** Held-out `test[:100]` splits on GSM8K and MATH-500 (`temperature=0.0`), run identically across every checkpoint.

---

## 3. Empirical Results

### 3.1 Phase 2: Scratch GRPO & Cold-Start Length Collapse (Countdown)
- **4-Operand Countdown + Strict Format:** Only `2/100` steps produced non-zero reward (`0%` format rate)—reward was too sparse for `0.5B` cold start.
- **3-Operand Countdown + Partial Format Shaping:** `format_rate` climbed smoothly from **`0.0% → 100.0%`** and eval accuracy reached `2.0%`. However, `avg_completion_tokens` shrank from `270.3 → 75.6`: with dense format reward and sparse correctness, length normalization incentivized emitting minimal valid tags quickly.

### 3.2 Phase 3–4: GSM8K Training & Controlled Ablations (`Qwen2.5-0.5B-Instruct`)

| Run | Controlled Change | GSM8K `pass@1` | MATH-500 `pass@1` (OOD) | Avg Words (GSM8K) | Final Train Reward |
|---|---|---|---|---|---|
| **Base Model** | Untouched baseline | `36.0%` | `35.0%` | `167.8` | — |
| **Standard GRPO** | `G=8, β=0.04, fmt=0.1` | `45.0%` (+9.0) | `32.0%` (-3.0) | `178.4` | `45.0%` |
| **Dr. GRPO** | `scale_rewards=false` | `41.0%` (+5.0) | **`35.0%`** (0.0) | `168.8` | `45.0%` |
| **No Format Reward** | `use_format_reward=false` | `46.0%` (+10.0) | `33.0%` (-2.0) | `178.4` | `42.5%` |
| **Group Size 4** | `num_generations=4` | `45.0%` (+9.0) | `29.0%` (-6.0) | `175.6` | `35.0%` |
| **No KL** | `beta=0.0` | **`50.0%`** (**+14.0**) | **`35.0%`** (0.0) | `177.4` | **`62.5%`** |

---

## 4. Key Takeaways
1. **No-KL (`β = 0.0`) unlocked the largest gain:** With LoRA + PPO ratio clipping (`ε = 0.2`), removing the KL penalty did not cause collapse over 300 steps and boosted GSM8K to **`50.0%`** (+14 pts) while preserving MATH-500 OOD (`35.0%`).
2. **Dr. GRPO halved KL drift:** Removing std/length normalization cut KL in half (`0.0054` vs `0.0109`) and preserved OOD MATH-500 (`35.0%`), trading off some in-domain GSM8K gain (`41.0%` vs `45.0%`).
3. **Format reward on an instruct model:** `Qwen2.5-0.5B-Instruct` already uses `\boxed{...}`; dropping the `0.1` tag-format bonus slightly improved both GSM8K (`46.0%`) and MATH-500 (`33.0%`).
4. **Smaller group size (`G = 4`) hurts OOD generalization:** While `G=4` matched `G=8` on GSM8K (`45.0%`), policy entropy rose (`0.341 → 0.403`) and MATH-500 dropped to `29.0%`.

---

## 5. Limitations & Future Work
- `0.5B` parameters still hit a capacity ceiling on multi-step competition math; scaling to `Qwen2.5-Math-1.5B` (`configs/math_grpo_1.5b.yaml`) and mixed GSM8K+MATH training are the clearest next steps.
- Evaluations used `test[:100]` (`temperature=0.0`); full-split `pass@k` (`k=4, 16, 64`) can be run with the existing `thinktank/eval/run_eval.py` harness.
