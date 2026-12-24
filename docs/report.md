# ThinkTank Technical Report (Single-Seed Pilot)

> **Headline:** In a single-seed pilot on the first 100 test questions, GRPO improved `Qwen2.5-0.5B-Instruct` GSM8K accuracy from **36.0%** `[27.3%, 45.8%]` to **50.0%** `[40.4%, 59.6%]` with no KL penalty (McNemar exact `p = 0.0125`). Full-set evaluation (`1,319` GSM8K, `500` MATH-500) and multiple seeds are required to separate ablation differences from sampling noise.

---

## 1. Scope & Engineering
ThinkTank implements **Group Relative Policy Optimization (GRPO)** from scratch in PyTorch (`thinktank/grpo_scratch/`) and scales it with **Hugging Face TRL + vLLM** (`thinktank/training/run_trl_grpo.py`) on `Qwen/Qwen2.5-0.5B-Instruct`, paired with a Next.js research site (`web/`).

- **Verifiers:** `math_verifier.py` (`math-verify` + `sympy` fallback + balanced-brace `\boxed{...}` extraction) and `countdown_verifier.py` (safe `ast`-based exact-`Fraction` evaluator).
- **Training Setup (GSM8K runs):** LoRA (`r=16, α=32`), `lr=1e-5`, `max_steps=300` (`~0.15` epochs of GSM8K train), `fp16` + `use_vllm=true` on Google Colab T4 (`~5.0s/step`, ~25 min per run from `trainer_state.json`).
- **Pilot Eval Setup:** Identical `temperature=0.0` greedy harness on **`GSM8K test[:100]`** and **`MATH-500[:100]`** (1 seed: `42`).

---

## 2. Results (100-Question Single-Seed Pilot)

### 2.1 Held-Out Accuracy with 95% Wilson CIs & Paired McNemar Tests
Computed via `python -m thinktank.analysis.stats`:

| Run | Config Changes vs. Standard GRPO | `GSM8K[:100]` (95% CI) | McNemar `p` vs Base | `\boxed{}` Rate | `MATH-500[:100]` (95% CI) | McNemar `p` vs Base |
|---|---|---|---|---|---|---|
| **Base** | Untouched `Qwen2.5-0.5B-Instruct` | `36.0%` `[27.3, 45.8]` | — | `60%` | `35.0%` `[26.4, 44.7]` | — |
| **Standard GRPO** | `G=8, β=0.04, fmt=0.1` | `45.0%` `[35.6, 54.8]` | `0.093` | `94%` | `32.0%` `[23.7, 41.7]` | `0.629` |
| **Dr. GRPO** | `scale_rewards=false` **and** `loss_type=dr_grpo` | `41.0%` `[31.9, 50.8]` | `0.359` | `89%` | `35.0%` `[26.4, 44.7]` | `1.000` |
| **No Format Reward** | `use_format_reward=false` | `46.0%` `[36.6, 55.7]` | `0.064` | `93%` | `33.0%` `[24.6, 42.7]` | `0.754` |
| **Group Size 4** | `num_generations=4` | `45.0%` `[35.6, 54.8]` | `0.078` | `87%` | `29.0%` `[21.0, 38.5]` | `0.146` |
| **No KL** | `beta=0.0` | **`50.0%`** `[40.4, 59.6]` | **`0.0125`** | `92%` | `35.0%` `[26.4, 44.7]` | `1.000` |

### 2.2 Trailing 20-Step Training Averages (Steps 285–300)

| Run | Train Correctness (20-step MA) | Mean KL (20-step MA) | Mean Length (20-step MA) |
|---|---|---|---|
| **Standard GRPO** | `51.9%` | `0.0092` | `294.0` tokens |
| **Dr. GRPO** | `48.1%` | `0.0048` | `270.6` tokens |
| **No Format Reward** | `50.6%` | `0.0077` | `290.6` tokens |
| **Group Size 4** | `41.9%` | `0.0059` | `302.0` tokens |
| **No KL** | `58.8%` | `0.0000` | `291.5` tokens |

---

## 3. Honest Diagnosis & Limitations

1. **Formatting vs. Reasoning Gain:** Our base GSM8K measurement (`36.0%`) is lower than Qwen's ~50% figure because `40/100` base outputs lacked `\boxed{...}` (falling back to last-line extraction). After RL, `\boxed{...}` usage rose to **`87–94%`**, while strict `<think>`/`<answer>` tag compliance stayed `0–2%` and self-check phrases stayed `0–3%`. Thus, **a substantial part of the GSM8K gain reflects cleaner `\boxed{}` answer formatting/extractability**, not newly emerged `<think>` reasoning.
2. **Statistical Power on `n = 100`:** Only **No-KL (`36% → 50%`)** reaches `p < 0.05` (`p = 0.0125`) against the base model on `n = 100`. Differences among the ablations (`41%` vs `45%` vs `46%` vs `50%` on GSM8K, and `29%`–`35%` on `MATH-500[:100]`) have overlapping 95% CIs and cannot be separated from sampling noise without full-set evaluation and multiple seeds.
3. **Multi-Variable Dr. GRPO:** `configs/ablations/dr_grpo.yaml` changed both `scale_rewards` and `loss_type`, so those two effects are confounded here.
4. **Countdown Validation Scope:** On local 3-operand Countdown (`Qwen2.5-0.5B-Instruct`), our from-scratch GRPO loop drove tag-format compliance from `0% → 100%`, while eval accuracy only moved `0% → 2%` (1/50 examples). This validates that the scratch loop learns **format**, not that it solves Countdown. Our note that sequence-length normalization caused the `270 → 76` token drop is a **hypothesis**, not a controlled test.
5. **Missing Pieces for Full Study:** Full-set GSM8K (`1,319`) + MATH-500 (`500`) + `pass@k` (`k=1,4,16`) evaluation (`configs/eval_full_vllm.yaml` is prepared for Colab `vLLM`), multi-seed runs, and `1.5B` (`configs/math_grpo_1.5b.yaml`) scaling.

---

## 4. References
- Shao et al. (2024), *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (GRPO).
- DeepSeek-AI (2025), *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*.
- Liu et al. (2025), *Understanding R1-Zero-Like Training: A Critical Perspective* (Dr. GRPO).
- Yu et al. (2025), *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*.
- TinyZero & Hugging Face Open-R1 / TRL `GRPOTrainer`.
