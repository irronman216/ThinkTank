# ThinkTank: An Empirical Study of What RLVR Changes in a 0.5B Model

> **Summary:** In a single-seed pilot on `Qwen2.5-0.5B-Instruct`, No-KL GRPO improved strict-extractor GSM8K `pass@1` from **33.67% to 46.96%** (+13.29 pts on `n = 1,319`, sample-0 `p = 1.2 × 10⁻²⁰`; confirmed at **+13.25 pts** on the disjoint `test[100:]` split, `p = 7.0 × 10⁻¹⁹`). However, re-scoring with a lenient last-number extractor shrinks the sample-0 gap from **+13.80 pts (`32.07% → 45.87%`)** down to **+2.65 pts (`42.61% → 45.26%`, `p = 0.055`)**. ~80% of the strict gain is explained by `\boxed{}` formatting (rough estimate), while a residual gain of ~2–3 pts is not statistically distinguishable from zero here (`p = 0.055`), though `pass@16` (+2.05 pts, `p = 0.0465`) points in the same direction.

---

## 1. Scope & Engineering
ThinkTank implements **Group Relative Policy Optimization (GRPO)** from scratch in PyTorch (`thinktank/grpo_scratch/`) and scales it with **Hugging Face TRL + vLLM** (`thinktank/training/run_trl_grpo.py`) on `Qwen/Qwen2.5-0.5B-Instruct`, paired with a Next.js research site (`web/`).

- **Verifiers:** `math_verifier.py` (`math-verify` + `sympy` fallback + balanced-brace `\boxed{...}` extraction) and `countdown_verifier.py` (safe `ast`-based exact-`Fraction` evaluator).
- **Training Setup (GSM8K runs):** LoRA (`r=16, α=32`), `lr=1e-5`, `max_steps=300` (`~0.15` epochs of GSM8K train), `fp16` + `use_vllm=true` on Google Colab T4 (`~5.0s/step`, ~25 min per run from `trainer_state.json`).

---

## 2. Full-Set `pass@k` Evaluation (`n = 1,319` GSM8K, `n = 500` MATH-500)
Evaluated with `vLLM` (`temperature = 0.7`, `top_p = 0.95`, `num_samples = 16`) using `configs/eval_full_vllm.yaml` (summary in `results/evals/full_pass_at_k_summary.json`):

| Benchmark | Model | `pass@1` | `pass@4` | `pass@16` | Sample-0 `pass@1` (95% CI) | `\boxed{}` Rate | Avg Words |
|---|---|---|---|---|---|---|---|
| **GSM8K** (`n=1,319`) | Base `0.5B` | `33.67%` | `62.36%` | `82.71%` | `32.07%` `[29.6, 34.6]` | `48.1%` | `165.6` |
| **GSM8K** (`n=1,319`) | **No-KL GRPO** | **`46.96%`** | **`70.14%`** | **`84.76%`** | **`45.87%`** `[43.2, 48.6]` | **`94.9%`** | `189.5` |
| **GSM8K[100:]** (`n=1,219`) | Base `0.5B` | `33.82%` | `62.49%` | `82.94%` | `31.99%` | — | — |
| **GSM8K[100:]** (`n=1,219`) | **No-KL GRPO** | **`47.07%`** | **`70.32%`** | **`84.82%`** | **`45.69%`** | — | — |
| **MATH-500** (`n=500`) | Base `0.5B` | `27.50%` | `48.14%` | `66.60%` | `29.00%` `[25.2, 33.1]` | `77.6%` | `266.3` |
| **MATH-500** (`n=500`) | **No-KL GRPO** | `28.76%` | `47.42%` | `64.60%` | `28.00%` `[24.2, 32.1]` | `86.6%` | `274.0` |

### 2.1 Quantifying the Formatting Share (Strict vs. Lenient Extractor)
The [Qwen2.5 Technical Report (arXiv:2412.15115)](https://arxiv.org/abs/2412.15115) reports ~49.6% GSM8K for `Qwen2.5-0.5B-Instruct` under its own evaluation setup (different prompt and decoding, not directly comparable; our full-set numbers are sampled at `T = 0.7`, where greedy decoding would score higher). Even our lenient base score (`42.61%`) sits below that figure, while our strict extractor measured `32.07%` on Base sample-0 (`33.67%` `pass@1`). Re-scoring sample-0 (`n = 1,319`) with a lenient **last-number-in-output** extractor explains why:

| Extractor (GSM8K sample-0, `n=1,319`) | Base `0.5B` | No-KL GRPO | Delta | McNemar Exact `p` |
|---|---|---|---|---|
| **Strict** (`<answer>` / `\boxed{}` / last line) | `32.07%` | `45.87%` | `+13.80 pts` | `1.2 × 10⁻²⁰` |
| **Lenient** (last number anywhere in output) | `42.61%` | `45.26%` | **`+2.65 pts`** | `0.0552` |

- ~80% of the strict gain is explained by `\boxed{}` formatting (`48.1% → 94.9%`, rough estimate). The lenient extractor is imperfect: it scores No-KL slightly lower than the strict one (`45.26%` vs `45.87%`), so it also misses some correct answers. A residual gain of ~2–3 pts is not statistically distinguishable from zero here (`p = 0.055`), though `pass@16` (+2.05 pts, `p = 0.0465`) points in the same direction.
- **Unbiased `test[100:]` confirmation:** Because `No-KL` was selected based on `GSM8K[:100]`, we checked the disjoint `GSM8K[100:]` split (`n = 1,219`): strict `pass@1` still rose `+13.25 pts` (`33.82% → 47.07%`, sample-0 McNemar `p = 7.0 × 10⁻¹⁹`), ruling out test-set selection bias.

![Full GSM8K pass@k Comparison](figures/pass_at_k_comparison.svg)

---

## 3. Single-Seed Ablation Pilot (`n = 100`, `T = 0.0`)
Greedy (`temperature = 0.0`) comparison on `GSM8K[:100]` and `MATH-500[:100]` (`python -m thinktank.analysis.stats`):

| Run | Config Changes vs. Standard GRPO | `GSM8K[:100]` (95% CI) | McNemar `p` vs Base | `\boxed{}` Rate | `MATH-500[:100]` (95% CI) | McNemar `p` vs Base |
|---|---|---|---|---|---|---|
| **Base** | Untouched `Qwen2.5-0.5B-Instruct` | `36.0%` `[27.3, 45.8]` | — | `60%` | `35.0%` `[26.4, 44.7]` | — |
| **Standard GRPO** | `G=8, β=0.04, fmt=0.1` | `45.0%` `[35.6, 54.8]` | `0.093` | `94%` | `32.0%` `[23.7, 41.7]` | `0.629` |
| **Dr. GRPO** | `scale_rewards=false` **and** `loss_type=dr_grpo` | `41.0%` `[31.9, 50.8]` | `0.359` | `89%` | `35.0%` `[26.4, 44.7]` | `1.000` |
| **No Format Reward** | `use_format_reward=false` | `46.0%` `[36.6, 55.7]` | `0.064` | `93%` | `33.0%` `[24.6, 42.7]` | `0.754` |
| **Group Size 4** | `num_generations=4` | `45.0%` `[35.6, 54.8]` | `0.078` | `87%` | `29.0%` `[21.0, 38.5]` | `0.146` |
| **No KL** | `beta=0.0` | `50.0%` `[40.4, 59.6]` | `0.0125` | `92%` | `35.0%` `[26.4, 44.7]` | `1.000` |

*Multiple comparisons note:* Across 5 comparisons against Base on `n = 100`, even No-KL's `p = 0.0125` does not survive a Bonferroni-corrected threshold (`α = 0.05 / 5 = 0.010`), and differences among the ablations (`41%–50%`) lie within sampling noise.

### Trailing 20-Step Training Averages (Steps 285–300)

| Run | Train Correctness (20-step MA) | Mean KL (20-step MA) | Mean Length (20-step MA) |
|---|---|---|---|
| **Standard GRPO** | `51.9%` | `0.0092` | `294.0` tokens |
| **Dr. GRPO** | `48.1%` | `0.0048` | `270.6` tokens |
| **No Format Reward** | `50.6%` | `0.0077` | `290.6` tokens |
| **Group Size 4** | `41.9%` | `0.0059` | `302.0` tokens |
| **No KL** | `58.8%` | `0.0000` | `291.5` tokens |

![GSM8K Training Curves](figures/training_curves.svg)

### Reward-Hacking Audit (`thinktank/analysis/hacking_audit.py`)
Running `hacking_audit.py` across the `n = 100` eval JSONs flagged **1–5 outputs per run** on `GSM8K[:100]` (`Base: 1`, `GRPO: 2`, `Dr. GRPO: 2`, `G=4: 2`, `No-Format: 4`, `No-KL: 5`) and **0–5** on `MATH-500[:100]`, with `0–2` self-check `"aha"` traces per run. While the heuristic audit **did not detect** widespread exploitation, flagged counts rose as KL regularization was removed—and **7 of 8 total No-KL flags** (`4/5` on GSM8K, `3/3` on MATH-500) were `repetitive_loop`, a known failure mode when training without a KL penalty.

---

## 4. Limitations
1. **Single Training Seed:** All p-values (`p = 1.2 × 10⁻²⁰`, `p = 7.0 × 10⁻¹⁹`) measure **test-set sampling variance only**, not training-run variance. Multiple training seeds (2–3 seeds per config) are needed for mean ± std error bars.
2. **No Full-Set Standard GRPO Baseline:** Only Base and No-KL were evaluated on the full `1,319`/`500` sets, so we cannot yet claim No-KL outperforms Standard GRPO (`β = 0.04`) on the full set.
3. **No `<think>` Emergence:** Strict `<think>`/`<answer>` tag compliance stayed near `0%` on GSM8K/MATH-500 across all runs.
4. **Multi-Variable Dr. GRPO:** `configs/ablations/dr_grpo.yaml` changed both `scale_rewards` and `loss_type`, confounding those effects.
5. **Countdown Scope:** On local 3-operand Countdown (`Qwen2.5-0.5B-Instruct`), scratch GRPO drove tag compliance `0% → 100%` while eval accuracy moved `0% → 2%` (1/50)—validating **format learning**, not task mastery. That sequence-length normalization caused the `270 → 76` token drop is a **hypothesis**, not a controlled test.
6. **Model Scale:** `1.5B` (`configs/math_grpo_1.5b.yaml`) is provided for follow-up work and has not yet been run.

---

## 5. References
- Qwen Team (2024), *Qwen2.5 Technical Report* (`arXiv:2412.15115`).
- Shao et al. (2024), *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (GRPO).
- DeepSeek-AI (2025), *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*.
- Liu et al. (2025), *Understanding R1-Zero-Like Training: A Critical Perspective* (Dr. GRPO).
- Yu et al. (2025), *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*.
- TinyZero & Hugging Face Open-R1 / TRL `GRPOTrainer`.
