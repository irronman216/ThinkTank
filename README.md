# ThinkTank

> Teaching a small language model to think, using only right-or-wrong feedback (RLVR with GRPO).

ThinkTank implements **Group Relative Policy Optimization (GRPO)** from scratch in PyTorch and scales it with **Hugging Face TRL + vLLM** on `Qwen2.5` (0.5B–1.5B) models, paired with an interactive Next.js research website.

---

## Pilot Results (`Qwen/Qwen2.5-0.5B-Instruct`, `n=100`, single seed)

> Full-set (`1,319` GSM8K / `500` MATH-500) and multi-seed runs are needed to separate ablation differences (`41%–50%`) from sampling noise (~±10% 95% CI at `n=100`). See [docs/report.md](docs/report.md) for Wilson CIs, paired McNemar tests, and formatting/extraction analysis.

| Experiment | Benchmark | `pass@1` (95% CI) | Notes |
|---|---|---|---|
| **Phase 0 Baseline** | `GSM8K[:100]` | `36.0%` `[27.3, 45.8]` | `60%` `\boxed{}` rate; `0%` `<think>` tags |
| **Phase 0 Baseline** | `MATH-500[:100]` | `35.0%` `[26.4, 44.7]` | `90%` `\boxed{}` rate; `8%` self-check rate |
| **Phase 2 Scratch GRPO** (3-op Countdown) | Format compliance | `0.0% → 100.0%` | Proves format learning; eval acc `0% → 2%` |
| **Phase 3 Standard GRPO** (`G=8, β=0.04`) | `GSM8K[:100]` | `45.0%` `[35.6, 54.8]` | McNemar `p=0.093`; `MATH-500[:100]`: `32.0%` |
| **Phase 4 Dr. GRPO** (`scale_rewards=false`, `loss_type=dr_grpo`) | `GSM8K[:100]` | `41.0%` `[31.9, 50.8]` | McNemar `p=0.359`; `MATH-500[:100]`: `35.0%` |
| **Phase 4 No Format Reward** | `GSM8K[:100]` | `46.0%` `[36.6, 55.7]` | McNemar `p=0.064`; `MATH-500[:100]`: `33.0%` |
| **Phase 4 Group Size 4** (`G=4`) | `GSM8K[:100]` | `45.0%` `[35.6, 54.8]` | McNemar `p=0.078`; `MATH-500[:100]`: `29.0%` |
| **Phase 4 No KL** (`β=0.0`) | `GSM8K[:100]` | **`50.0%`** `[40.4, 59.6]` | **McNemar `p=0.0125`**; `MATH-500[:100]`: `35.0%` |

Full run details and commands are recorded in [docs/experiment_log.md](docs/experiment_log.md) and [docs/report.md](docs/report.md).

---

## Repository Structure

- `thinktank/rewards/` — `math_verifier.py` (`math-verify` + `sympy` fallback), `countdown_verifier.py` (AST + `Fraction`), `format_reward.py` (strict & partial)
- `thinktank/grpo_scratch/` — from-scratch PyTorch GRPO (`sampler.py`, `advantage.py`, `loss.py`, `trainer.py`)
- `thinktank/training/` — scaled `GRPOTrainer` + `vLLM` pipeline (`run_trl_grpo.py`)
- `thinktank/eval/` — `pass@k`, behavioral metrics, baseline harness (`run_eval.py`)
- `thinktank/analysis/` — `hacking_audit.py` and `plots.py`
- `thinktank/api/` — optional FastAPI `/compare` backend (`server.py`)
- `configs/` — YAML configs for baselines, Countdown, GSM8K, MATH, and 5 ablations
- `web/` — Next.js + Tailwind + Recharts + Framer Motion research website

---

## Quickstart

```powershell
# 1. Local environment (Python 3.12 via uv)
uv venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv pip install -e ".[dev]"

# 2. Run lint & unit tests (36 tests)
ruff check .
pytest

# 3. Phase 0 baseline & Phase 2 scratch GRPO
python -m thinktank.eval.run_eval --config configs/eval_baseline.yaml
python -m thinktank.grpo_scratch.trainer --config configs/countdown_scratch.yaml

# 4. Sync results & preview website
python scripts/export_results.py
cd web && npm install && npm run dev
```

### Scaled Cloud Runs (Colab / RunPod Linux + `vLLM`)

```bash
pip install -e ".[scaled]"
python -m thinktank.training.run_trl_grpo --config configs/gsm8k_grpo_0.5b.yaml
python -m thinktank.training.run_trl_grpo --config configs/math_grpo_1.5b.yaml
```
