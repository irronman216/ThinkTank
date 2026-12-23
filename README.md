# ThinkTank

> Teaching a small language model to think, using only right-or-wrong feedback (RLVR with GRPO).

ThinkTank implements **Group Relative Policy Optimization (GRPO)** from scratch in PyTorch and scales it with **Hugging Face TRL + vLLM** on `Qwen2.5` (0.5B–1.5B) models, paired with an interactive Next.js research website.

---

## Verified Local Results (`Qwen/Qwen2.5-0.5B-Instruct`, RTX 5070 8 GB)

| Experiment | Metric | Result | Notes |
|---|---|---|---|
| **Phase 0 Baseline** | GSM8K (`test[:100]`) `pass@1` | **36.0%** | `0.0%` `<think>`/`<answer>` tag compliance |
| **Phase 0 Baseline** | MATH-500 (`test[:100]`) `pass@1` | **35.0%** | `8.0%` self-check phrase rate |
| **Phase 2 Scratch GRPO** (3-op Countdown, 100 steps) | Format compliance | **0.0% → 100.0%** | `eval_accuracy`: `0% → 2%`; length collapsed `270 → 76` tokens |
| **Phase 3 TRL + vLLM** (GSM8K 0.5B, 300 steps) | GSM8K (`test[:100]`) `pass@1` | **36.0% → 45.0%** | **+9.0 pts**; train length `187 → 284` tokens; MATH-500 OOD: `32.0%` |
| **Phase 4 Ablation** (Dr. GRPO, GSM8K 0.5B) | GSM8K (`test[:100]`) `pass@1` | **36.0% → 41.0%** | **+5.0 pts**; half KL (`0.0054`); MATH-500 OOD preserved (`35.0%`) |
| **Phase 4 Ablation** (No KL `β=0`, GSM8K 0.5B) | GSM8K (`test[:100]`) `pass@1` | **36.0% → 50.0%** | **+14.0 pts** (best); MATH-500 OOD preserved (`35.0%`) |
| **Phase 4 Ablation** (No Format Reward, GSM8K 0.5B) | GSM8K (`test[:100]`) `pass@1` | **36.0% → 46.0%** | **+10.0 pts**; MATH-500 OOD: `33.0%` |
| **Phase 4 Ablation** (Group Size `G=4`, GSM8K 0.5B) | GSM8K (`test[:100]`) `pass@1` | **36.0% → 45.0%** | **+9.0 pts**; MATH-500 OOD dropped to `29.0%` |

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
