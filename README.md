# ThinkTank

> *I trained a `0.5B` model with GRPO, got +13.3 points on GSM8K, then found roughly 80% of it came from answer formatting.*

ThinkTank is an empirical study of what RLVR (GRPO) actually changes in a `0.5B` language model—implemented from scratch in PyTorch and scaled with **Hugging Face TRL + vLLM** on `Qwen/Qwen2.5-0.5B-Instruct`, paired with a local Next.js research site (`web/`).

---

## Key Findings (`Qwen/Qwen2.5-0.5B-Instruct`, Single-Seed Pilot)

See [docs/report.md](docs/report.md) for full Wilson CIs, paired McNemar tests, `test[100:]` checks, and the lenient-extractor breakdown.

| Experiment | Benchmark | `pass@1` | Notes |
|---|---|---|---|
| **Full-Set Base** (`T=0.7, n=16`) | GSM8K (`n=1,319`) | `33.67%` | `pass@4=62.36%`, `pass@16=82.71%`, `\boxed{}=48.1%` |
| **Full-Set No-KL GRPO** (`T=0.7, n=16`) | GSM8K (`n=1,319`) | **`46.96%`** | **+13.29 pts** (sample-0 `p=1.2e-20`); `pass@16=84.76%`; `\boxed{}=94.9%` |
| **Disjoint `test[100:]`** (`T=0.7, n=16`) | GSM8K (`n=1,219`) | `33.82% → 47.07%` | **+13.25 pts** (sample-0 `p=7.0e-19`); rules out selection bias |
| **Lenient Extractor** (sample-0, `n=1,319`) | GSM8K (`n=1,319`) | `42.61% → 45.26%` | **+2.65 pts** (`p=0.055`); ~80% of strict gain is `\boxed{}` formatting |
| **Full-Set Base vs. No-KL** (`T=0.7, n=16`) | MATH-500 (`n=500`) | `27.50%` / `28.76%` | No significant OOD shift (`p=0.688`); `pass@16=66.6% / 64.6%` |
| **Phase 2 Scratch GRPO** (3-op Countdown) | Format compliance | `0.0% → 100.0%` | Validates format learning; eval acc `0% → 2%` |
| **Pilot Ablations** (`T=0.0`, `n=100`, 1 seed) | `GSM8K[:100]` | `41.0% – 50.0%` | `Dr. GRPO=41%`, `GRPO=45%`, `G=4=45%`, `NoFmt=46%`, `NoKL=50%` |

---

## Repository Structure

- `thinktank/rewards/` — `math_verifier.py` (`math-verify` + `sympy` fallback), `countdown_verifier.py` (AST + `Fraction`), `format_reward.py` (strict & partial)
- `thinktank/grpo_scratch/` — from-scratch PyTorch GRPO (`sampler.py`, `advantage.py`, `loss.py`, `trainer.py`)
- `thinktank/training/` — scaled `GRPOTrainer` + `vLLM` pipeline (`run_trl_grpo.py`)
- `thinktank/eval/` — `pass@k`, behavioral metrics, baseline harness (`run_eval.py`)
- `thinktank/analysis/` — `stats.py` (Wilson CI, McNemar, audits), `hacking_audit.py`, `plots.py`
- `thinktank/api/` — optional FastAPI `/compare` backend (`server.py`)
- `configs/` — YAML configs for baselines, Countdown, GSM8K, 4 run ablations (`dr_grpo`, `no_kl`, `no_format_reward`, `group_size_4`), plus `group_size_16` and `math_grpo_1.5b` (provided, not yet run)
- `web/` — Next.js + Tailwind + Recharts + Framer Motion site

---

## Quickstart

```powershell
# 1. Local environment (Python 3.12 via uv)
uv venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv pip install -e ".[dev]"

# 2. Run lint & unit tests (38 tests)
ruff check .
pytest

# 3. Statistical audit on saved evals
python -m thinktank.analysis.stats

# 4. Sync results & preview website
python scripts/export_results.py
cd web && npm install && npm run dev
```

### Scaled Cloud Runs (Colab / RunPod Linux + `vLLM`)

```bash
pip install -e ".[scaled]"
python -m thinktank.training.run_trl_grpo --config configs/gsm8k_grpo_0.5b.yaml
# Optional 1.5B follow-up (provided, not yet run):
# python -m thinktank.training.run_trl_grpo --config configs/math_grpo_1.5b.yaml
```
