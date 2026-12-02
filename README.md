# ThinkTank

> Teaching a small language model to think using only right-or-wrong feedback (RLVR with GRPO).

See [ThinkTank_Plan.md](ThinkTank_Plan.md) for the full research plan, architecture, and build phases.

## Setup (Local with `uv`)

```powershell
uv venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv pip install -e ".[dev]"
```

For CUDA PyTorch on Windows/Linux, install the matching CUDA wheel if needed:

```powershell
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
```

## Quick Checks

```powershell
pytest
ruff check .
```

## Phase 0: Baseline Evaluation

```powershell
python -m thinktank.eval.run_eval --config configs/eval_baseline.yaml
```
