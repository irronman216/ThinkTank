"""Training curve aggregation and optional matplotlib plotting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_metrics_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load step-by-step metrics from a JSONL file."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def export_training_lab_json(runs: dict[str, Path], out_path: Path) -> dict[str, Any]:
    """Bundle multiple training runs into a single JSON for the Training Lab UI."""
    payload = {
        "runs": {
            name: load_metrics_jsonl(metrics_file)
            for name, metrics_file in runs.items()
            if metrics_file.exists()
        }
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def plot_training_curves(metrics_path: Path, out_dir: Path, title: str = "ThinkTank GRPO") -> None:
    """Plot reward, accuracy, KL, and completion length if matplotlib is installed."""
    import matplotlib.pyplot as plt

    rows = load_metrics_jsonl(metrics_path)
    if not rows:
        return

    steps = [r["step"] for r in rows]
    rewards = [r.get("mean_reward", 0.0) for r in rows]
    lengths = [r.get("avg_completion_tokens", 0.0) for r in rows]
    kls = [r.get("kl", 0.0) for r in rows]

    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot(steps, rewards)
    axes[0].set_title("Mean Reward")
    axes[1].plot(steps, lengths)
    axes[1].set_title("Avg Completion Tokens")
    axes[2].plot(steps, kls)
    axes[2].set_title("KL Divergence")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_dir / f"{metrics_path.parent.name}_curves.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Training Lab JSON and optional PNG plots.")
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=Path("results/training_lab.json"))
    parser.add_argument("--plot-dir", type=Path, default=Path("docs/figures"))
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    run_name = args.metrics.parent.name
    export_training_lab_json({run_name: args.metrics}, args.out_json)
    print(f"Exported Training Lab JSON to {args.out_json}")
    if args.plot:
        plot_training_curves(args.metrics, args.plot_dir, title=run_name)


if __name__ == "__main__":
    main()
