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


def export_svg_figures(
    training_lab_path: Path,
    full_summary_path: Path,
    out_dir: Path,
) -> None:
    """Generate dependency-free SVG figures for docs/report.md."""
    out_dir.mkdir(parents=True, exist_ok=True)

    if full_summary_path.exists():
        summary = json.loads(full_summary_path.read_text(encoding="utf-8"))
        gsm = summary["datasets"]["gsm8k"]
        bm, nm = gsm["base"]["metrics"], gsm["no_kl"]["metrics"]
        bars = [
            ("pass@1", bm["pass@1"] * 100, nm["pass@1"] * 100),
            ("pass@4", bm["pass@4"] * 100, nm["pass@4"] * 100),
            ("pass@16", bm["pass@16"] * 100, nm["pass@16"] * 100),
        ]
        svg1 = [
            '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="320" '
            'style="background:#09090b;font-family:sans-serif">',
            '<text x="320" y="28" fill="#f4f4f5" font-size="15" font-weight="bold" '
            'text-anchor="middle">Full GSM8K (n=1,319): Base vs. No-KL GRPO</text>',
            '<rect x="430" y="42" width="12" height="12" fill="#71717a"/>'
            '<text x="448" y="52" fill="#d4d4d8" font-size="12">Base 0.5B</text>',
            '<rect x="525" y="42" width="12" height="12" fill="#34d399"/>'
            '<text x="543" y="52" fill="#d4d4d8" font-size="12">No-KL GRPO</text>',
        ]
        for i, (label, b_val, n_val) in enumerate(bars):
            x0 = 90 + i * 180
            bh, nh = b_val * 2.0, n_val * 2.0
            svg1.append(
                f'<rect x="{x0}" y="{270 - bh:.1f}" width="48" height="{bh:.1f}" '
                f'fill="#71717a" rx="3"/>'
            )
            svg1.append(
                f'<text x="{x0 + 24}" y="{264 - bh:.1f}" fill="#d4d4d8" font-size="11" '
                f'text-anchor="middle">{b_val:.1f}%</text>'
            )
            svg1.append(
                f'<rect x="{x0 + 56}" y="{270 - nh:.1f}" width="48" height="{nh:.1f}" '
                f'fill="#34d399" rx="3"/>'
            )
            svg1.append(
                f'<text x="{x0 + 80}" y="{264 - nh:.1f}" fill="#34d399" font-size="11" '
                f'font-weight="bold" text-anchor="middle">{n_val:.1f}%</text>'
            )
            svg1.append(
                f'<text x="{x0 + 52}" y="292" fill="#e4e4e7" font-size="12" '
                f'text-anchor="middle">{label}</text>'
            )
        svg1.append('<line x1="55" y1="270" x2="600" y2="270" stroke="#3f3f46"/>')
        svg1.append("</svg>")
        (out_dir / "pass_at_k_comparison.svg").write_text("\n".join(svg1), encoding="utf-8")

    if training_lab_path.exists():
        lab = json.loads(training_lab_path.read_text(encoding="utf-8"))["runs"]
        series = [
            ("No-KL (beta=0)", lab.get("no_kl_0.5b", []), "#34d399"),
            ("Standard GRPO", lab.get("gsm8k_grpo_0.5b", []), "#38bdf8"),
            ("No Format", lab.get("no_format_reward_0.5b", []), "#fbbf24"),
            ("Dr. GRPO", lab.get("dr_grpo_0.5b", []), "#a78bfa"),
            ("Group Size 4", lab.get("group_size_4_0.5b", []), "#f472b6"),
        ]
        svg2 = [
            '<svg xmlns="http://www.w3.org/2000/svg" width="680" height="340" '
            'style="background:#09090b;font-family:sans-serif">',
            '<text x="340" y="28" fill="#f4f4f5" font-size="15" font-weight="bold" '
            'text-anchor="middle">GSM8K Training Correctness Reward (0.5B, 300 Steps)</text>',
        ]
        for idx, (name, rows, color) in enumerate(series):
            if not rows:
                continue
            pts = " ".join(
                f"{65 + (r['step'] / 300) * 460:.1f},{290 - r['correct_rate'] * 300:.1f}"
                for r in rows
            )
            svg2.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}"/>')
            ly = 65 + idx * 22
            svg2.append(
                f'<rect x="540" y="{ly - 9}" width="12" height="12" fill="{color}"/>'
                f'<text x="558" y="{ly}" fill="#d4d4d8" font-size="11">{name}</text>'
            )
        svg2.append('<line x1="65" y1="290" x2="525" y2="290" stroke="#3f3f46"/>')
        svg2.append('<line x1="65" y1="60" x2="65" y2="290" stroke="#3f3f46"/>')
        svg2.append(
            '<text x="295" y="315" fill="#a1a1aa" font-size="11" '
            'text-anchor="middle">Training Step (0 to 300)</text>'
        )
        svg2.append("</svg>")
        (out_dir / "training_curves.svg").write_text("\n".join(svg2), encoding="utf-8")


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
