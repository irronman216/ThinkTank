const ABLATIONS = [
  { name: "Baseline (GSM8K 0.5B)", config: "configs/gsm8k_grpo_0.5b.yaml", change: "G=8, β=0.04, format=0.1" },
  { name: "Group Size 4", config: "configs/ablations/group_size_4.yaml", change: "num_generations: 4" },
  { name: "Group Size 16", config: "configs/ablations/group_size_16.yaml", change: "num_generations: 16" },
  { name: "No KL Penalty", config: "configs/ablations/no_kl.yaml", change: "beta: 0.0" },
  { name: "No Format Reward", config: "configs/ablations/no_format_reward.yaml", change: "use_format_reward: false" },
  { name: "Dr. GRPO", config: "configs/ablations/dr_grpo.yaml", change: "scale_rewards: false, loss_type: dr_grpo" },
];

export default function ReproducePage() {
  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-3xl font-bold text-white">Reproduce &amp; Ablations</h1>
        <p className="mt-1 text-sm text-zinc-400">
          Exact commands to reproduce local Phase 0–2 runs and launch scaled Phase 3–4 runs on
          Colab / Linux + vLLM.
        </p>
      </div>

      <section className="space-y-4">
        <h2 className="text-lg font-semibold text-white">1. Local Setup &amp; Scratch GRPO (Windows / Linux)</h2>
        <pre className="overflow-x-auto rounded-xl border border-zinc-800 bg-zinc-900/70 p-4 font-mono text-xs leading-relaxed text-zinc-200">
{`git clone https://github.com/irronman216/ThinkTank.git && cd ThinkTank
uv venv --python 3.12 && uv pip install -e ".[dev]"
pytest

# Phase 0 baseline
python -m thinktank.eval.run_eval --config configs/eval_baseline.yaml

# Phase 2 from-scratch GRPO on Countdown
python -m thinktank.grpo_scratch.trainer --config configs/countdown_scratch.yaml`}
        </pre>
      </section>

      <section className="space-y-4">
        <h2 className="text-lg font-semibold text-white">2. Scaled TRL + vLLM Runs (Colab / RunPod Linux)</h2>
        <pre className="overflow-x-auto rounded-xl border border-zinc-800 bg-zinc-900/70 p-4 font-mono text-xs leading-relaxed text-zinc-200">
{`pip install -e ".[scaled]"
python -m thinktank.training.run_trl_grpo --config configs/gsm8k_grpo_0.5b.yaml
python -m thinktank.training.run_trl_grpo --config configs/math_grpo_1.5b.yaml`}
        </pre>
      </section>

      <section className="space-y-4">
        <h2 className="text-lg font-semibold text-white">3. Controlled Ablation Matrix</h2>
        <div className="overflow-hidden rounded-xl border border-zinc-800">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-zinc-800 bg-zinc-900 text-xs uppercase text-zinc-400">
              <tr>
                <th className="px-4 py-3">Run</th>
                <th className="px-4 py-3">Config</th>
                <th className="px-4 py-3">Controlled Change</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-800 bg-zinc-950 text-xs">
              {ABLATIONS.map((a) => (
                <tr key={a.name}>
                  <td className="px-4 py-3 font-medium text-white">{a.name}</td>
                  <td className="px-4 py-3 font-mono text-emerald-300">{a.config}</td>
                  <td className="px-4 py-3 font-mono text-zinc-400">{a.change}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
