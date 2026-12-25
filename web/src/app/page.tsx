import Link from "next/link";
import { ArrowRight, FlaskConical, History, Sparkles, Terminal } from "lucide-react";

const STATS = [
  { label: "Full GSM8K pass@1", value: "33.7% → 47.0%", note: "Strict (+13.3); Lenient: +2.7 pts" },
  { label: "Full GSM8K pass@16", value: "82.7% → 84.8%", note: "Reliability + \\boxed{} (48%→95%)" },
  { label: "Full MATH-500 (n=500)", value: "27.5% → 28.8%", note: "No sig. OOD shift (p=0.688)" },
  { label: "Verified Unit Tests", value: "38 / 38", note: "Verifiers, GRPO, TRL, Stats" },
];

const CARDS = [
  {
    href: "/training-lab",
    icon: FlaskConical,
    title: "Training Lab",
    desc: "Interactive reward, format compliance, completion length, and KL curves from real runs.",
  },
  {
    href: "/time-machine",
    icon: History,
    title: "Training Time Machine",
    desc: "Scrub across checkpoints from Step 0 to Step 100 and watch <think> formatting emerge.",
  },
  {
    href: "/how-grpo-works",
    icon: Sparkles,
    title: "How GRPO Works",
    desc: "Visual step-by-step walkthrough: sample group, verify, normalize advantages, clip & update.",
  },
  {
    href: "/reproduce",
    icon: Terminal,
    title: "Reproduce & Ablations",
    desc: "Exact local + Colab/vLLM commands and 5 controlled ablation configs ready to launch.",
  },
];

export default function HomePage() {
  return (
    <div className="space-y-12">
      <section className="space-y-5 rounded-2xl border border-zinc-800 bg-gradient-to-b from-zinc-900/80 to-zinc-950 p-8">
        <div className="inline-flex items-center gap-2 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-medium text-emerald-300">
          RLVR Research Project · PyTorch + TRL + vLLM
        </div>
        <h1 className="max-w-3xl text-3xl font-bold tracking-tight text-white sm:text-5xl">
          An empirical study of what RLVR changes in a 0.5B model.
        </h1>
        <p className="max-w-2xl text-base leading-relaxed text-zinc-400">
          ThinkTank implements Group Relative Policy Optimization (GRPO) from scratch in PyTorch and
          scales it with Hugging Face TRL + vLLM on Qwen2.5-0.5B-Instruct—measuring pass@k,
          answer-formatting effects, and reward hacking end to end.
        </p>
        <div className="flex flex-wrap gap-3 pt-2">
          <Link
            href="/training-lab"
            className="inline-flex items-center gap-2 rounded-lg bg-emerald-500 px-4 py-2 text-sm font-semibold text-zinc-950 transition hover:bg-emerald-400"
          >
            Explore Training Lab
            <ArrowRight className="h-4 w-4" />
          </Link>
          <Link
            href="/how-grpo-works"
            className="inline-flex items-center gap-2 rounded-lg border border-zinc-700 px-4 py-2 text-sm font-medium text-zinc-200 transition hover:border-zinc-500 hover:bg-zinc-900"
          >
            How GRPO Works
          </Link>
        </div>
      </section>

      <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {STATS.map((s) => (
          <div key={s.label} className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-5">
            <p className="text-xs font-medium uppercase tracking-wider text-zinc-400">{s.label}</p>
            <p className="mt-2 font-mono text-2xl font-bold text-white">{s.value}</p>
            <p className="mt-1 text-xs text-zinc-500">{s.note}</p>
          </div>
        ))}
      </section>

      <section className="grid gap-4 sm:grid-cols-2">
        {CARDS.map((card) => {
          const Icon = card.icon;
          return (
            <Link
              key={card.href}
              href={card.href}
              className="group rounded-xl border border-zinc-800 bg-zinc-900/40 p-6 transition hover:border-emerald-500/40 hover:bg-zinc-900"
            >
              <div className="flex items-center gap-3">
                <div className="rounded-lg bg-zinc-800 p-2 text-emerald-400 group-hover:bg-emerald-500/15">
                  <Icon className="h-5 w-5" />
                </div>
                <h2 className="text-lg font-semibold text-white">{card.title}</h2>
              </div>
              <p className="mt-3 text-sm text-zinc-400">{card.desc}</p>
            </Link>
          );
        })}
      </section>
    </div>
  );
}
