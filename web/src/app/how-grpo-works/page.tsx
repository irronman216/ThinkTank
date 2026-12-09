"use client";

import { useState } from "react";
import { motion } from "framer-motion";

const STEPS = [
  {
    title: "1. Sample a Group of G Completions",
    subtitle: "No value/critic network needed",
    detail:
      "For a single math prompt q, the current policy π_θ samples G = 8 independent responses in parallel (e.g., via vLLM or KV-cached generation).",
    items: [
      { id: "o₁", text: "<think>12×3=36...</think><answer>36</answer>", reward: 1.0 },
      { id: "o₂", text: "<think>12+4=16...</think><answer>16</answer>", reward: 0.1 },
      { id: "o₃", text: "The answer is 42.", reward: 0.0 },
      { id: "o₄", text: "<think>9×4=36</think><answer>36</answer>", reward: 1.0 },
    ],
  },
  {
    title: "2. Score Every Response with Verifiers",
    subtitle: "Purely automatic right-or-wrong + format",
    detail:
      "Deterministic verifiers (math-verify, Countdown AST, strict tag checker) assign a scalar reward r_i to each rollout. No human preference model required.",
    items: [
      { id: "o₁", text: "Correct + Format", reward: 1.1 },
      { id: "o₂", text: "Wrong + Format", reward: 0.1 },
      { id: "o₃", text: "Wrong + No Format", reward: 0.0 },
      { id: "o₄", text: "Correct + Format", reward: 1.1 },
    ],
  },
  {
    title: "3. Compute Group-Relative Advantages",
    subtitle: "A_i = (r_i − mean(r)) / (std(r) + ε)",
    detail:
      "Each completion is compared against its own group mean (μ = 0.575, σ = 0.526). Above-average responses get positive advantage; below-average get negative.",
    items: [
      { id: "o₁", text: "Advantage: +1.00 (push up)", reward: 1.0 },
      { id: "o₂", text: "Advantage: −0.90 (push down)", reward: -0.9 },
      { id: "o₃", text: "Advantage: −1.09 (push down)", reward: -1.09 },
      { id: "o₄", text: "Advantage: +1.00 (push up)", reward: 1.0 },
    ],
  },
  {
    title: "4. Clipped Policy Update + KL Penalty",
    subtitle: "Stay close to π_ref while reinforcing winning traces",
    detail:
      "Update θ with PPO-style ratio clipping (1 ± ε) over completion tokens only (prompt tokens are masked out), plus β · KL(π_θ || π_ref) to prevent collapse.",
    items: [
      { id: "GRPO", text: "Normalizes by group std & sequence length", reward: 1.0 },
      { id: "Dr. GRPO", text: "Removes std & length normalization to avoid length bias", reward: 1.0 },
    ],
  },
];

export default function HowGrpoWorksPage() {
  const [step, setStep] = useState(0);
  const current = STEPS[step];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-3xl font-bold text-white">How GRPO Works</h1>
        <p className="mt-1 text-sm text-zinc-400">
          Interactive walkthrough of Group Relative Policy Optimization—implemented from scratch in{" "}
          <code className="text-zinc-300">thinktank/grpo_scratch/</code>.
        </p>
      </div>

      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        {STEPS.map((s, idx) => (
          <button
            key={s.title}
            onClick={() => setStep(idx)}
            className={`rounded-lg border p-3 text-left text-xs transition ${
              step === idx
                ? "border-emerald-500/60 bg-emerald-500/15 text-emerald-200"
                : "border-zinc-800 bg-zinc-900/50 text-zinc-400 hover:text-zinc-200"
            }`}
          >
            <div className="font-mono text-[11px] opacity-75">Step {idx + 1}</div>
            <div className="mt-0.5 font-semibold">{s.title.replace(/^\d+\.\s*/, "")}</div>
          </button>
        ))}
      </div>

      <motion.div
        key={step}
        initial={{ opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.2 }}
        className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-6 space-y-5"
      >
        <div>
          <h2 className="text-xl font-semibold text-white">{current.title}</h2>
          <p className="mt-0.5 font-mono text-xs text-emerald-400">{current.subtitle}</p>
          <p className="mt-3 text-sm leading-relaxed text-zinc-300">{current.detail}</p>
        </div>

        <div className="grid gap-3 sm:grid-cols-2">
          {current.items.map((item) => (
            <div
              key={item.id}
              className="flex items-center justify-between rounded-lg border border-zinc-800 bg-zinc-950 p-4"
            >
              <div>
                <span className="font-mono text-xs font-semibold text-zinc-400">{item.id}</span>
                <p className="mt-1 text-xs text-zinc-200">{item.text}</p>
              </div>
              <span
                className={`rounded px-2 py-1 font-mono text-xs font-semibold ${
                  item.reward > 0
                    ? "bg-emerald-500/15 text-emerald-300"
                    : item.reward < 0
                      ? "bg-rose-500/15 text-rose-300"
                      : "bg-zinc-800 text-zinc-400"
                }`}
              >
                {item.reward > 0 ? `+${item.reward}` : item.reward}
              </span>
            </div>
          ))}
        </div>
      </motion.div>
    </div>
  );
}
