"use client";

import { useState } from "react";
import { CheckCircle2, ChevronDown, ChevronUp, XCircle } from "lucide-react";
import timeMachineData from "@/data/time_machine.json";

export default function TimeMachinePage() {
  const problems = timeMachineData.problems;
  const [problemIdx, setProblemIdx] = useState(0);
  const problem = problems[problemIdx];
  const [ckptIdx, setCkptIdx] = useState(problem.checkpoints.length - 1);
  const [showThink, setShowThink] = useState(true);

  const safeCkptIdx = Math.min(ckptIdx, problem.checkpoints.length - 1);
  const ckpt = problem.checkpoints[safeCkptIdx];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-3xl font-bold text-white">Training Time Machine</h1>
        <p className="mt-1 text-sm text-zinc-400">
          Scrub across training checkpoints to watch tag structure and reasoning emerge on the same
          prompt.
        </p>
      </div>

      <div className="flex flex-wrap gap-2">
        {problems.map((p, idx) => (
          <button
            key={p.id}
            onClick={() => {
              setProblemIdx(idx);
              setCkptIdx(0);
            }}
            className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
              idx === problemIdx
                ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-300"
                : "border-zinc-800 bg-zinc-900 text-zinc-400 hover:text-zinc-200"
            }`}
          >
            {p.title}
          </button>
        ))}
      </div>

      <div className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-6 space-y-5">
        <div>
          <p className="text-xs font-semibold uppercase tracking-wider text-zinc-500">Prompt</p>
          <p className="mt-1 text-sm text-zinc-200">{problem.prompt}</p>
          <p className="mt-1 font-mono text-xs text-zinc-400">Target: {problem.target}</p>
        </div>

        <div className="space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="font-semibold text-emerald-300">{ckpt.label}</span>
            <span className="font-mono text-zinc-400">{ckpt.tokens} tokens</span>
          </div>
          <input
            type="range"
            min={0}
            max={Math.max(problem.checkpoints.length - 1, 0)}
            value={safeCkptIdx}
            onChange={(e) => setCkptIdx(Number(e.target.value))}
            className="w-full accent-emerald-400"
          />
          <div className="flex justify-between font-mono text-[11px] text-zinc-500">
            {problem.checkpoints.map((c) => (
              <span key={c.step}>Step {c.step}</span>
            ))}
          </div>
        </div>

        <div className="flex flex-wrap gap-3 text-xs">
          <span
            className={`inline-flex items-center gap-1 rounded-full px-2.5 py-1 font-medium ${
              ckpt.correct
                ? "bg-emerald-500/15 text-emerald-300"
                : "bg-rose-500/15 text-rose-300"
            }`}
          >
            {ckpt.correct ? <CheckCircle2 className="h-3.5 w-3.5" /> : <XCircle className="h-3.5 w-3.5" />}
            {ckpt.correct ? "Verified Correct" : "Incorrect"}
          </span>
          <span
            className={`inline-flex items-center gap-1 rounded-full px-2.5 py-1 font-medium ${
              ckpt.format_ok
                ? "bg-cyan-500/15 text-cyan-300"
                : "bg-zinc-800 text-zinc-400"
            }`}
          >
            {ckpt.format_ok ? "Strict <think>/<answer> OK" : "No Strict Tags"}
          </span>
        </div>

        <div className="space-y-3 rounded-lg border border-zinc-800 bg-zinc-950 p-4">
          <button
            onClick={() => setShowThink((v) => !v)}
            className="flex w-full items-center justify-between text-xs font-semibold text-zinc-300"
          >
            <span>&lt;think&gt; reasoning trace</span>
            {showThink ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
          </button>
          {showThink && (
            <pre className="whitespace-pre-wrap font-mono text-xs leading-relaxed text-zinc-400">
              {ckpt.think}
            </pre>
          )}
          <div className="border-t border-zinc-800 pt-3">
            <span className="text-xs font-semibold text-zinc-400">&lt;answer&gt;: </span>
            <code className="font-mono text-sm text-emerald-300">{ckpt.answer}</code>
          </div>
        </div>
      </div>
    </div>
  );
}
