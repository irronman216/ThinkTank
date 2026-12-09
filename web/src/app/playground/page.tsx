"use client";

import { useState } from "react";
import { Play, Sparkles } from "lucide-react";

const PRESETS = [
  {
    title: "3-Operand Countdown: [12, 4, 3] → 36",
    problem:
      "Using the numbers [12, 4, 3], create an arithmetic equation using +, -, *, / and parentheses that equals 36. Use each number exactly once.",
    baseOutput: "We can multiply 12 * 3 = 36.",
    rlOutput:
      "<think>We need 36 using 12, 4, and 3 once each. Notice 12 - 3 = 9, and 9 * 4 = 36.</think>\n<answer>(12 - 3) * 4</answer>",
  },
  {
    title: "GSM8K Word Problem",
    problem:
      "A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?",
    baseOutput:
      "It takes 2 / 2 = 1 bolt of white fiber. So in total it takes 2 + 1 = 3 bolts. \\boxed{3}",
    rlOutput:
      "<think>Blue fiber = 2 bolts. White fiber = half of 2 = 1 bolt. Total = 2 + 1 = 3 bolts.</think>\n<answer>3</answer>",
  },
];

function splitThinkAnswer(text: string): { think: string | null; answer: string } {
  const thinkMatch = text.match(/<think>([\s\S]*?)<\/think>/);
  const ansMatch = text.match(/<answer>([\s\S]*?)<\/answer>/);
  return {
    think: thinkMatch ? thinkMatch[1].trim() : null,
    answer: ansMatch ? ansMatch[1].trim() : text.trim(),
  };
}

export default function PlaygroundPage() {
  const [problem, setProblem] = useState(PRESETS[0].problem);
  const [baseOut, setBaseOut] = useState(PRESETS[0].baseOutput);
  const [rlOut, setRlOut] = useState(PRESETS[0].rlOutput);
  const [apiUrl, setApiUrl] = useState("http://localhost:8000");
  const [loading, setLoading] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  async function runLive() {
    setLoading(true);
    setStatusMsg(null);
    try {
      const res = await fetch(`${apiUrl}/compare`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ problem, max_new_tokens: 512 }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setBaseOut(data.base_output);
      setRlOut(data.thinktank_output);
      setStatusMsg("Live inference completed.");
    } catch {
      setStatusMsg("Live backend offline — showing precomputed comparison.");
    } finally {
      setLoading(false);
    }
  }

  const baseParsed = splitThinkAnswer(baseOut);
  const rlParsed = splitThinkAnswer(rlOut);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-3xl font-bold text-white">Playground</h1>
        <p className="mt-1 text-sm text-zinc-400">
          Compare the untouched base model against ThinkTank side by side. Uses precomputed
          examples by default, or connects to your FastAPI server when running.
        </p>
      </div>

      <div className="flex flex-wrap gap-2">
        {PRESETS.map((p) => (
          <button
            key={p.title}
            onClick={() => {
              setProblem(p.problem);
              setBaseOut(p.baseOutput);
              setRlOut(p.rlOutput);
              setStatusMsg(null);
            }}
            className="rounded-lg border border-zinc-800 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-zinc-300 hover:border-zinc-600 hover:text-white"
          >
            {p.title}
          </button>
        ))}
      </div>

      <div className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-5 space-y-4">
        <textarea
          rows={3}
          value={problem}
          onChange={(e) => setProblem(e.target.value)}
          className="w-full rounded-lg border border-zinc-800 bg-zinc-950 p-3 text-sm text-zinc-100 focus:border-emerald-500 focus:outline-none"
        />
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2 text-xs text-zinc-400">
            <span>API URL:</span>
            <input
              value={apiUrl}
              onChange={(e) => setApiUrl(e.target.value)}
              className="rounded border border-zinc-800 bg-zinc-950 px-2 py-1 font-mono text-xs text-zinc-200"
            />
          </div>
          <button
            onClick={runLive}
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-lg bg-emerald-500 px-4 py-2 text-xs font-semibold text-zinc-950 transition hover:bg-emerald-400 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" />
            {loading ? "Running..." : "Run Live Compare"}
          </button>
        </div>
        {statusMsg && <p className="font-mono text-xs text-amber-300">{statusMsg}</p>}
      </div>

      <div className="grid gap-4 md:grid-cols-2">
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-5 space-y-3">
          <div className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
            Base Model (Untouched)
          </div>
          {baseParsed.think && (
            <details open className="rounded-lg border border-zinc-800 bg-zinc-950 p-3">
              <summary className="cursor-pointer font-mono text-xs text-zinc-400">
                &lt;think&gt;
              </summary>
              <p className="mt-2 whitespace-pre-wrap font-mono text-xs text-zinc-300">
                {baseParsed.think}
              </p>
            </details>
          )}
          <div className="rounded-lg border border-zinc-800 bg-zinc-950 p-3 font-mono text-xs text-zinc-200">
            {baseParsed.answer}
          </div>
        </div>

        <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/5 p-5 space-y-3">
          <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-emerald-300">
            <Sparkles className="h-3.5 w-3.5" />
            ThinkTank (GRPO)
          </div>
          {rlParsed.think && (
            <details open className="rounded-lg border border-zinc-800 bg-zinc-950 p-3">
              <summary className="cursor-pointer font-mono text-xs text-emerald-300">
                &lt;think&gt;
              </summary>
              <p className="mt-2 whitespace-pre-wrap font-mono text-xs text-zinc-300">
                {rlParsed.think}
              </p>
            </details>
          )}
          <div className="rounded-lg border border-emerald-500/30 bg-zinc-950 p-3 font-mono text-xs text-emerald-300">
            {rlParsed.answer}
          </div>
        </div>
      </div>
    </div>
  );
}
