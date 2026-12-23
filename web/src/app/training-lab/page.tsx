"use client";

import { useMemo, useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import labData from "@/data/training_lab.json";

type MetricRow = {
  step: number;
  mean_reward: number;
  correct_rate: number;
  format_rate: number;
  self_check_rate?: number;
  avg_completion_tokens: number;
  kl: number;
};

const METRICS = [
  { key: "correct_rate", label: "Correctness Rate", color: "#22c55e" },
  { key: "mean_reward", label: "Mean Reward", color: "#38bdf8" },
  { key: "format_rate", label: "Format Rate", color: "#34d399" },
  { key: "avg_completion_tokens", label: "Avg Completion Tokens", color: "#fbbf24" },
  { key: "kl", label: "KL Divergence", color: "#f472b6" },
] as const;

export default function TrainingLabPage() {
  const runsMap = labData.runs as Record<string, MetricRow[]>;
  const gsm8kRows = runsMap["gsm8k_grpo_0.5b"] ?? [];
  const drGrpoRows = runsMap["dr_grpo_0.5b"] ?? [];
  const noKlRows = runsMap["no_kl_0.5b"] ?? [];
  const noFmtRows = runsMap["no_format_reward_0.5b"] ?? [];
  const g4Rows = runsMap["group_size_4_0.5b"] ?? [];
  const countdownRows = runsMap["scratch_countdown"] ?? [];
  const hasGsm8k = gsm8kRows.length > 0;
  const hasDrGrpo = drGrpoRows.length > 0;
  const hasNoKl = noKlRows.length > 0;
  const hasNoFmt = noFmtRows.length > 0;
  const hasG4 = g4Rows.length > 0;

  const [runKey, setRunKey] = useState<
    "no_kl" | "no_fmt" | "g4" | "gsm8k" | "dr_grpo" | "3op" | "4op"
  >(hasNoKl ? "no_kl" : hasGsm8k ? "gsm8k" : "3op");
  const [metric, setMetric] = useState<(typeof METRICS)[number]["key"]>("correct_rate");

  const rows = useMemo(() => {
    if (runKey === "no_kl") return noKlRows;
    if (runKey === "no_fmt") return noFmtRows;
    if (runKey === "g4") return g4Rows;
    if (runKey === "gsm8k") return gsm8kRows;
    if (runKey === "dr_grpo") return drGrpoRows;
    if (countdownRows.length <= 100) return countdownRows;
    return runKey === "4op" ? countdownRows.slice(0, 100) : countdownRows.slice(100);
  }, [noKlRows, noFmtRows, g4Rows, gsm8kRows, drGrpoRows, countdownRows, runKey]);

  const activeMetric = METRICS.find((m) => m.key === metric) ?? METRICS[0];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold text-white">Training Lab</h1>
          <p className="mt-1 text-sm text-zinc-400">
            Live metrics exported directly from{" "}
            <code className="text-zinc-300">results/training_lab.json</code>.
          </p>
        </div>

        <div className="flex flex-wrap rounded-lg border border-zinc-800 bg-zinc-900 p-1 text-xs">
          {hasNoKl && (
            <button
              onClick={() => setRunKey("no_kl")}
              className={`rounded-md px-3 py-1.5 font-medium transition ${
                runKey === "no_kl"
                  ? "bg-emerald-500 text-zinc-950"
                  : "text-zinc-400 hover:text-white"
              }`}
            >
              Run 5: No KL (β=0)
            </button>
          )}
          {hasNoFmt && (
            <button
              onClick={() => setRunKey("no_fmt")}
              className={`rounded-md px-3 py-1.5 font-medium transition ${
                runKey === "no_fmt"
                  ? "bg-emerald-500 text-zinc-950"
                  : "text-zinc-400 hover:text-white"
              }`}
            >
              Run 6: No Format Reward
            </button>
          )}
          {hasG4 && (
            <button
              onClick={() => setRunKey("g4")}
              className={`rounded-md px-3 py-1.5 font-medium transition ${
                runKey === "g4"
                  ? "bg-emerald-500 text-zinc-950"
                  : "text-zinc-400 hover:text-white"
              }`}
            >
              Run 7: Group Size 4
            </button>
          )}
          {hasGsm8k && (
            <button
              onClick={() => setRunKey("gsm8k")}
              className={`rounded-md px-3 py-1.5 font-medium transition ${
                runKey === "gsm8k"
                  ? "bg-emerald-500 text-zinc-950"
                  : "text-zinc-400 hover:text-white"
              }`}
            >
              Run 3: GSM8K 0.5B (TRL+vLLM)
            </button>
          )}
          {hasDrGrpo && (
            <button
              onClick={() => setRunKey("dr_grpo")}
              className={`rounded-md px-3 py-1.5 font-medium transition ${
                runKey === "dr_grpo"
                  ? "bg-emerald-500 text-zinc-950"
                  : "text-zinc-400 hover:text-white"
              }`}
            >
              Run 4: Dr. GRPO (Ablation)
            </button>
          )}
          <button
            onClick={() => setRunKey("3op")}
            className={`rounded-md px-3 py-1.5 font-medium transition ${
              runKey === "3op" ? "bg-emerald-500 text-zinc-950" : "text-zinc-400 hover:text-white"
            }`}
          >
            Run 2: Countdown 3-Op
          </button>
          {countdownRows.length > 100 && (
            <button
              onClick={() => setRunKey("4op")}
              className={`rounded-md px-3 py-1.5 font-medium transition ${
                runKey === "4op" ? "bg-emerald-500 text-zinc-950" : "text-zinc-400 hover:text-white"
              }`}
            >
              Run 1: Countdown 4-Op
            </button>
          )}
        </div>
      </div>

      <div className="flex flex-wrap gap-2">
        {METRICS.map((m) => (
          <button
            key={m.key}
            onClick={() => setMetric(m.key)}
            className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
              metric === m.key
                ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-300"
                : "border-zinc-800 bg-zinc-900 text-zinc-400 hover:text-zinc-200"
            }`}
          >
            {m.label}
          </button>
        ))}
      </div>

      <div className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-6">
        <div className="mb-4 flex items-center justify-between">
          <h2 className="text-sm font-semibold text-zinc-200">{activeMetric.label} vs. Step</h2>
          <span className="font-mono text-xs text-zinc-500">{rows.length} steps logged</span>
        </div>
        <div className="h-80 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={rows}>
              <CartesianGrid stroke="#27272a" strokeDasharray="3 3" />
              <XAxis dataKey="step" stroke="#71717a" fontSize={12} />
              <YAxis stroke="#71717a" fontSize={12} />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#18181b",
                  borderColor: "#3f3f46",
                  borderRadius: "8px",
                  fontSize: "12px",
                }}
              />
              <Line
                type="monotone"
                dataKey={activeMetric.key}
                stroke={activeMetric.color}
                strokeWidth={2}
                dot={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-5 text-sm text-zinc-300">
        <strong className="text-white">Observation:</strong> In Run 2 (3-operand Countdown with
        partial format shaping), <code className="text-emerald-300">format_rate</code> climbs from{" "}
        <span className="font-mono">0% → 100%</span> while{" "}
        <code className="text-amber-300">avg_completion_tokens</code> drops from{" "}
        <span className="font-mono">270 → 76</span>—a classic length-collapse effect when format
        reward is dense and correctness reward is sparse.
      </div>
    </div>
  );
}
