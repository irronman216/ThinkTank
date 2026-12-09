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
  self_check_rate: number;
  avg_completion_tokens: number;
  kl: number;
};

const METRICS = [
  { key: "format_rate", label: "Format Rate", color: "#34d399" },
  { key: "mean_reward", label: "Mean Reward", color: "#38bdf8" },
  { key: "avg_completion_tokens", label: "Avg Completion Tokens", color: "#fbbf24" },
  { key: "kl", label: "KL Divergence", color: "#f472b6" },
  { key: "self_check_rate", label: "Self-Check Rate", color: "#a78bfa" },
] as const;

export default function TrainingLabPage() {
  const rawRows = (labData.runs.scratch_countdown ?? []) as MetricRow[];
  const hasTwoSegments = rawRows.length > 100;

  const [segment, setSegment] = useState<"3op" | "4op">(hasTwoSegments ? "3op" : "4op");
  const [metric, setMetric] = useState<(typeof METRICS)[number]["key"]>("format_rate");

  const rows = useMemo(() => {
    if (!hasTwoSegments) return rawRows;
    return segment === "4op" ? rawRows.slice(0, 100) : rawRows.slice(100);
  }, [rawRows, hasTwoSegments, segment]);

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

        {hasTwoSegments && (
          <div className="flex rounded-lg border border-zinc-800 bg-zinc-900 p-1 text-xs">
            <button
              onClick={() => setSegment("3op")}
              className={`rounded-md px-3 py-1.5 font-medium transition ${
                segment === "3op" ? "bg-emerald-500 text-zinc-950" : "text-zinc-400 hover:text-white"
              }`}
            >
              Run 2: 3-Op + Partial Format
            </button>
            <button
              onClick={() => setSegment("4op")}
              className={`rounded-md px-3 py-1.5 font-medium transition ${
                segment === "4op" ? "bg-emerald-500 text-zinc-950" : "text-zinc-400 hover:text-white"
              }`}
            >
              Run 1: 4-Op Strict Format
            </button>
          </div>
        )}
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
