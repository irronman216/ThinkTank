import auditData from "@/data/baseline_audit.json";

type AhaSample = {
  problem: string;
  gold: string;
  completion: string;
};

export default function AhaGalleryPage() {
  const mathAudit = auditData.datasets.math500;
  const ahaSamples = (mathAudit?.aha_samples ?? []) as AhaSample[];

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-3xl font-bold text-white">Aha Gallery &amp; Reward-Hacking Audit</h1>
        <p className="mt-1 text-sm text-zinc-400">
          Curated self-correction traces and failure modes surfaced by{" "}
          <code className="text-zinc-300">thinktank.analysis.hacking_audit</code>.
        </p>
      </div>

      <section className="rounded-xl border border-amber-500/30 bg-amber-500/5 p-6 space-y-2">
        <span className="font-mono text-xs font-semibold uppercase tracking-wider text-amber-300">
          Case Study #1 · Length Collapse (Countdown 3-Op)
        </span>
        <h2 className="text-lg font-semibold text-white">
          Farming the Format Tag Without Solving the Equation
        </h2>
        <p className="text-sm leading-relaxed text-zinc-300">
          In Run 2, partial format shaping gave a dense +0.025 reward for emitting{" "}
          <code>&lt;think&gt;...&lt;/think&gt;</code> and{" "}
          <code>&lt;answer&gt;...&lt;/answer&gt;</code> while correctness was still rare. Combined
          with length normalization, average completion length collapsed from{" "}
          <strong className="text-white">270 → 76 tokens</strong> as the model learned to emit
          minimal tags quickly.
        </p>
      </section>

      <section className="space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="text-xl font-semibold text-white">
            Base Model Self-Check Traces (MATH-500)
          </h2>
          <span className="font-mono text-xs text-zinc-400">
            {mathAudit?.num_aha_examples ?? 0} found in {auditData.model_name}
          </span>
        </div>

        <div className="grid gap-4">
          {ahaSamples.slice(0, 4).map((sample, idx) => (
            <div
              key={idx}
              className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-5 space-y-3"
            >
              <div className="flex items-start justify-between gap-4">
                <p className="text-sm font-medium text-white">{sample.problem}</p>
                <span className="shrink-0 rounded bg-emerald-500/15 px-2 py-0.5 font-mono text-xs text-emerald-300">
                  Gold: {sample.gold}
                </span>
              </div>
              <pre className="max-h-48 overflow-y-auto whitespace-pre-wrap rounded-lg border border-zinc-800 bg-zinc-950 p-3 font-mono text-xs text-zinc-400">
                {sample.completion}
              </pre>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
