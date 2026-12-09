"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Brain, ExternalLink } from "lucide-react";

const NAV_ITEMS = [
  { href: "/", label: "Overview" },
  { href: "/playground", label: "Playground" },
  { href: "/time-machine", label: "Time Machine" },
  { href: "/training-lab", label: "Training Lab" },
  { href: "/how-grpo-works", label: "How GRPO Works" },
  { href: "/aha-gallery", label: "Aha & Audit" },
  { href: "/reproduce", label: "Reproduce" },
];

export function Navbar() {
  const pathname = usePathname();

  return (
    <header className="sticky top-0 z-50 border-b border-zinc-800 bg-zinc-950/85 backdrop-blur">
      <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-3">
        <Link href="/" className="flex items-center gap-2 font-semibold text-zinc-100">
          <Brain className="h-5 w-5 text-emerald-400" />
          <span>ThinkTank</span>
          <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 font-mono text-xs text-emerald-300">
            RLVR / GRPO
          </span>
        </Link>

        <nav className="hidden items-center gap-1 md:flex">
          {NAV_ITEMS.map((item) => {
            const active = pathname === item.href;
            return (
              <Link
                key={item.href}
                href={item.href}
                className={`rounded-md px-3 py-1.5 text-sm transition ${
                  active
                    ? "bg-zinc-800 text-white"
                    : "text-zinc-400 hover:bg-zinc-900 hover:text-zinc-100"
                }`}
              >
                {item.label}
              </Link>
            );
          })}
        </nav>

        <a
          href="https://github.com/irronman216/ThinkTank"
          target="_blank"
          rel="noreferrer"
          className="flex items-center gap-1.5 rounded-md border border-zinc-700 px-3 py-1.5 text-xs font-medium text-zinc-200 transition hover:border-zinc-500 hover:bg-zinc-900"
        >
          <ExternalLink className="h-3.5 w-3.5" />
          <span>GitHub</span>
        </a>
      </div>
    </header>
  );
}
