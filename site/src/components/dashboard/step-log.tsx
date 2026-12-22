"use client";

import * as React from "react";
import { TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { FOCUS_RING, Panel, Section } from "@/components/dashboard/primitives";
import { fmtCompact, fmtDur, fmtInt, fmtNum, fmtPct } from "@/lib/format";
import { kindOf } from "@/lib/metrics";
import type { RLStep, SFTStep, VersionData } from "@/lib/telemetry";

type Column<T> = { head: string; cell: (row: T) => React.ReactNode };

const RL_COLUMNS: Column<RLStep>[] = [
  { head: "Raw reward", cell: (s) => fmtNum(s.raw_reward) },
  { head: "Group reward", cell: (s) => fmtNum(s.filtered_reward) },
  { head: "Filtered", cell: (s) => fmtPct(s.filter_ratio) },
  { head: "Truncated", cell: (s) => fmtPct(s.truncated_ratio) },
  { head: "Avg tokens", cell: (s) => fmtCompact(s.completion_tokens_mean) },
  { head: "Trained", cell: (s) => fmtCompact(s.target_tokens) },
  { head: "Grad norm", cell: (s) => fmtNum(s.grad_norm, 5) },
  { head: "KL", cell: (s) => fmtNum(s.ppo_kl, 5) },
  { head: "Clip", cell: (s) => fmtPct(s.ppo_clip_frac, 2) },
  { head: "K3", cell: (s) => fmtNum(s.inference_k3) },
  { head: "Time", cell: (s) => fmtDur(s.step_time_s) },
  { head: "Latency", cell: (s) => `${s.sampler_latency_mean_s}s` },
  { head: "Cache", cell: (s) => fmtPct(s.prompt_cache_hit_ratio) },
];

const SFT_COLUMNS: Column<SFTStep>[] = [
  { head: "Loss", cell: (s) => fmtNum(s.loss, 5) },
  { head: "Grad norm", cell: (s) => fmtNum(s.grad_norm) },
  { head: "Tokens", cell: (s) => fmtInt(s.tokens) },
  { head: "Time", cell: (s) => `${s.step_s.toFixed(1)}s` },
];

function LogTable<T extends { step: number }>({ rows, columns, label }: { rows: T[]; columns: Column<T>[]; label: string }) {
  // Newest first: in a live run the latest step is the one being watched.
  const newest = [...rows].reverse();
  const pinned = "sticky left-0 bg-surface";
  return (
    <Panel className="p-2">
      <div tabIndex={0} role="region" aria-label={label} className={`max-h-[440px] overflow-auto rounded-[12px] [scrollbar-width:thin] ${FOCUS_RING}`}>
        <table className="w-full text-[13px]">
          <TableHeader className="[&_tr]:border-0">
            <TableRow className="hover:bg-transparent">
              <TableHead className={`${pinned} top-0 z-20 px-3 text-fg-muted shadow-[inset_0_-1px_0_var(--track)]`}>Step</TableHead>
              {columns.map((c) => (
                <TableHead key={c.head} className="sticky top-0 z-10 bg-surface px-3 text-right text-fg-muted shadow-[inset_0_-1px_0_var(--track)]">
                  {c.head}
                </TableHead>
              ))}
            </TableRow>
          </TableHeader>
          <TableBody>
            {newest.map((row) => (
              <TableRow key={row.step} className="group border-[var(--border-soft)] hover:bg-subtle">
                <TableCell className={`${pinned} z-10 px-3 font-medium tabular-nums group-hover:bg-subtle`}>{row.step}</TableCell>
                {columns.map((c) => (
                  <TableCell key={c.head} className="px-3 text-right tabular-nums">
                    {c.cell(row)}
                  </TableCell>
                ))}
              </TableRow>
            ))}
          </TableBody>
        </table>
      </div>
    </Panel>
  );
}

export function StepLog({ version }: { version: VersionData }) {
  const kind = kindOf(version);
  const rl = version.rl_steps ?? [];
  const sft = version.sft_steps ?? [];
  if (kind === "base" || (kind === "rl" && !rl.length)) return null;
  const label = `${version.label} step log`;
  return (
    <Section title="Step log" note={`Every recorded step of ${version.label}, newest first.`}>
      {kind === "rl" ? (
        <LogTable rows={rl} columns={RL_COLUMNS} label={label} />
      ) : (
        <LogTable rows={sft} columns={SFT_COLUMNS} label={label} />
      )}
    </Section>
  );
}
