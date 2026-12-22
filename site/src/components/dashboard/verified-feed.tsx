"use client";

import * as React from "react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import { Latex } from "@/components/math";
import { EmptyState } from "@/components/uistacks/empty-state";
import { FilterChips } from "@/components/uistacks/filter-chips";
import {
  Fact,
  OUTCOME,
  OutcomeBadge,
  outcomeOf,
  Panel,
  PanelTitle,
  Section,
  type Outcome,
} from "@/components/dashboard/primitives";
import { fmtInt } from "@/lib/format";
import { leanToLatex } from "@/lib/latex";
import type { VersionData } from "@/lib/telemetry";

const spring = { type: "spring", stiffness: 420, damping: 34 } as const;

function Statements({ version }: { version: VersionData }) {
  const reduce = useReducedMotion();
  const [filter, setFilter] = React.useState<string[]>([]);
  const wins = (version.recent_wins ?? []).map((w) => ({ ...w, kind: outcomeOf(w.outcome) }));
  const options = (["proved", "disproved"] as Outcome[])
    .map((kind) => ({ value: kind, label: OUTCOME[kind].label, count: wins.filter((w) => w.kind === kind).length }))
    .filter((o) => o.count > 0);
  // A filter kept from another version may have nothing left to match.
  const active = filter.filter((f) => options.some((o) => o.value === f));
  const shown = active.length ? wins.filter((w) => active.includes(w.kind)) : wins;

  return (
    <Panel className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <PanelTitle>Recent statements</PanelTitle>
        <FilterChips
          aria-label="Filter statements by outcome"
          multiple={false}
          clearLabel={false}
          size="sm"
          // The selected chip's count is too faint at 12 px; give it the label's colour.
          className="[&_[aria-checked=true]_.tabular-nums]:text-select-text"
          options={options}
          value={active}
          onValueChange={setFilter}
        />
      </div>
      <ul className="divide-y divide-[var(--border-soft)]">
        <AnimatePresence initial={false} mode="popLayout">
          {shown.map((w) => (
            <motion.li
              key={`${w.kind}-${w.statement}`}
              layout={reduce ? false : "position"}
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={reduce ? { duration: 0 } : spring}
              className="grid gap-x-5 gap-y-2 py-4 last:pb-1 sm:grid-cols-[132px_minmax(0,1fr)]"
            >
              <div className="flex items-center gap-2.5 sm:flex-col sm:items-start sm:gap-1.5">
                <OutcomeBadge outcome={w.kind} />
                <span className="text-[12px] leading-4 text-fg-muted sm:pl-0.5">{w.domain}</span>
              </div>
              <div className="min-w-0">
                <div className="math-scroll py-0.5">
                  <Latex tex={w.latex ?? leanToLatex(w.statement)} className="whitespace-nowrap text-[15px] text-fg" />
                </div>
                <code className="mt-1.5 block font-mono text-[12px] leading-[18px] text-fg-muted [overflow-wrap:anywhere]">
                  {w.statement}
                </code>
              </div>
            </motion.li>
          ))}
        </AnimatePresence>
      </ul>
    </Panel>
  );
}

function Domains({ version }: { version: VersionData }) {
  const reduce = useReducedMotion();
  const domains = version.domain_share ?? [];
  if (!domains.length) return null;
  const top = Math.max(...domains.map((d) => d.count));
  return (
    <Panel>
      <PanelTitle note="Every disproof counts as a counterexample">Wins by domain</PanelTitle>
      <ul className="mt-4 flex flex-col gap-3">
        {domains.map((d, i) => (
          <li key={d.domain} className="flex flex-col gap-1.5">
            <div className="flex items-baseline justify-between gap-3 text-[13px] leading-5">
              <span className="min-w-0 truncate text-fg">{d.domain}</span>
              <span className="font-medium tabular-nums text-fg">{fmtInt(d.count)}</span>
            </div>
            <span aria-hidden className="block h-1.5 overflow-hidden rounded-full bg-[color-mix(in_srgb,var(--fg)_6%,transparent)]">
              <motion.span
                className="block h-full rounded-full"
                style={{ background: OUTCOME[d.domain === "Counterexample" ? "disproved" : "proved"].color }}
                initial={reduce ? false : { width: 0 }}
                whileInView={{ width: `${(d.count / top) * 100}%` }}
                viewport={{ once: true }}
                transition={reduce ? { duration: 0 } : { ...spring, delay: i * 0.03 }}
              />
            </span>
          </li>
        ))}
      </ul>
    </Panel>
  );
}

function Pipeline({ version }: { version: VersionData }) {
  const p = version.producer ?? {};
  const errors = (version.rl_steps ?? []).reduce((sum, s) => sum + (s.sampler_errors ?? 0), 0);
  return (
    <Panel>
      <PanelTitle note="Rollouts on their way from the sampler to the trainer">Rollout pipeline</PanelTitle>
      <dl className="mt-2 divide-y divide-[var(--border-soft)]">
        <Fact label="Policy version">{p.published_version ?? version.done_steps}</Fact>
        <Fact label="In flight">{fmtInt(p.in_flight_samples ?? 0)}</Fact>
        <Fact label="Buffered groups">{fmtInt(p.buffered_groups ?? 0)}</Fact>
        <Fact label="Rows submitted">{fmtInt(p.rows_submitted ?? 0)}</Fact>
        <Fact label="Rows completed">{fmtInt(p.rows_completed ?? 0)}</Fact>
        <Fact label="Rows filtered out">{fmtInt(p.rows_rejected ?? 0)}</Fact>
        <Fact label="Recovered errors">{fmtInt(p.recoverable_errors ?? 0)}</Fact>
        <Fact label="Sampler errors, all steps">{fmtInt(errors)}</Fact>
      </dl>
    </Panel>
  );
}

export function VerifiedFeed({
  version,
  versions,
  onSelect,
}: {
  version: VersionData;
  versions: VersionData[];
  onSelect: (id: string) => void;
}) {
  const wins = version.recent_wins ?? [];
  const other = versions.find((v) => v.recent_wins?.length);
  if (!wins.length && !other) return null;
  return (
    <Section
      title="Verified by Lean"
      note={
        wins.length
          ? `Short, recent statements ${version.label} settled during training. A disproof is a proof of the negation, so both outcomes are results.`
          : "Statements settled during reinforcement learning, each with a proof Lean accepted."
      }
    >
      {wins.length ? (
        <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_320px]">
          <Statements version={version} />
          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-1">
            <Domains version={version} />
            <Pipeline version={version} />
          </div>
        </div>
      ) : (
        <Panel className="flex justify-center py-12">
          <EmptyState
            size="sm"
            title={`No statements recorded for ${version.label}`}
            description="Verified statements are published for the reinforcement learning runs."
            secondaryAction={other && { label: `Show ${other.label}`, onClick: () => onSelect(other.id) }}
          />
        </Panel>
      )}
    </Section>
  );
}
