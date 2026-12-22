"use client";

import * as React from "react";
import { animate, motion, useMotionValue, useReducedMotion, useTransform } from "motion/react";
import { Badge } from "@/components/uistacks/badge";
import { Progress } from "@/components/uistacks/progress";
import { StatCard } from "@/components/uistacks/stat-card";
import { OUTCOME, Panel, Swatch, type Outcome } from "@/components/dashboard/primitives";
import { useNow } from "@/lib/browser-state";
import { fmtCompact, fmtDur, fmtInt, fmtNum, fmtPct } from "@/lib/format";
import { cumulative, kindOf } from "@/lib/metrics";
import type { VersionData } from "@/lib/telemetry";

const METHOD_NOTE: Record<string, string> = {
  RLVR: "Reinforcement learning, rewarded only when Lean accepts the proof",
  SFT: "Supervised fine-tuning",
  Base: "Reference model, no training steps",
};

/** More steps than this and separate segments turn to dust; use one bar. */
const MAX_SEGMENTS = 40;

/** "Step 16/128: generating rollouts" repeats the step count shown beside it; keep the activity. */
function phaseText(phase: string | undefined): string | null {
  const text = phase?.replace(/^Step\s+\d+\/\d+:\s*/i, "").trim();
  if (!text || text === "Complete") return null;
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function Elapsed({ version, updatedAt }: { version: VersionData; updatedAt: number }) {
  const now = useNow(updatedAt);
  const live = version.running && typeof version.started_at === "number";
  return <>{fmtDur(live ? now - (version.started_at as number) : version.elapsed_s)}</>;
}

function HeaderFact({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div>
      <dt className="text-[13px] leading-5 text-fg-muted">{label}</dt>
      <dd className="text-[15px] font-medium leading-6 tabular-nums text-fg">{children}</dd>
    </div>
  );
}

export function RunHeader({ version, updatedAt }: { version: VersionData; updatedAt: number }) {
  const kind = kindOf(version);
  const phase = phaseText(version.live_phase);
  const steps = `${version.done_steps} of ${version.total_steps} steps`;
  return (
    <Panel className="flex flex-col gap-5">
      <div className="flex flex-wrap items-start justify-between gap-x-10 gap-y-4">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2.5">
            <h2 className="text-[28px] font-medium leading-9 tracking-[-0.02em] text-fg">{version.label}</h2>
            <Badge size="lg">{version.method}</Badge>
            {version.running ? (
              <Badge
                size="lg"
                tone="success"
                icon={
                  <span className="relative grid size-2 place-items-center">
                    <span className="absolute size-2 animate-ping rounded-full bg-success opacity-60 motion-reduce:hidden" />
                    <span className="size-2 rounded-full bg-success" />
                  </span>
                }
              >
                Training
              </Badge>
            ) : (
              kind !== "base" && <Badge size="lg">Complete</Badge>
            )}
          </div>
          <p className="mt-1 text-pretty text-[14px] leading-[22px] text-fg-muted">
            {phase ?? METHOD_NOTE[version.method] ?? version.method}
          </p>
        </div>
        {kind === "rl" && (
          <dl className="flex flex-wrap gap-x-8 gap-y-3">
            <HeaderFact label="Elapsed">
              <Elapsed version={version} updatedAt={updatedAt} />
            </HeaderFact>
            <HeaderFact label="Rollouts">{fmtInt(version.totals.raw_samples ?? 0)}</HeaderFact>
            <HeaderFact label="Average step">{fmtDur(version.totals.avg_step_s)}</HeaderFact>
          </dl>
        )}
      </div>
      {version.total_steps > 0 && (
        <Progress
          type={version.total_steps <= MAX_SEGMENTS ? "segments" : "bar"}
          segments={version.total_steps}
          value={version.done_steps}
          max={version.total_steps}
          size="md"
          label="Progress"
          valueText={steps}
        />
      )}
    </Panel>
  );
}

/** Rolls from the last number to the new one, like the stat cards beside it. */
function RollingInt({ value }: { value: number }) {
  const reduce = useReducedMotion();
  const shown = useMotionValue(value);
  const text = useTransform(shown, (v) => fmtInt(v));
  React.useEffect(() => {
    const run = animate(shown, value, { duration: reduce ? 0 : 0.8, ease: [0.22, 1, 0.36, 1] });
    return () => run.stop();
  }, [shown, value, reduce]);
  return <motion.span>{text}</motion.span>;
}

function WinsCard({ proved, disproved, total }: { proved: number; disproved: number; total: number }) {
  const parts: { outcome: Outcome; count: number }[] = [
    { outcome: "proved", count: proved },
    { outcome: "disproved", count: disproved },
  ];
  const sum = proved + disproved || 1;
  return (
    <Panel className="flex flex-col">
      <p className="text-[13px] leading-5 text-fg-muted">Verified wins</p>
      <p className="mt-1 text-[28px] font-medium leading-9 tracking-[-0.02em] text-fg">
        <RollingInt value={total} />
      </p>
      <p className="mt-0.5 text-[13px] leading-5 text-fg-muted">accepted by Lean</p>
      <div className="mt-auto pt-4">
        <div aria-hidden className="flex h-2 gap-0.5">
          {parts.map(({ outcome, count }) =>
            count > 0 ? (
              <motion.span
                key={outcome}
                initial={false}
                animate={{ flexGrow: count / sum }}
                transition={{ type: "spring", stiffness: 420, damping: 34 }}
                className="basis-0 rounded-full"
                style={{ background: OUTCOME[outcome].color }}
              />
            ) : null,
          )}
        </div>
        <dl className="mt-2.5 flex justify-between gap-3 text-[13px] leading-5">
          {parts.map(({ outcome, count }) => (
            <div key={outcome} className="flex items-baseline gap-1.5">
              <dt className="flex items-center gap-1.5 text-fg-muted">
                <Swatch color={OUTCOME[outcome].color} />
                {OUTCOME[outcome].label}
              </dt>
              <dd className="font-medium tabular-nums text-fg">{fmtInt(count)}</dd>
            </div>
          ))}
        </dl>
      </div>
    </Panel>
  );
}

const GRID = "grid grid-cols-1 gap-4 min-[520px]:grid-cols-2 lg:grid-cols-4";

function RlStats({ version }: { version: VersionData }) {
  const steps = version.rl_steps ?? [];
  const last = steps.at(-1);
  const prev = steps.at(-2);
  const labels = steps.map((s) => `Step ${s.step}`);
  const change = last && prev ? last.raw_reward - prev.raw_reward : undefined;
  return (
    <div className={GRID}>
      <StatCard
        label="Raw reward, latest step"
        value={last?.raw_reward ?? 0}
        format={(v) => fmtNum(v, 3)}
        delta={change}
        deltaLabel={change === undefined ? undefined : Math.abs(change).toFixed(3)}
        comparison={prev ? `vs step ${prev.step}` : undefined}
        data={steps.map((s) => s.raw_reward)}
        labels={labels}
      />
      <WinsCard
        total={version.totals.verified_wins ?? 0}
        proved={version.totals.proved_wins ?? 0}
        disproved={version.totals.disproved_wins ?? 0}
      />
      <StatCard
        label="Trained tokens"
        value={version.totals.trained_tokens}
        format={fmtCompact}
        comparison="running total by step"
        data={cumulative(steps.map((s) => s.target_tokens))}
        labels={labels}
      />
      <StatCard
        label="Step time, latest step"
        value={last?.step_time_s ?? 0}
        format={fmtDur}
        comparison={`average ${fmtDur(version.totals.avg_step_s)}`}
        data={steps.map((s) => s.step_time_s)}
        labels={labels}
      />
    </div>
  );
}

function SftStats({ version }: { version: VersionData }) {
  const steps = version.sft_steps ?? [];
  const labels = steps.map((s) => `Step ${s.step}`);
  const loss = steps.filter((s) => typeof s.loss === "number");
  const grad = steps.filter((s) => typeof s.grad_norm === "number");
  const average = steps.reduce((sum, s) => sum + s.step_s, 0) / Math.max(1, steps.length);
  return (
    <div className={GRID}>
      <StatCard
        label="Final loss"
        value={version.totals.final_loss ?? 0}
        format={(v) => fmtNum(v)}
        comparison={loss.length ? `from ${fmtNum(loss[0].loss, 2)} at step ${loss[0].step}` : undefined}
        data={loss.map((s) => s.loss as number)}
        labels={loss.map((s) => `Step ${s.step}`)}
      />
      <StatCard
        label="Final grad norm"
        value={version.totals.final_grad_norm ?? 0}
        format={(v) => fmtNum(v, 3)}
        comparison={grad.length ? `from ${fmtNum(grad[0].grad_norm, 2)} at step ${grad[0].step}` : undefined}
        data={grad.map((s) => s.grad_norm as number)}
        labels={grad.map((s) => `Step ${s.step}`)}
      />
      <StatCard
        label="Trained tokens"
        value={version.totals.trained_tokens}
        format={fmtCompact}
        comparison="running total by step"
        data={cumulative(steps.map((s) => s.tokens))}
        labels={labels}
      />
      <StatCard
        label="Step time, last step"
        value={steps.at(-1)?.step_s ?? 0}
        format={(v) => `${v.toFixed(1)}s`}
        comparison={`average ${average.toFixed(1)}s`}
        data={steps.map((s) => s.step_s)}
        labels={labels}
      />
    </div>
  );
}

function BaseStats({ version }: { version: VersionData }) {
  const e = version.eval;
  if (!e) return null;
  return (
    <div className={GRID}>
      <StatCard label="Solved" value={e.solve_rate} format={fmtPct} comparison={`${e.solved} of ${e.n} held-out statements`} />
      <StatCard label="Proved" value={e.proved_rate} format={fmtPct} comparison={`${e.proved_ok} of ${e.proved_n} true statements`} />
      <StatCard label="Disproved" value={e.disproved_rate} format={fmtPct} comparison={`${e.disproved_ok} of ${e.disproved_n} false statements`} />
      <StatCard label="Tokens per statement" value={e.avg_tokens} format={fmtInt} comparison={`${e.avg_wall_s}s average wall time`} />
    </div>
  );
}

export function RunStats({ version }: { version: VersionData }) {
  const kind = kindOf(version);
  if (kind === "rl") return <RlStats version={version} />;
  if (kind === "sft") return <SftStats version={version} />;
  return <BaseStats version={version} />;
}
