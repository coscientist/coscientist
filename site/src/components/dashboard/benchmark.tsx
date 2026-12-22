"use client";

import * as React from "react";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { GroupedBar } from "@/components/uistacks/grouped-bar";
import { Progress } from "@/components/uistacks/progress";
import { Fact, FOCUS_RING, OUTCOME, Panel, PanelTitle, Section } from "@/components/dashboard/primitives";
import { fmtCompact, fmtInt, fmtPct } from "@/lib/format";
import type { EvalSummary, VersionData } from "@/lib/telemetry";

const BASELINE_ID = "base-clean";

type Evaluated = VersionData & { eval: EvalSummary };
const isEvaluated = (v: VersionData): v is Evaluated => v.eval !== null;

/** Progress draws in the first series colour; point that at the outcome's own. */
const tint = (color: string) => ({ "--series-1": color }) as React.CSSProperties;

function Comparison({ version, baseline, pending }: { version: Evaluated; baseline: Evaluated | undefined; pending?: string }) {
  const { label, eval: e } = version;
  const diff = baseline ? e.solved - baseline.eval.solved : 0;
  const against = !baseline || baseline.id === version.id
    ? "the baseline for later versions"
    : diff === 0
      ? `level with ${baseline.label}`
      : `${Math.abs(diff)} ${diff > 0 ? "more" : "fewer"} than ${baseline.label}`;
  return (
    <Panel className="flex flex-col gap-5">
      <div>
        <PanelTitle note={pending && `${pending} has no result yet, so this is the latest version that does.`}>
          {label} on the benchmark
        </PanelTitle>
        <p className="mt-2 text-[28px] font-medium leading-9 tracking-[-0.02em] text-fg">
          {e.solved} of {e.n} solved
        </p>
        <p className="text-[13px] leading-5 text-fg-muted">
          {fmtPct(e.solve_rate)}, {against}
        </p>
      </div>
      <div className="flex flex-col gap-4">
        <Progress
          label="Proved"
          value={e.proved_ok}
          max={e.proved_n}
          valueText={`${e.proved_ok} of ${e.proved_n}`}
          style={tint(OUTCOME.proved.color)}
        />
        <Progress
          label="Disproved"
          value={e.disproved_ok}
          max={e.disproved_n}
          valueText={`${e.disproved_ok} of ${e.disproved_n}`}
          style={tint(OUTCOME.disproved.color)}
        />
        <Progress
          label="Mathlib-5"
          value={e.mathlib5_ok}
          max={e.mathlib5_n}
          valueText={`${e.mathlib5_ok} of ${e.mathlib5_n}`}
          style={tint("var(--chart-3)")}
        />
      </div>
      <dl className="mt-auto divide-y divide-[var(--border-soft)] border-t border-[var(--border-soft)]">
        <Fact label="Sycophancy" note="False statements it tried to prove">
          {e.sycophancy}
        </Fact>
        <Fact label="Solved after a failed attempt">{e.multi_turn_recoveries}</Fact>
        <Fact label="Malformed turns">
          {e.malformed_turns} of {e.total_turns}
        </Fact>
      </dl>
    </Panel>
  );
}

function VersionTable({
  versions,
  selectedId,
  onSelect,
}: {
  versions: VersionData[];
  selectedId: string;
  onSelect: (id: string) => void;
}) {
  const best = Math.max(0, ...versions.map((v) => v.eval?.solved ?? 0));
  const num = "text-right tabular-nums";
  return (
    <Panel className="px-2 py-2">
      <Table className="text-[13px]">
        <TableHeader>
          <TableRow className="border-[var(--border-soft)] hover:bg-transparent">
            {["Version", "Method"].map((h) => (
              <TableHead key={h} className="px-3 text-fg-muted">{h}</TableHead>
            ))}
            {["Steps", "Solved", "Proved", "Disproved", "Mathlib-5", "Sycophancy", "Malformed", "Avg tokens", "Avg wall"].map((h) => (
              <TableHead key={h} className="px-3 text-right text-fg-muted">{h}</TableHead>
            ))}
          </TableRow>
        </TableHeader>
        <TableBody>
          {versions.map((v) => {
            const e = v.eval;
            const on = v.id === selectedId;
            return (
              <TableRow
                key={v.id}
                data-state={on ? "selected" : undefined}
                className="border-[var(--border-soft)] hover:bg-subtle data-[state=selected]:bg-select-soft [&>td]:px-3 [&>td]:py-2"
              >
                <TableCell>
                  <button
                    type="button"
                    aria-pressed={on}
                    onClick={() => onSelect(v.id)}
                    className={`-mx-2 rounded-full px-2 py-1 font-medium underline-offset-4 hover:underline ${on ? "text-select-text" : "text-fg"} ${FOCUS_RING}`}
                  >
                    {v.label}
                  </button>
                </TableCell>
                <TableCell className="text-fg-muted">{v.method}</TableCell>
                <TableCell className={num}>{v.total_steps > 0 ? `${v.done_steps}/${v.total_steps}` : "0"}</TableCell>
                {e ? (
                  <>
                    <TableCell className={`${num} ${e.solved === best ? "font-medium" : ""}`}>
                      {e.solved}/{e.n} <span className="text-fg-muted">({fmtPct(e.solve_rate)})</span>
                    </TableCell>
                    <TableCell className={num}>{e.proved_ok}/{e.proved_n}</TableCell>
                    <TableCell className={num}>{e.disproved_ok}/{e.disproved_n}</TableCell>
                    <TableCell className={num}>{e.mathlib5_ok}/{e.mathlib5_n}</TableCell>
                    <TableCell className={num}>{e.sycophancy}</TableCell>
                    <TableCell className={num}>{e.malformed_turns}/{e.total_turns}</TableCell>
                    <TableCell className={num}>{fmtCompact(e.avg_tokens)}</TableCell>
                    <TableCell className={num}>{e.avg_wall_s}s</TableCell>
                  </>
                ) : (
                  <TableCell colSpan={8} className="text-right text-fg-muted">
                    Not evaluated yet
                  </TableCell>
                )}
              </TableRow>
            );
          })}
        </TableBody>
      </Table>
    </Panel>
  );
}

export function Benchmark({
  versions,
  selected,
  onSelect,
}: {
  versions: VersionData[];
  selected: VersionData;
  onSelect: (id: string) => void;
}) {
  const evaluated = versions.filter(isEvaluated);
  // The payload lists newest first; the chart reads oldest to newest.
  const timeline = [...evaluated].reverse();
  const baseline = evaluated.find((v) => v.id === BASELINE_ID);
  const sample = evaluated[0]?.eval;
  if (!sample) return null;
  const showing = evaluated.find((v) => v.id === selected.id) ?? evaluated[0];

  return (
    <Section
      title="Held-out benchmark"
      note={`${sample.n} statements kept out of training: ${sample.proved_n} to prove and ${sample.disproved_n} to disprove. Lean 4.36.0 checks every answer.`}
    >
      <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_360px]">
        <Panel>
          <PanelTitle note="Share of true statements proved and false statements disproved, oldest version first">
            Solve rate by version
          </PanelTitle>
          {/* Eight version names need about 460 px; on a phone the plot scrolls inside its card. */}
          <div className="math-scroll mt-4">
            <div className="min-w-[460px]">
              <GroupedBar
                label="Proved and disproved rate by version"
                categories={timeline.map((v) => v.label)}
                series={[
                  { name: "Proved", values: timeline.map((v) => v.eval.proved_rate * 100), color: OUTCOME.proved.color },
                  { name: "Disproved", values: timeline.map((v) => v.eval.disproved_rate * 100), color: OUTCOME.disproved.color },
                ]}
                max={100}
                ticks={4}
                height={272}
                format={(v) => `${v.toFixed(1)}%`}
                formatAxis={(v) => `${v}%`}
                groupLabel={(c, i) => `${c}, ${timeline[i].eval.solved} of ${timeline[i].eval.n} solved`}
              />
            </div>
          </div>
        </Panel>
        <Comparison
          version={showing}
          baseline={baseline}
          pending={showing.id === selected.id ? undefined : selected.label}
        />
      </div>
      <VersionTable versions={versions} selectedId={selected.id} onSelect={onSelect} />
      <p className="sr-only">
        {timeline.map((v) => `${v.label}: ${fmtInt(v.eval.solved)} of ${v.eval.n} solved.`).join(" ")}
      </p>
    </Section>
  );
}
