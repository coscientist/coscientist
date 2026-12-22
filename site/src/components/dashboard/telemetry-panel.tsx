"use client";

import * as React from "react";
import { useReducedMotion } from "motion/react";
import { Area, Bar, CartesianGrid, ComposedChart, Line, XAxis, YAxis } from "recharts";
import { ChartContainer, ChartTooltip, type ChartConfig } from "@/components/ui/chart";
import { EmptyState } from "@/components/uistacks/empty-state";
import { Tabs } from "@/components/uistacks/tabs";
import { Panel, Swatch } from "@/components/dashboard/primitives";
import { isAllZero, kindOf, latestOf, rlMetrics, sftMetrics, type Metric } from "@/lib/metrics";
import type { VersionData } from "@/lib/telemetry";

/** The subject is blue; whatever gives it context is grey. */
const SERIES_COLOR = ["var(--chart-1)", "var(--chart-3)"];

interface TipProps {
  active?: boolean;
  label?: string | number;
  payload?: readonly { dataKey?: unknown; value?: unknown }[];
  metric: Metric;
}

/** Same ink as the UI Stacks chart tooltip, so every chart on the page reads alike. */
function ChartTip({ active, label, payload, metric }: TipProps) {
  if (!active || !payload?.length) return null;
  // The subject is drawn twice (wash and line), so read each series once.
  const valueOf = (key: string) => payload.find((p) => p.dataKey === key)?.value;
  const values = metric.series.map((s) => valueOf(s.key));
  const total = values.reduce<number>((sum, v) => sum + (typeof v === "number" ? v : 0), 0);
  const dim = "text-[color-mix(in_srgb,var(--inverse-fg)_68%,transparent)]";
  const strong = "font-medium tabular-nums text-[var(--inverse-fg)]";
  return (
    <div className="min-w-[168px] rounded-[12px] bg-[var(--inverse)] p-3 shadow-[var(--shadow-overlay)]">
      <p className={`text-[12px] font-medium leading-4 ${dim}`}>Step {label}</p>
      <div className="mt-2 flex flex-col gap-1.5 text-[13px] leading-5">
        {metric.series.map((s, i) => {
          const value = values[i];
          return (
            <div key={s.key} className="flex items-center gap-2">
              <Swatch color={SERIES_COLOR[i]} />
              <span className={`flex-1 pr-4 ${dim}`}>{s.label}</span>
              <span className={strong}>{typeof value === "number" ? metric.format(value) : "-"}</span>
            </div>
          );
        })}
        {metric.stacked && (
          <div className="flex items-center gap-2 border-t border-[color-mix(in_srgb,var(--inverse-fg)_18%,transparent)] pt-1.5">
            <span className={`flex-1 ${dim}`}>Whole step</span>
            <span className={strong}>{metric.format(total)}</span>
          </div>
        )}
      </div>
    </div>
  );
}

/** Round step numbers for a long run; every step for a short one. */
function stepTicks(steps: number[]): number[] {
  if (steps.length <= 20) return steps;
  const every = steps.length <= 50 ? 5 : steps.length <= 120 ? 10 : 50;
  return steps.filter((s) => s === steps[0] || s % every === 0);
}

/** Gridlines for a duration: the smallest round interval that needs five lines or fewer. */
function timeTicks(metric: Metric): number[] {
  const peak = Math.max(
    ...metric.rows.map((r) => metric.series.reduce((sum, s) => sum + (r[s.key] ?? 0), 0)),
  );
  const every = [10, 30, 60, 120, 300, 600, 1800, 3600].find((s) => peak / s <= 5) ?? 7200;
  return Array.from({ length: Math.ceil(peak / every) + 1 }, (_, i) => i * every);
}

function MetricChart({ metric }: { metric: Metric }) {
  const reduce = useReducedMotion();
  const zero = isAllZero(metric);
  const config = Object.fromEntries(
    metric.series.map((s, i) => [s.key, { label: s.label, color: SERIES_COLOR[i] }]),
  ) satisfies ChartConfig;
  // Draw in once per metric; without this, every resize would erase the lines and draw them again.
  const [drawn, setDrawn] = React.useState(false);
  const motionProps = {
    isAnimationActive: !reduce && !drawn,
    animationDuration: 450,
    animationEasing: "ease-out" as const,
    onAnimationEnd: () => setDrawn(true),
  };
  const [subject, context] = metric.series;
  const dots = metric.rows.length <= 40;
  const first = metric.rows[0]?.step;
  const last = metric.rows.at(-1)?.step;
  const yTicks = metric.seconds ? timeTicks(metric) : undefined;
  return (
    <ChartContainer
      config={config}
      className="aspect-auto h-[260px] w-full rounded-[12px] has-[svg:focus-visible]:ring-2 has-[svg:focus-visible]:ring-[var(--select)] sm:h-[300px]"
      role="group"
      aria-label={`${metric.label} by step, step ${first} to ${last}. Arrow keys read each step; the step log below lists every value.`}
    >
      <ComposedChart data={metric.rows} margin={{ left: 0, right: 10, top: 10, bottom: 0 }} accessibilityLayer>
        <CartesianGrid vertical={false} stroke="var(--border-soft)" />
        <XAxis
          dataKey="step"
          tickLine={false}
          axisLine={false}
          tickMargin={10}
          minTickGap={24}
          ticks={stepTicks(metric.rows.map((r) => r.step ?? 0))}
          interval="equidistantPreserveStart"
          tick={{ fill: "var(--fg-muted)", fontSize: 12 }}
        />
        <YAxis
          width={52}
          tickLine={false}
          axisLine={false}
          tickMargin={8}
          tickCount={5}
          tickFormatter={metric.axis}
          // A flat zero still needs a scale, or the axis collapses.
          domain={[0, yTicks?.at(-1) ?? metric.max ?? (zero ? 0.01 : "auto")]}
          ticks={yTicks}
          tick={{ fill: "var(--fg-muted)", fontSize: 12 }}
        />
        <ChartTooltip
          cursor={metric.stacked ? { fill: "color-mix(in srgb, var(--fg) 5%, transparent)" } : { stroke: "var(--track-strong)", strokeWidth: 1 }}
          content={({ active, label, payload }) => (
            <ChartTip active={active} label={label} payload={payload} metric={metric} />
          )}
        />
        {metric.stacked
          ? metric.series.map((s, i) => (
              <Bar
                key={s.key}
                dataKey={s.key}
                stackId="total"
                fill={SERIES_COLOR[i]}
                stroke="var(--surface)"
                strokeWidth={1}
                maxBarSize={22}
                radius={i === metric.series.length - 1 ? [4, 4, 0, 0] : 0}
                {...motionProps}
              />
            ))
          : null}
        {!metric.stacked && !context && (
          <Area
            dataKey={subject.key}
            type="linear"
            stroke="none"
            fill={SERIES_COLOR[0]}
            fillOpacity={0.1}
            activeDot={false}
            tooltipType="none"
            {...motionProps}
          />
        )}
        {!metric.stacked && context && (
          <Line
            dataKey={context.key}
            type="linear"
            stroke={SERIES_COLOR[1]}
            strokeWidth={2}
            strokeLinejoin="round"
            strokeLinecap="round"
            dot={false}
            activeDot={{ r: 4, fill: SERIES_COLOR[1], stroke: "var(--surface)", strokeWidth: 2 }}
            {...motionProps}
          />
        )}
        {!metric.stacked && (
          <Line
            dataKey={subject.key}
            type="linear"
            stroke={SERIES_COLOR[0]}
            strokeWidth={2}
            strokeLinejoin="round"
            strokeLinecap="round"
            dot={dots ? { r: 4, fill: SERIES_COLOR[0], stroke: "var(--surface)", strokeWidth: 2 } : false}
            activeDot={{ r: 5, fill: SERIES_COLOR[0], stroke: "var(--surface)", strokeWidth: 2 }}
            {...motionProps}
          />
        )}
      </ComposedChart>
    </ChartContainer>
  );
}

export function TelemetryPanel({ version, versions }: { version: VersionData; versions: VersionData[] }) {
  const [picked, setPicked] = React.useState("reward");
  const kind = kindOf(version);
  const metrics = React.useMemo(() => {
    if (kind === "rl") return rlMetrics(version.rl_steps ?? []);
    return sftMetrics(
      version,
      versions.find((v) => v.id !== version.id && kindOf(v) === "sft"),
    );
  }, [kind, version, versions]);

  // Runs share metric names, so a pick carries over; where it doesn't exist, start at the first.
  const metric = metrics.find((m) => m.id === picked) ?? metrics[0];
  const latest = latestOf(metric);

  if (!latest) {
    return (
      <Panel className="flex justify-center py-14">
        <EmptyState
          title="Waiting for the first step"
          description={`${version.label} hasn't finished a step yet. Its telemetry appears here as soon as it does.`}
        />
      </Panel>
    );
  }

  const items = metrics.map((m) => {
    const now = latestOf(m);
    return { value: m.id, label: m.label, count: now ? m.format(now.value) : undefined };
  });

  return (
    <Panel className="grid gap-5 lg:grid-cols-[232px_minmax(0,1fr)] lg:gap-8">
      <Tabs
        className="hidden lg:flex"
        variant="vertical"
        label="Metric"
        items={items}
        value={metric.id}
        onValueChange={setPicked}
      />
      <Tabs
        className="lg:hidden"
        variant="pill"
        size="sm"
        label="Metric"
        items={items.map(({ value, label }) => ({ value, label }))}
        value={metric.id}
        onValueChange={setPicked}
      />
      <div className="flex min-w-0 flex-col gap-4">
        <div className="flex flex-wrap items-start justify-between gap-x-6 gap-y-3">
          <div className="min-w-0">
            <h3 className="text-[15px] font-medium leading-5 text-fg">{metric.label}</h3>
            <p className="mt-0.5 max-w-[60ch] text-pretty text-[13px] leading-5 text-fg-muted">
              {metric.note}
              {isAllZero(metric) && ` Zero at all ${metric.rows.length} recorded steps.`}
            </p>
          </div>
          <p className="text-[13px] leading-5 text-fg-muted">
            Step {latest.step}{" "}
            <span className="ml-1 text-[20px] font-medium leading-7 tracking-[-0.015em] text-fg">
              {metric.format(latest.value)}
            </span>
          </p>
        </div>
        {metric.series.length > 1 && (
          <ul className="flex flex-wrap gap-x-4 gap-y-1 text-[13px] leading-5 text-fg-muted">
            {metric.series.map((s, i) => (
              <li key={s.key} className="flex items-center gap-1.5">
                <Swatch color={SERIES_COLOR[i]} />
                {s.label}
              </li>
            ))}
          </ul>
        )}
        <MetricChart key={`${version.id}-${metric.id}`} metric={metric} />
      </div>
    </Panel>
  );
}
