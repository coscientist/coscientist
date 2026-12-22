import type { RLStep, SFTStep, VersionData } from "@/lib/telemetry";
import { fmtCompact, fmtDur, fmtInt, fmtNum, fmtPct, fmtTick } from "@/lib/format";

export type VersionKind = "rl" | "sft" | "base";

/** RLVR runs carry `rl_steps` from the start; reference models carry no steps at all. */
export function kindOf(v: VersionData): VersionKind {
  if (v.rl_steps) return "rl";
  if (v.sft_steps?.length) return "sft";
  return "base";
}

export interface MetricSeries {
  key: string;
  label: string;
}

export interface Metric {
  id: string;
  label: string;
  /** One line under the title: what the lines are. */
  note: string;
  /** The first series is the subject; a second one is drawn in grey as context. */
  series: MetricSeries[];
  rows: Record<string, number | null>[];
  format: (v: number) => string;
  axis: (v: number) => string;
  /** Fixed top of the axis, for shares and rewards. */
  max?: number;
  /** Values are seconds, so gridlines land on whole minutes. */
  seconds?: boolean;
  /** Parts of one total, drawn as stacked columns. */
  stacked?: boolean;
}

type Row = Record<string, number | null>;
const num5 = (v: number) => fmtNum(v, 5);
const pct = (v: number) => fmtPct(v);
const pctAxis = (v: number) => fmtPct(v, v > 0 && v < 0.01 ? 1 : 0);
const minutes = (v: number) => (v === 0 ? "0" : v < 120 ? `${Math.round(v)}s` : `${Math.round(v / 60)}m`);

export function rlMetrics(steps: RLStep[]): Metric[] {
  const rows = steps as unknown as Row[];
  return [
    {
      id: "reward",
      label: "Reward",
      note: "Mean verified reward per step, over every rollout and over the groups kept for training.",
      series: [
        { key: "raw_reward", label: "All rollouts" },
        { key: "filtered_reward", label: "Kept groups" },
      ],
      rows,
      format: (v) => fmtNum(v),
      axis: fmtTick,
      max: 1,
    },
    {
      id: "grad",
      label: "Grad norm",
      note: "Gradient norm of each policy update.",
      series: [{ key: "grad_norm", label: "Grad norm" }],
      rows,
      format: num5,
      axis: fmtTick,
    },
    {
      id: "kl",
      label: "KL",
      note: "How far each update moved the policy from the one that wrote the rollouts.",
      series: [
        { key: "ppo_kl", label: "PPO KL" },
        { key: "inference_k3", label: "Inference K3" },
      ],
      rows,
      format: num5,
      axis: fmtTick,
    },
    {
      id: "clip",
      label: "Clip fraction",
      note: "Share of tokens where the PPO ratio hit its clip range.",
      series: [{ key: "ppo_clip_frac", label: "Clipped" }],
      rows,
      format: (v) => fmtPct(v, 2),
      axis: pctAxis,
    },
    {
      id: "length",
      label: "Completion length",
      note: "Tokens per completion: the mean, and the shortest one trained on.",
      series: [
        { key: "completion_tokens_mean", label: "Mean" },
        { key: "trainable_tokens_min", label: "Shortest" },
      ],
      rows,
      format: fmtInt,
      axis: fmtCompact,
    },
    {
      id: "filter",
      label: "Truncation",
      note: "Completions cut off at the token limit, next to rollouts dropped by the group filter.",
      series: [
        { key: "truncated_ratio", label: "Truncated" },
        { key: "filter_ratio", label: "Filtered out" },
      ],
      rows,
      format: pct,
      axis: pctAxis,
      max: 1,
    },
    {
      id: "time",
      label: "Step time",
      note: "Where each step went: training the policy, or waiting for rollouts and Lean.",
      series: [
        { key: "train_time_s", label: "Training" },
        { key: "wait_time_s", label: "Waiting" },
      ],
      rows,
      format: fmtDur,
      axis: minutes,
      seconds: true,
      stacked: true,
    },
    {
      id: "throughput",
      label: "Tokens per second",
      note: "Training throughput of each step.",
      series: [{ key: "train_tokens_per_s", label: "Tokens per second" }],
      rows,
      format: (v) => fmtNum(v, 1),
      axis: fmtCompact,
    },
    {
      id: "cache",
      label: "Prompt cache",
      note: "Share of prompt tokens served from the cache.",
      series: [{ key: "prompt_cache_hit_ratio", label: "Cache hits" }],
      rows,
      format: pct,
      axis: pctAxis,
    },
  ];
}

/** `other` is the second SFT run, drawn behind this one on the loss chart. */
export function sftMetrics(version: VersionData, other: VersionData | undefined): Metric[] {
  const steps = version.sft_steps ?? [];
  const otherSteps = other?.sft_steps ?? [];
  const rows = steps as unknown as Row[];
  const byStep = (list: SFTStep[]) => new Map(list.map((s) => [s.step, s.loss]));
  const mine = byStep(steps);
  const theirs = byStep(otherSteps);
  const last = Math.max(steps.at(-1)?.step ?? 0, otherSteps.at(-1)?.step ?? 0);
  const lossRows = Array.from({ length: last }, (_, i) => ({
    step: i + 1,
    loss: mine.get(i + 1) ?? null,
    other_loss: theirs.get(i + 1) ?? null,
  }));
  return [
    {
      id: "loss",
      label: "Loss",
      note: other
        ? `Training loss of ${version.label}, with ${other.label} behind it for comparison.`
        : "Training loss of each step.",
      series: [
        { key: "loss", label: version.label },
        ...(other ? [{ key: "other_loss", label: other.label }] : []),
      ],
      rows: lossRows,
      format: (v) => fmtNum(v),
      axis: fmtTick,
    },
    {
      id: "grad",
      label: "Grad norm",
      note: "Gradient norm of each update.",
      series: [{ key: "grad_norm", label: "Grad norm" }],
      rows,
      format: (v) => fmtNum(v),
      axis: fmtTick,
    },
    {
      id: "tokens",
      label: "Tokens",
      note: "Tokens trained on in each step.",
      series: [{ key: "tokens", label: "Tokens" }],
      rows,
      format: fmtInt,
      axis: fmtCompact,
    },
    {
      id: "time",
      label: "Step time",
      note: "Wall-clock time of each step.",
      series: [{ key: "step_s", label: "Step time" }],
      rows,
      format: (v) => `${v.toFixed(1)}s`,
      axis: minutes,
      seconds: true,
    },
  ];
}

/** The last recorded value of a metric's subject. */
export function latestOf(metric: Metric): { step: number; value: number } | null {
  const key = metric.series[0].key;
  for (let i = metric.rows.length - 1; i >= 0; i--) {
    const row = metric.rows[i];
    const value = metric.stacked
      ? metric.series.reduce((sum, s) => sum + (row[s.key] ?? 0), 0)
      : row[key];
    if (typeof value === "number") return { step: row.step ?? i + 1, value };
  }
  return null;
}

export function isAllZero(metric: Metric): boolean {
  return (
    metric.rows.length > 0 &&
    metric.rows.every((row) => metric.series.every((s) => !row[s.key]))
  );
}

/** Running total, so the last point equals the headline. */
export function cumulative(values: number[]): number[] {
  const out: number[] = [];
  for (const v of values) out.push((out.at(-1) ?? 0) + v);
  return out;
}
