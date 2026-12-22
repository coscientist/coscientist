"use client";

import * as React from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  XAxis,
  YAxis,
} from "recharts";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent } from "@/components/ui/card";
import {
  ChartContainer,
  ChartLegend,
  ChartLegendContent,
  ChartTooltip,
  ChartTooltipContent,
  type ChartConfig,
} from "@/components/ui/chart";
import { Progress } from "@/components/ui/progress";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";

import { Latex } from "@/components/math";
import { leanToLatex } from "@/lib/latex";
import type { SitePayload } from "@/lib/telemetry";

function fmtDur(seconds: number | undefined): string {
  const s = Math.max(0, Math.round(seconds || 0));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${String(s % 60).padStart(2, "0")}s`;
  return `${Math.floor(m / 60)}h ${String(m % 60).padStart(2, "0")}m`;
}

function fmtCompact(n: number | undefined): string {
  if (typeof n !== "number") return "-";
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}k`;
  return String(n);
}

function fmtPct(v: number | undefined): string {
  if (typeof v !== "number") return "-";
  return `${(v * 100).toFixed(1)}%`;
}

function fmtNum(v: number | null | undefined, digits = 4): string {
  if (typeof v !== "number") return "-";
  return v.toFixed(digits);
}

function fmtOutcome(outcome: string): string {
  const upper = outcome.toUpperCase();
  if (upper === "PROVED") return "Proved";
  if (upper === "DISPROVED") return "Disproved";
  return outcome.charAt(0).toUpperCase() + outcome.slice(1).toLowerCase();
}

const OUTCOME_SUCCESS_BADGE_CLASS =
  "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300";

const rewardChartConfig = {
  raw_reward: { label: "Raw Reward", color: "var(--chart-1)" },
  filtered_reward: { label: "Group Reward", color: "var(--chart-2)" },
} satisfies ChartConfig;

const policyChartConfig = {
  grad_norm: { label: "Grad Norm", color: "var(--chart-1)" },
  ppo_clip_frac: { label: "PPO Clip", color: "var(--chart-3)" },
  ppo_kl: { label: "PPO KL", color: "var(--chart-4)" },
} satisfies ChartConfig;

const tokenChartConfig = {
  completion_tokens_mean: { label: "Mean Tokens", color: "var(--chart-1)" },
  trainable_tokens_min: { label: "Min Tokens", color: "var(--chart-2)" },
} satisfies ChartConfig;

const timingChartConfig = {
  step_time_s: { label: "Step Time (s)", color: "var(--chart-1)" },
  train_time_s: { label: "Train Time (s)", color: "var(--chart-2)" },
  train_tokens_per_s: { label: "Tokens / s", color: "var(--chart-3)" },
} satisfies ChartConfig;

const benchChartConfig = {
  solve_rate: { label: "Solved", color: "var(--chart-1)" },
  proved_rate: { label: "Proved", color: "var(--chart-2)" },
  disproved_rate: { label: "Disproved", color: "var(--chart-3)" },
} satisfies ChartConfig;

const sftChartConfig = {
  v1: { label: "v1 Loss", color: "var(--chart-1)" },
  v2: { label: "v2 Loss", color: "var(--chart-2)" },
} satisfies ChartConfig;

export function Dashboard({ initialData }: { initialData: SitePayload }) {
  const [data, setData] = React.useState<SitePayload>(initialData);
  const [nowSec, setNowSec] = React.useState<number>(() => Date.now() / 1000);

  React.useEffect(() => {
    const tick = setInterval(() => setNowSec(Date.now() / 1000), 1000);
    const poll = setInterval(async () => {
      try {
        const res = await fetch("/status.json", { cache: "no-store" });
        if (res.ok) {
          const fresh = (await res.json()) as SitePayload;
          setData(fresh);
        }
      } catch {
        // ignore transient poll errors
      }
    }, 30000);
    return () => {
      clearInterval(tick);
      clearInterval(poll);
    };
  }, []);

  const versions = data.versions || [];
  const rlVersions = versions.filter((v) => v.rl_steps);
  const activeRL = rlVersions.find((v) => v.running) || rlVersions[0];
  const rlSteps = activeRL?.rl_steps || [];
  const lastRL = rlSteps[rlSteps.length - 1];
  const progressPct =
    activeRL && activeRL.total_steps > 0
      ? Math.min(100, Math.round((activeRL.done_steps / activeRL.total_steps) * 100))
      : 0;
  const elapsedSec =
    activeRL && activeRL.running && typeof activeRL.started_at === "number"
      ? nowSec - activeRL.started_at
      : activeRL?.elapsed_s || 0;

  const evalRows = [...versions]
    .reverse()
    .filter((v) => v.eval)
    .map((v) => ({
      label: v.label,
      solve_rate: Number(((v.eval?.solve_rate || 0) * 100).toFixed(1)),
      proved_rate: Number(((v.eval?.proved_rate || 0) * 100).toFixed(1)),
      disproved_rate: Number(((v.eval?.disproved_rate || 0) * 100).toFixed(1)),
    }));

  const sftV1 = versions.find((v) => v.id === "v1")?.sft_steps || [];
  const sftV2 = versions.find((v) => v.id === "v2")?.sft_steps || [];
  const maxSftStep = Math.max(sftV1.length, sftV2.length);
  const sftMerged = Array.from({ length: maxSftStep }, (_, i) => {
    const step = i + 1;
    const p1 = sftV1.find((p) => p.step === step);
    const p2 = sftV2.find((p) => p.step === step);
    return {
      step,
      v1: p1?.loss ?? null,
      v2: p2?.loss ?? null,
    };
  });

  const domains = activeRL?.domain_share || [];
  const maxDom = domains.length ? Math.max(...domains.map((d) => d.count)) : 1;
  const producer = activeRL?.producer || {};

  return (
    <main className="mx-auto w-full max-w-6xl space-y-4 p-4 sm:p-6">
      {activeRL && (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
          <Card size="sm">
            <CardContent className="space-y-2">
              <div className="text-xs text-muted-foreground">Step</div>
              <div className="text-2xl font-semibold tabular-nums">
                {activeRL.done_steps}/{activeRL.total_steps}
              </div>
              <Progress value={progressPct} />
            </CardContent>
          </Card>
          <Card size="sm">
            <CardContent className="space-y-1">
              <div className="text-xs text-muted-foreground">Raw Reward</div>
              <div className="text-2xl font-semibold tabular-nums">
                {fmtNum(lastRL?.raw_reward)}
              </div>
              <div className="text-xs text-muted-foreground tabular-nums">
                Group {fmtNum(lastRL?.filtered_reward)}
              </div>
            </CardContent>
          </Card>
          <Card size="sm">
            <CardContent className="space-y-1">
              <div className="text-xs text-muted-foreground">Verified Wins</div>
              <div className="text-2xl font-semibold tabular-nums">
                {activeRL.totals.verified_wins ?? 0}
              </div>
              <div className="text-xs text-muted-foreground tabular-nums">
                {activeRL.totals.proved_wins ?? 0} Proved, {activeRL.totals.disproved_wins ?? 0} Disproved
              </div>
            </CardContent>
          </Card>
          <Card size="sm">
            <CardContent className="space-y-1">
              <div className="text-xs text-muted-foreground">Trained Tokens</div>
              <div className="text-2xl font-semibold tabular-nums">
                {fmtCompact(activeRL.totals.trained_tokens)}
              </div>
              <div className="text-xs text-muted-foreground tabular-nums">
                {activeRL.totals.raw_samples ?? 0} Rollouts
              </div>
            </CardContent>
          </Card>
          <Card size="sm">
            <CardContent className="space-y-1">
              <div className="text-xs text-muted-foreground">Truncation</div>
              <div className="text-2xl font-semibold tabular-nums">
                {fmtPct(lastRL?.truncated_ratio)}
              </div>
              <div className="text-xs text-muted-foreground tabular-nums">
                Mean {fmtCompact(lastRL?.completion_tokens_mean)} Tokens
              </div>
            </CardContent>
          </Card>
          <Card size="sm">
            <CardContent className="space-y-1">
              <div className="text-xs text-muted-foreground">Elapsed</div>
              <div className="text-2xl font-semibold tabular-nums">
                {fmtDur(elapsedSec)}
              </div>
              <div className="text-xs text-muted-foreground tabular-nums">
                Avg Step {fmtDur(activeRL.totals.avg_step_s)}
              </div>
            </CardContent>
          </Card>
        </div>
      )}

      {rlSteps.length > 0 && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <Card size="sm">
            <CardContent>
              <ChartContainer config={rewardChartConfig} className="h-[210px] w-full">
                <LineChart data={rlSteps} margin={{ left: 4, right: 12, top: 8, bottom: 0 }}>
                  <CartesianGrid vertical={false} />
                  <XAxis dataKey="step" tickLine={false} axisLine={false} tickMargin={8} />
                  <YAxis domain={[0, 1]} tickLine={false} axisLine={false} width={38} />
                  <ChartTooltip content={<ChartTooltipContent />} />
                  <ChartLegend content={<ChartLegendContent />} />
                  <Line dataKey="raw_reward" type="monotone" stroke="var(--color-raw_reward)" strokeWidth={2} dot />
                  <Line dataKey="filtered_reward" type="monotone" stroke="var(--color-filtered_reward)" strokeWidth={2} strokeDasharray="4 4" dot />
                </LineChart>
              </ChartContainer>
            </CardContent>
          </Card>

          <Card size="sm">
            <CardContent>
              <ChartContainer config={policyChartConfig} className="h-[210px] w-full">
                <LineChart data={rlSteps} margin={{ left: 4, right: 12, top: 8, bottom: 0 }}>
                  <CartesianGrid vertical={false} />
                  <XAxis dataKey="step" tickLine={false} axisLine={false} tickMargin={8} />
                  <YAxis tickLine={false} axisLine={false} width={44} />
                  <ChartTooltip content={<ChartTooltipContent />} />
                  <ChartLegend content={<ChartLegendContent />} />
                  <Line dataKey="grad_norm" type="monotone" stroke="var(--color-grad_norm)" strokeWidth={2} dot />
                  <Line dataKey="ppo_clip_frac" type="monotone" stroke="var(--color-ppo_clip_frac)" strokeWidth={2} dot />
                  <Line dataKey="ppo_kl" type="monotone" stroke="var(--color-ppo_kl)" strokeWidth={2} dot />
                </LineChart>
              </ChartContainer>
            </CardContent>
          </Card>

          <Card size="sm">
            <CardContent>
              <ChartContainer config={tokenChartConfig} className="h-[210px] w-full">
                <LineChart data={rlSteps} margin={{ left: 4, right: 12, top: 8, bottom: 0 }}>
                  <CartesianGrid vertical={false} />
                  <XAxis dataKey="step" tickLine={false} axisLine={false} tickMargin={8} />
                  <YAxis tickLine={false} axisLine={false} width={44} />
                  <ChartTooltip content={<ChartTooltipContent />} />
                  <ChartLegend content={<ChartLegendContent />} />
                  <Line dataKey="completion_tokens_mean" type="monotone" stroke="var(--color-completion_tokens_mean)" strokeWidth={2} dot />
                  <Line dataKey="trainable_tokens_min" type="monotone" stroke="var(--color-trainable_tokens_min)" strokeWidth={2} strokeDasharray="4 4" dot />
                </LineChart>
              </ChartContainer>
            </CardContent>
          </Card>

          <Card size="sm">
            <CardContent>
              <ChartContainer config={timingChartConfig} className="h-[210px] w-full">
                <LineChart data={rlSteps} margin={{ left: 4, right: 12, top: 8, bottom: 0 }}>
                  <CartesianGrid vertical={false} />
                  <XAxis dataKey="step" tickLine={false} axisLine={false} tickMargin={8} />
                  <YAxis tickLine={false} axisLine={false} width={44} />
                  <ChartTooltip content={<ChartTooltipContent />} />
                  <ChartLegend content={<ChartLegendContent />} />
                  <Line dataKey="step_time_s" type="monotone" stroke="var(--color-step_time_s)" strokeWidth={2} dot />
                  <Line dataKey="train_time_s" type="monotone" stroke="var(--color-train_time_s)" strokeWidth={2} strokeDasharray="4 4" dot />
                  <Line dataKey="train_tokens_per_s" type="monotone" stroke="var(--color-train_tokens_per_s)" strokeWidth={2} dot />
                </LineChart>
              </ChartContainer>
            </CardContent>
          </Card>
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {evalRows.length > 0 && (
          <Card size="sm">
            <CardContent>
              <ChartContainer config={benchChartConfig} className="h-[210px] w-full">
                <LineChart data={evalRows} margin={{ left: 4, right: 12, top: 8, bottom: 0 }}>
                  <CartesianGrid vertical={false} />
                  <XAxis dataKey="label" tickLine={false} axisLine={false} tickMargin={8} />
                  <YAxis domain={[0, 100]} tickLine={false} axisLine={false} width={38} />
                  <ChartTooltip content={<ChartTooltipContent />} />
                  <ChartLegend content={<ChartLegendContent />} />
                  <Line dataKey="solve_rate" type="monotone" stroke="var(--color-solve_rate)" strokeWidth={2} dot />
                  <Line dataKey="proved_rate" type="monotone" stroke="var(--color-proved_rate)" strokeWidth={2} dot />
                  <Line dataKey="disproved_rate" type="monotone" stroke="var(--color-disproved_rate)" strokeWidth={2} dot />
                </LineChart>
              </ChartContainer>
            </CardContent>
          </Card>
        )}

        {sftMerged.length > 0 && (
          <Card size="sm">
            <CardContent>
              <ChartContainer config={sftChartConfig} className="h-[210px] w-full">
                <LineChart data={sftMerged} margin={{ left: 4, right: 12, top: 8, bottom: 0 }}>
                  <CartesianGrid vertical={false} />
                  <XAxis dataKey="step" tickLine={false} axisLine={false} tickMargin={8} />
                  <YAxis tickLine={false} axisLine={false} width={38} />
                  <ChartTooltip content={<ChartTooltipContent />} />
                  <ChartLegend content={<ChartLegendContent />} />
                  <Line dataKey="v1" type="monotone" stroke="var(--color-v1)" strokeWidth={2} dot={false} connectNulls />
                  <Line dataKey="v2" type="monotone" stroke="var(--color-v2)" strokeWidth={2} dot={false} connectNulls />
                </LineChart>
              </ChartContainer>
            </CardContent>
          </Card>
        )}
      </div>

      <Card size="sm">
        <CardContent>
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Version</TableHead>
                <TableHead>Method</TableHead>
                <TableHead className="text-right">Steps</TableHead>
                <TableHead className="text-right">Solved</TableHead>
                <TableHead className="text-right">Proved</TableHead>
                <TableHead className="text-right">Disproved</TableHead>
                <TableHead className="text-right">Mathlib-5</TableHead>
                <TableHead className="text-right">Sycophancy</TableHead>
                <TableHead className="text-right">Malformed</TableHead>
                <TableHead className="text-right">Avg Tokens</TableHead>
                <TableHead className="text-right">Avg Wall</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {versions.map((v) => {
                const e = v.eval;
                return (
                  <TableRow key={v.id}>
                    <TableCell className="font-medium">{v.label}</TableCell>
                    <TableCell className="text-muted-foreground">{v.method}</TableCell>
                    <TableCell className="text-right tabular-nums">
                      {v.total_steps > 0 ? `${v.done_steps}/${v.total_steps}` : "0"}
                    </TableCell>
                    <TableCell className="text-right font-medium tabular-nums">
                      {e ? `${e.solved}/${e.n} (${fmtPct(e.solve_rate)})` : "-"}
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      {e ? `${e.proved_ok}/${e.proved_n}` : "-"}
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      {e ? `${e.disproved_ok}/${e.disproved_n}` : "-"}
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      {e ? `${e.mathlib5_ok}/${e.mathlib5_n}` : "-"}
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      {e ? String(e.sycophancy) : "-"}
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      {e ? `${e.malformed_turns}/${e.total_turns}` : "-"}
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      {e ? fmtCompact(e.avg_tokens) : "-"}
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      {e ? `${e.avg_wall_s}s` : "-"}
                    </TableCell>
                  </TableRow>
                );
              })}
            </TableBody>
          </Table>
        </CardContent>
      </Card>

      {rlSteps.length > 0 && (
        <Card size="sm">
          <CardContent>
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Step</TableHead>
                  <TableHead className="text-right">Raw</TableHead>
                  <TableHead className="text-right">Group</TableHead>
                  <TableHead className="text-right">Filter</TableHead>
                  <TableHead className="text-right">Truncated</TableHead>
                  <TableHead className="text-right">Avg Tokens</TableHead>
                  <TableHead className="text-right">Trained</TableHead>
                  <TableHead className="text-right">Grad</TableHead>
                  <TableHead className="text-right">KL</TableHead>
                  <TableHead className="text-right">Clip</TableHead>
                  <TableHead className="text-right">K3</TableHead>
                  <TableHead className="text-right">Time</TableHead>
                  <TableHead className="text-right">Latency</TableHead>
                  <TableHead className="text-right">Cache</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {rlSteps.map((s) => (
                  <TableRow key={s.step}>
                    <TableCell className="font-medium tabular-nums">{s.step}</TableCell>
                    <TableCell className="text-right font-medium tabular-nums">{fmtNum(s.raw_reward)}</TableCell>
                    <TableCell className="text-right tabular-nums">{fmtNum(s.filtered_reward)}</TableCell>
                    <TableCell className="text-right tabular-nums">{fmtPct(s.filter_ratio)}</TableCell>
                    <TableCell className="text-right tabular-nums">{fmtPct(s.truncated_ratio)}</TableCell>
                    <TableCell className="text-right tabular-nums">{fmtCompact(s.completion_tokens_mean)}</TableCell>
                    <TableCell className="text-right tabular-nums">{fmtCompact(s.target_tokens)}</TableCell>
                    <TableCell className="text-right tabular-nums">{fmtNum(s.grad_norm, 4)}</TableCell>
                    <TableCell className="text-right tabular-nums">{fmtNum(s.ppo_kl, 4)}</TableCell>
                    <TableCell className="text-right tabular-nums">{fmtPct(s.ppo_clip_frac)}</TableCell>
                    <TableCell className="text-right tabular-nums">{fmtNum(s.inference_k3, 4)}</TableCell>
                    <TableCell className="text-right tabular-nums">{fmtDur(s.step_time_s)}</TableCell>
                    <TableCell className="text-right tabular-nums">{s.sampler_latency_mean_s}s</TableCell>
                    <TableCell className="text-right tabular-nums">{fmtPct(s.prompt_cache_hit_ratio)}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </CardContent>
        </Card>
      )}

      {activeRL && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <Card size="sm">
            <CardContent>
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Metric</TableHead>
                    <TableHead className="text-right">Value</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  <TableRow>
                    <TableCell className="text-muted-foreground">Phase</TableCell>
                    <TableCell className="text-right">{activeRL.live_phase || "-"}</TableCell>
                  </TableRow>
                  <TableRow>
                    <TableCell className="text-muted-foreground">Policy Version</TableCell>
                    <TableCell className="text-right tabular-nums">v{producer.published_version ?? activeRL.done_steps}</TableCell>
                  </TableRow>
                  <TableRow>
                    <TableCell className="text-muted-foreground">In Flight</TableCell>
                    <TableCell className="text-right tabular-nums">{producer.in_flight_samples ?? 0}</TableCell>
                  </TableRow>
                  <TableRow>
                    <TableCell className="text-muted-foreground">Buffered Groups</TableCell>
                    <TableCell className="text-right tabular-nums">{producer.buffered_groups ?? 0}</TableCell>
                  </TableRow>
                  <TableRow>
                    <TableCell className="text-muted-foreground">Rows Submitted</TableCell>
                    <TableCell className="text-right tabular-nums">{producer.rows_submitted ?? 0}</TableCell>
                  </TableRow>
                  <TableRow>
                    <TableCell className="text-muted-foreground">Rows Completed</TableCell>
                    <TableCell className="text-right tabular-nums">{producer.rows_completed ?? 0}</TableCell>
                  </TableRow>
                  <TableRow>
                    <TableCell className="text-muted-foreground">Rows Filtered</TableCell>
                    <TableCell className="text-right tabular-nums">{producer.rows_rejected ?? 0}</TableCell>
                  </TableRow>
                  <TableRow>
                    <TableCell className="text-muted-foreground">Sampler Errors</TableCell>
                    <TableCell className="text-right tabular-nums">{lastRL?.sampler_errors ?? 0}</TableCell>
                  </TableRow>
                </TableBody>
              </Table>
            </CardContent>
          </Card>

          <Card size="sm">
            <CardContent>
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Domain</TableHead>
                    <TableHead>Share</TableHead>
                    <TableHead className="text-right">Wins</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {domains.map((d) => (
                    <TableRow key={d.domain}>
                      <TableCell>{d.domain}</TableCell>
                      <TableCell className="w-1/2">
                        <Progress value={Math.round((d.count / maxDom) * 100)} />
                      </TableCell>
                      <TableCell className="text-right tabular-nums">{d.count}</TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </CardContent>
          </Card>
        </div>
      )}

      {activeRL?.recent_wins && activeRL.recent_wins.length > 0 && (
        <Card size="sm">
          <CardContent>
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Outcome</TableHead>
                  <TableHead>Domain</TableHead>
                  <TableHead>Statement</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {activeRL.recent_wins.map((w, idx) => (
                  <TableRow key={idx}>
                    <TableCell>
                      <Badge variant="outline" className={OUTCOME_SUCCESS_BADGE_CLASS}>
                        {fmtOutcome(w.outcome)}
                      </Badge>
                    </TableCell>
                    <TableCell className="text-muted-foreground">{w.domain}</TableCell>
                    <TableCell className="max-w-0 w-full overflow-x-auto whitespace-nowrap">
                      <Latex
                        tex={w.latex ?? leanToLatex(w.statement)}
                        title={w.statement}
                        className="text-sm"
                      />
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </CardContent>
        </Card>
      )}
    </main>
  );
}
