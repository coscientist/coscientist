"use client";

import * as React from "react";
import { MotionConfig } from "motion/react";
import { Benchmark } from "@/components/dashboard/benchmark";
import { FOCUS_RING, Section } from "@/components/dashboard/primitives";
import { RunHeader, RunStats } from "@/components/dashboard/run-overview";
import { StepLog } from "@/components/dashboard/step-log";
import { TelemetryPanel } from "@/components/dashboard/telemetry-panel";
import { VerifiedFeed } from "@/components/dashboard/verified-feed";
import { Latex } from "@/components/math";
import { EmptyState } from "@/components/uistacks/empty-state";
import { Tabs } from "@/components/uistacks/tabs";
import { ThemeToggle } from "@/components/uistacks/theme-toggle";
import { useHashVersion, useNow, useTheme } from "@/lib/browser-state";
import { fmtAgo } from "@/lib/format";
import { kindOf } from "@/lib/metrics";
import type { SitePayload } from "@/lib/telemetry";

const POLL_MS = 30_000;

function UpdatedAgo({ at }: { at: number }) {
  const now = useNow(at);
  return (
    <time dateTime={new Date(at * 1000).toISOString()} className="text-[13px] leading-5 text-fg-muted">
      Updated {fmtAgo(now - at)}
    </time>
  );
}

function SiteHeader({ updatedAt }: { updatedAt: number }) {
  const [theme, setTheme] = useTheme();
  return (
    <header className="flex flex-col gap-6 pt-6 sm:pt-8">
      <div className="flex items-center justify-between gap-4">
        <span
          aria-hidden
          className="grid size-9 place-items-center rounded-[10px] bg-[var(--inverse)] text-[20px] text-[var(--inverse-fg)]"
        >
          <Latex tex="\vdash" />
        </span>
        <div className="flex items-center gap-4">
          <UpdatedAgo at={updatedAt} />
          <ThemeToggle value={theme} onValueChange={setTheme} />
        </div>
      </div>
      <div>
        <h1 className="text-[36px] font-medium leading-[1.1] tracking-[-0.03em] text-fg sm:text-[44px]">Coscientist 1</h1>
        <p className="mt-3 max-w-[60ch] text-pretty text-[16px] leading-[26px] text-fg-muted">
          Proves or disproves statements in mathematical analysis. Built on Inkling 2 Small, with every result checked by
          Lean 4.36.0.
        </p>
      </div>
    </header>
  );
}

export function Dashboard({ initialData }: { initialData: SitePayload }) {
  const [data, setData] = React.useState<SitePayload>(initialData);
  const [hash, select] = useHashVersion();

  React.useEffect(() => {
    const poll = setInterval(async () => {
      try {
        const res = await fetch("/status.json", { cache: "no-store" });
        if (res.ok) setData((await res.json()) as SitePayload);
      } catch {
        // Keep the last good payload; the header says how old it is.
      }
    }, POLL_MS);
    return () => clearInterval(poll);
  }, []);

  const versions = data.versions ?? [];
  const selected =
    versions.find((v) => v.id === hash) ??
    versions.find((v) => v.running) ??
    versions.find((v) => v.rl_steps) ??
    versions[0];

  return (
    <MotionConfig reducedMotion="user">
      <main className="mx-auto flex w-full max-w-[1200px] flex-col px-4 pb-16 sm:px-6 lg:px-8">
        <SiteHeader updatedAt={data.updated_at} />
        {selected ? (
          <>
            <nav
              aria-label="Versions"
              className="sticky top-0 z-30 -mx-4 mt-6 bg-[color-mix(in_srgb,var(--canvas)_88%,transparent)] px-4 py-3 backdrop-blur-md sm:-mx-6 sm:px-6 lg:-mx-8 lg:px-8"
            >
              <Tabs
                variant="pill"
                label="Version"
                value={selected.id}
                onValueChange={select}
                items={versions.map((v) => ({
                  value: v.id,
                  label: v.label,
                  icon: v.running ? <span title="Training now" className="size-2 rounded-full bg-success" /> : undefined,
                }))}
              />
              <span role="status" className="sr-only">
                Showing {selected.label}, {selected.method}
              </span>
            </nav>
            <div className="mt-1 flex flex-col gap-12">
              <div className="flex flex-col gap-4">
                <RunHeader version={selected} updatedAt={data.updated_at} />
                <RunStats key={kindOf(selected)} version={selected} />
              </div>
              {kindOf(selected) !== "base" && (
                <Section title="Training telemetry" note="Pick a metric to plot it across every step of the run.">
                  <TelemetryPanel version={selected} versions={versions} />
                </Section>
              )}
              <Benchmark versions={versions} selected={selected} onSelect={select} />
              <VerifiedFeed version={selected} versions={versions} onSelect={select} />
              <StepLog version={selected} />
            </div>
          </>
        ) : (
          <div className="flex justify-center py-24">
            <EmptyState
              title="No runs published yet"
              description="Telemetry appears here once the first version is published."
            />
          </div>
        )}
        <footer className="mt-16 flex flex-wrap gap-x-6 gap-y-2 border-t border-[var(--track)] pt-5 text-[13px] leading-5 text-fg-muted">
          <a href="/status.json" className={`rounded-[6px] py-1 underline-offset-4 hover:text-fg hover:underline ${FOCUS_RING}`}>
            Raw telemetry (JSON)
          </a>
          <a href="/.well-known/mcp.json" className={`rounded-[6px] py-1 underline-offset-4 hover:text-fg hover:underline ${FOCUS_RING}`}>
            MCP server
          </a>
        </footer>
      </main>
    </MotionConfig>
  );
}
