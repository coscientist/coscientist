"use client";

import * as React from "react";
import { Latex } from "@/components/math";
import { Badge } from "@/components/uistacks/badge";

export const FOCUS_RING =
  "outline-none focus-visible:ring-2 focus-visible:ring-[var(--select)] focus-visible:ring-offset-2 focus-visible:ring-offset-[var(--bg)]";

/** A titled region of the page: heading and one line of context, with its controls on the right. */
export function Section({
  title,
  note,
  action,
  children,
}: {
  title: string;
  note?: React.ReactNode;
  action?: React.ReactNode;
  children: React.ReactNode;
}) {
  const id = React.useId();
  return (
    <section aria-labelledby={id} className="flex flex-col gap-4">
      <div className="flex flex-wrap items-end justify-between gap-x-6 gap-y-3">
        <div className="min-w-0 max-w-[68ch]">
          <h2 id={id} className="text-[20px] font-medium leading-7 tracking-[-0.015em] text-fg">
            {title}
          </h2>
          {note && <p className="mt-0.5 text-pretty text-[14px] leading-[22px] text-fg-muted">{note}</p>}
        </div>
        {action}
      </div>
      {children}
    </section>
  );
}

/** The UI Stacks card surface. */
export function Panel({ className = "", ...rest }: React.ComponentProps<"div">) {
  return (
    <div
      {...rest}
      className={`min-w-0 rounded-[20px] bg-surface p-5 shadow-[var(--shadow-card)] ${className}`}
    />
  );
}

export function PanelTitle({ children, note }: { children: React.ReactNode; note?: React.ReactNode }) {
  return (
    <div>
      <h3 className="text-[15px] font-medium leading-5 text-fg">{children}</h3>
      {note && <p className="mt-0.5 text-pretty text-[13px] leading-5 text-fg-muted">{note}</p>}
    </div>
  );
}

export type Outcome = "proved" | "disproved";

export function outcomeOf(raw: string): Outcome {
  return raw.toUpperCase() === "DISPROVED" ? "disproved" : "proved";
}

/** One colour per outcome across the page. A disproof is a verified result too, so neither is red. */
export const OUTCOME: Record<Outcome, { label: string; tex: string; color: string }> = {
  proved: { label: "Proved", tex: "\\vdash \\varphi", color: "var(--chart-1)" },
  disproved: { label: "Disproved", tex: "\\vdash \\neg\\varphi", color: "var(--chart-2)" },
};

/** The outcome in Lean's own notation: a proof of the statement, or a proof of its negation. */
export function OutcomeBadge({ outcome }: { outcome: Outcome }) {
  const o = OUTCOME[outcome];
  return (
    <Badge
      size="lg"
      icon={<Latex tex={o.tex} className="text-[11px] leading-none" />}
      style={
        {
          "--tone-soft": `color-mix(in srgb, ${o.color} 12%, transparent)`,
          "--tone-text": `color-mix(in srgb, ${o.color} 45%, var(--fg))`,
        } as React.CSSProperties
      }
    >
      {o.label}
    </Badge>
  );
}

export function Swatch({ color }: { color: string }) {
  return <span aria-hidden className="size-2 shrink-0 rounded-full" style={{ background: color }} />;
}

/** A label and value row; numbers line up on the right. */
export function Fact({ label, note, children }: { label: string; note?: string; children: React.ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-4 py-2">
      <dt className="min-w-0 text-[13px] leading-5 text-fg-muted">
        {label}
        {note && <span className="block text-[12px] leading-4 text-fg-subtle">{note}</span>}
      </dt>
      <dd className="shrink-0 text-right text-[13px] font-medium leading-5 tabular-nums text-fg">{children}</dd>
    </div>
  );
}
