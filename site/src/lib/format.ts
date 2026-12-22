/** Number and time formatting shared by the dashboard. A missing value reads "-". */

export function fmtDur(seconds: number | null | undefined): string {
  const s = Math.max(0, Math.round(seconds || 0));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${String(s % 60).padStart(2, "0")}s`;
  return `${Math.floor(m / 60)}h ${String(m % 60).padStart(2, "0")}m`;
}

export function fmtAgo(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return "just now";
  const m = Math.floor(s / 60);
  if (m < 60) return `${m} min ago`;
  const h = Math.floor(m / 60);
  if (h < 48) return `${h} h ago`;
  return `${Math.floor(h / 24)} days ago`;
}

export function fmtCompact(n: number | null | undefined): string {
  if (typeof n !== "number") return "-";
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}k`;
  return String(Math.round(n));
}

export function fmtInt(n: number | null | undefined): string {
  if (typeof n !== "number") return "-";
  return Math.round(n).toLocaleString("en-US");
}

/** Takes a fraction: 0.875 reads "87.5%". */
export function fmtPct(v: number | null | undefined, digits = 1): string {
  if (typeof v !== "number") return "-";
  if (v === 0) return "0%";
  return `${(v * 100).toFixed(digits)}%`;
}

export function fmtNum(v: number | null | undefined, digits = 4): string {
  if (typeof v !== "number") return "-";
  if (v === 0) return "0"; // An exact zero, not a small number rounded away.
  return v.toFixed(digits);
}

/** Axis ticks: the shortest honest form of a small number. */
export function fmtTick(v: number): string {
  return String(Number(v.toPrecision(3)));
}
