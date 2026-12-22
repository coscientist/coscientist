import { readFileSync } from "node:fs";
import path from "node:path";

export interface RLStep {
  step: number;
  raw_reward: number;
  filtered_reward: number;
  raw_samples: number;
  filtered_samples: number;
  filter_ratio: number;
  truncated_ratio: number;
  completion_tokens_mean: number;
  trainable_tokens_min: number;
  trainable_tokens_max: number;
  target_tokens: number;
  grad_norm: number;
  ppo_kl: number;
  ppo_clip_frac: number;
  ppo_ratio_mean: number;
  inference_k3: number;
  step_time_s: number;
  train_time_s: number;
  wait_time_s: number;
  train_tokens_per_s: number;
  sampler_latency_mean_s: number;
  sampler_errors: number;
  prompt_cache_hit_ratio: number;
}

export interface SFTStep {
  step: number;
  loss: number | null;
  grad_norm: number | null;
  tokens: number;
  step_s: number;
}

export interface EvalSummary {
  n: number;
  solved: number;
  solve_rate: number;
  proved_ok: number;
  proved_n: number;
  proved_rate: number;
  disproved_ok: number;
  disproved_n: number;
  disproved_rate: number;
  mathlib5_ok: number;
  mathlib5_n: number;
  sycophancy: number;
  malformed_turns: number;
  total_turns: number;
  malformed_rate: number;
  multi_turn_recoveries: number;
  avg_tokens: number;
  avg_wall_s: number;
}

export interface VersionData {
  id: string;
  label: string;
  method: string;
  running: boolean;
  started_at?: number | null;
  elapsed_s?: number;
  total_steps: number;
  done_steps: number;
  live_phase?: string;
  producer?: {
    published_version?: number;
    in_flight_samples?: number;
    rows_submitted?: number;
    rows_completed?: number;
    rows_rejected?: number;
    buffered_groups?: number;
    recoverable_errors?: number;
  };
  totals: {
    trained_tokens: number;
    raw_samples?: number;
    verified_wins?: number;
    proved_wins?: number;
    disproved_wins?: number;
    avg_step_s?: number;
    final_loss?: number | null;
    final_grad_norm?: number | null;
  };
  rl_steps?: RLStep[];
  sft_steps?: SFTStep[];
  domain_share?: { domain: string; count: number }[];
  recent_wins?: {
    outcome: string;
    domain: string;
    statement: string;
    latex?: string;
  }[];
  eval: EvalSummary | null;
}

export interface SitePayload {
  updated_at: number;
  versions: VersionData[];
}

export function loadStatusPayload(): SitePayload {
  const file = path.join(process.cwd(), "public", "status.json");
  return JSON.parse(readFileSync(file, "utf-8")) as SitePayload;
}
