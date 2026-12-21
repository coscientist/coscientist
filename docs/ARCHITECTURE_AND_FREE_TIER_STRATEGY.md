# Coscientist Architecture & Fireworks Free Serverless Training Maximization Strategy

**Date:** December 22, 2026  
**Target Model:** `accounts/fireworks/models/inkling-2-small` (`thinkingmachines/Inkling-2-Small`, Apache 2.0 + Model AUP)  
**Lean Toolchain:** `leanprover/lean4:v4.36.0` + `mathlib4` (`v4.36.0`, commit `fc4f59e5`)  
**Free Training Window:** December 22, 2026 – January 7, 2027 (16 days remaining)

---

## 1. Live Ground-Truth Findings (Preflight & Astra Audit Verified)

Read-only verification against Fireworks live catalog, API, `firectl`, Hugging Face, and installed SDK (`fireworks-ai==1.2.47`, `fireworks-training-cookbook==2026.12.18.1`) surfaced seven operational constraints governing Gate 0–5:

1. **Serverless Context Ceiling:** `inkling-2-small` native context is 1,048,576 tokens, but Fireworks **Serverless Training** caps sequence length at **`262,144` tokens** (`serverlessCtx: 262144`).
2. **Free Serverless Training Economics (`training_tier="free"`):**
   - Trainer tokens (`forward_backward`, `forward`, `optim_step`): **$0** (no token/dollar cap; 1 active free run/account/model; lower scheduling priority behind paid work).
   - Active-session rollout sampling from **checkpoints written by the active free run while the run/session is live**: **$0**.
   - Sessions become eligible for expiry after 10 minutes without active runs (reaped on 5-minute sweeps); SDK heartbeat runs every 10s. Training checkpoints remain loadable for ~30 days, including after session deletion, but **sampling ended-run checkpoints or bare `base_model` incurs paid sampler rates** (`$0.30/1M` prefill, `$0.03/1M` cached prefill, `$1.00/1M` sample, `$1.50/1M` train).
   - **Defense-in-depth warning:** Client-side guards (`FreeSessionGuard`) dramatically reduce accidental paid calls, but a narrow client-to-server TOCTOU window exists if a session expires mid-flight. Set an explicit Fireworks dashboard monthly spend cap alongside client guards.
3. **Cookbook Paid-Sampling & Anchor Traps (Avoided by Design):**
   - **`sft_generation_eval.py:192`** creates a bare `create_sampling_client(base_model=...)` — **paid even during free training!** Keep `generation_eval=False` in cookbook `sft_loop` and evaluate strictly against an owned step-0 `b0` checkpoint inside the active free run.
   - **Stock serverless `dpo_loop.py`** rejects adapter warm starts (`:1021`) and snapshots the frozen reference at `:1096` *before* policy restoration at `:1171` (resulting in a zero-adapter reference or paid standalone reference sampling). Post-SFT DPO must instead use a dedicated free-tier loop: create fresh free LoRA client -> restore SFT DCP weights -> save new frozen reference snapshot inside the active free run -> run preference updates with persisted anchor & reference-score provenance.
   - **Stock `async_rl_loop_serverless.py`** defaults to Kimi K3 / rank 64 / unspecified tier and implements GRPO/REINFORCE (not full DAPO). All-zero or all-one reward groups yield zero advantage — dynamic reward-variance filtering and explicit overlength/normalization definitions are mandatory before Gate 5 RL.
4. **Serving & Export Reality:**
   - **SMI** currently supports only `glm-5p3-flash`, `kimi-k3`, and `muse-glimmer-30b` — **NOT** `inkling-2-small`.
   - **Fireworks On-Demand Serving:** `inkling-2-small` exposes FP4 shapes on `4× NVIDIA_B300_288GB` (`pah0hvj9` supports `--enable-addons`; Inkling 2 live merge loads only attention + shared-outer routed-expert LoRA).
   - **Self-Serve Weight Download:** `:getDownloadEndpoint` requires emailing `support@fireworks.ai` unless already enabled on the account. Gate 2 explicitly probes `:getDownloadEndpoint` and distinguishes HTTP 200 with non-empty `filenameToSignedUrls` from support-gated HTTP 403/404.
5. **Renderer, Tokenizer & R3 Contract:**
   - `training/renderer/inkling2.py` (`renderer_name="inkling2"`, `--tokenizer-model thinkingmachines/Inkling-2-Small`, stop token `200006`, `has_extension_property=True`) is verified locally on all 4 Gate 2 smoke examples (`reduction="mean"` matching cookbook SFT).
   - `inkling2` has **no production TITO certification** yet (`ValueError: renderer 'inkling2' has no production TITO certification`), and R3 Parquet routing references have a 6-hour default retention and require verified shared-storage binding (`r3_store_id`). Gate 5 RL therefore requires an explicit preflight confirming live R3 capability, token-native segment assembly (`ModelTurnOutput.completion_token_ids` / `completion_logprobs`), and zero staleness (`sampling_steps_ahead=0`).
6. **Account & Spend Safety (`sunghyuncho`):**
   - Verified active, unsuspended, 0 deployments, 0 custom models, `serverless-training-concurrent-runs: 32`, `monthly-spend-usd: 9,999,999` (no low platform cap!).
7. **Lean 4.36.0 Ecosystem Alignment:**
   - Local workstation (18-core Apple Silicon, 128 GiB RAM) runs `leanprover/lean4:v4.36.0` (soundness-patched `>= v4.34.1`) with all 9,117 Mathlib `v4.36.0` `.olean` files cached locally.
   - `teorth/analysis` (`Apache-2.0`) and `PrimeNumberTheoremAnd` (`Apache-2.0`) both pin `v4.36.0`; `carleson` (`Apache-2.0`) pins `v4.37.0-rc2`.

---

## 2. Gate 1 — Soundness-Hardened Isolated Trusted Grader

Implemented in `lean/CoscientistGrader/Verifier.lean`, `lean/Main.lean`, and `src/coscientist/grader/`:

- **Immutable Content-Addressed Spec Cache (`TrustedGrader.prepare_locked_spec`):** Compiles locked `Spec.lean` inside the OS sandbox under an exclusive `fcntl.flock`, hashes `Spec.olean`, marks it read-only (`0555`/`0444`), and shares the cache across `TrustedGrader` and `ExploratoryRepl` — eliminating redundant full-Mathlib recompiles while verifying `Spec.olean` SHA-256 before and after candidate compilation.
- **Thread-Safe OS Isolation (`sandbox.py`):** Uses `start_new_session=True` + POSIX `ulimit` (zero `preexec_fn`, safe under multi-threaded Python 3.12), bounded log-file capture (`256 KiB` cap), hard monotonic wall-clock timeout with process-group `SIGKILL`, and macOS Seatbelt (`sandbox-exec`) denying network, writes outside scratch dir, and secret reads (`.env`, `$HOME`) for **both** untrusted `Candidate.lean` compilation AND read-only `coscientist-checker` execution (defense-in-depth around `Lean.readModuleData` / `CompactedRegion.read`).
- **Kernel Replay & Whole-Module Hygiene (`coscientist-checker`):**
  - Never calls `importModules` on untrusted `Candidate.olean` (reads raw `ModuleData` via `Lean.readModuleData`).
  - Requires direct `import Spec`; rejects split `module` (`isModule=true`), `import all`, non-`Init` `meta import`, direct `Lean.*`/`Lake.*` imports, unauthorized modules, shadowing of `Spec`/`Mathlib`/`Init` constants, candidate-declared axioms/quotients, and `unsafe`/`partial` declarations.
  - Replays all candidate constants via `Lean.Kernel.Environment.replay`, typechecks `_coscientist_kernel_verified_target : Spec.<Expected> := Submission.<Mode>` in the Lean 4.36.0 kernel, and audits BOTH the target dependency cone AND every other constant in `Candidate.olean` and `Spec` strictly to `{propext, Classical.choice, Quot.sound}` (zero `sorryAx` anywhere in accepted training artifacts).
- **Phase-Specific Infrastructure Timeouts:** Every timeout (`spec_compile`, `candidate_compile`, `kernel_verify`) returns a structured immutable `GradeResult` with `infrastructure_failure=True` (never uncaught `TimeoutExpired` and never conflated with mathematical rejection).

---

## 3. Agent-Time Execution Cadence to Maximize Free-Tier Value (Hours per Cycle, Continuous through Jan 7)

Execution runs on **agent time** (minutes-to-hours per gated cycle, 24/7), never human-day calendar blocks — enabling **many full evidence-gated research iterations** before the January 7, 2027 Free Serverless Training cutoff while optimizing **verified, informative training examples and paired causal improvement per wall-clock hour** on the 1 active free `inkling-2-small` slot:

| Cycle / Gate | Agent-Time Horizon | Objective & Mandatory Exit Criterion |
|---|---|---|
| **Gate 1 + Gate 2 Readiness** | ~1 hour (complete) | All 47+ tests (Gate 1 adversarial grader, offline Gate 2 failure-path mocks, governance/contract/quarantine) passing; Astra Pass 2 re-verification + Fable Pass 1 at 09:00 KST. |
| **Gate 2 Live Free Smoke** | ~15–30 minutes | Approved `$0` free smoke validates `b0`, 2 SFT steps (`loss:sum`, `grad_norm`), `d1`/`s1` saves, promotion, `:getDownloadEndpoint`, and clean session deletion. |
| **Gate 3 Frozen `b0` Baseline & Natural-Stall Mining** | ~1–3 hours | `$0` in-session `b0` 2×2 diagnostic rollouts (Ordinary vs Persistent harness) across quarantined Apache-2.0 analysis problems (`teorth/analysis`, `mathlib4` analysis slices, ≥100 falsified `¬P` conjectures) using 12–16 parallel local Lean 4.36.0 workers; classifies premature surrender vs knowledge vs retrieval gaps. |
| **Gate 4 Recovery SFT vs Standard SFT Ablation** | ~2–6 hours per sweep | Train curated recovery SFT (masked failed turns `weight=0`, verified recoveries `weight=1`, verified `¬P` disproofs) vs standard proof SFT on matched data/compute (`reduction="mean"`, `generation_eval=False`), evaluated in-session at `$0`. |
| **Gate 5 Single-Objective Post-SFT (DPO or On-Policy RL)** | ~4–12 hours per iteration | Escalate to **one** objective only after Gate 4 clears lift + non-inferiority gates: either custom free-tier post-SFT DPO (anchored to restored SFT checkpoint inside active free run) OR token-native `sampling_steps_ahead=0` on-policy RL after explicit R3 shared-storage preflight & reward-variance filtering. |
| **Multi-Cycle Compounding & Final Parity** | Continuous cycles through Jan 7 | Repeat data-curation -> recovery SFT -> targeted RL/DPO -> frozen 2×2 factorial evaluation (`A/B/C/D`, exact McNemar CIs, safety non-regression) across multiple full generations; archive winning adapter, rollback DCP, provenance ledger, and target cloud serving parity before cutoff. |
