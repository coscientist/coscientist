# Coscientist Architecture & Fireworks Free Serverless Training Maximization Strategy

**Date:** December 22, 2026  
**Target Model:** `accounts/fireworks/models/inkling-2-small` (`thinkingmachines/Inkling-2-Small`, Apache 2.0 + Model AUP)  
**Lean Toolchain:** `leanprover/lean4:v4.36.0` + `mathlib4` (`v4.36.0`, commit `fc4f59e5`)  
**Free Training Window:** December 22, 2026 – January 7, 2027 (16 days remaining)

---

## 1. Live Ground-Truth Findings (Preflight Verified)

Read-only verification against Fireworks live catalog, API, `firectl`, and Hugging Face surfaced six constraints that directly govern Gate 0 and Gate 2:

1. **Serverless Context Ceiling:** `inkling-2-small` native context is 1,048,576 tokens, but Fireworks **Serverless Training** caps sequence length at **`262,144` tokens** (`serverlessCtx: 262144`). All SFT/DPO/RL trajectories and harness rollouts must respect `<= 262,144` tokens (with target training slices at `8K–32K` tokens for throughput).
2. **Free Serverless Training Economics (`training_tier="free"`):**
   - Trainer tokens (`forward_backward`, `forward`, `optim_step`): **$0** (no token/dollar cap; 1 active free run/account/model; spare capacity).
   - In-session rollout sampling from **checkpoints written by the active free run while the session is open**: **$0**.
   - **Critical billing trap:** Direct base-model sampling without an active run checkpoint OR sampling after session deletion/expiry bills at **paid sampler rates** (`$0.30/1M` prefill, `$0.03/1M` cached prefill, `$1.00/1M` sample, `$1.50/1M` train). `FreeSessionGuard` (`src/coscientist/fireworks_guard.py`) fails closed on every such path.
3. **Serving & Export Reality:**
   - **SMI (Specialized Model Inference)** currently supports only `glm-5p3-flash`, `kimi-k3`, and `muse-glimmer-30b` — **NOT** `inkling-2-small`.
   - **Fireworks On-Demand Serving:** `inkling-2-small` exposes FP4 deployment shapes on `4× NVIDIA_B300_288GB` (`pah0hvj9`, `d5wnnkvd`), including `--enable-addons` support on `pah0hvj9` (shared-outer routed-expert + attention LoRA only; per-expert routed-expert LoRA fails to load on Inkling 2).
   - **Self-Serve Weight Download:** Fireworks docs state model weight downloads (`firectl model download` / `:getDownloadEndpoint`) require emailing `support@fireworks.ai` unless already enabled on the account. Gate 2 explicitly probes `:getDownloadEndpoint` on a promoted smoke adapter so we know immediately whether external cloud vLLM/SGLang export requires a support ticket.
4. **Renderer & Tokenizer Contract:**
   - Official cookbook renderer `training/renderer/inkling2.py` (`renderer_name="inkling2"`, `reasoning_effort=0.9`, `has_extension_property=True`) is installed via `fireworks-training-cookbook==2026.12.18.1`.
   - `--tokenizer-model thinkingmachines/Inkling-2-Small` is mandatory (no cookbook default).
   - Note: `training/renderer/tito/` does not yet include an `inkling2` TITO renderer — multi-turn RL must maintain strict token-level trajectory consistency or single-turn-per-reset handoffs (`branch_reset_every_n_turns`) to avoid token-alignment drift.
5. **Account & Spend Safety (`sunghyuncho`):**
   - Verified active, unsuspended, 0 deployments, 0 custom models, `serverless-training-concurrent-runs: 32`, `monthly-spend-usd: 9,999,999` (no low platform cap!). Fail-closed client-side billing guards are therefore mandatory.
6. **Lean 4.36.0 Ecosystem Alignment:**
   - Local workstation (18-core Apple Silicon, 128 GB RAM) runs `leanprover/lean4:v4.36.0` (soundness-patched `>= v4.34.1`) with all 9,117 Mathlib `v4.36.0` prebuilt `.olean`s cached locally.
   - Both `teorth/analysis` (`Apache-2.0`) and `AlexKontorovich/PrimeNumberTheoremAnd` (`Apache-2.0`) pin `leanprover/lean4:v4.36.0`; `fpvandoorn/carleson` (`Apache-2.0`) pins `v4.37.0-rc2`.

---

## 2. Gate 1 — Soundness-Hardened Isolated Trusted Grader

Implemented in `lean/CoscientistGrader/Verifier.lean`, `lean/Main.lean`, and `src/coscientist/grader/`:

- **Two-Stage Physical Separation:**
  1. `Spec.lean` is compiled first into a read-only directory (`0555`/`0444`), defining locked `Spec.TargetStatement : Prop`, canonical universal-closure `Spec.NegatedTargetStatement : Prop := ¬ TargetStatement`, and optional `Spec.WitnessStatement : Prop`. `Spec.olean` is SHA-256 hashed before and after untrusted compilation.
  2. Untrusted `Candidate.lean` compiles inside an isolated OS sandbox (`macos-seatbelt` via `sandbox-exec` + `rlimit` CPU/fsize + scrubbed environment + process-group timeout kill): zero network access, zero writes outside scratch dir, zero reads of `.env` / `$HOME` credentials / repo secrets.
- **Zero-Untrusted-Execution Kernel Replay (`coscientist-checker`):**
  - Never runs `importModules` on untrusted `Candidate.olean` (so zero untrusted `initialize` hooks, plugins, or environment extensions execute).
  - Reads `Candidate.olean` strictly as inert `ModuleData` via `Lean.readModuleData`.
  - Rejects split `module` artifacts (`isModule=true`), `import all`, non-`Init` `meta import`, direct `Lean.*`/`Lake.*` imports, unauthorized modules outside `Spec`'s import graph, duplicate/mismatched constant tables, shadowing of any `Spec`/`Mathlib`/`Init` constant, candidate-declared `axiomInfo`/`quotInfo`, and any `unsafe`/`partial` declaration.
  - Replays every candidate declaration through the Lean 4.36.0 kernel from scratch (`Lean.Kernel.Environment.replay`), then asks the kernel directly to typecheck `_coscientist_kernel_verified_target : Spec.<Expected> := Submission.<Mode>`.
  - Performs an exhaustive recursive DFS over the final `Kernel.Environment` verifying ONLY `{propext, Classical.choice, Quot.sound}` appear anywhere in the transitive proof cone (closing `sorryAx`, `native_decide` / `Lean.ofReduceBool`, `Lean.trustCompiler`, custom axioms, and `unsafe`/`partial` transitive dependencies).
- **Decoupled Exploratory REPL (`ExploratoryRepl`):** Always returns `trusted=False, verdict="EXPLORATORY_ONLY"`, structurally incapable of granting `PROVED` or `DISPROVED`.
- **Non-Vacuity & Mathlib Junk-Value Screening (`semantic_screen.py`):** Requires a kernel-verified `Submission.witness : Spec.WitnessStatement` for synthetic/mutated items and screens unguarded Mathlib total-default traps (`/`, `⁻¹`, `∫`, `∑'`, `Real.log`/`sqrt`/`rpow`, `sSup`/`sInf`, `deriv`, `ℕ` subtraction, `limUnder`).

---

## 3. Strategy to Maximize Fireworks Free Serverless Training Value (Dec 22 – Jan 7)

Because Fireworks Free Serverless Training permits **1 active free run per model (`inkling-2-small`) with unlimited `$0` trainer tokens and unlimited `$0` active-session checkpoint sampling**:

1. **Zero-Dollar Local Verification Cluster:** Run 12–16 parallel `TrustedGrader` Lean 4.36.0 workers directly on this 18-core / 128 GB host — `$0` cloud CPU cluster cost.
2. **Zero-Dollar In-Session Baseline & Stall Mining (Gate 3):** Inside an active free `inkling-2-small` session, snapshot the step-0 zero-adapter checkpoint (`b0`) via `save_weights_for_sampler("b0")` and run both `ORDINARY` and `PERSISTENT` harness diagnostic rollouts against `b0` while the session is open. Every rollout is `$0` and yields genuine on-policy naturally stalled analysis prefixes directly from `Inkling 2 Small`!
3. **100% Free-Slot Duty Cycle:** Never leave an idle session open (free slot limit = 1 per model); always promote valuable checkpoints and delete finished sessions cleanly, then immediately launch the next gated stage:
   - **Days 1–2 (Gate 2):** Free smoke run (`b0` probe, 2 SFT steps, `d1` DCP, `s1` sampler, promotion, `:getDownloadEndpoint` probe).
   - **Days 2–4 (Gate 3):** `$0` in-session `b0` diagnostic baselines (Ordinary vs Persistent harness) on quarantined Apache-2.0 analysis problems (`teorth/analysis`, `mathlib4` analysis slices, falsified `¬P` conjectures) -> diagnose premature surrender vs knowledge vs retrieval gaps.
   - **Days 4–9 (Gate 4):** Curated Recovery SFT (masked failed exploratory prefixes + verified Lean recoveries + `¬P` disproofs from Apache-2.0 corpora and optional open-weight teacher `Goedel-Prover-V3` / `DeepSeek-V4.1-Flash-1214`) vs standard proof SFT ablation, evaluated in-session (`b0` vs `sft-k`) at `$0`.
   - **Days 9–15 (Gate 5):** Single-objective post-SFT DPO (anchored to frozen post-Stage-2 SFT checkpoint!) OR strictly on-policy verifiable GRPO/DAPO RL with local 18-core `TrustedGrader` reward and R3 router replay — all training + rollouts at `$0` before the Jan 7 cutoff!
   - **Day 16 (Jan 6–7 Final Parity & Archival):** Promote winning adapter(s), export/download (once support ticket cleared) or run bounded target-GPU serving parity test, archive rollback checkpoints + full 6-dimension Release Scorecard.
