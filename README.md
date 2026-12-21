# Coscientist

Relentless, unsycophantic formal mathematical analysis prover in **Lean 4** (`v4.36.0` + `mathlib4 v4.36.0`) targeting **`thinkingmachines/Inkling-2-Small`** via **Fireworks Free Serverless Training**.

## Toolchain & Setup (via `mise` + `uv`)

```bash
mise install
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
cd lean && lake update && lake exe cache get && lake build coscientist-checker
```

## Run Full Gate 1, Gate 2 Offline & Governance Test Suite

```bash
.venv/bin/pytest -v
```

## Components

- `lean/CoscientistGrader/Verifier.lean` & `lean/Main.lean` — standalone OS-sandboxed Lean 4.36.0 kernel replay & transitive axiom auditor (`coscientist-checker`), constructing canonical `_root_.Not Spec.TargetStatement` directly inside the kernel for `DISPROOF` mode and enforcing whole-module zero-sorry hygiene.
- `src/coscientist/grader/` — isolated OS-sandboxed `TrustedGrader` (macOS Seatbelt + Linux `bwrap`), content-addressed immutable `Spec` cache, decoupled `ExploratoryRepl`, bound `StructuredAnalysisProblem` non-vacuity verifier, and Mathlib junk-value screener.
- `src/coscientist/provenance.py` — fail-closed, payload-verified, file-locked Apache-2.0-clean provenance ledger & data residency controls.
- `src/coscientist/quarantine.py` — five-boundary dependency-aware benchmark quarantine (alpha/Unicode-normalized statements, project/document, theorem family, forward/circular dependencies, and reverse dependencies).
- `src/coscientist/contract.py` & `src/coscientist/harness.py` — strictly evidence-bound epistemic contract (`PROVED`, `DISPROVED`, `UNRESOLVED_WITH_EVIDENCE`, plus `PREMATURE_STOP` for ordinary baseline accounting), 2×2 `ORDINARY` vs `PERSISTENT` harness, and infra-aware `run_2x2_factorial` scorecard.
- `src/coscientist/fireworks_guard.py` & `src/coscientist/fireworks_solver.py` — fail-closed Fireworks Free Serverless Training billing guard (`qualify_sampler_name` SDK parity, live active-session/run reconciliation) and guarded `$0` active-session `GuardedFreeSessionSolver`.
- `src/coscientist/benchmarks.py` — verified Apache-2.0-clean Gate 3 diagnostic seed suite (disjoint from Gate 2 smoke examples).
- `scripts/gate2_free_smoke.py` & `scripts/gate3_free_baseline.py` — read-only-by-default (`--plan-only`) Gate 2 smoke/portability and Gate 3 `$0` active-session `b0` diagnostic runners.
- `docs/ARCHITECTURE_AND_FREE_TIER_STRATEGY.md` — live preflight ground truth and agent-time Fireworks Free Serverless Training maximization plan.
