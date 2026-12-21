# Coscientist

Relentless, unsycophantic formal mathematical analysis prover in **Lean 4** (`v4.36.0` + `mathlib4 v4.36.0`) targeting **`thinkingmachines/Inkling-2-Small`** via **Fireworks Free Serverless Training**.

## Toolchain & Setup (via `mise` + `uv`)

```bash
mise install
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
cd lean && lake update && lake exe cache get && lake build coscientist-checker
```

## Run Gate 1 Trusted Grader & Governance Tests

```bash
.venv/bin/pytest -v
```

## Components

- `lean/CoscientistGrader/Verifier.lean` & `lean/Main.lean` — standalone zero-untrusted-execution Lean 4.36.0 kernel replay & transitive axiom auditor (`coscientist-checker`).
- `src/coscientist/grader/` — isolated OS-sandboxed `TrustedGrader`, decoupled `ExploratoryRepl`, non-vacuity verifier, and Mathlib junk-value screener.
- `src/coscientist/provenance.py` — fail-closed per-record Apache-2.0-clean provenance ledger & data residency controls.
- `src/coscientist/quarantine.py` — four-boundary dependency-aware benchmark quarantine.
- `src/coscientist/contract.py` & `src/coscientist/harness.py` — three-way epistemic contract (`PROVED`, `DISPROVED`, `UNRESOLVED_WITH_EVIDENCE`) and 2×2 `ORDINARY` vs `PERSISTENT` orchestration harness.
- `src/coscientist/fireworks_guard.py` — fail-closed Fireworks Free Serverless Training billing & active-session checkpoint ownership guard.
- `scripts/gate2_free_smoke.py` — read-only-by-default Gate 2 smoke & portability test harness.
- `docs/ARCHITECTURE_AND_FREE_TIER_STRATEGY.md` — live preflight ground truth and 16-day Fireworks Free Serverless Training maximization plan.
