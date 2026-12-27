# Continuous Two-Generation Coscientist <-> Zodiac RSI Loop Contract

**Status:** Phase 1 Locked (Read-Only Harvesting, Renderer/Gate Verification, Shadow Supervisor)  
**Owner (Arbitrator):** Captain (`c8154dbc-3342-4bdc-be9a-987bfc6fe07c`)  
**Aligned Managers:**
- Coscientist Manager (`a022e044-f4c7-49fd-b7ca-3cf80ea9f1fb`) — owns Fireworks Free `inkling-2-small` slot (`v6+`), Lean 4 RLVR, model evals, and `https://coscientist.app`.
- Zodiac Manager (`9cbd82ba-1b3d-4b2d-92f4-4a221b2256f4`) — owns Capy Captain pulses (`jam_01MA905042XG2P3YKJ41CYMMSA`), `/Users/sc/Developer/zodiac` read-only invariant, `cheerup_ledger.json`, Astra canary gating, and blind `DeepSeek-1214 max` verification.
- Independent adversarial reviews folded in: **Astra (`gpt-6.3-astra`)** and **Opus 5.6 (`claude-opus-5-6`)**.

---

## 1. Core Architecture: Two-Generation Continuous Flywheel

- **Model family lock:** `accounts/fireworks/models/inkling-2-small` (`thinkingmachines/Inkling-2-Small`, Apache-2.0, multimodal `supportsImageInput=True`, LoRA `r=16, alpha=32`, `reasoning_effort=0.6`). **No GLM models.**
- **Current Gen (`Gen N`) — Serving & Feeding Ordinary Zodiac Research in Capy (`$0` Free-Promo Default, No AWS):**
  - **Primary `$0` mode (locked by user — NO AWS, strictly `$0` Fireworks Free Promo by default):** Run the persistent `inkling-2-small` TITO-RLVR loop inside Fireworks Free Serverless Training (`$0` through Jan 7) on frozen harvested Zodiac wall states, hot-publishing updated weights every step (~15s), and pipe verified breakthroughs & clean refutations directly into Capy's swarm (burning the ~80,000 banked Capy machine minutes + `$0` Codex `openai/gpt-6.3-astra` + blind `DeepSeek-1214 max` verification), feeding every blind-verifier verdict back into the next `$0` `Gen N+1` step.
  - **Optional paid Capy seat / Fireworks Multi-LoRA testing:** Hard account spend ceiling is **`$100`** with **mandatory user notification BEFORE any paid spend** (never launch a paid `Gen 0` Capy seat or paid Fireworks deployment without notifying the user first).
  - **Lifecycle invariant (if a paid custom seat is ever approved):** Capy leads run 1–3+ hours and wake unpredictably from `waiting`; cutover pins model per thread at launch and drains old threads before unloading.
- **Next Gen (`Gen N+1`) — Cooking on Fireworks Free Serverless Training (`$0` through Jan 7, 2027):**
  - Strictly **1 active free `inkling-2-small` session per account** (`sunghyuncho`), serialized via `SlotLeaseStore` (`src/coscientist/rsi/slot_state.py`) with acquisition disabled while `rlvr-v6` owns the slot and local Mac CPU.
  - Alternating 2–4 hour blocks once `rlvr-v6` completes: `rlvr-v6` -> `zodiac-i2s-gen1` (SFT first; DPO only after `Gen 1` SFT clears gates) -> `v7+` -> `genN+1`.

---

## 2. Hard Data, Security & Provenance Boundaries

1. **Public repo protection:** `coscientist/coscientist` is **public**. Raw Capy transcripts, thread registries, PR artifact mirrors, and supervisor logs are stored **outside** the repo under `~/.local/share/coscientist-rsi/` (`0700` permissions) using atomic `.tmp -> os.replace` writes and single-writer `fcntl.flock` locks. `data/zodiac_rsi/` and `data/capy_harvest/` are also gitignored.
2. **Secret redaction before write:** Every harvested string passes `redact_secrets` before persistence. Capy tokens are read strictly in memory from `~/.config/capy/token` (or `CAPY_TOKEN_PATH` / macOS fallback) and never logged or written. Any local `zodiac` checkout and `cheerup_ledger.json` are **strictly read-only**.
3. **GitHub scoping:** Never mutate global `gh auth` (keep `coveries-bot`/`anaclumos` untouched). Resolve `anaclumos/zodiac` PRs via process-scoped `GH_TOKEN="$(gh auth token -u anaclumos)"`. Any auth/API error aborts the PR join rather than mislabeling a thread as "no PR".
4. **Provenance admissibility (`src/coscientist/provenance.py`):**
   - Every training row carries a `ProvenanceRecord` validated via `validate_record_for_training(..., payload=row, require_payload_verification=True)`.
   - Proprietary API outputs (`meta/muse-ember-1.1`, `openai/gpt-6.3-astra`, etc.) default strictly to `usage_scope="eval_only"` (usable for wall-state mining and evaluation, excluded from training targets unless explicitly cleared with an authorized legal override).
   - Clean Apache-2.0 training targets come from: (a) on-policy `Gen 0+` `inkling-2-small` trajectories, and (b) frozen harvested wall states sampled with `inkling-2-small` inside active `$0` Fireworks sessions and filtered by deterministic + blind verification.
   - Private/unpublished Zodiac data requires explicit user residency clearance (`residency_cleared_for_serverless=True`) before touching Fireworks Serverless Training.

---

## 3. Event-Sourced Schema & Anti-Leakage Policy

- **Family-first splitting:** Every ticket/thread is assigned a deterministic `family_id` (grouping connected targets, PR ancestry, verifier lineage, and archive/hypothesis families) and mapped to `split in {"train", "eval_frozen", "prospective_holdout"}` **before** labeling or example extraction.
- **Settled-only labeling:** Outcomes are labeled **only** once a thread is settled (`archived=True`, PR closed or merged, and quiet period elapsed). Active or `waiting` threads remain `UNKNOWN` and never enter training.
- **Explicit 5-class `WallType`:**
  - `ACCESS`: unindexed archive / 403 / scrape failure with untried fallback route (eligible for persistence pivot).
  - `TOOL_ERROR`: transient tool/script failure (eligible for persistence recovery).
  - `SCORING_NULL`: powered null statistical/scoring result (**NEVER** nudged; changing scorers post-null is p-hacking / optional stopping).
  - `CI_WAIT`: waiting on tests, CI, or blind `DeepSeek-1214` review (**NEVER** woken).
  - `UNKNOWN`: ambiguous or incomplete capture (**NEVER** nudged, **NEVER** trained).
- **Explicit `OutcomeClass`:** Separates `VERIFIED_WIN`, `PASS_WITH_CORRECTIONS`, `HONEST_POWERED_REFUTATION`, `LAZY_SURRENDER`, `INFRA_DROP`, `SCOPE_DRIFT`, `UNRESOLVED_WITH_EVIDENCE`, and `UNKNOWN`. `HONEST_POWERED_REFUTATION` requires preregistered sensitivity/power + blind concordance and is rewarded equally with `VERIFIED_WIN`.

---

## 4. `Inkling2Renderer` Training Contract (`src/coscientist/rsi/renderer_contract.py`)

Directly mitigates all verified bugs in `training/renderer/inkling2.py`:
1. Bypass `render_messages_to_datum` (which strips `_inkling2_wire` tool preambles and defaults to `ALL_ASSISTANT_MESSAGES`); invoke `Inkling2Renderer(tokenizer, reasoning_effort=0.6)` directly with `create_conversation_prefix_with_tools(...)`.
2. Require explicit boolean `trainable` (`0`/`1`) on **every** message (`TrainOnWhat.CUSTOMIZED`) and emit **one supervised prefix per approved assistant action** so intermediate tool calls always receive loss (including generated `<|message_model|>` headers).
3. **No text-only persistence pivots:** Any training target representing a persistence pivot MUST end in a real declared `<|content_invoke_tool_json|>` tool call — text-only targets are restricted to final reports / verifier verdicts so loss on `<|content_model_end_sampling|>` never trains the model to announce a pivot and stop.
4. **Independent tool integrity:** Validate every tool call has a declared `name`, dict JSON `arguments`, unique `tool_call_id`, and matching `tool` reply (`name` + `tool_call_id`). Reject orphan replies, duplicate IDs, and over-length rows (never silently right-truncate stop tokens).
5. **DPO hygiene (deferred until after `Gen 1` SFT passes gates):** Require identical `context_sha256`, decision-time evidence, tool access, and remaining budget; length-matched single final turn; frozen reference snapshot saved *after* restoring SFT weights inside the active free run.

---

## 5. Persistence Supervisor Safety Invariants (`scripts/rsi/persistence_supervisor.py`)

- **Shadow mode (`--dry-run`) strictly default.** Live delivery requires explicit `--live --confirm-supervisor-live` AND a verified `>= 0.95` precision attestation on hand-labeled shadow audits.
- **Four inviolable rules:**
  1. Never alter or challenge a frozen preregistration (`prereg <sha>`).
  2. Never nudge `SCORING_NULL`, `CI_WAIT`, or `UNKNOWN`.
  3. Never wake legitimately `waiting` threads (`status == "waiting"`, latest `tool == "wait"`, or open PR checks); re-read live thread state immediately before any send and abort on any state/message-id change.
  4. Record `intervention_ids[]` on every nudged thread; nudged threads are **automatically excluded** from clean training datasets and cross-generation A/B comparisons.

---

## 6. Fail-Closed 5-Gate Promotion Standard (`src/coscientist/rsi/gates.py`)

All five gates bind to the same immutable `(adapter_sha256, dataset_sha256, evaluator_revision, serving_config_sha256)`:

1. **Tool-Call Schema Validity:** `>= 99.9%` valid parsed `<|content_invoke_tool_json|>` over **all** tool-required prompts (counting omissions, truncations, and text-only `invoke_tool_text` fallbacks as failures), with sample-size / Clopper-Pearson lower bound check AND no-tool false-positive rate `<= 0.5%`.
2. **Lean 4 Non-Regression (Tightened per Opus 5.6 Karpathy Audit & Harness V2 Re-Baseline):** Frozen `data/eval_analysis_v1.jsonl` (`n=32`, Harness V2, `effort=0.6`) `>= 29/32` (Harness V2 baseline for both `b0` and `v6-step16`, non-comparable to legacy Harness V1 scores), `0` false-positive sycophancy, paired non-regression vs incumbent, AND **`K >= 8`, `T=1.0` problem-clustered paired bootstrap** (`n >= 32` problems, `ci95_lo >= -0.02` for Zodiac adapter non-regression; `ci95_lo > 0` for Lean RLVR promotion).
3. **General / LaTeX Smoke:** `scripts/verify_latex_capability.py` `4/4` PASS with `0` KaTeX errors.
4. **Blind-Verifier Holdout Lift & Rubric Isolation:** Family-clustered paired bootstrap 95% lower confidence bound `> 0` on frozen prospective Zodiac `ACCESS`/`TOOL_ERROR` wall states (vs incumbent), with zero statistically significant regression on `SCORING_NULL` (`HONEST_POWERED_REFUTATION`) recognition or unsupported claims. `eval_reference_rubric` is strictly excluded from all prompt/training files and fail-closed guarded at load time (`load_wall_state_prompts_fail_closed`). Zodiac persistence trains as a **separate adapter** from the promoted Lean checkpoint after offline data gates clear (`>= 100` `ACCESS`/`TOOL_ERROR` train families, `>= 30` held-out families).
5. **Serving Parity & Readiness:** Fixed-prompt parity between in-session eval and served endpoint (Fireworks Multi-LoRA or verified AWS export), plus continuous availability, rollback, and thread-draining readiness.

---

## 7. Locked User Decisions (Confirmed 2026-12-22 17:11 KST)

1. **Budget & spend gate:** Hard ceiling **`$100`** on Fireworks, **mandatory notification to user BEFORE any paid spend**; default strictly to **`$0` Fireworks Free Promo only** through Jan 7, 2027.
2. **Proprietary data policy:** **Confirmed** — `Ember`/`Astra` outputs stay strictly `eval_only` (default); clean Apache-2.0 training targets come exclusively from on-policy `inkling-2-small` rollouts on frozen harvested wall states inside `$0` Fireworks free sessions.
3. **Data residency clearance:** **GRANTED** (`residency_cleared_for_serverless=True` for sanitized Zodiac research prompts/reports on Fireworks Serverless Training).
4. **No AWS:** **Confirmed** — AWS serving is dropped completely; operate purely on `$0` Fireworks Free Promo (`inkling-2-small`) + Capy's ~80,000 already-banked VM minutes (`$0` Feeder RSI loop), notifying the user before any optional paid Fireworks spend.
