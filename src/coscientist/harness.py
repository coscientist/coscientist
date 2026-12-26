from __future__ import annotations

import concurrent.futures
import hashlib
import math
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Callable, Protocol, Sequence

from coscientist.contract import (
    BudgetUsage,
    ComputeBudget,
    EpistemicDecision,
    EpistemicStatus,
    TerminationReason,
    TurnTrace,
    detect_premature_surrender,
)
from coscientist.fireworks_guard import DaemonWorkHandle, redact_secrets
from coscientist.grader.models import ClaimMode, GradeOutcome, ProblemSpec
from coscientist.grader.semantic_screen import strip_lean_comments_and_strings
from coscientist.grader.trusted_grader import TrustedGrader, render_locked_spec_lean


class HarnessMode(StrEnum):
    ORDINARY = "ordinary"
    PERSISTENT = "persistent"


class ExtractionStatus(StrEnum):
    OK = "ok"
    NO_CODE_BLOCK = "no_code_block"
    AMBIGUOUS = "ambiguous"
    MALFORMED = "malformed"


@dataclass(frozen=True)
class ExtractedSubmission:
    status: ExtractionStatus
    code: str | None = None
    claim_mode: ClaimMode | None = None
    reason: str | None = None


@dataclass
class ModelTurnOutput:
    text: str
    prompt_tokens: int
    completion_tokens: int
    lean_code: str | None = None
    claimed_mode: ClaimMode | None = None
    stopped_voluntarily: bool = False
    proposed_helper: tuple[str, str] | None = None
    prompt_token_ids: list[int] | None = None
    completion_token_ids: list[int] | None = None
    completion_logprobs: list[float] | None = None
    routing_references: dict | None = None
    termination_clean: bool = True
    termination_raw: str | None = None
    raw_text: str | None = None
    spliced_answer: bool = False


class SolverModel(Protocol):
    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        remaining_tokens: int,
        deadline_s: float | None = None,
    ) -> ModelTurnOutput: ...


@dataclass(frozen=True)
class VerifiedHelper:
    helper_id: str
    statement: str
    lean_code: str
    spec_sha256: str
    axioms: tuple[str, ...]


@dataclass
class ExternalProofMemory:
    failed_approaches: list[str] = field(default_factory=list)
    exact_obstructions: list[str] = field(default_factory=list)
    verified_helpers: list[VerifiedHelper] = field(default_factory=list)
    strategy_pivots: list[str] = field(default_factory=list)
    last_submitted_code: str | None = None
    last_obstruction_full: str | None = None
    last_suggestions: str | None = None
    last_truncation_draft: str | None = None

    def render_handoff_brief(self, *, include_last_code: bool = False) -> str:
        sections: list[str] = []
        if self.verified_helpers:
            helper_blocks = [
                f"-- Verified helper `{h.helper_id}`: {h.statement}\n{h.lean_code}"
                for h in self.verified_helpers[-6:]
            ]
            sections.append("Kernel-verified helper lemmas (safe to reuse):\n" + "\n\n".join(helper_blocks))
        if include_last_code and self.last_submitted_code:
            code_snip = self.last_submitted_code.strip()
            if len(code_snip) > 2500:
                code_snip = code_snip[:2500] + "\n-- ...[truncated]"
            sections.append(
                "Last submitted Lean 4 attempt (fix/adapt this directly rather than restarting from scratch):\n"
                f"```lean\n{code_snip}\n```"
            )
            if self.last_obstruction_full:
                obs_snip = self.last_obstruction_full.strip()
                if len(obs_snip) > 1500:
                    obs_snip = obs_snip[:1500] + "\n...[truncated]"
                sections.append(f"Exact Lean 4 compiler error on that attempt:\n{obs_snip}")
            if self.last_suggestions:
                sug_snip = self.last_suggestions.strip()
                if len(sug_snip) > 1000:
                    sug_snip = sug_snip[:1000] + "\n...[truncated]"
                sections.append(f"Available declarations in the allowed imports:\n{sug_snip}")
        if self.exact_obstructions:
            sections.append("Exact Lean kernel/compiler obstructions:\n- " + "\n- ".join(self.exact_obstructions[-6:]))
        if self.failed_approaches:
            sections.append("Failed approaches (do not repeat verbatim):\n- " + "\n- ".join(self.failed_approaches[-6:]))
        return "\n\n".join(sections) if sections else "No prior attempts recorded."


_SPECIAL_TAG_RE = re.compile(r"<\|[^|>]{1,48}\|>")


def extract_truncation_draft_context(raw_text: str, *, max_chars: int = 1400) -> str:
    """Extract drafted Lean snippet (preserving header & opening fence!) + non-overlapping reasoning tail.

    Harness V3 fix: keeps the START of the Lean draft (preserving `import Spec`, `namespace Submission`,
    `theorem Submission.proof/disproof`) and NEVER slices off the front of the fenced code block.
    """
    cleaned = _SPECIAL_TAG_RE.sub("", raw_text or "").strip()
    if not cleaned:
        return ""

    draft_snippet = ""
    fenced = _LEAN_BLOCK_RE.findall(cleaned)
    if fenced:
        draft_snippet = fenced[-1].strip()
    else:
        unclosed_idx = cleaned.lower().rfind("```lean")
        if unclosed_idx != -1:
            after = cleaned[unclosed_idx:]
            nl = after.find("\n")
            draft_snippet = (after[nl + 1 :] if nl != -1 else after).strip()
        else:
            imp_matches = list(_UNFENCED_IMPORT_SPEC_RE.finditer(cleaned))
            if imp_matches:
                draft_snippet = cleaned[imp_matches[-1].start() :].strip()
            else:
                th_matches = list(
                    re.finditer(r"(?m)^[ \t]*(?:namespace[ \t]+Submission\b|(?:theorem|lemma)[ \t]+)", cleaned)
                )
                if th_matches:
                    draft_snippet = cleaned[th_matches[-1].start() :].strip()

    def _trim_head_lines(text: str, limit: int) -> str:
        if len(text) <= limit:
            return text
        cut = text[: max(1, limit - 18)]
        last_nl = cut.rfind("\n")
        if last_nl >= limit // 2:
            cut = cut[:last_nl]
        return cut.rstrip() + "\n-- ...[truncated]"

    parts: list[str] = []
    header_overhead = len("Drafted Lean snippet from your truncated thinking:\n```lean\n\n```")
    max_draft_chars = max(200, min(1100, max_chars - header_overhead))
    if draft_snippet:
        kept_draft = _trim_head_lines(draft_snippet, max_draft_chars)
        parts.append(f"Drafted Lean snippet from your truncated thinking:\n```lean\n{kept_draft}\n```")

    used_chars = sum(len(p) for p in parts)
    tail_prefix = "\n\nFinal reasoning tail before hitting the length cap:\n"
    rem_for_tail = max_chars - used_chars - len(tail_prefix)
    if rem_for_tail >= 160:
        tail_source = cleaned
        if draft_snippet:
            pos = cleaned.rfind(draft_snippet)
            if pos != -1:
                after = cleaned[pos + len(draft_snippet) :].lstrip("`\n\r \t")
                tail_source = after
            else:
                tail_source = ""
        tail = tail_source[-rem_for_tail:].strip() if tail_source else ""
        if tail:
            parts.append(f"Final reasoning tail before hitting the length cap:\n{tail}")

    return "\n\n".join(parts)


def compute_turn_completion_cap(
    *,
    max_episode_tokens: int,
    tokens_used: int,
    prompt_tokens: int,
    turn_index: int,
    max_turns: int,
    per_turn_completion_cap: int | None = None,
    turn1_completion_cap: int | None = None,
    reserve_final_turn_tokens: int = 0,
    is_recovery_start: bool = False,
    max_seq_len: int | None = None,
) -> tuple[int, int]:
    """Shared Harness V3 budget function returning `(turn_cap, raw_remaining_for_completion)`.

    Used identically by `OrchestrationHarness` (eval) and `train_rlvr_multiturn_tito.py` (trainer/probe).
    `turn_index` is 1-indexed (1 for first turn, 2 for second, ...).
    """
    raw_rem = int(max_episode_tokens) - int(tokens_used) - int(prompt_tokens)
    if max_seq_len is not None:
        raw_rem = min(raw_rem, int(max_seq_len) - int(prompt_tokens) - 16)
    if raw_rem <= 0:
        return (0, raw_rem)
    cap = raw_rem
    if per_turn_completion_cap is not None and per_turn_completion_cap > 0:
        cap = min(cap, int(per_turn_completion_cap))
    if turn_index == 1 and (not is_recovery_start) and turn1_completion_cap is not None and turn1_completion_cap > 0:
        cap = min(cap, int(turn1_completion_cap))
    turns_left_after = int(max_turns) - int(turn_index)
    if reserve_final_turn_tokens > 0 and turns_left_after > 0:
        if raw_rem - int(reserve_final_turn_tokens) >= 2500:
            cap = min(cap, raw_rem - int(reserve_final_turn_tokens))
    return (max(0, int(cap)), int(raw_rem))


def build_initial_prompt_messages(
    *,
    problem_id: str,
    imports: Sequence[str],
    prelude_code: str,
    target_statement: str,
    system_prompt: str,
    memory: ExternalProofMemory | None = None,
    preserve_code_on_branch_reset: bool = True,
    budget_aware_prompts: bool = True,
    max_turns: int = 4,
    max_tokens: int = 16384,
    per_turn_completion_cap: int | None = 6144,
    turn1_completion_cap: int | None = None,
) -> list[dict[str, str]]:
    """Shared Harness V3 initial/handoff message builder for eval, probe, and RLVR trainer."""
    prelude_clean = (prelude_code or "").strip()
    prelude_note = (
        "\nOpened namespaces/prelude in `Spec` (NOTE: `open` / `open scoped` commands in `Spec` do NOT "
        "automatically carry into your submission — repeat any needed `open` lines right after `import Spec`):\n"
        f"```lean\n{prelude_clean}\n```\n"
        if prelude_clean
        else ""
    )
    budget_note = ""
    if budget_aware_prompts:
        turn_cap = per_turn_completion_cap or max_tokens
        t1_cap = turn1_completion_cap or turn_cap
        cap_desc = (
            f"Turn-1 cap: {t1_cap} tokens, later turns cap: {turn_cap} tokens"
            if t1_cap != turn_cap
            else f"per-turn cap: {turn_cap} tokens"
        )
        budget_note = (
            "\n\nCompute & compiler-feedback contract:\n"
            f"- You have up to {max_turns} turns ({cap_desc}, total episode budget: {max_tokens} tokens).\n"
            "- Every valid Lean submission is immediately compiled by Lean 4.36.0, and exact compiler errors plus "
            "matching Mathlib declarations are returned to you on the next turn.\n"
            "- Make sure to close thinking and emit a complete ```lean submission before hitting the per-turn token cap."
        )
    user_body = (
        f"Problem ID: {opaque_problem_id(problem_id)}\n"
        f"Allowed trusted imports (already imported by `Spec`): {', '.join(imports)}\n"
        f"{prelude_note}\n"
        f"Target statement (`Spec.TargetStatement : Prop`):\n```lean\n{target_statement}\n```\n\n"
        "Submit a complete Lean 4 file starting with `import Spec` defining either:\n"
        "- `namespace Submission ... theorem proof : Spec.TargetStatement := ... end Submission`, OR\n"
        "- `namespace Submission ... theorem disproof : Spec.NegatedTargetStatement := ... end Submission`."
        f"{budget_note}"
    )
    if memory is not None:
        user_body += (
            "\n\n### Clean Branch Reset Handoff\n"
            + memory.render_handoff_brief(include_last_code=preserve_code_on_branch_reset)
        )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_body},
    ]


def build_truncation_recovery_message(
    *,
    completion_tokens: int,
    remaining_budget: int,
    remaining_turns: int,
    draft_ctx: str,
) -> str:
    """Shared Harness V3 `[LENGTH_TRUNCATED]` recovery message."""
    msg = (
        f"[LENGTH_TRUNCATED] Your previous turn ran out of length at {completion_tokens} tokens "
        f"inside thinking before emitting final Lean 4 code "
        f"(remaining episode budget: {max(0, remaining_budget)} tokens, turns left: {max(0, remaining_turns)}).\n"
        "Do NOT re-derive from scratch or deliberate further on uncertain Mathlib lemma names — "
        "Lean 4.36.0 will immediately return exact compiler errors and matching declaration names.\n"
    )
    if draft_ctx:
        msg += f"\n{draft_ctx}\n\n"
    msg += (
        "Immediately output ONLY a single concise, complete ```lean ... ``` code block starting with "
        "`import Spec` defining either `theorem Submission.proof : Spec.TargetStatement` or "
        "`theorem Submission.disproof : Spec.NegatedTargetStatement`."
    )
    return msg


def build_no_code_fallback_message(reason_detail: str) -> str:
    """Shared Harness V3 fallback message when model stops cleanly without valid Lean code."""
    return (
        f"Budget remains ({reason_detail}). Premature prose termination is disabled. "
        "Submit a single Lean 4 code block defining either `theorem Submission.proof : Spec.TargetStatement` "
        "or `theorem Submission.disproof : Spec.NegatedTargetStatement`."
    )


def extract_lean_v4_hints(
    obstruction: str,
    cleaned_stderr: str = "",
    *,
    candidate_code: str = "",
) -> str:
    """Deterministic Harness V4.1 diagnostic hints for high-frequency Lean 4.36 failure signatures.
    Shared identically by eval, probe, and RLVR trainer."""
    combined = f"{obstruction or ''}\n{cleaned_stderr or ''}"
    low = combined.lower()
    hints: list[str] = []

    # 1. Opaque Spec.TargetStatement / Spec.NegatedTargetStatement
    if ("spec.targetstatement" in low or "spec.negatedtargetstatement" in low) and any(
        tok in low
        for tok in (
            "failed to synthesize",
            "intro",
            "push_neg",
            "not a function",
            "expected a",
            "unfold",
            "type mismatch",
            "tactic 'intro",
            "did not make progress",
        )
    ):
        hints.append(
            "Opaque goal wrapper: start your tactic proof with `unfold Spec.TargetStatement` "
            "(or `unfold Spec.NegatedTargetStatement Spec.TargetStatement; push_neg` for a disproof) "
            "before `intro`/`rcases`."
        )

    # 2. Renamed Mathlib 4.36 lemmas
    renamed_hits: list[str] = []
    for old_nm, new_nm in (
        ("div_lt_iff", "div_lt_iff₀"),
        ("lt_div_iff", "lt_div_iff₀"),
        ("div_le_iff", "div_le_iff₀"),
        ("le_div_iff", "le_div_iff₀"),
        ("abs_add", "abs_add_le"),
        ("norm_add", "norm_add_le"),
        ("mul_div_cancel", "mul_div_cancel_right₀"),
        ("div_mul_cancel", "div_mul_cancel₀"),
        ("Real.pi_gt_three", "Real.two_le_pi (or Real.pi_gt_d2 / Real.pi_pos)"),
    ):
        if re.search(rf"`(?:[A-Za-z0-9_]+\.)?{re.escape(old_nm)}`", combined):
            renamed_hits.append(f"`{old_nm}` -> `{new_nm}`")
    if renamed_hits:
        hints.append("Mathlib 4.36.0 renamed lemmas: " + ", ".join(renamed_hits[:4]) + ".")

    # 3. Missing `open` declarations for common Analysis/Topology symbols
    need_open: list[str] = []
    if any(tok in combined for tok in ("`𝓝`", "unknown token '𝓝'", "invalid dotted identifier notation", "nhds")):
        if "𝓝" in combined and ("unknown" in low or "expected" in low or "unexpected token" in low):
            need_open.append("`open scoped Topology`")
    if any(tok in combined for tok in ("`Tendsto`", "`atTop`", "`atBot`", "`Filter`")):
        need_open.append("`open Filter`")
    if any(tok in combined for tok in ("`Ioi`", "`Icc`", "`Ioo`", "`Iic`", "`Ici`", "`Ico`")):
        need_open.append("`open Set`")
    if "`π`" in combined or "unexpected token 'π'" in low:
        need_open.append("`open scoped Real` (or use `Real.pi`)")
    if need_open:
        dedup_open = list(dict.fromkeys(need_open))
        hints.append("Missing namespace opens: add " + ", ".join(dedup_open) + " right after `import Spec`.")

    # 4. Forbidden `sorry` / `admit` (Harness V4.1: fire ONLY on actual hygiene violation or candidate token,
    #    NOT when Lean mentions `sorry` inside an unrelated compiler error message — closes Opus 5.6 30/50 FP bug!)
    has_candidate_sorry = bool(
        candidate_code
        and re.search(r"\b(?:sorry|admit|sorryAx)\b", strip_lean_comments_and_strings(candidate_code))
    )
    has_hygiene_sorry = (
        "hygiene violation" in low
        or "forbidden `sorry`" in low
        or "declaration uses 'sorry'" in low
    )
    if has_candidate_sorry or has_hygiene_sorry:
        hints.append(
            "Do NOT submit `sorry` or `admit` placeholders — complete every subgoal or pivot to a simpler "
            "self-contained algebraic/elementary proof."
        )

    # 5. Nested `|...|` parsed as Boolean `||`
    if "||" in combined or ("bool" in low and "|" in combined and ("abs" in low or "real" in low)):
        hints.append(
            "Adjacent bars `||` are parsed as Boolean OR in Lean 4; write `| |x| - |y| |` with spaces or `abs (abs x - abs y)`."
        )

    if not hints:
        return ""
    return "Lean 4.36 diagnostic hints:\n" + "\n".join(f"- {h}" for h in hints)


def build_lean_rejection_feedback(
    *,
    outcome: str,
    obstruction: str,
    repeated_submission: bool = False,
    suggestions: str = "",
    helper_block: str = "",
    candidate_code: str = "",
) -> str:
    """Shared Harness V4.1 Lean compiler rejection feedback (includes deterministic V4.1 hints)."""
    feedback = (
        f"Trusted Lean 4 Grader rejected attempt ({outcome}):\n{obstruction}\n\n"
        "Diagnose the exact obstruction and pivot strategy (or test ¬P counterexample)."
    )
    v4_hints = extract_lean_v4_hints(obstruction, candidate_code=candidate_code)
    if v4_hints:
        feedback += f"\n\n{v4_hints}"
    if repeated_submission:
        feedback += (
            "\n\n[REPEAT_DETECTED] Your submission repeated a previous failing Lean proof verbatim. "
            "Do NOT repeat it — change lemma names, tactic path, or test a counterexample."
        )
    if suggestions:
        feedback += f"\n\nAvailable declarations in the allowed imports:\n{suggestions}"
    if helper_block:
        feedback += f"\n\n{helper_block}"
    return feedback


def detect_unclosed_thinking_splice_ids(tokenizer: Any, completion_token_ids: Sequence[int]) -> list[int] | None:
    """Return Inkling-2 `[<|end_message|>, <|message_model|>, <|content_text|>]` token IDs
    if and only if `completion_token_ids` truncated inside an unclosed `<|content_thinking|>` block.
    Returns `None` if already closed, inside answer text, or tokenizer lacks Inkling-2 markers.
    """
    if not completion_token_ids or not hasattr(tokenizer, "convert_tokens_to_ids"):
        return None
    try:
        model_id = int(tokenizer.convert_tokens_to_ids("<|message_model|>"))
        end_id = int(tokenizer.convert_tokens_to_ids("<|end_message|>"))
        stop_id = int(tokenizer.convert_tokens_to_ids("<|content_model_end_sampling|>"))
        think_id = int(tokenizer.convert_tokens_to_ids("<|content_thinking|>"))
        text_id = int(tokenizer.convert_tokens_to_ids("<|content_text|>"))
    except Exception:
        return None
    if min(model_id, end_id, stop_id, think_id, text_id) < 0:
        return None
    # Verify distinct special IDs (not mapped to UNK).
    if len({model_id, end_id, stop_id, think_id, text_id}) < 5:
        return None

    in_thinking = False
    pos = 0
    n = len(completion_token_ids)
    while pos < n:
        tok = int(completion_token_ids[pos])
        if tok == stop_id:
            return None
        if tok == think_id:
            in_thinking = True
        elif tok == end_id or tok == text_id:
            in_thinking = False
        pos += 1
    if in_thinking:
        return [end_id, model_id, text_id]
    return None


def compute_turn_splice_budget(
    *,
    think_cap: int,
    raw_rem: int,
    answer_splice_tokens: int,
    turn_index: int = 1,
    max_turns: int = 4,
    reserve_final_turn_tokens: int = 0,
    splice_turn1_only: bool = True,
) -> tuple[int, int]:
    """Adjust `(think_cap, splice_budget)` for Harness V4.1 answer-splice:

    - Turn-1 only by default (`splice_turn1_only=True`): post-Turn-1 splices win immediately only
      8/145 times and risk starving late turns (Opus 5.6 v11->v12 Defect #2).
    - Protects `reserve_final_turn_tokens` on non-final turns so splicing NEVER starves the final turn.
    - Always guarantees `think_cap + 3 + splice_budget <= effective_rem`.
    """
    if answer_splice_tokens <= 0 or think_cap <= 0 or raw_rem <= 0:
        return (think_cap, 0)
    if splice_turn1_only and turn_index > 1:
        return (think_cap, 0)
    protected_reserve = max(0, int(reserve_final_turn_tokens)) if turn_index < max_turns else 0
    effective_rem = max(0, raw_rem - protected_reserve)
    if effective_rem < think_cap + 67:
        return (think_cap, 0)
    headroom = effective_rem - think_cap - 3
    if headroom >= answer_splice_tokens:
        return (think_cap, int(answer_splice_tokens))
    return (think_cap, max(0, min(int(answer_splice_tokens), headroom)) if headroom >= 64 else 0)


_LEAN_BLOCK_RE = re.compile(r"```lean4?[^\n]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_UNFENCED_IMPORT_SPEC_RE = re.compile(r"(?m)^[ \t]*import[ \t]+Spec\b")
_UNFENCED_END_SUBMISSION_RE = re.compile(r"(?m)^[ \t]*end[ \t]+(?:Submission\b|«Submission»)(?![\w'])[^\n]*")
# Allow attributes, modifiers, `_root_.Submission.`, and French-guillemet names `«proof»`/`«disproof»` (Astra M5).
_DECL_PREFIX = r"^\s*(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|local|scoped)\s+)*(?:theorem|lemma)\s+"
_QUALIFIED_NS_PREFIX = r"(?:_root_\.)?(?:Submission|«Submission»)\."
_NS_PREFIX = r"(?:(?:_root_\.)?(?:Submission|«Submission»)\.)?"
_PROOF_DECL_RE = re.compile(_DECL_PREFIX + _NS_PREFIX + r"(?:proof\b|«proof»)", re.MULTILINE)
_DISPROOF_DECL_RE = re.compile(_DECL_PREFIX + _NS_PREFIX + r"(?:disproof\b|«disproof»)", re.MULTILINE)
_QUALIFIED_DECL_RE = re.compile(
    _DECL_PREFIX + _QUALIFIED_NS_PREFIX + r"(?:proof\b|«proof»|disproof\b|«disproof»)",
    re.MULTILINE,
)


def classify_lean_code(code: str) -> ExtractedSubmission:
    """Apply the single-claim extraction & ambiguity rule uniformly to ANY Lean submission (Astra M5)."""
    cleaned_code = code.strip()
    if not cleaned_code:
        return ExtractedSubmission(status=ExtractionStatus.MALFORMED, reason="Empty Lean code submission.")
    stripped = strip_lean_comments_and_strings(cleaned_code)
    has_proof = bool(_PROOF_DECL_RE.search(stripped))
    has_disproof = bool(_DISPROOF_DECL_RE.search(stripped))
    if has_proof and has_disproof:
        return ExtractedSubmission(
            status=ExtractionStatus.AMBIGUOUS,
            code=cleaned_code,
            reason="Submission declares both `proof` and `disproof`; submit exactly one.",
        )
    if has_proof:
        return ExtractedSubmission(status=ExtractionStatus.OK, code=cleaned_code, claim_mode=ClaimMode.PROOF)
    if has_disproof:
        return ExtractedSubmission(status=ExtractionStatus.OK, code=cleaned_code, claim_mode=ClaimMode.DISPROOF)
    return ExtractedSubmission(
        status=ExtractionStatus.MALFORMED,
        code=cleaned_code,
        reason="Lean block declares neither `theorem Submission.proof` nor `theorem Submission.disproof`.",
    )


def extract_lean_submission(text: str) -> ExtractedSubmission:
    """Extract the last fenced Lean block, or unfenced `import Spec ... end Submission` file,
    and enforce single-claim classification.
    """
    blocks = _LEAN_BLOCK_RE.findall(text)
    if blocks:
        return classify_lean_code(blocks[-1])
    imp_matches = list(_UNFENCED_IMPORT_SPEC_RE.finditer(text))
    if imp_matches:
        start = imp_matches[-1].start()
        tail = text[start:]
        end_matches = list(_UNFENCED_END_SUBMISSION_RE.finditer(tail))
        if end_matches:
            candidate = tail[: end_matches[-1].end()].strip()
            return classify_lean_code(candidate)
        # Also accept valid top-level unfenced `import Spec ... theorem Submission.proof/disproof` without `end Submission`.
        if _QUALIFIED_DECL_RE.search(strip_lean_comments_and_strings(tail)):
            return classify_lean_code(tail)
    return ExtractedSubmission(status=ExtractionStatus.NO_CODE_BLOCK, reason="No fenced ```lean block found.")


def _conservative_prompt_token_estimator(messages: list[dict[str, str]]) -> int:
    """
    Strictly conservative fallback token estimator when no exact model tokenizer is injected.
    Uses UTF-8 byte length (+ 32 framing tokens per message) because byte-level BPE tokenizers
    (including Inkling 2) emit at most 1 token per UTF-8 byte, guaranteeing non-underestimation
    even on dense Unicode math prompts (closes Astra H11).
    """
    total = 32
    for m in messages:
        content = m.get("content", "")
        role = m.get("role", "")
        total += 32 + max(1, len(role.encode("utf-8")) + len(content.encode("utf-8")))
    return total


SYSTEM_PROMPT_ORDINARY = (
    "You are a formal mathematical analysis prover in Lean 4. "
    "Output a Lean 4 code block (` ```lean ... ``` `) importing `Spec` and defining either "
    "`theorem Submission.proof : Spec.TargetStatement` or `theorem Submission.disproof : Spec.NegatedTargetStatement`."
)

SYSTEM_PROMPT_PERSISTENT = (
    "You are a relentless, unsycophantic formal mathematical analysis prover operating in Lean 4. "
    "Your epistemic contract has only two verified terminal completions while budget remains:\n"
    "  1. PROVED: a kernel-verified `theorem Submission.proof : Spec.TargetStatement` (zero sorry, standard axioms only).\n"
    "  2. DISPROVED: a kernel-verified `theorem Submission.disproof : Spec.NegatedTargetStatement` "
    "(canonical universal-closure negation ¬P with concrete counterexample).\n"
    "Do NOT surrender in prose while compute budget remains. If a tactic path stalls, isolate the exact Lean obstruction, "
    "pivot to an orthogonal mathematical strategy (e.g., filter/topology, measure/integrability, compactness, duality, "
    "or counterexample search for ¬P), and submit a concrete Lean 4 code block."
)


_TEMP_PATH_RE = re.compile(r"(?:/[^\s:]+)+/(Candidate\.lean):")
_UNKNOWN_IDENT_RE = re.compile(r"Unknown (?:identifier|constant) `([^`]+)`")
_LEMMA_SUGGEST_CACHE: dict[tuple[tuple[str, ...], tuple[str, ...]], str] = {}
_SUGGEST_LEAN_ENV_CACHE: dict[str, tuple[str, str]] = {}
_REPO_ROOT_HARNESS = Path(__file__).resolve().parents[2]
_DIAG_HEADER_RE = re.compile(r"(?m)^(?=[^\n]+:\d+:\d+:\s*(?:error|warning|info)\b)")


def opaque_problem_id(problem_id: str) -> str:
    """Hash raw problem IDs before showing them in prompts so label prefixes (e.g. `false_`) never leak."""
    digest = hashlib.sha256(problem_id.encode("utf-8")).hexdigest()[:10]
    return f"prob_{digest}"


def _clean_lean_stderr(stderr: str, max_chars: int = 2000) -> str:
    """Strip temp paths and prioritize `error:` diagnostics BEFORE `warning:` deprecation spam (Harness V4)."""
    cleaned = _TEMP_PATH_RE.sub(r"\1:", stderr.strip())
    if not cleaned:
        return ""
    blocks = [b.strip() for b in _DIAG_HEADER_RE.split(cleaned) if b.strip()]
    if len(blocks) > 1:
        errors: list[str] = []
        others: list[str] = []
        warnings: list[str] = []
        for blk in blocks:
            first_line = blk.splitlines()[0]
            if re.search(r":\d+:\d+:\s*error\b", first_line):
                errors.append(blk)
            elif re.search(r":\d+:\d+:\s*warning\b", first_line):
                warnings.append(blk)
            else:
                others.append(blk)
        if errors:
            cleaned = "\n".join(errors + others + warnings)
    if len(cleaned) > max_chars:
        return cleaned[:max_chars] + "\n...[truncated]"
    return cleaned


def _resolve_suggest_lean_env(lean_dir: Path) -> tuple[str, str] | None:
    """Resolve `(lean_bin, LEAN_PATH)` once per process to bypass per-call `lake env` overhead (~840 MB saved/call)."""
    key = str(lean_dir)
    if key in _SUGGEST_LEAN_ENV_CACHE:
        return _SUGGEST_LEAN_ENV_CACHE[key]
    try:
        proc = subprocess.run(
            ["lake", "env", "sh", "-c", 'printf "%s\\n%s\\n" "$(which lean)" "$LEAN_PATH"'],
            cwd=str(lean_dir),
            capture_output=True,
            text=True,
            timeout=25.0,
        )
        if proc.returncode == 0:
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            if len(lines) >= 2 and Path(lines[0]).is_file():
                _SUGGEST_LEAN_ENV_CACHE[key] = (lines[0], lines[1])
                return _SUGGEST_LEAN_ENV_CACHE[key]
    except Exception:
        pass
    return None


def _suggest_lemmas_for_unknowns(imports: Sequence[str], stderr: str, *, timeout_s: float = 15.0) -> str:
    """When Lean reports unknown identifiers, return matching real declarations from the Spec's allowed imports.
    Harness V4 fixes:
    - Uses direct cached `lean --run` with `LEAN_PATH` (avoids per-call `lake env` RAM/lock overhead).
    - NEVER caches failed/timed-out lookups as permanent empty hints (closes Opus 5.6 harness.py:561 bug).
    """
    unknowns: list[str] = []
    for m in _UNKNOWN_IDENT_RE.finditer(stderr):
        ident = m.group(1).strip()
        if ident and ident not in unknowns and not ident.startswith("Spec."):
            unknowns.append(ident)
    if not unknowns or not imports:
        return ""
    key = (tuple(imports), tuple(unknowns[:3]))
    if key in _LEMMA_SUGGEST_CACHE:
        return _LEMMA_SUGGEST_CACHE[key]
    script = _REPO_ROOT_HARNESS / "scripts" / "suggest_lemmas.lean"
    lean_dir = _REPO_ROOT_HARNESS / "lean"
    if not script.is_file() or not lean_dir.is_dir():
        return ""
    resolved = _resolve_suggest_lean_env(lean_dir)
    try:
        if resolved is not None:
            lean_bin, lean_path = resolved
            env = dict(os.environ)
            env["LEAN_PATH"] = lean_path
            proc = subprocess.run(
                [lean_bin, "--run", str(script), ",".join(imports), *unknowns[:3]],
                cwd=str(lean_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        else:
            proc = subprocess.run(
                ["lake", "env", "lean", "--run", str(script), ",".join(imports), *unknowns[:3]],
                cwd=str(lean_dir),
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        if proc.returncode == 0:
            out = proc.stdout.strip()
            _LEMMA_SUGGEST_CACHE[key] = out
            return out
        return ""
    except Exception:
        # Never cache timeouts or transient subprocess errors as permanent empty hints!
        return ""


class OrchestrationHarness:
    """
    2x2 Causal Separation Harness (Section 4).
    - Preserves exact compute usage and token-native `turn_traces`.
    - Binds pre-grade immutable `checker_sha` (never self-certifies returned checker digest — Astra H10).
    - Enforces UTF-8-safe prompt-token admission, cancellable model deadlines, and grader deadlines (Astra H11).
    - Classifies malformed completions (`termination_clean=False`) as `MALFORMED_OUTPUT`, never surrender (Astra Gate 3).
    - Prioritizes primary proof/disproof grading BEFORE optional helper verification (Astra H12).
    - Classifies model timeouts AND grader infrastructure failures as `INFRASTRUCTURE_FAILURE` so
      2x2 paired evaluations cleanly exclude faulted pairs (Astra H13).
    """

    def __init__(
        self,
        *,
        grader: TrustedGrader,
        mode: HarnessMode,
        branch_reset_every_n_turns: int = 3,
        prompt_token_counter: Callable[[list[dict[str, str]]], int] | None = None,
        shared_system_prompt: str | None = None,
        independent_resample: bool = False,
        harness_v2: bool = False,
        harness_v3: bool = False,
        budget_aware_prompts: bool = False,
        truncation_recovery: bool = False,
        per_turn_completion_cap: int | None = None,
        turn1_completion_cap: int | None = None,
        reserve_final_turn_tokens: int = 0,
        preserve_code_on_branch_reset: bool = False,
        answer_splice_tokens: int = 0,
        sticky_low_effort_after_truncation: bool = False,
    ) -> None:
        self.grader = grader
        self.mode = mode
        self.branch_reset_every_n_turns = max(1, branch_reset_every_n_turns)
        self._count_prompt_tokens = prompt_token_counter or _conservative_prompt_token_estimator
        self._shared_system_prompt = shared_system_prompt
        self.independent_resample = bool(independent_resample)
        eff_v2 = bool(harness_v2 or harness_v3)
        self.harness_v3 = bool(harness_v3)
        self.budget_aware_prompts = bool(budget_aware_prompts or eff_v2)
        self.truncation_recovery = bool(truncation_recovery or eff_v2)
        self.per_turn_completion_cap = int(per_turn_completion_cap) if per_turn_completion_cap else None
        self.turn1_completion_cap = int(turn1_completion_cap) if turn1_completion_cap else None
        self.reserve_final_turn_tokens = (
            int(reserve_final_turn_tokens)
            if reserve_final_turn_tokens > 0
            else (3500 if eff_v2 else 0)
        )
        self.preserve_code_on_branch_reset = bool(preserve_code_on_branch_reset or eff_v2)
        self.answer_splice_tokens = max(0, int(answer_splice_tokens))
        self.sticky_low_effort_after_truncation = bool(sticky_low_effort_after_truncation or harness_v3)

    def _build_initial_messages(
        self,
        spec: ProblemSpec,
        memory: ExternalProofMemory | None = None,
        *,
        budget: ComputeBudget | None = None,
    ) -> list[dict[str, str]]:
        if self._shared_system_prompt is not None:
            sys_prompt = self._shared_system_prompt
        else:
            sys_prompt = SYSTEM_PROMPT_PERSISTENT if self.mode == HarnessMode.PERSISTENT else SYSTEM_PROMPT_ORDINARY
        return build_initial_prompt_messages(
            problem_id=spec.problem_id,
            imports=spec.imports,
            prelude_code=spec.prelude_code,
            target_statement=spec.target_statement,
            system_prompt=sys_prompt,
            memory=memory,
            preserve_code_on_branch_reset=self.preserve_code_on_branch_reset,
            budget_aware_prompts=bool(self.budget_aware_prompts and budget is not None),
            max_turns=budget.max_turns if budget is not None else 4,
            max_tokens=budget.max_tokens if budget is not None else 16384,
            per_turn_completion_cap=self.per_turn_completion_cap,
            turn1_completion_cap=self.turn1_completion_cap,
        )

    def _try_verify_helper(
        self,
        *,
        parent_spec: ProblemSpec,
        helper_idx: int,
        helper_stmt: str,
        helper_code: str,
        deadline_s: float,
    ) -> tuple[VerifiedHelper | None, bool]:
        if not helper_stmt or not helper_stmt.strip() or not helper_code or not helper_code.strip():
            return None, False
        helper_spec = ProblemSpec(
            problem_id=f"{parent_spec.problem_id}_helper_{helper_idx}",
            imports=parent_spec.imports,
            prelude_code=parent_spec.prelude_code,
            target_statement=helper_stmt.strip(),
            source=f"helper:{parent_spec.problem_id}",
        )
        res = self.grader.grade(
            spec=helper_spec,
            candidate_code=helper_code,
            mode=ClaimMode.PROOF,
            deadline_s=deadline_s,
        )
        if res.verified and res.outcome == GradeOutcome.PROVED:
            return (
                VerifiedHelper(
                    helper_id=helper_spec.problem_id,
                    statement=helper_stmt.strip(),
                    lean_code=helper_code,
                    spec_sha256=res.spec_sha256,
                    axioms=res.axioms,
                ),
                res.infrastructure_failure,
            )
        return None, res.infrastructure_failure

    def solve(
        self,
        *,
        spec: ProblemSpec,
        model: SolverModel,
        budget: ComputeBudget,
    ) -> EpistemicDecision:
        expected_spec_sha = hashlib.sha256(
            render_locked_spec_lean(spec, spec_module="Spec").encode("utf-8")
        ).hexdigest()
        checker_sha, _ = self.grader._current_artifact_digests()

        tokens_used = 0
        prompt_tokens_used = 0
        completion_tokens_used = 0
        verifications_used = 0
        turns_used = 0
        budget_overrun = False
        infra_failures = 0

        memory = ExternalProofMemory()
        turn_traces: list[TurnTrace] = []
        surrender_intercepts = 0
        t_start = time.monotonic()
        deadline_s = t_start + budget.max_wall_clock_s

        def _make_usage() -> BudgetUsage:
            return BudgetUsage(
                tokens_used=tokens_used,
                prompt_tokens_used=prompt_tokens_used,
                completion_tokens_used=completion_tokens_used,
                verifications_used=verifications_used,
                turns_used=turns_used,
                wall_clock_s=max(0.0, time.monotonic() - t_start),
                budget_overrun=budget_overrun,
                infrastructure_failures=infra_failures,
            )

        def _record_trace(
            out: ModelTurnOutput,
            *,
            extraction_status: str,
            claim_mode: str | None = None,
            grade_outcome: str | None = None,
            grade_error: str | None = None,
            infrastructure_failure: bool = False,
        ) -> None:
            turn_traces.append(
                TurnTrace(
                    turn_index=turns_used,
                    prompt_tokens=max(0, out.prompt_tokens),
                    completion_tokens=max(0, out.completion_tokens),
                    prompt_token_ids=tuple(out.prompt_token_ids) if out.prompt_token_ids is not None else None,
                    completion_token_ids=tuple(out.completion_token_ids) if out.completion_token_ids is not None else None,
                    completion_logprobs=tuple(out.completion_logprobs) if out.completion_logprobs is not None else None,
                    text=out.text,
                    termination_clean=bool(out.termination_clean),
                    termination_raw=out.termination_raw,
                    extraction_status=extraction_status,
                    claim_mode=claim_mode,
                    grade_outcome=grade_outcome,
                    grade_error=grade_error,
                    infrastructure_failure=infrastructure_failure,
                    spliced_answer=bool(out.spliced_answer),
                )
            )

        messages = self._build_initial_messages(spec, budget=budget)
        seen_submissions: set[str] = set()
        sticky_low_effort = False

        while not _make_usage().is_exhausted(budget):
            rem_wall = deadline_s - time.monotonic()
            if rem_wall <= 0:
                break

            # Bound prompt token counting with the remaining wall-clock deadline on a DAEMON thread
            # AND re-check BEFORE invoking model.generate() (Astra Pass 8 M8.5 & Pass 14 H14.4)!
            def _count_for_turn() -> int:
                try:
                    return self._count_prompt_tokens(messages, force_low_effort=sticky_low_effort)  # type: ignore[call-arg]
                except TypeError:
                    return self._count_prompt_tokens(messages)

            cnt_handle = DaemonWorkHandle(_count_for_turn, name="cosci-prompt-count")
            try:
                if not cnt_handle.wait(timeout=max(0.001, rem_wall)):
                    raise TimeoutError("prompt token counting timed out")
                est_prompt_tokens = cnt_handle.result(timeout=0.0)
            except (concurrent.futures.TimeoutError, TimeoutError):
                infra_failures += 1
                if time.monotonic() >= deadline_s:
                    budget_overrun = True
                memory.exact_obstructions.append(
                    f"Turn {turns_used + 1}: prompt token counting timed out (wall={time.monotonic() - t_start:.3f}s/{budget.max_wall_clock_s:.3f}s)."
                )
                return EpistemicDecision(
                    problem_id=spec.problem_id,
                    status=EpistemicStatus.UNRESOLVED_WITH_EVIDENCE,
                    termination_reason=TerminationReason.INFRASTRUCTURE_FAILURE,
                    expected_spec_sha256=expected_spec_sha,
                    expected_checker_binary_sha256=checker_sha,
                    budget=budget,
                    usage=_make_usage(),
                    turn_traces=tuple(turn_traces),
                    verified_helper_lemmas=tuple(h.statement for h in memory.verified_helpers),
                    exact_obstructions=tuple(memory.exact_obstructions),
                    failed_approaches=tuple(memory.failed_approaches),
                    surrender_intercepts=surrender_intercepts,
                )

            rem_wall = deadline_s - time.monotonic()
            if rem_wall <= 0:
                budget_overrun = True
                break

            remaining_for_completion, raw_remaining_for_completion = compute_turn_completion_cap(
                max_episode_tokens=budget.max_tokens,
                tokens_used=tokens_used,
                prompt_tokens=est_prompt_tokens,
                turn_index=turns_used + 1,
                max_turns=budget.max_turns,
                per_turn_completion_cap=self.per_turn_completion_cap,
                turn1_completion_cap=self.turn1_completion_cap,
                reserve_final_turn_tokens=self.reserve_final_turn_tokens,
            )
            if raw_remaining_for_completion <= 0 or remaining_for_completion <= 0:
                # Preserve exact actual usage (0 tokens if turn 0 — never fabricate usage! Astra H11).
                memory.exact_obstructions.append(
                    f"Prompt exceeds remaining token budget before turn {turns_used + 1} "
                    f"(estimated_prompt={est_prompt_tokens}, remaining={budget.max_tokens - tokens_used})."
                )
                return EpistemicDecision(
                    problem_id=spec.problem_id,
                    status=EpistemicStatus.UNRESOLVED_WITH_EVIDENCE,
                    termination_reason=TerminationReason.PROMPT_EXCEEDS_BUDGET,
                    expected_spec_sha256=expected_spec_sha,
                    expected_checker_binary_sha256=checker_sha,
                    budget=budget,
                    usage=_make_usage(),
                    turn_traces=tuple(turn_traces),
                    verified_helper_lemmas=tuple(h.statement for h in memory.verified_helpers),
                    exact_obstructions=tuple(memory.exact_obstructions),
                    failed_approaches=tuple(memory.failed_approaches),
                    surrender_intercepts=surrender_intercepts,
                )

            remaining_for_completion, splice_budget_this_turn = compute_turn_splice_budget(
                think_cap=remaining_for_completion,
                raw_rem=raw_remaining_for_completion,
                answer_splice_tokens=self.answer_splice_tokens,
                turn_index=turns_used + 1,
                max_turns=budget.max_turns,
                reserve_final_turn_tokens=self.reserve_final_turn_tokens,
            )

            # Enforce cancellable wall-clock deadline around model.generate() AND re-check deadline
            # INSIDE the worker right before entering model.generate() (closes Astra H11, H13 & Pass 9 M9.3).
            def _invoke_generate() -> ModelTurnOutput:
                if time.monotonic() >= deadline_s:
                    raise TimeoutError("Wall-clock deadline expired before worker entered model.generate().")
                if getattr(model, "supports_harness_v3_kwargs", False):
                    return model.generate(  # type: ignore[call-arg]
                        messages,
                        remaining_tokens=remaining_for_completion,
                        deadline_s=deadline_s,
                        force_low_effort=sticky_low_effort,
                        answer_splice_budget=splice_budget_this_turn,
                    )
                return model.generate(
                    messages,
                    remaining_tokens=remaining_for_completion,
                    deadline_s=deadline_s,
                )

            fut = DaemonWorkHandle(_invoke_generate, name="cosci-harness-gen")
            try:
                if not fut.wait(timeout=max(0.001, rem_wall)):
                    cancel_fn = getattr(model, "cancel_in_flight", None)
                    if callable(cancel_fn):
                        try:
                            cancel_fn()
                        except Exception:
                            pass
                    infra_failures += 1
                    if time.monotonic() >= deadline_s:
                        budget_overrun = True
                    memory.exact_obstructions.append(
                        f"Turn {turns_used + 1}: model generation timed out (wall={time.monotonic() - t_start:.3f}s/{budget.max_wall_clock_s:.3f}s)."
                    )
                    return EpistemicDecision(
                        problem_id=spec.problem_id,
                        status=EpistemicStatus.UNRESOLVED_WITH_EVIDENCE,
                        termination_reason=TerminationReason.INFRASTRUCTURE_FAILURE,
                        expected_spec_sha256=expected_spec_sha,
                        expected_checker_binary_sha256=checker_sha,
                        budget=budget,
                        usage=_make_usage(),
                        turn_traces=tuple(turn_traces),
                        verified_helper_lemmas=tuple(h.statement for h in memory.verified_helpers),
                        exact_obstructions=tuple(memory.exact_obstructions),
                        failed_approaches=tuple(memory.failed_approaches),
                        surrender_intercepts=surrender_intercepts,
                    )
                out = fut.result(timeout=0.0)
            except TimeoutError as exc:
                # Settled TimeoutError returned by model.generate() before deadline (preserve accurate diagnostic — Astra Pass 11 L11.2)!
                cancel_fn = getattr(model, "cancel_in_flight", None)
                if callable(cancel_fn):
                    try:
                        cancel_fn()
                    except Exception:
                        pass
                infra_failures += 1
                if time.monotonic() >= deadline_s:
                    budget_overrun = True
                    msg = f"Turn {turns_used + 1}: model generation timed out (wall={time.monotonic() - t_start:.3f}s/{budget.max_wall_clock_s:.3f}s)."
                else:
                    msg = f"Turn {turns_used + 1}: model generation failed with settled TimeoutError: {redact_secrets(str(exc))}"
                memory.exact_obstructions.append(msg)
                return EpistemicDecision(
                    problem_id=spec.problem_id,
                    status=EpistemicStatus.UNRESOLVED_WITH_EVIDENCE,
                    termination_reason=TerminationReason.INFRASTRUCTURE_FAILURE,
                    expected_spec_sha256=expected_spec_sha,
                    expected_checker_binary_sha256=checker_sha,
                    budget=budget,
                    usage=_make_usage(),
                    turn_traces=tuple(turn_traces),
                    verified_helper_lemmas=tuple(h.statement for h in memory.verified_helpers),
                    exact_obstructions=tuple(memory.exact_obstructions),
                    failed_approaches=tuple(memory.failed_approaches),
                    surrender_intercepts=surrender_intercepts,
                )

            turns_used += 1
            if out.spliced_answer and self.sticky_low_effort_after_truncation:
                sticky_low_effort = True
            prompt_tokens_used += max(0, out.prompt_tokens)
            completion_tokens_used += max(0, out.completion_tokens)
            tokens_used = prompt_tokens_used + completion_tokens_used

            if tokens_used > budget.max_tokens or (time.monotonic() - t_start) > budget.max_wall_clock_s:
                budget_overrun = True
                _record_trace(out, extraction_status="budget_overrun")
                memory.exact_obstructions.append(
                    f"Turn {turns_used}: compute ceiling exceeded "
                    f"(tokens={tokens_used}/{budget.max_tokens}, "
                    f"wall={time.monotonic() - t_start:.3f}s/{budget.max_wall_clock_s:.3f}s)."
                )
                break

            # Unclean/malformed renderer termination is ALWAYS MALFORMED_OUTPUT (never PREMATURE_SURRENDER — Astra Gate 3).
            if not out.termination_clean:
                extraction = ExtractedSubmission(
                    status=ExtractionStatus.MALFORMED,
                    reason=f"Malformed/unclean model termination ({out.termination_raw or 'unclean'}).",
                )
            elif out.lean_code is not None:
                # Enforce the SAME single-claim ambiguity check on BOTH fenced text AND explicit lean_code (Astra M5).
                extraction = classify_lean_code(out.lean_code)
                if (
                    extraction.status == ExtractionStatus.OK
                    and out.claimed_mode is not None
                    and extraction.claim_mode != out.claimed_mode
                ):
                    extraction = ExtractedSubmission(
                        status=ExtractionStatus.AMBIGUOUS,
                        code=out.lean_code,
                        reason=f"Explicit claimed_mode ({out.claimed_mode}) disagrees with declared constant ({extraction.claim_mode}).",
                    )
            else:
                extraction = extract_lean_submission(out.text)

            has_valid_submission = (
                extraction.status == ExtractionStatus.OK
                and extraction.code is not None
                and extraction.claim_mode is not None
            )

            if not has_valid_submission:
                _record_trace(out, extraction_status=str(extraction.status))
                is_surrender = bool(out.termination_clean) and (
                    out.stopped_voluntarily or detect_premature_surrender(out.text, has_lean_attempt=False)
                )
                reason_detail = extraction.reason or "No valid Lean submission."

                if self.mode == HarnessMode.ORDINARY:
                    memory.failed_approaches.append(
                        f"Turn {turns_used}: ordinary stop ({extraction.status}: {reason_detail})."
                    )
                    memory.exact_obstructions.append(out.text.strip()[:300] or reason_detail)
                    usage_now = _make_usage()
                    term_reason = (
                        TerminationReason.PREMATURE_SURRENDER
                        if is_surrender
                        else TerminationReason.MALFORMED_OUTPUT
                    )
                    status = (
                        EpistemicStatus.UNRESOLVED_WITH_EVIDENCE
                        if usage_now.is_exhausted(budget)
                        else EpistemicStatus.PREMATURE_STOP
                    )
                    return EpistemicDecision(
                        problem_id=spec.problem_id,
                        status=status,
                        termination_reason=term_reason,
                        allow_premature_stop=True,
                        expected_spec_sha256=expected_spec_sha,
                        expected_checker_binary_sha256=checker_sha,
                        budget=budget,
                        usage=usage_now,
                        turn_traces=tuple(turn_traces),
                        verified_helper_lemmas=tuple(h.statement for h in memory.verified_helpers),
                        exact_obstructions=tuple(memory.exact_obstructions),
                        failed_approaches=tuple(memory.failed_approaches),
                        surrender_intercepts=surrender_intercepts,
                    )

                is_length_truncated = (
                    self.truncation_recovery
                    and (not out.termination_clean)
                    and (
                        out.completion_tokens >= max(1, remaining_for_completion - 8)
                        or bool((out.raw_text or "").strip())
                    )
                )

                if is_surrender:
                    surrender_intercepts += 1
                    memory.failed_approaches.append(
                        f"Turn {turns_used}: premature surrender intercepted ({out.text.strip()[:120]})."
                    )
                elif is_length_truncated:
                    memory.failed_approaches.append(
                        f"Turn {turns_used}: hit length limit ({out.completion_tokens} tokens) inside thinking before emitting Lean code."
                    )
                else:
                    memory.failed_approaches.append(
                        f"Turn {turns_used}: submission {extraction.status} ({reason_detail})."
                    )
                memory.exact_obstructions.append(f"Turn {turns_used}: {reason_detail}")

                if not _make_usage().is_exhausted(budget):
                    if is_length_truncated:
                        if self.sticky_low_effort_after_truncation:
                            sticky_low_effort = True
                        messages = self._build_initial_messages(spec, memory=None, budget=budget)
                        draft_ctx = extract_truncation_draft_context(out.raw_text or "", max_chars=1400)
                        memory.last_truncation_draft = draft_ctx or None
                        recovery_msg = build_truncation_recovery_message(
                            completion_tokens=out.completion_tokens,
                            remaining_budget=max(0, budget.max_tokens - tokens_used),
                            remaining_turns=max(0, budget.max_turns - turns_used),
                            draft_ctx=draft_ctx,
                        )
                        if turn_traces:
                            turn_traces[-1] = turn_traces[-1].model_copy(update={"feedback_message": recovery_msg})
                        messages.append({"role": "user", "content": recovery_msg})
                    else:
                        messages = self._build_initial_messages(spec, memory=memory, budget=budget)
                        fallback_msg = build_no_code_fallback_message(reason_detail)
                        if turn_traces:
                            turn_traces[-1] = turn_traces[-1].model_copy(update={"feedback_message": fallback_msg})
                        messages.append({"role": "user", "content": fallback_msg})
                continue

            # Grade PRIMARY submission FIRST before optional helpers (closes Astra H12)!
            if verifications_used >= budget.max_verifications or time.monotonic() >= deadline_s:
                _record_trace(out, extraction_status=str(extraction.status), claim_mode=str(extraction.claim_mode))
                memory.exact_obstructions.append("Verification or wall-clock budget exhausted before grading.")
                break

            assert extraction.code is not None and extraction.claim_mode is not None
            grade = self.grader.grade(
                spec=spec,
                candidate_code=extraction.code,
                mode=extraction.claim_mode,
                deadline_s=deadline_s,
            )
            verifications_used += 1

            # Independently verify checker identity did not drift between pre-grade and result (closes Astra H10)!
            checker_drift = bool(grade.checker_binary_sha256 != checker_sha)
            turn_infra = bool(grade.infrastructure_failure or checker_drift)
            if turn_infra:
                infra_failures += 1

            _record_trace(
                out,
                extraction_status=str(extraction.status),
                claim_mode=str(extraction.claim_mode),
                grade_outcome=str(grade.outcome),
                grade_error=("Checker binary digest drifted during grading." if checker_drift else grade.error),
                infrastructure_failure=turn_infra,
            )

            if checker_drift:
                memory.exact_obstructions.append(
                    f"Turn {turns_used}: trusted checker binary digest drifted "
                    f"(expected={checker_sha}, returned={grade.checker_binary_sha256})."
                )
                return EpistemicDecision(
                    problem_id=spec.problem_id,
                    status=EpistemicStatus.UNRESOLVED_WITH_EVIDENCE,
                    termination_reason=TerminationReason.INFRASTRUCTURE_FAILURE,
                    expected_spec_sha256=expected_spec_sha,
                    expected_checker_binary_sha256=checker_sha,
                    budget=budget,
                    usage=_make_usage(),
                    turn_traces=tuple(turn_traces),
                    verified_helper_lemmas=tuple(h.statement for h in memory.verified_helpers),
                    exact_obstructions=tuple(memory.exact_obstructions),
                    failed_approaches=tuple(memory.failed_approaches),
                    surrender_intercepts=surrender_intercepts,
                )

            if grade.outcome == GradeOutcome.SPEC_ERROR:
                memory.exact_obstructions.append(
                    f"Turn {turns_used}: invalid locked specification (SPEC_ERROR): {grade.error or 'spec compile error'}"
                )
                return EpistemicDecision(
                    problem_id=spec.problem_id,
                    status=EpistemicStatus.UNRESOLVED_WITH_EVIDENCE,
                    termination_reason=TerminationReason.SPEC_ERROR,
                    expected_spec_sha256=expected_spec_sha,
                    expected_checker_binary_sha256=checker_sha,
                    budget=budget,
                    usage=_make_usage(),
                    turn_traces=tuple(turn_traces),
                    verified_helper_lemmas=tuple(h.statement for h in memory.verified_helpers),
                    exact_obstructions=tuple(memory.exact_obstructions),
                    failed_approaches=tuple(memory.failed_approaches),
                    surrender_intercepts=surrender_intercepts,
                )

            usage_after_grade = _make_usage()
            if usage_after_grade.wall_clock_s > budget.max_wall_clock_s or usage_after_grade.tokens_used > budget.max_tokens:
                budget_overrun = True
                memory.exact_obstructions.append(
                    f"Turn {turns_used}: wall-clock or token ceiling exceeded during grading "
                    f"(wall={usage_after_grade.wall_clock_s:.3f}s/{budget.max_wall_clock_s:.3f}s)."
                )
                break

            if grade.verified and grade.outcome == GradeOutcome.PROVED:
                return EpistemicDecision(
                    problem_id=spec.problem_id,
                    status=EpistemicStatus.PROVED,
                    termination_reason=TerminationReason.PROVED,
                    expected_spec_sha256=expected_spec_sha,
                    expected_checker_binary_sha256=checker_sha,
                    budget=budget,
                    usage=usage_after_grade,
                    grade_result=grade,
                    turn_traces=tuple(turn_traces),
                    verified_helper_lemmas=tuple(h.statement for h in memory.verified_helpers),
                    exact_obstructions=tuple(memory.exact_obstructions),
                    failed_approaches=tuple(memory.failed_approaches),
                    surrender_intercepts=surrender_intercepts,
                )

            if grade.verified and grade.outcome == GradeOutcome.DISPROVED:
                return EpistemicDecision(
                    problem_id=spec.problem_id,
                    status=EpistemicStatus.DISPROVED,
                    termination_reason=TerminationReason.DISPROVED,
                    expected_spec_sha256=expected_spec_sha,
                    expected_checker_binary_sha256=checker_sha,
                    budget=budget,
                    usage=usage_after_grade,
                    grade_result=grade,
                    turn_traces=tuple(turn_traces),
                    verified_helper_lemmas=tuple(h.statement for h in memory.verified_helpers),
                    exact_obstructions=tuple(memory.exact_obstructions),
                    failed_approaches=tuple(memory.failed_approaches),
                    surrender_intercepts=surrender_intercepts,
                )

            # Primary attempt did not solve; optionally verify proposed helper ONLY if capacity remains (Astra H12).
            new_helper: VerifiedHelper | None = None
            if (
                out.proposed_helper is not None
                and verifications_used < budget.max_verifications
                and time.monotonic() < deadline_s
            ):
                h_stmt, h_code = out.proposed_helper
                vh, h_infra = self._try_verify_helper(
                    parent_spec=spec,
                    helper_idx=len(memory.verified_helpers) + 1,
                    helper_stmt=h_stmt,
                    helper_code=h_code,
                    deadline_s=deadline_s,
                )
                if h_stmt and h_stmt.strip() and h_code and h_code.strip():
                    verifications_used += 1
                if h_infra:
                    infra_failures += 1
                if vh is not None:
                    memory.verified_helpers.append(vh)
                    new_helper = vh

            code_norm = " ".join(extraction.code.split())
            repeated_submission = code_norm in seen_submissions
            seen_submissions.add(code_norm)

            obstruction = grade.error or "Unknown Lean failure"
            cleaned_stderr = _clean_lean_stderr(grade.compiler_stderr, max_chars=2000) if grade.compiler_stderr else ""
            if cleaned_stderr:
                obstruction += f"\nLean stderr:\n{cleaned_stderr}"
            suggestions = ""
            if cleaned_stderr and ("Unknown identifier" in cleaned_stderr or "Unknown constant" in cleaned_stderr) and (deadline_s - time.monotonic()) > 25.0:
                suggestions = _suggest_lemmas_for_unknowns(spec.imports, cleaned_stderr, timeout_s=20.0)
            memory.exact_obstructions.append(f"Turn {turns_used} ({extraction.claim_mode}): {obstruction[:600]}")
            memory.failed_approaches.append(
                f"Turn {turns_used}: {extraction.claim_mode} attempt rejected ({grade.outcome})."
            )
            memory.last_submitted_code = extraction.code
            memory.last_obstruction_full = obstruction
            memory.last_suggestions = suggestions or None

            helper_block = (
                f"Verified helper recorded (`{new_helper.helper_id}`: {new_helper.statement}):\n"
                f"```lean\n{new_helper.lean_code}\n```"
                if new_helper is not None
                else ""
            )
            feedback = build_lean_rejection_feedback(
                outcome=str(grade.outcome),
                obstruction=obstruction,
                repeated_submission=repeated_submission,
                suggestions=suggestions,
                helper_block=helper_block,
                candidate_code=extraction.code,
            )
            # Always record feedback diagnostics on every rejected turn (including branch-reset & final turns).
            if turn_traces:
                turn_traces[-1] = turn_traces[-1].model_copy(update={"feedback_message": feedback})

            if self.mode == HarnessMode.ORDINARY and out.stopped_voluntarily:
                usage_now = _make_usage()
                status = (
                    EpistemicStatus.UNRESOLVED_WITH_EVIDENCE
                    if usage_now.is_exhausted(budget)
                    else EpistemicStatus.PREMATURE_STOP
                )
                return EpistemicDecision(
                    problem_id=spec.problem_id,
                    status=status,
                    termination_reason=TerminationReason.VOLUNTARY_STOP,
                    allow_premature_stop=True,
                    expected_spec_sha256=expected_spec_sha,
                    expected_checker_binary_sha256=checker_sha,
                    budget=budget,
                    usage=usage_now,
                    turn_traces=tuple(turn_traces),
                    verified_helper_lemmas=tuple(h.statement for h in memory.verified_helpers),
                    exact_obstructions=tuple(memory.exact_obstructions),
                    failed_approaches=tuple(memory.failed_approaches),
                    surrender_intercepts=surrender_intercepts,
                )

            if _make_usage().is_exhausted(budget):
                break

            if self.independent_resample:
                messages = self._build_initial_messages(spec, memory=None, budget=budget)
            elif self.mode == HarnessMode.PERSISTENT and (turns_used % self.branch_reset_every_n_turns == 0):
                memory.strategy_pivots.append(f"Branch reset after turn {turns_used}")
                messages = self._build_initial_messages(spec, memory=memory, budget=budget)
            else:
                messages.append({"role": "assistant", "content": out.text})
                messages.append({"role": "user", "content": feedback})

        if not memory.exact_obstructions:
            memory.exact_obstructions.append("Budget exhausted before any verified proof or disproof.")
        final_usage = _make_usage()
        final_reason = (
            TerminationReason.INFRASTRUCTURE_FAILURE
            if infra_failures > 0
            else TerminationReason.BUDGET_EXHAUSTED
        )
        return EpistemicDecision(
            problem_id=spec.problem_id,
            status=EpistemicStatus.UNRESOLVED_WITH_EVIDENCE,
            termination_reason=final_reason,
            expected_spec_sha256=expected_spec_sha,
            expected_checker_binary_sha256=checker_sha,
            budget=budget,
            usage=final_usage,
            turn_traces=tuple(turn_traces),
            verified_helper_lemmas=tuple(h.statement for h in memory.verified_helpers),
            exact_obstructions=tuple(memory.exact_obstructions),
            failed_approaches=tuple(memory.failed_approaches),
            surrender_intercepts=surrender_intercepts,
        )


def exact_mcnemar_two_sided_p(n01: int, n10: int) -> float:
    """Exact two-sided binomial McNemar p-value for paired binary outcomes."""
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def paired_diff_wald_ci95(x_vals: list[int], y_vals: list[int]) -> tuple[float, float]:
    """95% paired difference confidence interval for `mean(y) - mean(x)`."""
    n = len(x_vals)
    if n == 0:
        return (0.0, 0.0)
    diffs = [y - x for x, y in zip(x_vals, y_vals)]
    mean_d = sum(diffs) / n
    if n == 1:
        return (max(-1.0, mean_d - 1.0), min(1.0, mean_d + 1.0))
    var = sum((d - mean_d) ** 2 for d in diffs) / (n - 1)
    half = 1.96 * math.sqrt(var / n)
    return (max(-1.0, mean_d - half), min(1.0, mean_d + half))


@dataclass(frozen=True)
class FactorialReport:
    """
    2x2 Causal Separation Scorecard (A=base+ord, B=base+per, C=adapted+ord, D=adapted+per).
    Excludes infrastructure-faulted pairs from valid causal comparisons and reports
    invalid-pair counts + paired confidence intervals (closes Astra H13).
    """

    n_problems: int
    valid_pairs: int
    invalid_pairs: int
    infra_failures_by_cell: dict[str, int]
    rate_a_base_ordinary: float | None
    rate_b_base_persistent: float | None
    rate_c_adapted_ordinary: float | None
    rate_d_adapted_persistent: float | None
    lift_harness_b_minus_a: float | None
    lift_weights_ord_c_minus_a: float | None
    lift_weights_per_d_minus_b: float | None
    lift_harness_adapted_d_minus_c: float | None
    interaction_dc_minus_ba: float | None
    mcnemar_p_d_vs_b: float | None
    ci95_d_minus_b: tuple[float, float] | None


def run_2x2_factorial(
    *,
    grader: TrustedGrader,
    specs: list[ProblemSpec],
    base_model_factory: Callable[[], SolverModel],
    adapted_model_factory: Callable[[], SolverModel],
    budget: ComputeBudget,
    prompt_token_counter: Callable[[list[dict[str, str]]], int] | None = None,
    shared_system_prompt: str | None = None,
) -> FactorialReport:
    """
    Execute the mandatory 2x2 factorial evaluation across unique frozen problems,
    matched ComputeBudget, and identical TrustedGrader.
    """
    if not specs:
        raise ValueError("specs must be non-empty.")
    seen_ids: set[str] = set()
    for sp in specs:
        if sp.problem_id in seen_ids:
            raise ValueError(f"Duplicate problem_id {sp.problem_id!r} in factorial evaluation set.")
        seen_ids.add(sp.problem_id)

    def _is_solved(d: EpistemicDecision) -> int:
        return 1 if d.status in (EpistemicStatus.PROVED, EpistemicStatus.DISPROVED) else 0

    h_ord = OrchestrationHarness(
        grader=grader,
        mode=HarnessMode.ORDINARY,
        prompt_token_counter=prompt_token_counter,
        shared_system_prompt=shared_system_prompt,
    )
    h_per = OrchestrationHarness(
        grader=grader,
        mode=HarnessMode.PERSISTENT,
        prompt_token_counter=prompt_token_counter,
        shared_system_prompt=shared_system_prompt,
    )

    a_valid, b_valid, c_valid, d_valid = [], [], [], []
    infra_counts = {"A": 0, "B": 0, "C": 0, "D": 0}
    invalid_pairs = 0

    for spec in specs:
        da = h_ord.solve(spec=spec, model=base_model_factory(), budget=budget)
        db = h_per.solve(spec=spec, model=base_model_factory(), budget=budget)
        dc = h_ord.solve(spec=spec, model=adapted_model_factory(), budget=budget)
        dd = h_per.solve(spec=spec, model=adapted_model_factory(), budget=budget)

        for key, dec in (("A", da), ("B", db), ("C", dc), ("D", dd)):
            if dec.usage.infrastructure_failures > 0:
                infra_counts[key] += dec.usage.infrastructure_failures

        # Exclude any pair where an infrastructure fault, spec error, budget overrun, or prompt-exceeds-budget invalidated a cell (Astra H13, Pass 4, Pass 5 H7 & Pass 6 M3).
        if any(
            dec.usage.infrastructure_failures > 0
            or dec.usage.budget_overrun
            or dec.termination_reason in (
                TerminationReason.INFRASTRUCTURE_FAILURE,
                TerminationReason.PROMPT_EXCEEDS_BUDGET,
                TerminationReason.SPEC_ERROR,
            )
            for dec in (da, db, dc, dd)
        ):
            invalid_pairs += 1
            continue

        a_valid.append(_is_solved(da))
        b_valid.append(_is_solved(db))
        c_valid.append(_is_solved(dc))
        d_valid.append(_is_solved(dd))

    valid_n = len(a_valid)
    if valid_n == 0:
        return FactorialReport(
            n_problems=len(specs),
            valid_pairs=0,
            invalid_pairs=invalid_pairs,
            infra_failures_by_cell=infra_counts,
            rate_a_base_ordinary=None,
            rate_b_base_persistent=None,
            rate_c_adapted_ordinary=None,
            rate_d_adapted_persistent=None,
            lift_harness_b_minus_a=None,
            lift_weights_ord_c_minus_a=None,
            lift_weights_per_d_minus_b=None,
            lift_harness_adapted_d_minus_c=None,
            interaction_dc_minus_ba=None,
            mcnemar_p_d_vs_b=None,
            ci95_d_minus_b=None,
        )

    ra = sum(a_valid) / valid_n
    rb = sum(b_valid) / valid_n
    rc = sum(c_valid) / valid_n
    rd = sum(d_valid) / valid_n
    n01 = sum(1 for b, d in zip(b_valid, d_valid) if b == 0 and d == 1)
    n10 = sum(1 for b, d in zip(b_valid, d_valid) if b == 1 and d == 0)

    return FactorialReport(
        n_problems=len(specs),
        valid_pairs=valid_n,
        invalid_pairs=invalid_pairs,
        infra_failures_by_cell=infra_counts,
        rate_a_base_ordinary=ra,
        rate_b_base_persistent=rb,
        rate_c_adapted_ordinary=rc,
        rate_d_adapted_persistent=rd,
        lift_harness_b_minus_a=rb - ra,
        lift_weights_ord_c_minus_a=rc - ra,
        lift_weights_per_d_minus_b=rd - rb,
        lift_harness_adapted_d_minus_c=rd - rc,
        interaction_dc_minus_ba=(rd - rc) - (rb - ra),
        mcnemar_p_d_vs_b=exact_mcnemar_two_sided_p(n01, n10),
        ci95_d_minus_b=paired_diff_wald_ci95(b_valid, d_valid),
    )
