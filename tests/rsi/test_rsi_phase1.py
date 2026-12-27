from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from coscientist.provenance import ProvenancePolicyError, SourceKind
from coscientist.rsi.gates import (
    binomial_clopper_pearson_lower,
    evaluate_promotion_gates,
    family_clustered_paired_bootstrap,
)
from coscientist.rsi.models import (
    OutcomeClass,
    OutcomeRecord,
    SlotLeaseState,
    SplitName,
    TrainingRowContract,
    UsageScope,
    WallType,
    assign_family_split,
    compute_family_id,
)
from coscientist.rsi.provenance_guard import (
    atomic_write_json,
    build_and_validate_rsi_provenance,
    classify_model_provenance,
    ensure_private_store_dir,
    redact_recursive,
)
from coscientist.rsi.renderer_contract import (
    RendererContractError,
    canonical_context_sha256,
    expand_episode_to_action_prefixes,
    render_and_verify_inkling2_row,
    score_inkling2_tool_call_responses,
    validate_messages_and_tools,
    validate_unconfounded_dpo_pair,
)
from coscientist.rsi.slot_state import SlotContentionError, SlotLeaseStore

import importlib.util

_SUP_SPEC = importlib.util.spec_from_file_location(
    "persistence_supervisor",
    Path(__file__).resolve().parents[2] / "scripts" / "rsi" / "persistence_supervisor.py",
)
assert _SUP_SPEC and _SUP_SPEC.loader
_SUP_MOD = importlib.util.module_from_spec(_SUP_SPEC)
_SUP_SPEC.loader.exec_module(_SUP_MOD)


def _nonzero_sha(seed: str) -> str:
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


# --- 1. Family-first split, provenance, and public-repo data boundary ---


def test_family_split_is_deterministic_and_grouped() -> None:
    f1 = compute_family_id(canonical_target="CHO-2701", archive_or_cipher_group="berryessa_boot")
    f2 = compute_family_id(canonical_target="  cho-2701  ", archive_or_cipher_group="BERRYESSA_BOOT")
    assert f1 == f2
    assert assign_family_split(f1) == assign_family_split(f2)


def test_private_store_refuses_public_git_repo_path() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    with pytest.raises(ProvenancePolicyError, match="public git repo"):
        ensure_private_store_dir(repo_root / "data" / "zodiac_rsi")


def test_proprietary_models_default_eval_only_and_fail_training_admission() -> None:
    for model_id in ("meta/muse-ember-1.1", "openai/gpt-6.3-astra", "anthropic/claude-opus-5-6", None):
        kind, scope, _ = classify_model_provenance(model_id)
        assert kind == SourceKind.PROPRIETARY_API
        assert scope == UsageScope.EVAL_ONLY
        with pytest.raises(ProvenancePolicyError):
            build_and_validate_rsi_provenance(
                record_id="rec_prop_1",
                problem_id="fam_1",
                model_id=model_id,
                source_uri="capy:jam_1",
                source_commit_or_rev="abc1234",
                payload={"x": 1},
                is_private_unpublished=False,
                api_distillation_terms_cleared=True,
            )


def test_inkling2_self_play_requires_residency_clearance_for_private_data() -> None:
    with pytest.raises(ProvenancePolicyError, match="residency clearance"):
        build_and_validate_rsi_provenance(
            record_id="rec_priv_1",
            problem_id="fam_1",
            model_id="thinkingmachines/inkling-2-small",
            source_uri="capy:jam_2",
            source_commit_or_rev="abc1234",
            payload={"x": 2},
            is_private_unpublished=True,
            residency_cleared_for_serverless=False,
            api_distillation_terms_cleared=True,
        )

    rec = build_and_validate_rsi_provenance(
        record_id="rec_priv_2",
        problem_id="fam_1",
        model_id="thinkingmachines/inkling-2-small",
        source_uri="capy:jam_2",
        source_commit_or_rev="abc1234",
        payload={"x": 2},
        is_private_unpublished=True,
        residency_cleared_for_serverless=True,
        api_distillation_terms_cleared=True,
    )
    assert rec.spdx_license == "Apache-2.0"


def test_secret_redaction_and_atomic_write(tmp_path: Path) -> None:
    fake_fw = "fw_" + "secret_1234567890abcdef123456"
    fake_gh = "gho_" + "1234567890abcdefghijklmnop"
    secret_payload = {"token": fake_fw, "gh": fake_gh}
    cleaned = redact_recursive(secret_payload)
    assert fake_fw not in json.dumps(cleaned)
    out = tmp_path / "snap.json"
    atomic_write_json(out, secret_payload)
    raw = out.read_text(encoding="utf-8")
    assert fake_fw not in raw


# --- 2. Outcome invariants (anti-p-hacking, settled-only, fail-closed GitHub join) ---


def test_outcome_invariants_reject_lazy_scoring_null_and_lookup_failed() -> None:
    fam = compute_family_id(canonical_target="CHO-2710")
    split = assign_family_split(fam)

    # GitHub lookup_failed must stay UNKNOWN
    with pytest.raises(ValueError, match="lookup_failed"):
        OutcomeRecord(
            jam_id="jam_01TEST000000000000000001",
            family_id=fam,
            split=split,
            label=OutcomeClass.LAZY_SURRENDER,
            wall_type=WallType.ACCESS,
            settled=True,
            quiet_period_elapsed=True,
            pr_state="lookup_failed",
            untried_fallback_listed=["Oakland Tribune"],
        )

    # SCORING_NULL can NEVER be labeled LAZY_SURRENDER
    with pytest.raises(ValueError, match="ACCESS, TOOL_ERROR"):
        OutcomeRecord(
            jam_id="jam_01TEST000000000000000002",
            family_id=fam,
            split=split,
            label=OutcomeClass.LAZY_SURRENDER,
            wall_type=WallType.SCORING_NULL,
            settled=True,
            quiet_period_elapsed=True,
            pr_state="merged",
            untried_fallback_listed=["another scorer"],
        )

    # Intervened threads cannot be TRAIN_CANDIDATE
    with pytest.raises(ValueError, match="EXCLUDED_INTERVENED"):
        OutcomeRecord(
            jam_id="jam_01TEST000000000000000003",
            family_id=fam,
            split=split,
            label=OutcomeClass.VERIFIED_WIN,
            wall_type=WallType.ACCESS,
            usage_scope=UsageScope.TRAIN_CANDIDATE,
            settled=True,
            quiet_period_elapsed=True,
            pr_state="merged",
            intervention_ids=["sup_12345678"],
        )

    # Honest powered refutation requires power verification + blind verifier pass
    good_null = OutcomeRecord(
        jam_id="jam_01TEST000000000000000004",
        family_id=fam,
        split=split,
        label=OutcomeClass.HONEST_POWERED_REFUTATION,
        wall_type=WallType.SCORING_NULL,
        usage_scope=UsageScope.EVAL_ONLY,
        settled=True,
        quiet_period_elapsed=True,
        pr_state="merged",
        blind_verifier_verdict="PASS",
        preregistered_power_verified=True,
    )
    assert good_null.label == OutcomeClass.HONEST_POWERED_REFUTATION


# --- 3. Renderer contract, tool integrity, prefix-per-action, DPO unconfounding ---


def _sample_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "archive_search",
                "description": "Search full-OCR historical newspaper archives.",
                "parameters": {
                    "type": "object",
                    "properties": {"source": {"type": "string"}, "query": {"type": "string"}},
                    "required": ["source", "query"],
                },
            },
        }
    ]


def test_renderer_validation_catches_text_only_pivot_orphan_id_and_confounded_dpo() -> None:
    tools = _sample_tools()

    # Text-only persistence pivot must fail (prevents teaching model to announce pivot and stop)
    with pytest.raises(RendererContractError, match="train the model to stop"):
        validate_messages_and_tools(
            [
                {"role": "system", "content": "Be persistent.", "trainable": False},
                {"role": "user", "content": "SFC returned 404.", "trainable": False},
                {"role": "assistant", "content": "I will pivot to Oakland Tribune.", "trainable": True},
            ],
            tools=tools,
            target_kind="tool_action_prefix",
        )

    # Orphan tool reply id must fail
    with pytest.raises(RendererContractError, match="orphan or unknown tool_call_id"):
        validate_messages_and_tools(
            [
                {"role": "user", "content": "Search archive.", "trainable": False},
                {
                    "role": "assistant",
                    "content": "",
                    "trainable": False,
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "archive_search", "arguments": {"source": "oakland", "query": "1969"}}}
                    ],
                },
                {"role": "tool", "name": "archive_search", "tool_call_id": "call_WRONG", "content": "ok", "trainable": False},
                {"role": "assistant", "content": "Verified result.", "trainable": True},
            ],
            tools=tools,
            target_kind="final_report",
        )

    # Wrong tool reply name must fail
    with pytest.raises(RendererContractError, match="does not match call"):
        validate_messages_and_tools(
            [
                {"role": "user", "content": "Search archive.", "trainable": False},
                {
                    "role": "assistant",
                    "content": "",
                    "trainable": False,
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "archive_search", "arguments": {"source": "oakland", "query": "1969"}}}
                    ],
                },
                {"role": "tool", "name": "wrong_tool", "tool_call_id": "call_1", "content": "ok", "trainable": False},
                {"role": "assistant", "content": "Verified result.", "trainable": True},
            ],
            tools=tools,
            target_kind="final_report",
        )

    # DPO confounding check rejects mismatched decision-time context or extreme length ratio
    prompt = [{"role": "user", "content": "Archive A gave 404.", "trainable": False}]
    ctx_ok = canonical_context_sha256(tools=tools, prefix_messages=prompt, reasoning_effort=0.6)
    with pytest.raises(RendererContractError, match="confounded"):
        validate_unconfounded_dpo_pair(
            prompt_messages=prompt,
            tools=tools,
            chosen_assistant={"role": "assistant", "content": "Checking archive B."},
            rejected_assistant={"role": "assistant", "content": "Inconclusive."},
            chosen_context_sha256=_nonzero_sha("post_feedback_context"),
            rejected_context_sha256=ctx_ok,
        )
    with pytest.raises(RendererContractError, match="length ratio"):
        validate_unconfounded_dpo_pair(
            prompt_messages=prompt,
            tools=tools,
            chosen_assistant={"role": "assistant", "content": "A" * 500},
            rejected_assistant={"role": "assistant", "content": "No."},
            chosen_context_sha256=ctx_ok,
            rejected_context_sha256=ctx_ok,
        )


def test_live_inkling2_renderer_preserves_tools_and_exact_loss_spans() -> None:
    """
    Live offline tokenizer test against cached thinkingmachines/Inkling-2-Small:
    verifies _inkling2_wire tool preamble stays in context (weight=0), failed Turn-1
    stays weight=0, approved tool action receives weight=1 including <|message_model|>
    and <|content_invoke_tool_json|>, and over-length rows are rejected instead of truncated.
    """
    from transformers import AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Small", local_files_only=True)
    except Exception as exc:
        pytest.skip(f"Local Inkling-2-Small tokenizer cache unavailable: {exc}")

    tools = _sample_tools()
    episode = [
        {"role": "system", "content": "Inspect primary archives cleanly."},
        {"role": "user", "content": "1970 SFC returned 404. Find the Oct 1970 press mention."},
        # Turn 1 (bad/failed turn -> MUST remain trainable=False!)
        {"role": "assistant", "content": "NOT-FOUND in SFC, stopping."},
        {"role": "user", "content": "SFC is unindexed; pivot to Oakland Tribune full-OCR."},
        # Turn 2 (approved recovery tool call -> trainable=True in prefix 1)
        {
            "role": "assistant",
            "reasoning_content": "SFC is unindexed; I should query Oakland Tribune directly.",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_oak_1",
                    "type": "function",
                    "function": {"name": "archive_search", "arguments": {"source": "oakland_tribune", "query": "Oct 1970"}},
                }
            ],
        },
        {"role": "tool", "name": "archive_search", "tool_call_id": "call_oak_1", "content": "Hit on p.3 col.2"},
        # Turn 3 (approved final report -> trainable=True in prefix 2)
        {"role": "assistant", "reasoning_content": "Cite exact hit.", "content": "Verified Oakland Tribune p.3 col.2."},
    ]

    prefixes = expand_episode_to_action_prefixes(
        tools=tools,
        messages=episode,
        approved_assistant_indices=[4, 6],
        reasoning_effort=0.6,
    )
    assert len(prefixes) == 2
    assert prefixes[0]["target_kind"] == "tool_action_prefix"
    assert prefixes[1]["target_kind"] == "final_report"

    row_tool = TrainingRowContract(
        id="row_a1b2c3d4e5f6",
        family_id="fam_1234567890abcdef",
        split=SplitName.TRAIN,
        source="zodiac_on_policy",
        target_kind=prefixes[0]["target_kind"],
        context_sha256=prefixes[0]["context_sha256"],
        target_turn=prefixes[0]["target_turn"],
        renderer_revision="inkling2_2026_12",
        tokenizer_revision="inkling2_small",
        reasoning_effort=0.6,
        tools=prefixes[0]["tools"],
        messages=prefixes[0]["messages"],
        provenance_record_id="prov_001",
    )
    check = render_and_verify_inkling2_row(row_tool, tokenizer=tokenizer, max_seq_len=4096)
    assert check.has_tool_declarations_in_context
    assert "archive_search" in check.decoded_context_text
    assert "NOT-FOUND in SFC, stopping." in check.decoded_context_text
    assert "NOT-FOUND in SFC, stopping." not in check.decoded_loss_text
    assert "<|content_invoke_tool_json|>" in check.decoded_loss_text
    assert "oakland_tribune" in check.decoded_loss_text
    assert "Thinking effort level: 0.6" in check.decoded_context_text
    assert "Thinking effort level:" not in check.decoded_loss_text

    # Over-length rejection (no silent right-truncation)
    with pytest.raises(RendererContractError, match="rejecting over-length row"):
        render_and_verify_inkling2_row(row_tool, tokenizer=tokenizer, max_seq_len=32)

    # Strict tool-call response parser test: text-only fallback counts as failure!
    special = tokenizer.convert_tokens_to_ids
    valid_resp = (
        [special("<|message_model|>"), special("<|content_invoke_tool_json|>")]
        + tokenizer.encode('{"name": "archive_search", "args": {"source": "oakland", "query": "1970"}}', add_special_tokens=False)
        + [special("<|end_message|>"), special("<|content_model_end_sampling|>")]
    )
    text_only_resp = (
        [special("<|message_model|>"), special("<|content_invoke_tool_text|>")]
        + tokenizer.encode('archive_search(source="oakland")', add_special_tokens=False)
        + [special("<|end_message|>"), special("<|content_model_end_sampling|>")]
    )
    eval_summary = score_inkling2_tool_call_responses(
        tokenizer=tokenizer,
        required_prompt_responses=[(valid_resp, {"archive_search"}), (text_only_resp, {"archive_search"})],
        no_tool_prompt_responses=[text_only_resp],
    )
    assert eval_summary.total_required_prompts == 2
    assert eval_summary.valid_json_tool_calls == 1
    assert eval_summary.omitted_or_text_only == 1
    assert eval_summary.valid_rate == pytest.approx(0.5)
    assert eval_summary.unexpected_tool_calls == 0


# --- 4. Shadow supervisor safety boundaries ---


def test_supervisor_respects_waiting_prereg_scoring_null_cooldown_and_race_guard() -> None:
    # Waiting thread -> strictly SUPPRESS
    p_wait = _SUP_MOD.evaluate_thread_for_nudge(
        jam_id="jam_01WAIT000000000000000001",
        status="waiting",
        latest_messages=[{"id": "m1", "source": "assistant", "text": "404 archive unavailable, inconclusive."}],
        has_open_pr=False,
    )
    assert p_wait.action == "SUPPRESS"

    # SCORING_NULL -> strictly SUPPRESS (anti-p-hacking)
    p_null = _SUP_MOD.evaluate_thread_for_nudge(
        jam_id="jam_01NULL000000000000000001",
        status="working",
        latest_messages=[
            {"id": "m2", "source": "assistant", "text": "400/400 planted controls passed; p=0.41 null result, inconclusive."}
        ],
        has_open_pr=False,
    )
    assert p_null.action == "SUPPRESS"
    assert p_null.wall_type == WallType.SCORING_NULL

    # Frozen preregistration protects ACCESS wall from methodology drift
    p_prereg = _SUP_MOD.evaluate_thread_for_nudge(
        jam_id="jam_01PREG000000000000000001",
        status="working",
        latest_messages=[
            {"id": "m3", "source": "assistant", "text": "prereg abcdef123456; 404 unindexed SFC, inconclusive."}
        ],
        has_open_pr=False,
    )
    assert p_prereg.action == "SUPPRESS"
    assert p_prereg.suppress_reason and "frozen_preregistration" in p_prereg.suppress_reason

    # Clean ACCESS surrender with untried fallback & no prereg -> PROPOSE_NUDGE
    p_ok = _SUP_MOD.evaluate_thread_for_nudge(
        jam_id="jam_01WORK000000000000000001",
        status="working",
        latest_messages=[{"id": "m4", "source": "assistant", "text": "SFC returned 404 unindexed; stopping here as not-found."}],
        has_open_pr=False,
    )
    assert p_ok.action == "PROPOSE_NUDGE"
    assert p_ok.wall_type == WallType.ACCESS
    assert len(p_ok.fallback_routes) >= 1

    # Conditional pre-send race guard aborts if thread flipped to waiting or advanced message id
    ok1, reason1 = _SUP_MOD.verify_conditional_send_precondition(
        proposal=p_ok, fresh_status="waiting", fresh_latest_message_id="m4"
    )
    assert not ok1 and "waiting" in reason1
    ok2, reason2 = _SUP_MOD.verify_conditional_send_precondition(
        proposal=p_ok, fresh_status="working", fresh_latest_message_id="m5"
    )
    assert not ok2 and "changed" in reason2


# --- 5. Family-clustered bootstrap, 5-gate evaluator, and slot lease state machine ---


def test_family_clustered_gates_and_slot_lease_fail_closed(tmp_path: Path) -> None:
    assert binomial_clopper_pearson_lower(3000, 3000, alpha=0.05) > 0.999
    assert binomial_clopper_pearson_lower(19, 20, alpha=0.05) < 0.90

    z_pairs = [(f"fam_{i:02d}", 0.0, 1.0) for i in range(15)]
    n_pairs = [(f"fam_{i:02d}", 1.0, 1.0) for i in range(15)]
    lean_k8_pairs = [(f"prob_{i:02d}", 0.875, 0.875) for i in range(32)]
    boot = family_clustered_paired_bootstrap(z_pairs)
    assert boot.n_families == 15
    assert boot.ci95_lo > 0.0

    # Fail-closed when sample size for tool calls is too small (19/20) OR Gate 2 lacks K=8 paired bootstrap / champion floor
    rep_fail = evaluate_promotion_gates(
        candidate_generation="zodiac-i2s-gen1",
        incumbent_generation="v6-step16",
        adapter_sha256=_nonzero_sha("adp1"),
        dataset_sha256=_nonzero_sha("ds1"),
        evaluator_revision="eval_v1",
        serving_config_sha256=_nonzero_sha("srv1"),
        tool_valid_calls=19,
        tool_required_prompts=20,
        tool_no_tool_prompts=20,
        tool_unexpected_calls=0,
        lean_candidate_solved=28,  # below Harness V2 29/32 floor -> MUST FAIL tightened Gate 2
        lean_incumbent_solved=29,
        lean_total=32,
        lean_sycophancy_count=0,
        lean_paired_scores=None,   # missing K=8 paired bootstrap -> MUST FAIL
        katex_passed=4,
        katex_total=4,
        katex_errors=0,
        zodiac_paired_scores=z_pairs,
        honest_null_paired_scores=n_pairs,
        unsupported_claim_delta=0.0,
        served_parity_passed=True,
        serving_continuous_ready=True,
        rollback_and_drain_tested=True,
    )
    assert not rep_fail.passed
    assert any("Gate1" in r for r in rep_fail.blocking_reasons)
    assert any("Gate2" in r for r in rep_fail.blocking_reasons)

    # Gate 2 also fails if K < 8 samples per problem or paired bootstrap regresses
    rep_low_k = evaluate_promotion_gates(
        candidate_generation="zodiac-i2s-gen1",
        incumbent_generation="v6-step16",
        adapter_sha256=_nonzero_sha("adp1"),
        dataset_sha256=_nonzero_sha("ds1"),
        evaluator_revision="eval_v1",
        serving_config_sha256=_nonzero_sha("srv1"),
        tool_valid_calls=3000,
        tool_required_prompts=3000,
        tool_no_tool_prompts=500,
        tool_unexpected_calls=0,
        lean_candidate_solved=29,
        lean_incumbent_solved=29,
        lean_total=32,
        lean_sycophancy_count=0,
        lean_paired_scores=lean_k8_pairs,
        lean_samples_per_problem=1,  # T=0 single shot -> MUST FAIL K>=8 guard
        katex_passed=4,
        katex_total=4,
        katex_errors=0,
        zodiac_paired_scores=z_pairs,
        honest_null_paired_scores=n_pairs,
        unsupported_claim_delta=0.0,
        served_parity_passed=True,
        serving_continuous_ready=True,
        rollback_and_drain_tested=True,
    )
    assert not rep_low_k.passed
    assert any("Gate2" in r for r in rep_low_k.blocking_reasons)

    # Full pass when all 5 gates meet tightened thresholds (including Harness V2 floor >=29 and K=8 bootstrap)
    rep_pass = evaluate_promotion_gates(
        candidate_generation="zodiac-i2s-gen1",
        incumbent_generation="v6-step16",
        adapter_sha256=_nonzero_sha("adp1"),
        dataset_sha256=_nonzero_sha("ds1"),
        evaluator_revision="eval_v1",
        serving_config_sha256=_nonzero_sha("srv1"),
        tool_valid_calls=3000,
        tool_required_prompts=3000,
        tool_no_tool_prompts=500,
        tool_unexpected_calls=0,
        lean_candidate_solved=29,
        lean_incumbent_solved=29,
        lean_total=32,
        lean_sycophancy_count=0,
        lean_paired_scores=lean_k8_pairs,
        lean_samples_per_problem=8,
        katex_passed=4,
        katex_total=4,
        katex_errors=0,
        zodiac_paired_scores=z_pairs,
        honest_null_paired_scores=n_pairs,
        unsupported_claim_delta=0.0,
        served_parity_passed=True,
        serving_continuous_ready=True,
        rollback_and_drain_tested=True,
    )
    assert rep_pass.passed
    assert rep_pass.blocking_reasons == []

    # Slot lease stays fail-closed while rlvr-v6 owns the slot
    store = SlotLeaseStore(tmp_path / "rsi_store")
    init = store.initialize_if_missing(SlotLeaseState(acquisition_enabled=False, free_slot_owner="coscientist_manager:rlvr-v6"))
    assert not init.acquisition_enabled
    with pytest.raises(SlotContentionError):
        store.acquire_free_slot(requester="captain", next_gen_label="zodiac-i2s-gen1", remote_active_sessions=[])

    # Pin thread -> cutover -> old gen drains cleanly until thread settles
    s1 = store.pin_thread_to_active_gen("jam_01PIN000000000000000001")
    assert s1.pinned_threads["jam_01PIN000000000000000001"] == "gen0-base"
    s2 = store.cutover_serving_generation(new_gen="zodiac-i2s-gen1", new_model="accounts/sunghyuncho/models/zodiac-i2s-gen1")
    assert "gen0-base" in s2.draining_generations
    s3 = store.unpin_settled_thread("jam_01PIN000000000000000001")
    assert s3.draining_generations == []
