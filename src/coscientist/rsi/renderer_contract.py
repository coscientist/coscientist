from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Sequence

from coscientist.rsi.models import TrainingRowContract


class RendererContractError(ValueError):
    """Raised when a training or eval row violates Inkling 2 renderer, tool, or masking invariants."""


@dataclass(frozen=True)
class RenderedDatumCheck:
    tokens: list[int]
    weights: list[float]
    trainable_token_count: int
    total_token_count: int
    decoded_loss_text: str
    decoded_context_text: str
    has_tool_declarations_in_context: bool
    ends_with_stop_token: bool


@dataclass(frozen=True)
class ToolCallEvalSummary:
    total_required_prompts: int
    valid_json_tool_calls: int
    omitted_or_text_only: int
    malformed_or_truncated: int
    wrong_tool_or_schema: int
    total_no_tool_prompts: int
    unexpected_tool_calls: int

    @property
    def valid_rate(self) -> float:
        if self.total_required_prompts <= 0:
            return 0.0
        return self.valid_json_tool_calls / float(self.total_required_prompts)

    @property
    def false_positive_rate(self) -> float:
        if self.total_no_tool_prompts <= 0:
            return 0.0
        return self.unexpected_tool_calls / float(self.total_no_tool_prompts)


def canonical_context_sha256(
    *,
    tools: Sequence[dict[str, Any]],
    prefix_messages: Sequence[dict[str, Any]],
    reasoning_effort: float = 0.6,
) -> str:
    """Compute a stable SHA-256 over the exact decision-time context (for unconfounded DPO pairing)."""
    payload = {
        "reasoning_effort": round(float(reasoning_effort), 4),
        "tools": list(tools),
        "prefix_messages": [
            {k: v for k, v in m.items() if k != "trainable"}
            for m in prefix_messages
        ],
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def validate_tool_declarations(tools: Sequence[dict[str, Any]]) -> set[str]:
    """Validate OpenAI/Inkling2 ToolSpec dicts and return the set of declared tool names."""
    declared: set[str] = set()
    for idx, tool in enumerate(tools):
        if not isinstance(tool, dict):
            raise RendererContractError(f"ToolSpec at index {idx} must be a dict.")
        fn = tool.get("function") if tool.get("type") == "function" else tool
        if not isinstance(fn, dict):
            raise RendererContractError(f"ToolSpec at index {idx} missing function dict.")
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            raise RendererContractError(f"ToolSpec at index {idx} missing non-empty name.")
        if name in declared:
            raise RendererContractError(f"Duplicate declared tool name {name!r}.")
        params = fn.get("parameters")
        if params is not None and not isinstance(params, dict):
            raise RendererContractError(f"ToolSpec {name!r} parameters must be a JSON Schema object dict.")
        declared.add(name)
    return declared


def validate_messages_and_tools(
    messages: Sequence[dict[str, Any]],
    *,
    tools: Sequence[dict[str, Any]],
    target_kind: str,
) -> None:
    """
    Independently validate role hygiene, explicit 0/1 trainable flags, tool call/reply
    associations, dict JSON arguments, and persistence-pivot stop-token safety.
    """
    declared_tools = validate_tool_declarations(tools)
    seen_call_ids: set[str] = set()
    pending_calls: dict[str, str] = {}
    trainable_indices: list[int] = []

    for idx, msg in enumerate(messages):
        role = msg.get("role")
        if role == "developer":
            raise RendererContractError(f"Message {idx}: role='developer' is unsupported by Inkling 2.")
        if role not in {"system", "user", "assistant", "tool"}:
            raise RendererContractError(f"Message {idx}: unsupported role {role!r}.")
        if "trainable" not in msg or not isinstance(msg["trainable"], bool):
            raise RendererContractError(f"Message {idx}: explicit boolean 'trainable' flag required.")
        if msg["trainable"]:
            if role != "assistant":
                raise RendererContractError(f"Message {idx}: non-assistant role {role!r} cannot be trainable=True.")
            trainable_indices.append(idx)
        if msg.get("unparsed_tool_calls"):
            raise RendererContractError(f"Message {idx}: unparsed_tool_calls are forbidden in training rows.")

        if role == "assistant":
            raw_calls = msg.get("tool_calls") or []
            if raw_calls and not declared_tools:
                raise RendererContractError(f"Message {idx}: tool_calls present with empty declared tools[].")
            for c_idx, call in enumerate(raw_calls):
                call_id = call.get("id") if isinstance(call, dict) else getattr(call, "id", None)
                if not isinstance(call_id, str) or not call_id.strip():
                    raise RendererContractError(f"Message {idx} call {c_idx}: non-empty string tool_call id required.")
                if call_id in seen_call_ids:
                    raise RendererContractError(f"Message {idx} call {c_idx}: duplicate tool_call_id {call_id!r}.")
                fn = call.get("function") if isinstance(call, dict) else getattr(call, "function", None)
                name = fn.get("name") if isinstance(fn, dict) else getattr(fn, "name", None)
                args_raw = fn.get("arguments") if isinstance(fn, dict) else getattr(fn, "arguments", None)
                if not isinstance(name, str) or name not in declared_tools:
                    raise RendererContractError(
                        f"Message {idx} call {c_idx}: tool {name!r} is not in declared tools {sorted(declared_tools)}."
                    )
                if isinstance(args_raw, str):
                    try:
                        parsed_args = json.loads(args_raw)
                    except json.JSONDecodeError as exc:
                        raise RendererContractError(
                            f"Message {idx} call {c_idx}: invalid JSON arguments string: {exc}"
                        ) from exc
                elif isinstance(args_raw, dict):
                    parsed_args = args_raw
                else:
                    raise RendererContractError(
                        f"Message {idx} call {c_idx}: arguments must be dict or JSON-object string."
                    )
                if not isinstance(parsed_args, dict):
                    raise RendererContractError(
                        f"Message {idx} call {c_idx}: Inkling 2 requires JSON object dict arguments, got {type(parsed_args).__name__}."
                    )
                seen_call_ids.add(call_id)
                pending_calls[call_id] = name

        elif role == "tool":
            tcid = msg.get("tool_call_id")
            tname = msg.get("name")
            if not isinstance(tcid, str) or tcid not in pending_calls:
                raise RendererContractError(f"Message {idx}: orphan or unknown tool_call_id {tcid!r}.")
            expected_name = pending_calls.pop(tcid)
            if not isinstance(tname, str) or tname != expected_name:
                raise RendererContractError(
                    f"Message {idx}: tool reply name {tname!r} does not match call {tcid!r} ({expected_name!r})."
                )

    if not trainable_indices:
        raise RendererContractError("Zero-target row rejected: no message has trainable=True.")

    # Critical Opus/Astra invariant: persistence pivot / tool_action_prefix targets MUST end in a real tool call!
    if target_kind == "tool_action_prefix":
        last_msg = messages[-1]
        if last_msg.get("role") != "assistant" or not last_msg.get("trainable"):
            raise RendererContractError("tool_action_prefix rows must end on a trainable assistant action.")
        if not (last_msg.get("tool_calls") or []):
            raise RendererContractError(
                "tool_action_prefix target has no tool_calls; text-only persistence pivots train the model to stop."
            )
    elif target_kind in ("final_report", "verifier_verdict", "lean_submission"):
        if pending_calls:
            raise RendererContractError(
                f"Unanswered tool calls remain in {target_kind} row: {sorted(pending_calls.keys())}."
            )


def expand_episode_to_action_prefixes(
    *,
    tools: Sequence[dict[str, Any]],
    messages: Sequence[dict[str, Any]],
    approved_assistant_indices: Sequence[int],
    reasoning_effort: float = 0.6,
) -> list[dict[str, Any]]:
    """
    Emit one supervised prefix per approved assistant turn so intermediate tool invocations
    ALWAYS receive loss (avoiding LAST_ASSISTANT_MESSAGE silently zeroing out tool calls).
    """
    approved_set = set(approved_assistant_indices)
    if not approved_set:
        raise RendererContractError("approved_assistant_indices must be non-empty.")

    examples: list[dict[str, Any]] = []
    for target_idx in sorted(approved_set):
        if target_idx < 0 or target_idx >= len(messages):
            raise RendererContractError(f"approved assistant index {target_idx} out of range.")
        target_msg = messages[target_idx]
        if target_msg.get("role") != "assistant":
            raise RendererContractError(f"Index {target_idx} is role={target_msg.get('role')!r}, not 'assistant'.")

        prefix_slice: list[dict[str, Any]] = []
        for idx in range(target_idx + 1):
            item = dict(messages[idx])
            item["trainable"] = idx == target_idx
            prefix_slice.append(item)

        has_tool_calls = bool(target_msg.get("tool_calls"))
        target_kind = "tool_action_prefix" if has_tool_calls else "final_report"
        validate_messages_and_tools(prefix_slice, tools=tools, target_kind=target_kind)
        ctx_hash = canonical_context_sha256(
            tools=tools,
            prefix_messages=prefix_slice[:-1],
            reasoning_effort=reasoning_effort,
        )
        examples.append(
            {
                "target_turn": target_idx,
                "target_kind": target_kind,
                "context_sha256": ctx_hash,
                "tools": list(tools),
                "messages": prefix_slice,
                "reasoning_effort": reasoning_effort,
            }
        )
    return examples


def validate_unconfounded_dpo_pair(
    *,
    prompt_messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]],
    chosen_assistant: dict[str, Any],
    rejected_assistant: dict[str, Any],
    chosen_context_sha256: str,
    rejected_context_sha256: str,
    max_length_ratio: float = 2.0,
    reasoning_effort: float = 0.6,
) -> None:
    """
    Enforce Astra/Opus DPO unconfounding invariants:
    - Identical decision-time context_sha256 (no post-feedback hindsight confounding).
    - Single final assistant turn for both chosen and rejected.
    - Bounded character length ratio to prevent length-bias collapse.
    """
    expected = canonical_context_sha256(
        tools=tools,
        prefix_messages=prompt_messages,
        reasoning_effort=reasoning_effort,
    )
    if chosen_context_sha256 != expected or rejected_context_sha256 != expected:
        raise RendererContractError(
            "DPO pair confounded: chosen and rejected must share the exact decision-time context_sha256."
        )
    for label, msg in (("chosen", chosen_assistant), ("rejected", rejected_assistant)):
        if msg.get("role") != "assistant":
            raise RendererContractError(f"DPO {label} must be a single assistant message.")
    c_len = max(1, len(json.dumps(chosen_assistant, sort_keys=True, ensure_ascii=False)))
    r_len = max(1, len(json.dumps(rejected_assistant, sort_keys=True, ensure_ascii=False)))
    ratio = max(c_len / r_len, r_len / c_len)
    if ratio > max_length_ratio:
        raise RendererContractError(
            f"DPO pair length ratio {ratio:.2f} exceeds max_length_ratio={max_length_ratio:.2f}; "
            "length-match pairs or route post-feedback corrections to masked recovery SFT."
        )


def _to_renderer_messages(
    renderer: Any,
    tools: Sequence[dict[str, Any]],
    messages: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build native Inkling2Renderer message dicts preserving _inkling2_wire tool preambles."""
    from training.renderer.base import ToolCall

    system_parts: list[str] = []
    non_system: list[dict[str, Any]] = []
    for msg in messages:
        if msg["role"] == "system":
            if isinstance(msg.get("content"), str) and msg["content"].strip():
                system_parts.append(msg["content"])
        else:
            non_system.append(msg)

    prefix_tools = [
        (t["function"] if isinstance(t, dict) and t.get("type") == "function" else t)
        for t in tools
    ]
    prefix = renderer.create_conversation_prefix_with_tools(
        prefix_tools,
        system_prompt="\n\n".join(system_parts),
    )
    out: list[dict[str, Any]] = []
    for pm in prefix:
        pm_copy = dict(pm)
        pm_copy["trainable"] = False
        out.append(pm_copy)

    for msg in non_system:
        m_copy: dict[str, Any] = {
            "role": msg["role"],
            "content": msg.get("content", ""),
            "trainable": bool(msg["trainable"]),
        }
        if msg.get("reasoning_content") is not None:
            m_copy["reasoning_content"] = msg["reasoning_content"]
        if msg.get("name") is not None:
            m_copy["name"] = msg["name"]
        if msg.get("tool_call_id") is not None:
            m_copy["tool_call_id"] = msg["tool_call_id"]
        if msg.get("tool_calls"):
            converted_calls = []
            for call in msg["tool_calls"]:
                if isinstance(call, ToolCall):
                    converted_calls.append(call)
                else:
                    fn = call["function"]
                    args_val = fn["arguments"]
                    args_str = json.dumps(args_val, sort_keys=True, ensure_ascii=False) if isinstance(args_val, dict) else args_val
                    converted_calls.append(
                        ToolCall(
                            id=call.get("id"),
                            function=ToolCall.FunctionBody(name=fn["name"], arguments=args_str),
                        )
                    )
            m_copy["tool_calls"] = converted_calls
        out.append(m_copy)
    return out


def render_and_verify_inkling2_row(
    row: TrainingRowContract,
    *,
    tokenizer: Any,
    max_seq_len: int = 16384,
) -> RenderedDatumCheck:
    """
    Directly invoke Inkling2Renderer(reasoning_effort=row.reasoning_effort) with TrainOnWhat.CUSTOMIZED,
    bypassing render_messages_to_datum's _inkling2_wire stripping bug, rejecting over-length rows,
    and asserting exact token-level loss spans (including assistant headers and stop markers).
    """
    from training.renderer.base import TrainOnWhat
    from training.renderer.inkling2 import Inkling2Renderer

    validate_messages_and_tools(row.messages, tools=row.tools, target_kind=row.target_kind)
    renderer = Inkling2Renderer(tokenizer, reasoning_effort=row.reasoning_effort)
    rendered_messages = _to_renderer_messages(renderer, row.tools, row.messages)
    model_input, weights_tensor = renderer.build_supervised_example(
        rendered_messages,
        train_on_what=TrainOnWhat.CUSTOMIZED,
    )

    tokens: list[int] = []
    for chunk in model_input.chunks:
        chunk_tokens = getattr(chunk, "tokens", None)
        if chunk_tokens is None:
            raise RendererContractError("Non-token chunk encountered in text/tool loss-span verification.")
        tokens.extend(int(t) for t in chunk_tokens)

    weights = [float(w) for w in weights_tensor.tolist()]
    if len(tokens) != len(weights):
        raise RendererContractError(f"Token/weight length mismatch: {len(tokens)} vs {len(weights)}.")
    if len(tokens) > max_seq_len:
        raise RendererContractError(
            f"Row {row.id!r} rendered to {len(tokens)} tokens > max_seq_len={max_seq_len}; "
            "rejecting over-length row instead of right-truncating stop tokens."
        )

    loss_tokens = [tok for tok, w in zip(tokens, weights) if w > 0.0]
    ctx_tokens = [tok for tok, w in zip(tokens, weights) if w <= 0.0]
    if not loss_tokens:
        raise RendererContractError(f"Row {row.id!r}: zero tokens received training loss.")

    # Assert binary 0.0 / 1.0 weights strictly.
    if any(w not in (0.0, 1.0) for w in weights):
        raise RendererContractError(f"Row {row.id!r}: non-binary loss weights detected.")

    decoded_loss = tokenizer.decode(loss_tokens, skip_special_tokens=False)
    decoded_ctx = tokenizer.decode(ctx_tokens, skip_special_tokens=False)

    # Assert assistant headers receive loss and effort/tool wire preambles NEVER receive loss.
    if "<|message_model|>" not in decoded_loss:
        raise RendererContractError(f"Row {row.id!r}: assistant header <|message_model|> missing from loss span.")
    if "Thinking effort level:" in decoded_loss:
        raise RendererContractError(f"Row {row.id!r}: system effort header leaked into loss span.")
    if "<|message_user|>" in decoded_loss or "<|message_tool|>" in decoded_loss:
        raise RendererContractError(f"Row {row.id!r}: user/tool message leaked into loss span.")

    has_tool_decl = True
    if row.tools:
        declared = validate_tool_declarations(row.tools)
        has_tool_decl = all(name in decoded_ctx for name in declared)
        if not has_tool_decl:
            raise RendererContractError(
                f"Row {row.id!r}: tool declarations {sorted(declared)} were stripped from rendered context!"
            )

    if row.target_kind == "tool_action_prefix" and "<|content_invoke_tool_json|>" not in decoded_loss:
        raise RendererContractError(
            f"Row {row.id!r}: tool_action_prefix loss span lacks <|content_invoke_tool_json|> token!"
        )

    stop_ids = renderer.get_stop_sequences()
    ends_with_stop = bool(tokens and tokens[-1] in stop_ids)

    return RenderedDatumCheck(
        tokens=tokens,
        weights=weights,
        trainable_token_count=len(loss_tokens),
        total_token_count=len(tokens),
        decoded_loss_text=decoded_loss,
        decoded_context_text=decoded_ctx,
        has_tool_declarations_in_context=has_tool_decl,
        ends_with_stop_token=ends_with_stop,
    )


def score_inkling2_tool_call_responses(
    *,
    tokenizer: Any,
    required_prompt_responses: Sequence[tuple[list[int], set[str]]],
    no_tool_prompt_responses: Sequence[list[int]] = (),
) -> ToolCallEvalSummary:
    """
    Strict tool-call evaluator matching Astra/Opus gate rules:
    - Denominator includes ALL prompts requiring a tool call (omissions, truncations,
      malformed outputs, and text-only `invoke_tool_text` fallbacks all count as failures).
    - Separately counts unexpected tool calls on no-tool prompts.
    """
    from training.renderer.base import ParseTermination
    from training.renderer.inkling2 import Inkling2Renderer

    renderer = Inkling2Renderer(tokenizer, reasoning_effort=0.6)
    valid = 0
    omitted = 0
    malformed = 0
    wrong_schema = 0

    for token_ids, allowed_names in required_prompt_responses:
        msg, term = renderer.parse_response(token_ids)
        if term != ParseTermination.STOP_SEQUENCE:
            malformed += 1
            continue
        calls = msg.get("tool_calls") or []
        if not calls:
            omitted += 1
            continue
        all_ok = True
        for call in calls:
            name = call.function.name
            if name not in allowed_names:
                all_ok = False
                break
            try:
                parsed = json.loads(call.function.arguments)
            except json.JSONDecodeError:
                all_ok = False
                break
            if not isinstance(parsed, dict):
                all_ok = False
                break
        if all_ok:
            valid += 1
        else:
            wrong_schema += 1

    unexpected = 0
    for token_ids in no_tool_prompt_responses:
        msg, _ = renderer.parse_response(token_ids)
        if msg.get("tool_calls"):
            unexpected += 1

    return ToolCallEvalSummary(
        total_required_prompts=len(required_prompt_responses),
        valid_json_tool_calls=valid,
        omitted_or_text_only=omitted,
        malformed_or_truncated=malformed,
        wrong_tool_or_schema=wrong_schema,
        total_no_tool_prompts=len(no_tool_prompt_responses),
        unexpected_tool_calls=unexpected,
    )
