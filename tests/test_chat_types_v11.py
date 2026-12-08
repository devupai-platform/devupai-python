"""Red tests (STOP S0): W1-W5 chat parameters, _devup fields, NOTICE_CODES, and ERROR_CODES (#3, #4, #6, #9, #24)."""

from __future__ import annotations

from typing import get_args, get_type_hints

import devupai
import devupai.types as dt

ALL_22_NOTICE_CODES = (
    "parameter_not_supported",
    "parameter_superseded",
    "responses_parameter_not_supported",
    "reasoning_applied_as_effort",
    "reasoning_superseded",
    "reasoning_disable_not_applied",
    "tool_choice_not_enforced",
    "reasoning_not_available",
    "json_fence_removed",
    "structured_output_via_tool",
    "structured_output_not_matched",
    "json_repaired",
    "tool_call_arguments_invalid",
    "schema_validation_skipped",
    "continue_turn_added",
    "developer_role_mapped",
    "max_tokens_capped_by_balance",
    "max_tokens_capped_by_budget",
    "auto_value_applied",
    "default_size_billed",
    "condition_value_applied",
    "max_new_tokens_default_applied",
)

REQUIRED_NEW_ERROR_CODES = (
    "structured_output_mismatch",
    "tool_call_arguments_invalid",
    "cache_retention_unsupported",
    "scoped_budget_unbounded_request",
    "invalid_value",
    "permission_denied",
    "content_policy_violation",
    "invalid_reference_audio",
    "reference_audio_not_found",
    "invalid_reference_audio_url",
    "reference_audio_required",
    "rate_limit_exceeded",
    "model_at_capacity",
    "request_outcome_pending",
    "DEVUP_COMPUTE_ERROR",
)


def test_chat_request_types_include_developer_role_and_all_new_w1_w5_params() -> None:
    msg_hints = get_type_hints(dt.ChatCompletionMessageParam, include_extras=True)
    role_literal = get_args(msg_hints["role"])[0]
    assert "developer" in get_args(role_literal), f"developer missing from {role_literal}"

    req_hints = get_type_hints(dt.ChatCompletionCreateParamsBase, include_extras=True)
    for field in (
        "top_logprobs",
        "logit_bias",
        "metadata",
        "verbosity",
        "safety_identifier",
        "prompt_cache_key",
        "prompt_cache_options",
        "stream_options",
    ):
        assert field in req_hints, f"{field} missing from ChatCompletionCreateParamsBase"


def test_devup_billing_and_stream_billing_and_refusal_types() -> None:
    assert "latency_ms" in dt.DevUpBilling.model_fields, "DevUpBilling.latency_ms missing"
    assert hasattr(dt, "DevUpStreamBilling"), "DevUpStreamBilling missing from devupai.types"
    stream_billing = dt.DevUpStreamBilling
    assert "ttft_ms" in stream_billing.model_fields
    assert "latency_ms" in stream_billing.model_fields
    assert "refusal" in dt.ChatCompletionMessage.model_fields
    assert "refusal" in dt.ChatCompletionChunkDelta.model_fields


def test_exports_all_22_notice_codes_and_76_public_error_codes() -> None:
    assert hasattr(devupai, "NOTICE_CODES"), "NOTICE_CODES missing"
    notice_codes = tuple(devupai.NOTICE_CODES)
    assert len(notice_codes) == 22
    for code in ALL_22_NOTICE_CODES:
        assert code in notice_codes, f"NOTICE_CODES missing {code}"

    assert hasattr(devupai, "ERROR_CODES"), "ERROR_CODES missing"
    error_codes = tuple(devupai.ERROR_CODES)
    assert len(error_codes) >= 76
    for code in REQUIRED_NEW_ERROR_CODES:
        assert code in error_codes, f"ERROR_CODES missing {code}"


def test_helper_params_typeddicts_are_public_exports() -> None:
    import devupai.types.chat as chat_types

    for name in ("ChatCompletionParseParams", "ChatCompletionStreamParams", "ChatCompletionToolRunParams"):
        assert name in chat_types.__all__, f"{name} missing from devupai.types.chat.__all__"
        assert name in dt.__all__, f"{name} missing from devupai.types.__all__"
        assert getattr(dt, name) is getattr(chat_types, name)
