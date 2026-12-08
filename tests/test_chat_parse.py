"""Red tests (STOP S0) for chat.completions.parse() (S-2, S-3, sdk-parity #9, #27)."""

from __future__ import annotations

import json
from typing import Any

import anyio
import pytest
from helpers.mock_transport import MODEL_A, REQ_ID, MockAPI, error_response, json_response, sequence
from pydantic import BaseModel

import devupai
from devupai import AsyncDevupAI, BadRequestError, DevupAPIError


class CapitalAnswer(BaseModel):
    answer: str
    confidence: float


def _completion_payload(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "id": "chatcmpl-00000000-0000-4000-8000-000000000001",
        "object": "chat.completion",
        "created": 1700000000,
        "model": MODEL_A,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": json.dumps({"answer": "Algiers", "confidence": 0.98})},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
        "_devup": {"cost_dzd": 0.001, "balance_dzd": 99.99, "request_id": REQ_ID, "latency_ms": 120},
    }
    body.update(overrides)
    return body


def _call(client: Any, fn: Any, *args: Any, **kwargs: Any) -> Any:
    if isinstance(client, AsyncDevupAI):

        async def _run() -> Any:
            return await fn(*args, **kwargs)

        return anyio.run(_run)
    return fn(*args, **kwargs)


def test_parse_with_pydantic_v2_model(client_kind: str) -> None:
    api = MockAPI(sequence(json_response(_completion_payload())))
    client = api.client(client_kind)
    assert hasattr(client.chat.completions, "parse"), "chat.completions.parse missing"

    result = _call(
        client,
        client.chat.completions.parse,
        model=MODEL_A,
        messages=[{"role": "user", "content": "Capital of Algeria?"}],
        response_format=CapitalAnswer,
    )
    assert len(api.calls) == 1
    sent = api.calls[0].json()
    assert sent["response_format"]["type"] == "json_schema"
    assert sent["response_format"]["json_schema"]["name"] == "CapitalAnswer"
    assert sent["response_format"]["json_schema"]["strict"] is True
    assert sent["response_format"]["json_schema"]["schema"]["additionalProperties"] is False

    parsed = result.choices[0].message.parsed
    assert isinstance(parsed, CapitalAnswer)
    assert parsed.answer == "Algiers"
    assert parsed.confidence == 0.98


def test_parse_refusal_returns_parsed_none(client_kind: str) -> None:
    api = MockAPI(
        sequence(
            json_response(
                _completion_payload(
                    choices=[
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "refusal": "I cannot comply with that request.",
                            },
                            "finish_reason": "stop",
                        }
                    ]
                )
            )
        )
    )
    client = api.client(client_kind)
    assert hasattr(client.chat.completions, "parse")

    result = _call(
        client,
        client.chat.completions.parse,
        model=MODEL_A,
        messages=[{"role": "user", "content": "Refused"}],
        response_format=CapitalAnswer,
    )
    assert result.choices[0].message.refusal == "I cannot comply with that request."
    assert result.choices[0].message.parsed is None


def test_parse_length_finish_reason_raises_without_retry(client_kind: str) -> None:
    raw = _completion_payload(
        choices=[
            {
                "index": 0,
                "message": {"role": "assistant", "content": '{"answer":"Alg'},
                "finish_reason": "length",
            }
        ]
    )
    api = MockAPI(sequence(json_response(raw, headers={"x-devup-warnings": "structured_output_not_matched"})))
    client = api.client(client_kind)
    assert hasattr(devupai, "LengthFinishReasonError")
    assert hasattr(client.chat.completions, "parse")

    length_error_cls = devupai.LengthFinishReasonError
    with pytest.raises(length_error_cls) as exc_info:
        _call(
            client,
            client.chat.completions.parse,
            model=MODEL_A,
            messages=[{"role": "user", "content": "Truncated"}],
            response_format=CapitalAnswer,
        )
    assert exc_info.value.completion.id == raw["id"]
    assert exc_info.value.request_id == REQ_ID
    assert len(api.calls) == 1


def test_parse_local_validation_failure_raises_with_raw_content_request_id_and_notices(client_kind: str) -> None:
    bad_content = json.dumps({"answer": "Algiers", "confidence": "not-a-float"})
    raw = _completion_payload(
        choices=[{"index": 0, "message": {"role": "assistant", "content": bad_content}, "finish_reason": "stop"}],
        _devup={
            "cost_dzd": 0.001,
            "balance_dzd": 99.99,
            "request_id": REQ_ID,
            "warnings": [
                "The requested schema uses constructs or exceeds size bounds that are not checked "
                "automatically; the response is returned as produced."
            ],
        },
    )
    api = MockAPI(sequence(json_response(raw, headers={"x-devup-warnings": "schema_validation_skipped"})))
    client = api.client(client_kind)
    assert hasattr(devupai, "StructuredOutputParseError")
    assert hasattr(client.chat.completions, "parse")

    parse_error_cls = devupai.StructuredOutputParseError
    with pytest.raises(parse_error_cls) as exc_info:
        _call(
            client,
            client.chat.completions.parse,
            model=MODEL_A,
            messages=[{"role": "user", "content": "Bad shape"}],
            response_format=CapitalAnswer,
        )
    assert exc_info.value.raw_content == bad_content
    assert exc_info.value.request_id == REQ_ID
    assert "schema_validation_skipped" in exc_info.value.warnings
    assert len(exc_info.value.notices) == 1
    assert len(api.calls) == 1


def test_parse_server_400_stays_devup_api_error(client_kind: str) -> None:
    api = MockAPI(
        sequence(
            error_response(400, "Model output did not match the requested schema.", code="structured_output_mismatch")
        )
    )
    client = api.client(client_kind)
    assert hasattr(client.chat.completions, "parse")

    with pytest.raises(BadRequestError) as exc_info:
        _call(
            client,
            client.chat.completions.parse,
            model=MODEL_A,
            messages=[{"role": "user", "content": "Strict fail"}],
            response_format=CapitalAnswer,
        )
    assert isinstance(exc_info.value, DevupAPIError)
    assert exc_info.value.status == 400
    assert exc_info.value.code == "structured_output_mismatch"
    assert len(api.calls) == 1


def test_parse_strict_schema_preserves_field_named_properties(client_kind: str) -> None:
    class FeatureItem(BaseModel):
        name: str
        properties: list[str]

    api = MockAPI(
        sequence(
            json_response(
                _completion_payload(
                    choices=[
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": '{"name": "widget", "properties": ["fast", "typed"]}',
                            },
                            "finish_reason": "stop",
                        }
                    ]
                )
            )
        )
    )
    client = api.client(client_kind)
    parsed = _call(
        client,
        client.chat.completions.parse,
        model=MODEL_A,
        messages=[{"role": "user", "content": "Feature"}],
        response_format=FeatureItem,
    )
    sent_schema = api.calls[0].json()["response_format"]["json_schema"]["schema"]
    assert sent_schema["additionalProperties"] is False
    assert set(sent_schema["required"]) == {"name", "properties"}
    assert "additionalProperties" not in sent_schema["properties"]
    assert "required" not in sent_schema["properties"]
    assert sent_schema["properties"]["properties"]["type"] == "array"
    assert parsed.choices[0].message.parsed == FeatureItem(name="widget", properties=["fast", "typed"])


def test_parse_with_tools_and_tool_call_leaves_parsed_none(client_kind: str) -> None:
    body = {
        "id": "chatcmpl-tool-and-schema",
        "object": "chat.completion",
        "created": 1,
        "model": MODEL_A,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": '{"q":"Algiers"}'},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "_devup": {"cost_dzd": 0.2, "balance_dzd": 99.8, "request_id": REQ_ID},
    }
    api = MockAPI(sequence(json_response(body)))
    client = api.client(client_kind)
    parsed = _call(
        client,
        client.chat.completions.parse,
        model=MODEL_A,
        messages=[{"role": "user", "content": "Look up Algiers"}],
        response_format=CapitalAnswer,
        tools=[{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
    )
    assert parsed.choices[0].message.parsed is None
    assert parsed.choices[0].message.tool_calls is not None
    assert len(api.calls) == 1
