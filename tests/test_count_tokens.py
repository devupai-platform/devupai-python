"""Red tests (STOP S0) for POST /v1/chat/completions/count_tokens (S-6, sdk-parity #2, #23)."""

from __future__ import annotations

from typing import Any

import anyio
import pytest
from helpers.mock_transport import BASE, MODEL_A, REQ_ID, MockAPI, error_response, json_response, sequence

from devupai import AsyncDevupAI, DevupAPIError

TOKEN_COUNT_BODY: dict[str, Any] = {
    "object": "chat.completion.token_count",
    "model": MODEL_A,
    "input_tokens": 42,
    "input_tokens_estimated": True,
    "media_not_tokenized": ["image"],
    "estimate": {
        "input_cost_dzd": 0.0012,
        "max_cost_dzd": 0.0456,
        "max_output_tokens": 256,
    },
    "notices": [
        {
            "code": "developer_role_mapped",
            "message": 'Messages with role "developer" were sent with role "system" for this model.',
        }
    ],
}


def _call(client: Any, fn: Any, *args: Any, **kwargs: Any) -> Any:
    if isinstance(client, AsyncDevupAI):

        async def _run() -> Any:
            return await fn(*args, **kwargs)

        return anyio.run(_run)
    return fn(*args, **kwargs)


def test_count_tokens_request_response_and_headers(client_kind: str) -> None:
    api = MockAPI(
        sequence(
            json_response(
                TOKEN_COUNT_BODY,
                headers={
                    "x-ratelimit-limit": "60",
                    "x-ratelimit-remaining": "59",
                    "x-ratelimit-reset": "1733600060000",
                    "x-devup-warnings": "developer_role_mapped",
                },
            )
        )
    )
    client = api.client(client_kind)
    assert hasattr(client.chat.completions, "count_tokens"), "chat.completions.count_tokens missing"
    assert hasattr(client.chat.completions.with_response, "count_tokens"), "with_response.count_tokens missing"

    endpoint = getattr(client.chat.completions.count_tokens, "__devup_endpoint__", None)
    assert endpoint is not None
    assert endpoint.method == "POST"
    assert endpoint.path == "/chat/completions/count_tokens"
    assert endpoint.billed is False

    wrapped = _call(
        client,
        client.chat.completions.with_response.count_tokens,
        model=MODEL_A,
        messages=[{"role": "user", "content": "Count these tokens."}],
        max_tokens=256,
    )
    assert len(api.calls) == 1
    assert api.calls[0].method == "POST"
    assert api.calls[0].url == f"{BASE}/chat/completions/count_tokens"
    assert wrapped.request_id == REQ_ID
    assert wrapped.warnings == ["developer_role_mapped"]
    assert wrapped.data.input_tokens == 42
    assert wrapped.data.estimate.max_output_tokens == 256
    assert wrapped.rate_limit is not None
    assert wrapped.rate_limit.limit == 60
    assert wrapped.rate_limit.remaining == 59
    assert wrapped.rate_limit.reset == 1733600060000


@pytest.mark.parametrize("status", [408, 502, 504])
def test_count_tokens_uses_non_billed_default_retry_policy(client_kind: str, status: int) -> None:
    api = MockAPI(
        sequence(
            error_response(status, "Temporary error", code="service_unavailable", headers={"retry-after-ms": "0"}),
            json_response(TOKEN_COUNT_BODY),
        )
    )
    client = api.client(client_kind, max_retries=1)
    assert hasattr(client.chat.completions, "count_tokens")

    result = _call(
        client,
        client.chat.completions.count_tokens,
        model=MODEL_A,
        messages=[{"role": "user", "content": "Hello"}],
    )
    assert result.input_tokens == 42
    assert len(api.calls) == 2


def test_count_tokens_honors_should_retry_false_veto(client_kind: str) -> None:
    api = MockAPI(
        sequence(
            error_response(
                503,
                "Do not repeat",
                code="service_unavailable",
                headers={"x-should-retry": "false", "retry-after-ms": "0"},
            ),
            json_response(TOKEN_COUNT_BODY),
        )
    )
    client = api.client(client_kind, max_retries=2)
    assert hasattr(client.chat.completions, "count_tokens")

    with pytest.raises(DevupAPIError):
        _call(
            client,
            client.chat.completions.count_tokens,
            model=MODEL_A,
            messages=[{"role": "user", "content": "Hello"}],
        )
    assert len(api.calls) == 1
