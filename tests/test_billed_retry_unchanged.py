"""Regression & red tests (STOP S0): billed POST retry policy and x-should-retry veto stay unchanged (#19, #30)."""

from __future__ import annotations

from typing import Any

import anyio
import pytest
from helpers.mock_transport import MODEL_A, MockAPI, error_response, json_response, sequence
from pydantic import BaseModel

from devupai import AsyncDevupAI, DevupAPIError, InternalServerError


class SimpleResult(BaseModel):
    ok: bool


OK_CHAT: dict[str, Any] = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1700000000,
    "model": MODEL_A,
    "choices": [{"index": 0, "message": {"role": "assistant", "content": '{"ok": true}'}, "finish_reason": "stop"}],
}


def _call(client: Any, fn: Any, *args: Any, **kwargs: Any) -> Any:
    if isinstance(client, AsyncDevupAI):

        async def _run() -> Any:
            return await fn(*args, **kwargs)

        return anyio.run(_run)
    return fn(*args, **kwargs)


@pytest.mark.parametrize("status", [408, 500, 502, 504])
def test_billed_chat_create_never_retries_non_retryable_statuses(client_kind: str, status: int) -> None:
    api = MockAPI(
        sequence(
            error_response(status, "err", code="DEVUP_COMPUTE_ERROR", headers={"retry-after-ms": "0"}),
            json_response(OK_CHAT),
        )
    )
    client = api.client(client_kind, max_retries=2)
    with pytest.raises(DevupAPIError):
        _call(client, client.chat.completions.create, model=MODEL_A, messages=[{"role": "user", "content": "hi"}])
    assert len(api.calls) == 1


@pytest.mark.parametrize("status", [429, 503])
def test_billed_chat_create_retries_429_and_503_unless_vetoed(client_kind: str, status: int) -> None:
    api = MockAPI(
        sequence(
            error_response(status, "busy", code="service_unavailable", headers={"retry-after-ms": "0"}),
            json_response(OK_CHAT),
        )
    )
    client = api.client(client_kind, max_retries=1)
    _call(client, client.chat.completions.create, model=MODEL_A, messages=[{"role": "user", "content": "hi"}])
    assert len(api.calls) == 2

    api_veto = MockAPI(
        sequence(
            error_response(
                status, "stop", code="service_unavailable", headers={"x-should-retry": "false", "retry-after-ms": "0"}
            ),
            json_response(OK_CHAT),
        )
    )
    client_veto = api_veto.client(client_kind, max_retries=2)
    with pytest.raises(DevupAPIError):
        _call(
            client_veto,
            client_veto.chat.completions.create,
            model=MODEL_A,
            messages=[{"role": "user", "content": "hi"}],
        )
    assert len(api_veto.calls) == 1


def test_parse_inherits_billed_post_retry_no_502_retry(client_kind: str) -> None:
    api = MockAPI(sequence(error_response(502, "err", code="DEVUP_COMPUTE_ERROR"), json_response(OK_CHAT)))
    client = api.client(client_kind, max_retries=2)
    assert hasattr(client.chat.completions, "parse")

    with pytest.raises(InternalServerError):
        _call(
            client,
            client.chat.completions.parse,
            model=MODEL_A,
            messages=[{"role": "user", "content": "hi"}],
            response_format=SimpleResult,
        )
    assert len(api.calls) == 1
