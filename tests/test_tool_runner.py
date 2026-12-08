"""Red tests (STOP S0) for chat.completions.run_tools() (S-5, sdk-parity #29)."""

from __future__ import annotations

import json
from typing import Any

import anyio
import pytest
from helpers.mock_transport import MODEL_A, REQ_ID, MockAPI, error_response, json_response, sequence
from pydantic import BaseModel

import devupai
from devupai import AsyncDevupAI, InternalServerError, pydantic_function_tool

REQ_ID_2 = "req_" + "1" * 32


class AddArgs(BaseModel):
    a: int
    b: int


def _tool_call_reply(call_id: str, name: str, args: str, req_id: str, pt: int, ct: int) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{req_id}",
        "object": "chat.completion",
        "created": 1700000000,
        "model": MODEL_A,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": args}}],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
        "_devup": {"cost_dzd": 0.001, "balance_dzd": 99.0, "request_id": req_id, "latency_ms": 80},
    }


def _final_reply(content: str, req_id: str, pt: int, ct: int) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{req_id}",
        "object": "chat.completion",
        "created": 1700000000,
        "model": MODEL_A,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
        "_devup": {"cost_dzd": 0.002, "balance_dzd": 98.998, "request_id": req_id, "latency_ms": 95},
    }


def _call(client: Any, fn: Any, *args: Any, **kwargs: Any) -> Any:
    if isinstance(client, AsyncDevupAI):

        async def _run() -> Any:
            return await fn(*args, **kwargs)

        return anyio.run(_run)
    return fn(*args, **kwargs)


def test_run_tools_bounded_loop_aggregates_usage_and_devups(client_kind: str) -> None:
    assert hasattr(devupai, "DEFAULT_MAX_TOOL_ITERATIONS")
    assert hasattr(devupai, "pydantic_function_tool")

    api = MockAPI(
        sequence(
            json_response(_tool_call_reply("call_1", "add", '{"a": 2, "b": 3}', REQ_ID, 10, 5)),
            json_response(_final_reply("The sum is 5.", REQ_ID_2, 20, 6)),
        )
    )
    client = api.client(client_kind)
    assert hasattr(client.chat.completions, "run_tools"), "chat.completions.run_tools missing"

    def add_fn(args: AddArgs) -> dict[str, int]:
        return {"sum": args.a + args.b}

    tool = devupai.pydantic_function_tool(AddArgs, name="add", description="Add two integers", function=add_fn)
    result = _call(
        client,
        client.chat.completions.run_tools,
        model=MODEL_A,
        messages=[{"role": "user", "content": "What is 2 + 3?"}],
        tools=[tool],
    )
    assert len(api.calls) == 2
    assert result.iterations == 2
    assert result.final_content == "The sum is 5."
    assert result.usage.prompt_tokens == 30
    assert result.usage.completion_tokens == 11
    assert result.usage.total_tokens == 41
    assert [d.request_id for d in result.devups] == [REQ_ID, REQ_ID_2]


def test_run_tools_raises_max_tool_iterations_error(client_kind: str) -> None:
    api = MockAPI(
        sequence(
            json_response(_tool_call_reply("call_1", "ping", "{}", REQ_ID, 10, 5)),
            json_response(_tool_call_reply("call_2", "ping", "{}", REQ_ID_2, 15, 5)),
        )
    )
    client = api.client(client_kind)
    assert hasattr(devupai, "MaxToolIterationsError")
    assert hasattr(client.chat.completions, "run_tools")

    err_cls = devupai.MaxToolIterationsError
    with pytest.raises(err_cls) as exc_info:
        _call(
            client,
            client.chat.completions.run_tools,
            model=MODEL_A,
            messages=[{"role": "user", "content": "Loop"}],
            max_iterations=2,
            tools=[
                {
                    "type": "function",
                    "function": {"name": "ping", "parameters": {"type": "object"}},
                    "run": lambda _a: "pong",
                }
            ],
        )
    assert exc_info.value.max_iterations == 2
    assert len(exc_info.value.completions) == 2
    assert len(api.calls) == 2


def test_run_tools_sends_throwing_tool_error_to_model_without_retry(client_kind: str) -> None:
    invocations = 0

    def boom(_args: Any) -> str:
        nonlocal invocations
        invocations += 1
        raise RuntimeError("disk full")

    api = MockAPI(
        sequence(
            json_response(_tool_call_reply("call_err", "boom", "{}", REQ_ID, 10, 5)),
            json_response(_final_reply("The tool reported an error.", REQ_ID_2, 25, 8)),
        )
    )
    client = api.client(client_kind)
    assert hasattr(client.chat.completions, "run_tools")

    result = _call(
        client,
        client.chat.completions.run_tools,
        model=MODEL_A,
        messages=[{"role": "user", "content": "Run boom"}],
        tools=[{"type": "function", "function": {"name": "boom", "parameters": {"type": "object"}}, "run": boom}],
    )
    assert invocations == 1
    assert len(api.calls) == 2
    second_messages = api.calls[1].json()["messages"]
    tool_msgs = [m for m in second_messages if m.get("role") == "tool" and m.get("tool_call_id") == "call_err"]
    assert len(tool_msgs) == 1
    assert "disk full" in tool_msgs[0]["content"]
    assert result.final_content == "The tool reported an error."


def test_run_tools_async_stops_early_on_cancellation() -> None:
    async def _run() -> None:
        with anyio.CancelScope() as scope:

            async def cancelling_tool(_args: Any) -> str:
                scope.cancel()
                await anyio.sleep(0)
                return "done"

            api = MockAPI(
                sequence(
                    json_response(_tool_call_reply("call_cancel", "work", "{}", REQ_ID, 10, 5)),
                    json_response(_final_reply("Should never arrive", REQ_ID_2, 20, 6)),
                )
            )
            client = api.async_client()
            assert hasattr(client.chat.completions, "run_tools")
            await client.chat.completions.run_tools(
                model=MODEL_A,
                messages=[{"role": "user", "content": "Cancel mid-loop"}],
                tools=[
                    {
                        "type": "function",
                        "function": {"name": "work", "parameters": {"type": "object"}},
                        "run": cancelling_tool,
                    }
                ],
            )
            assert len(api.calls) == 1

    anyio.run(_run)


def test_run_tools_never_retries_billed_502(client_kind: str) -> None:
    api = MockAPI(sequence(error_response(502, "Temporary error", code="DEVUP_COMPUTE_ERROR")))
    client = api.client(client_kind, max_retries=2)
    assert hasattr(client.chat.completions, "run_tools")

    with pytest.raises(InternalServerError):
        _call(
            client,
            client.chat.completions.run_tools,
            model=MODEL_A,
            messages=[{"role": "user", "content": "Hi"}],
            tools=[
                {
                    "type": "function",
                    "function": {"name": "noop", "parameters": {"type": "object"}},
                    "run": lambda _a: "ok",
                }
            ],
        )
    assert len(api.calls) == 1


def test_tool_runner_unknown_tool_returns_clean_error_json(client_kind: str) -> None:
    api = MockAPI(
        sequence(
            json_response(_tool_call_reply("call_missing", "missing_tool", "{}", REQ_ID, 5, 3)),
            json_response(_final_reply("Handled unknown tool.", REQ_ID_2, 10, 4)),
        )
    )
    client = api.client(client_kind)
    result = _call(
        client,
        client.chat.completions.run_tools,
        model=MODEL_A,
        messages=[{"role": "user", "content": "Call missing"}],
        tools=[
            {
                "type": "function",
                "function": {"name": "known", "parameters": {"type": "object"}},
                "run": lambda _args: "ok",
            }
        ],
    )
    assert result.final_content == "Handled unknown tool."
    tool_msg = next(m for m in result.messages if m["role"] == "tool")
    assert json.loads(str(tool_msg["content"])) == {"error": 'Unknown tool "missing_tool".'}


def test_tool_runner_serializes_structured_assistant_content_parts(client_kind: str) -> None:
    first = _tool_call_reply("call_parts", "echo", '{"text":"hi"}', REQ_ID, 5, 3)
    first["choices"][0]["message"]["content"] = [{"type": "text", "text": "Checking..."}]
    api = MockAPI(
        sequence(
            json_response(first),
            json_response(_final_reply("All set.", REQ_ID_2, 10, 4)),
        )
    )
    client = api.client(client_kind)

    class EchoArgs(BaseModel):
        text: str

    tool = pydantic_function_tool(EchoArgs, name="echo", function=lambda args: args.text)
    result = _call(
        client,
        client.chat.completions.run_tools,
        model=MODEL_A,
        messages=[{"role": "user", "content": "Echo"}],
        tools=[tool],
    )
    assert result.final_content == "All set."
    second_payload = api.calls[1].json()
    assistant_msg = next(m for m in second_payload["messages"] if m["role"] == "assistant")
    assert assistant_msg["content"] == [{"type": "text", "text": "Checking..."}]
