"""Red tests (STOP S0) for chat.completions.stream() helper (S-4, sdk-parity #6, #9, #26, #28)."""

from __future__ import annotations

import json
from typing import Any

import anyio
import httpx
import pytest
from helpers.mock_transport import MODEL_A, REQ_ID, MockAPI, sequence
from pydantic import BaseModel

from devupai import AsyncDevupAI, ContentDeltaEvent, DevupAPIError, ToolCallEvent


class CityAnswer(BaseModel):
    city: str


USAGE: dict[str, Any] = {
    "prompt_tokens": 10,
    "completion_tokens": 2,
    "total_tokens": 12,
}


def _chunk(fields: dict[str, Any]) -> str:
    payload = {
        "id": "chatcmpl-00000000-0000-4000-8000-000000000000",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": MODEL_A,
        **fields,
    }
    return f"data: {json.dumps(payload)}\n\n"


def _sse(pieces: list[str], headers: dict[str, str] | None = None) -> httpx.Response:
    merged = {"content-type": "text/event-stream", "x-request-id": REQ_ID}
    if headers:
        merged.update(headers)
    return httpx.Response(200, headers=merged, content="".join(pieces).encode("utf-8"))


def test_stream_helper_text_reasoning_usage_devup_and_keepalive(client_kind: str) -> None:
    devup_meta = {
        "cost_dzd": 0.0025,
        "balance_dzd": 98.5,
        "request_id": REQ_ID,
        "latency_ms": 420,
        "ttft_ms": 95,
        "warnings": ["Minor JSON formatting syntax was corrected before returning the response."],
    }
    pieces = [
        ": keep-alive\n\n",
        _chunk(
            {
                "choices": [
                    {"index": 0, "delta": {"role": "assistant", "reasoning_content": "Step 1."}, "finish_reason": None}
                ]
            }
        ),
        ": keep-alive\n\n",
        _chunk({"choices": [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": None}]}),
        _chunk({"choices": [{"index": 0, "delta": {"content": " world"}, "finish_reason": "stop"}]}),
        _chunk({"choices": [], "usage": USAGE, "_devup": devup_meta}),
        "data: [DONE]\n\n",
    ]
    api = MockAPI(sequence(_sse(pieces, headers={"x-devup-warnings": "json_repaired"})))
    client = api.client(client_kind)
    assert hasattr(client.chat.completions, "stream"), "chat.completions.stream missing"

    if isinstance(client, AsyncDevupAI):

        async def _run_async() -> None:
            async with client.chat.completions.stream(
                model=MODEL_A,
                messages=[{"role": "user", "content": "Say hello"}],
            ) as stream:
                deltas = [text async for text in stream.text_stream]
                final = await stream.get_final_completion()
                assert deltas == ["Hello", " world"]
                assert final.choices[0].message.content == "Hello world"
                assert final.choices[0].message.reasoning_content == "Step 1."
                assert final.usage is not None and final.usage.total_tokens == 12
                assert final.devup is not None and final.devup.ttft_ms == 95 and final.devup.latency_ms == 420

        anyio.run(_run_async)
    else:
        with client.chat.completions.stream(
            model=MODEL_A,
            messages=[{"role": "user", "content": "Say hello"}],
        ) as stream:
            deltas = list(stream.text_stream)
            final = stream.get_final_completion()
            assert deltas == ["Hello", " world"]
            assert final.choices[0].message.content == "Hello world"
            assert final.choices[0].message.reasoning_content == "Step 1."
            assert final.usage is not None and final.usage.total_tokens == 12
            assert final.devup is not None and final.devup.ttft_ms == 95 and final.devup.latency_ms == 420

    sent = api.calls[0].json()
    assert sent["stream"] is True
    assert sent["stream_options"] == {"include_usage": True}


def test_stream_helper_accumulates_tool_calls_and_until_done(client_kind: str) -> None:
    pieces = [
        _chunk(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "get_weather", "arguments": '{"city":'},
                                }
                            ],
                        },
                        "finish_reason": None,
                    }
                ]
            }
        ),
        _chunk(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"Algiers"}'}}]},
                        "finish_reason": "tool_calls",
                    }
                ]
            }
        ),
        _chunk({"choices": [], "usage": USAGE}),
        "data: [DONE]\n\n",
    ]
    api = MockAPI(sequence(_sse(pieces)))
    client = api.client(client_kind)
    assert hasattr(client.chat.completions, "stream")

    if isinstance(client, AsyncDevupAI):

        async def _run_async() -> None:
            async with client.chat.completions.stream(
                model=MODEL_A, messages=[{"role": "user", "content": "Weather?"}]
            ) as stream:
                await stream.until_done()
                final = await stream.get_final_completion()
                assert final.choices[0].message.tool_calls is not None
                assert final.choices[0].message.tool_calls[0]["function"]["arguments"] == '{"city":"Algiers"}'

        anyio.run(_run_async)
    else:
        with client.chat.completions.stream(
            model=MODEL_A, messages=[{"role": "user", "content": "Weather?"}]
        ) as stream:
            stream.until_done()
            final = stream.get_final_completion()
            assert final.choices[0].message.tool_calls is not None
            assert final.choices[0].message.tool_calls[0]["function"]["arguments"] == '{"city":"Algiers"}'


def test_stream_helper_in_band_error_after_200_raises_typed_devup_api_error(client_kind: str) -> None:
    err_payload = {
        "error": {
            "message": "The model returned an empty response. The request was not billed.",
            "type": "devup_error",
            "code": "DEVUP_COMPUTE_ERROR",
        }
    }
    pieces = [
        ": keep-alive\n\n",
        f"data: {json.dumps(err_payload)}\n\n",
        "data: [DONE]\n\n",
    ]
    api = MockAPI(sequence(_sse(pieces)))
    client = api.client(client_kind)
    assert hasattr(client.chat.completions, "stream")

    if isinstance(client, AsyncDevupAI):

        async def _run_async() -> None:
            with pytest.raises(DevupAPIError) as exc_info:
                async with client.chat.completions.stream(
                    model=MODEL_A, messages=[{"role": "user", "content": "Think"}]
                ) as stream:
                    await stream.until_done()
            assert exc_info.value.code == "DEVUP_COMPUTE_ERROR"
            assert exc_info.value.request_id == REQ_ID

        anyio.run(_run_async)
    else:
        with pytest.raises(DevupAPIError) as exc_info:
            with client.chat.completions.stream(
                model=MODEL_A, messages=[{"role": "user", "content": "Think"}]
            ) as stream:
                stream.until_done()
        assert exc_info.value.code == "DEVUP_COMPUTE_ERROR"
        assert exc_info.value.request_id == REQ_ID


def test_stream_helper_parses_final_message_with_pydantic_schema(client_kind: str) -> None:
    pieces = [
        _chunk(
            {"choices": [{"index": 0, "delta": {"role": "assistant", "content": '{"city":'}, "finish_reason": None}]}
        ),
        _chunk({"choices": [{"index": 0, "delta": {"content": '"Oran"}'}, "finish_reason": "stop"}]}),
        _chunk({"choices": [], "usage": USAGE}),
        "data: [DONE]\n\n",
    ]
    api = MockAPI(sequence(_sse(pieces)))
    client = api.client(client_kind)
    assert hasattr(client.chat.completions, "stream")

    if isinstance(client, AsyncDevupAI):

        async def _run_async() -> None:
            async with client.chat.completions.stream(
                model=MODEL_A,
                messages=[{"role": "user", "content": "Pick a city"}],
                response_format=CityAnswer,
            ) as stream:
                final = await stream.get_final_completion()
                assert final.choices[0].message.parsed == CityAnswer(city="Oran")

        anyio.run(_run_async)
    else:
        with client.chat.completions.stream(
            model=MODEL_A,
            messages=[{"role": "user", "content": "Pick a city"}],
            response_format=CityAnswer,
        ) as stream:
            final = stream.get_final_completion()
            assert final.choices[0].message.parsed == CityAnswer(city="Oran")


def test_stream_helper_closes_cleanly_on_early_exit(client_kind: str) -> None:
    pieces = [
        _chunk({"choices": [{"index": 0, "delta": {"content": "Part 1"}, "finish_reason": None}]}),
        _chunk({"choices": [{"index": 0, "delta": {"content": "Part 2"}, "finish_reason": "stop"}]}),
        "data: [DONE]\n\n",
    ]
    api = MockAPI(sequence(_sse(pieces)))
    client = api.client(client_kind)
    assert hasattr(client.chat.completions, "stream")

    if isinstance(client, AsyncDevupAI):

        async def _run_async() -> None:
            async with client.chat.completions.stream(
                model=MODEL_A, messages=[{"role": "user", "content": "Early"}]
            ) as stream:
                async for text in stream.text_stream:
                    assert text == "Part 1"
                    break

        anyio.run(_run_async)
    else:
        with client.chat.completions.stream(model=MODEL_A, messages=[{"role": "user", "content": "Early"}]) as stream:
            for text in stream.text_stream:
                assert text == "Part 1"
                break


def test_stream_helper_early_break_does_not_leak_generator_exit(client_kind: str) -> None:
    pieces = [
        _chunk({"choices": [{"index": 0, "delta": {"content": "Part 1"}, "finish_reason": None}]}),
        _chunk({"choices": [{"index": 0, "delta": {"content": "Part 2"}, "finish_reason": "stop"}]}),
        "data: [DONE]\n\n",
    ]
    api = MockAPI(sequence(_sse(pieces)))
    client = api.client(client_kind)

    if isinstance(client, AsyncDevupAI):

        async def _run_async() -> None:
            async with client.chat.completions.stream(
                model=MODEL_A, messages=[{"role": "user", "content": "Early"}]
            ) as stream:
                ait = aiter(stream)
                await anext(ait)
                await ait.aclose()  # type: ignore[attr-defined]
                with pytest.raises(RuntimeError):
                    await stream.get_final_completion()

        anyio.run(_run_async)
    else:
        with client.chat.completions.stream(model=MODEL_A, messages=[{"role": "user", "content": "Early"}]) as stream:
            it = iter(stream)
            next(it)
            it.close()  # type: ignore[attr-defined]
            with pytest.raises(RuntimeError):
                stream.get_final_completion()


def test_stream_helper_until_done_drains_after_partial_iteration(client_kind: str) -> None:
    pieces = [
        _chunk({"choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hel"}, "finish_reason": None}]}),
        _chunk({"choices": [{"index": 0, "delta": {"content": "lo"}, "finish_reason": "stop"}]}),
        "data: [DONE]\n\n",
    ]
    api = MockAPI(sequence(_sse(pieces)))
    client = api.client(client_kind)

    if isinstance(client, AsyncDevupAI):

        async def _run_async() -> None:
            async with client.chat.completions.stream(
                model=MODEL_A, messages=[{"role": "user", "content": "Hi"}]
            ) as stream:
                ait = aiter(stream)
                first = await anext(ait)
                assert isinstance(first, ContentDeltaEvent)
                await stream.until_done()
                assert await stream.get_final_content() == "Hello"

        anyio.run(_run_async)
    else:
        with client.chat.completions.stream(model=MODEL_A, messages=[{"role": "user", "content": "Hi"}]) as stream:
            it = iter(stream)
            first = next(it)
            assert isinstance(first, ContentDeltaEvent)
            stream.until_done()
            assert stream.get_final_content() == "Hello"


def test_stream_helper_close_before_open_sends_nothing(client_kind: str) -> None:
    api = MockAPI(sequence(_sse(["data: [DONE]\n\n"])))
    client = api.client(client_kind)
    stream = client.chat.completions.stream(model=MODEL_A, messages=[{"role": "user", "content": "Closed"}])

    if isinstance(client, AsyncDevupAI):

        async def _run_async() -> None:
            await stream.close()
            with pytest.raises(RuntimeError):
                async with stream:
                    pass

        anyio.run(_run_async)
    else:
        stream.close()
        with pytest.raises(RuntimeError):
            with stream:
                pass
    assert len(api.calls) == 0


def test_stream_helper_close_mid_stream_does_not_return_truncated_completion(client_kind: str) -> None:
    pieces = [
        _chunk({"choices": [{"index": 0, "delta": {"content": "Part 1"}, "finish_reason": None}]}),
        _chunk({"choices": [{"index": 0, "delta": {"content": "Part 2"}, "finish_reason": "stop"}]}),
        "data: [DONE]\n\n",
    ]
    api = MockAPI(sequence(_sse(pieces)))
    client = api.client(client_kind)

    if isinstance(client, AsyncDevupAI):

        async def _run_async() -> None:
            async with client.chat.completions.stream(
                model=MODEL_A, messages=[{"role": "user", "content": "Close mid"}]
            ) as stream:
                async for event in stream:
                    if isinstance(event, ContentDeltaEvent):
                        await stream.close()
                with pytest.raises(RuntimeError):
                    await stream.get_final_completion()

        anyio.run(_run_async)
    else:
        with client.chat.completions.stream(
            model=MODEL_A, messages=[{"role": "user", "content": "Close mid"}]
        ) as stream:
            for event in stream:
                if isinstance(event, ContentDeltaEvent):
                    stream.close()
            with pytest.raises(RuntimeError):
                stream.get_final_completion()


def test_stream_helper_interleaved_tool_calls_emit_complete_events(client_kind: str) -> None:
    pieces = [
        _chunk(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_0",
                                    "type": "function",
                                    "function": {"name": "a", "arguments": '{"x":'},
                                }
                            ],
                        },
                        "finish_reason": None,
                    }
                ]
            }
        ),
        _chunk(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 1,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "b", "arguments": '{"y":'},
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ]
            }
        ),
        _chunk(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "1}"}}]},
                        "finish_reason": None,
                    }
                ]
            }
        ),
        _chunk(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"tool_calls": [{"index": 1, "function": {"arguments": "2}"}}]},
                        "finish_reason": "tool_calls",
                    }
                ]
            }
        ),
        "data: [DONE]\n\n",
    ]
    api = MockAPI(sequence(_sse(pieces)))
    client = api.client(client_kind)

    tool_events: list[Any] = []
    if isinstance(client, AsyncDevupAI):

        async def _run_async() -> None:
            async with client.chat.completions.stream(
                model=MODEL_A, messages=[{"role": "user", "content": "Tools"}]
            ) as stream:
                async for event in stream:
                    if isinstance(event, ToolCallEvent):
                        tool_events.append(event.tool_call)

        anyio.run(_run_async)
    else:
        with client.chat.completions.stream(model=MODEL_A, messages=[{"role": "user", "content": "Tools"}]) as stream:
            for event in stream:
                if isinstance(event, ToolCallEvent):
                    tool_events.append(event.tool_call)

    assert len(tool_events) == 2
    assert tool_events[0].arguments == '{"x":1}'
    assert tool_events[1].arguments == '{"y":2}'
