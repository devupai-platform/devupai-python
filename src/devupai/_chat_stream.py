"""Managed chat completion stream helpers: :class:`ChatCompletionStream` and :class:`AsyncChatCompletionStream`."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Coroutine, Iterator, Mapping
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any, Generic, Literal, Self, TypeAlias, TypeVar, cast

import anyio
import httpx
from pydantic import BaseModel

from devupai._errors import RateLimitInfo
from devupai._schema import is_schema_response_format, parse_completion_choices
from devupai._streaming import AsyncStream, Stream
from devupai.types.chat import (
    ChatCompletion,
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionMessage,
    ParsedChatCompletion,
    ParsedChatCompletionChoice,
    ParsedChatCompletionMessage,
)
from devupai.types.shared import DevUpStreamBilling, TokenUsage

__all__ = [
    "AccumulatedToolCall",
    "AsyncChatCompletionStream",
    "ChatCompletionStream",
    "ChatStreamEvent",
    "ChunkEvent",
    "ContentDeltaEvent",
    "ReasoningDeltaEvent",
    "ToolCallEvent",
]

ParsedT = TypeVar("ParsedT")


@dataclass(frozen=True)
class AccumulatedToolCall:
    """A function tool call reconstructed from streamed delta chunks."""

    index: int
    id: str
    type: Literal["function"]
    name: str
    arguments: str


@dataclass(frozen=True)
class ContentDeltaEvent:
    """Emitted for each non-empty ``delta.content`` string."""

    delta: str
    snapshot: str


@dataclass(frozen=True)
class ReasoningDeltaEvent:
    """Emitted for each non-empty ``delta.reasoning_content`` string."""

    delta: str
    snapshot: str


@dataclass(frozen=True)
class ToolCallEvent:
    """Emitted once for each completed tool call with its accumulated arguments."""

    tool_call: AccumulatedToolCall


@dataclass(frozen=True)
class ChunkEvent:
    """Emitted for every received :class:`~devupai.types.ChatCompletionChunk`."""

    chunk: ChatCompletionChunk
    snapshot: ChatCompletion


ChatStreamEvent: TypeAlias = ContentDeltaEvent | ReasoningDeltaEvent | ToolCallEvent | ChunkEvent


@dataclass
class _MutableToolCall:
    index: int
    id: str = ""
    name: str = ""
    arguments: str = ""

    def freeze(self) -> AccumulatedToolCall:
        return AccumulatedToolCall(
            index=self.index,
            id=self.id,
            type="function",
            name=self.name,
            arguments=self.arguments,
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }


def _empty_tool_calls() -> dict[int, _MutableToolCall]:
    return {}


def _empty_int_set() -> set[int]:
    return set()


@dataclass
class _ChoiceAccumulator:
    index: int
    role: str = "assistant"
    content: str | None = None
    reasoning_content: str | None = None
    refusal: str | None = None
    finish_reason: str | None = None
    tool_calls: dict[int, _MutableToolCall] = field(default_factory=_empty_tool_calls)
    emitted_tool_calls: set[int] = field(default_factory=_empty_int_set)


class _StreamAccumulator:
    """Shared chunk accumulator for sync and async managed chat completion streams."""

    def __init__(self, response_format: type[BaseModel] | Mapping[str, object] | None) -> None:
        self._response_format = response_format
        self._has_schema = is_schema_response_format(response_format)
        self._id = ""
        self._created = 0
        self._model = ""
        self._service_tier: str | None = None
        self._system_fingerprint: str | None = None
        self.usage: TokenUsage | None = None
        self.devup: DevUpStreamBilling | None = None
        self._choices: dict[int, _ChoiceAccumulator] = {}

    def ingest(self, chunk: ChatCompletionChunk) -> list[ChatStreamEvent]:
        events: list[ChatStreamEvent] = []
        if chunk.id:
            self._id = chunk.id
        if chunk.created:
            self._created = chunk.created
        if chunk.model:
            self._model = chunk.model
        if chunk.service_tier is not None:
            self._service_tier = chunk.service_tier
        if chunk.system_fingerprint is not None:
            self._system_fingerprint = chunk.system_fingerprint
        if chunk.usage is not None:
            self.usage = chunk.usage
        if chunk.devup is not None:
            self.devup = chunk.devup

        for choice_delta in chunk.choices:
            idx = choice_delta.index
            acc = self._choices.get(idx)
            if acc is None:
                acc = _ChoiceAccumulator(index=idx)
                self._choices[idx] = acc

            delta = choice_delta.delta
            if delta.role:
                acc.role = delta.role
            if delta.content is not None:
                acc.content = (acc.content or "") + delta.content
                if idx == 0 and delta.content:
                    events.append(ContentDeltaEvent(delta=delta.content, snapshot=acc.content))
            if delta.reasoning_content is not None:
                acc.reasoning_content = (acc.reasoning_content or "") + delta.reasoning_content
                if idx == 0 and delta.reasoning_content:
                    events.append(ReasoningDeltaEvent(delta=delta.reasoning_content, snapshot=acc.reasoning_content))
            if delta.refusal is not None:
                acc.refusal = (acc.refusal or "") + delta.refusal
            if delta.tool_calls:
                for tc_delta in delta.tool_calls:
                    tc_index = tc_delta.index
                    entry = acc.tool_calls.get(tc_index)
                    if entry is None:
                        entry = _MutableToolCall(index=tc_index)
                        acc.tool_calls[tc_index] = entry
                    if tc_delta.id:
                        entry.id = tc_delta.id
                    if tc_delta.function is not None:
                        if tc_delta.function.name:
                            entry.name += tc_delta.function.name
                        if tc_delta.function.arguments:
                            entry.arguments += tc_delta.function.arguments

            if choice_delta.finish_reason is not None:
                acc.finish_reason = choice_delta.finish_reason
                if idx == 0:
                    events.extend(self._flush_tool_calls(acc))

        events.append(ChunkEvent(chunk=chunk, snapshot=self.snapshot()))
        return events

    def flush(self) -> list[ChatStreamEvent]:
        acc = self._choices.get(0)
        if acc is None:
            return []
        return self._flush_tool_calls(acc)

    def _flush_tool_calls(self, acc: _ChoiceAccumulator) -> list[ChatStreamEvent]:
        out: list[ChatStreamEvent] = []
        for tc_index in sorted(acc.tool_calls):
            if tc_index not in acc.emitted_tool_calls:
                acc.emitted_tool_calls.add(tc_index)
                out.append(ToolCallEvent(tool_call=acc.tool_calls[tc_index].freeze()))
        return out

    def snapshot(self) -> ChatCompletion:
        choices: list[ChatCompletionChoice] = []
        for idx in sorted(self._choices):
            acc = self._choices[idx]
            tool_calls = [acc.tool_calls[tc_idx].as_dict() for tc_idx in sorted(acc.tool_calls)]
            message = ChatCompletionMessage.model_construct(
                role=acc.role,
                content=acc.content,
                reasoning_content=acc.reasoning_content,
                refusal=acc.refusal,
                name=None,
                tool_calls=tool_calls or None,
                tool_call_id=None,
            )
            choices.append(
                ChatCompletionChoice.model_construct(
                    index=acc.index,
                    message=message,
                    logprobs=None,
                    finish_reason=acc.finish_reason,
                )
            )
        return ChatCompletion.model_construct(
            id=self._id,
            object="chat.completion",
            created=self._created,
            model=self._model,
            service_tier=self._service_tier,
            choices=choices,
            system_fingerprint=self._system_fingerprint,
            usage=self.usage,
            devup=None,
        )

    def finalize(self, *, request_id: str | None, warnings: list[str]) -> ParsedChatCompletion[Any]:
        completion = self.snapshot()
        if self._has_schema:
            return parse_completion_choices(
                completion,
                self._response_format,
                request_id=request_id,
                warnings=warnings,
                devup_override=self.devup,
            )

        parsed_choices: list[ParsedChatCompletionChoice[Any]] = []
        for choice in completion.choices:
            msg = choice.message
            parsed_msg: ParsedChatCompletionMessage[Any] | None = None
            if msg is not None:
                parsed_msg = ParsedChatCompletionMessage[Any].model_construct(
                    role=msg.role,
                    content=msg.content,
                    reasoning_content=msg.reasoning_content,
                    refusal=msg.refusal,
                    name=msg.name,
                    tool_calls=msg.tool_calls,
                    tool_call_id=msg.tool_call_id,
                    parsed=None,
                )
            parsed_choices.append(
                ParsedChatCompletionChoice[Any].model_construct(
                    index=choice.index,
                    message=parsed_msg,
                    logprobs=choice.logprobs,
                    finish_reason=choice.finish_reason,
                )
            )
        return ParsedChatCompletion[Any].model_construct(
            id=completion.id,
            object=completion.object,
            created=completion.created,
            model=completion.model,
            service_tier=completion.service_tier,
            choices=parsed_choices,
            system_fingerprint=completion.system_fingerprint,
            usage=completion.usage,
            devup=self.devup,
        )


class ChatCompletionStream(Generic[ParsedT]):
    """Managed synchronous chat completion stream returned by ``client.chat.completions.stream()``.

    Use in a ``with`` block so the HTTP response is always closed on exit or error.
    """

    def __init__(
        self,
        opener: Callable[[], Stream[ChatCompletionChunk]],
        response_format: type[BaseModel] | Mapping[str, object] | None,
    ) -> None:
        self._opener = opener
        self._accumulator = _StreamAccumulator(response_format)
        self._stream: Stream[ChatCompletionChunk] | None = None
        self._iterator: Iterator[ChatStreamEvent] | None = None
        self._iterated = False
        self._abandoned = False
        self._done = False
        self._closed = False
        self._final: ParsedChatCompletion[ParsedT] | None = None
        self._error: BaseException | None = None

    def _ensure_open(self) -> Stream[ChatCompletionChunk]:
        if self._stream is not None:
            return self._stream
        if self._closed:
            raise RuntimeError("The stream is closed.")
        self._stream = self._opener()
        return self._stream

    @property
    def response(self) -> httpx.Response:
        """The underlying HTTP response."""
        return self._ensure_open().response

    @property
    def request_id(self) -> str | None:
        """Value of the ``x-request-id`` response header."""
        return self._ensure_open().request_id

    @property
    def client_request_id(self) -> str | None:
        """Value of the ``x-client-request-id`` response header."""
        return self._ensure_open().client_request_id

    @property
    def warnings(self) -> list[str]:
        """Notice codes from the ``X-DEVUP-Warnings`` response header."""
        return self._ensure_open().warnings

    @property
    def rate_limit(self) -> RateLimitInfo | None:
        """Parsed ``X-RateLimit-*`` response headers, or ``None`` when absent."""
        return self._ensure_open().rate_limit

    def __enter__(self) -> Self:
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Closes the underlying stream response."""
        if self._closed:
            return
        self._closed = True
        if self._stream is not None:
            self._stream.close()

    def __iter__(self) -> Iterator[ChatStreamEvent]:
        if self._iterated:
            raise RuntimeError("A stream can be iterated only once.")
        self._iterated = True
        iterator = self._iterate()
        self._iterator = iterator
        return iterator

    def _iterate(self) -> Iterator[ChatStreamEvent]:
        try:
            raw = self._ensure_open()
            for chunk in raw:
                if self._closed:
                    return
                yield from self._accumulator.ingest(chunk)
            if self._closed:
                return
            yield from self._accumulator.flush()
            self._final = cast(
                "ParsedChatCompletion[ParsedT]",
                self._accumulator.finalize(request_id=raw.request_id, warnings=raw.warnings),
            )
            self._done = True
        except GeneratorExit:
            self._abandoned = True
            self.close()
            raise
        except BaseException as exc:
            self._error = exc
            self._done = True
            self.close()
            raise
        finally:
            self.close()

    @property
    def text_stream(self) -> Iterator[str]:
        """Yields each non-empty ``delta.content`` text string in order."""
        for event in self:
            if isinstance(event, ContentDeltaEvent):
                yield event.delta

    def until_done(self) -> Self:
        """Consumes any remaining stream events until the stream finishes."""
        if self._error is not None:
            raise self._error
        if self._done:
            return self
        if self._abandoned or self._closed:
            return self
        if not self._iterated:
            for _ in self:
                pass
        elif self._iterator is not None:
            for _ in self._iterator:
                pass
        return self

    def get_final_completion(self) -> ParsedChatCompletion[ParsedT]:
        """Drains the stream if needed and returns the accumulated final completion."""
        self.until_done()
        if self._error is not None:
            raise self._error
        if self._final is None:
            raise RuntimeError("The stream was closed before completing.")
        return self._final

    def get_final_message(self) -> ParsedChatCompletionMessage[ParsedT]:
        """Drains the stream if needed and returns the final assistant message of choice 0."""
        final = self.get_final_completion()
        if not final.choices or final.choices[0].message is None:
            raise RuntimeError("The stream completed without a choice message.")
        return final.choices[0].message

    def get_final_content(self) -> str | None:
        """Drains the stream if needed and returns the final text content of choice 0, or ``None``."""
        message = self.get_final_message()
        return message.content if isinstance(message.content, str) else None

    def get_final_usage(self) -> TokenUsage | None:
        """Drains the stream if needed and returns the final token usage, or ``None``."""
        self.get_final_completion()
        return self._accumulator.usage

    def get_final_devup(self) -> DevUpStreamBilling | None:
        """Drains the stream if needed and returns the final ``_devup`` stream metadata, or ``None``."""
        self.get_final_completion()
        return self._accumulator.devup


class AsyncChatCompletionStream(Generic[ParsedT]):
    """Managed asynchronous chat completion stream returned by ``async_client.chat.completions.stream()``.

    Use in an ``async with`` block so the HTTP response is always closed on exit, error, or cancellation.
    """

    def __init__(
        self,
        opener: Callable[[], Coroutine[Any, Any, AsyncStream[ChatCompletionChunk]]],
        response_format: type[BaseModel] | Mapping[str, object] | None,
    ) -> None:
        self._opener = opener
        self._accumulator = _StreamAccumulator(response_format)
        self._stream: AsyncStream[ChatCompletionChunk] | None = None
        self._aiterator: AsyncIterator[ChatStreamEvent] | None = None
        self._iterated = False
        self._abandoned = False
        self._done = False
        self._closed = False
        self._final: ParsedChatCompletion[ParsedT] | None = None
        self._error: BaseException | None = None

    async def _ensure_open(self) -> AsyncStream[ChatCompletionChunk]:
        if self._stream is not None:
            return self._stream
        if self._closed:
            raise RuntimeError("The stream is closed.")
        self._stream = await self._opener()
        return self._stream

    def _require_open(self) -> AsyncStream[ChatCompletionChunk]:
        if self._stream is None:
            raise RuntimeError("Enter the AsyncChatCompletionStream with `async with` before reading its metadata.")
        return self._stream

    @property
    def response(self) -> httpx.Response:
        """The underlying HTTP response."""
        return self._require_open().response

    @property
    def request_id(self) -> str | None:
        """Value of the ``x-request-id`` response header."""
        return self._require_open().request_id

    @property
    def client_request_id(self) -> str | None:
        """Value of the ``x-client-request-id`` response header."""
        return self._require_open().client_request_id

    @property
    def warnings(self) -> list[str]:
        """Notice codes from the ``X-DEVUP-Warnings`` response header."""
        return self._require_open().warnings

    @property
    def rate_limit(self) -> RateLimitInfo | None:
        """Parsed ``X-RateLimit-*`` response headers, or ``None`` when absent."""
        return self._require_open().rate_limit

    async def __aenter__(self) -> Self:
        await self._ensure_open()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.close()

    async def close(self) -> None:
        """Closes the underlying async stream response, shielded against cancellation."""
        if self._closed:
            return
        self._closed = True
        if self._stream is not None:
            with anyio.CancelScope(shield=True):
                await self._stream.close()

    def __aiter__(self) -> AsyncIterator[ChatStreamEvent]:
        if self._iterated:
            raise RuntimeError("A stream can be iterated only once.")
        self._iterated = True
        aiterator = self._aiterate()
        self._aiterator = aiterator
        return aiterator

    async def _aiterate(self) -> AsyncIterator[ChatStreamEvent]:
        try:
            raw = await self._ensure_open()
            async for chunk in raw:
                if self._closed:
                    return
                for event in self._accumulator.ingest(chunk):
                    yield event
            if self._closed:
                return
            for event in self._accumulator.flush():
                yield event
            self._final = cast(
                "ParsedChatCompletion[ParsedT]",
                self._accumulator.finalize(request_id=raw.request_id, warnings=raw.warnings),
            )
            self._done = True
        except GeneratorExit:
            self._abandoned = True
            await self.close()
            raise
        except BaseException as exc:
            self._error = exc
            self._done = True
            await self.close()
            raise
        finally:
            await self.close()

    @property
    def text_stream(self) -> AsyncIterator[str]:
        """Yields each non-empty ``delta.content`` text string in order."""

        async def _gen() -> AsyncIterator[str]:
            async for event in self:
                if isinstance(event, ContentDeltaEvent):
                    yield event.delta

        return _gen()

    async def until_done(self) -> Self:
        """Consumes any remaining stream events until the stream finishes."""
        if self._error is not None:
            raise self._error
        if self._done:
            return self
        if self._abandoned or self._closed:
            return self
        if not self._iterated:
            async for _ in self:
                pass
        elif self._aiterator is not None:
            async for _ in self._aiterator:
                pass
        return self

    async def get_final_completion(self) -> ParsedChatCompletion[ParsedT]:
        """Drains the stream if needed and returns the accumulated final completion."""
        await self.until_done()
        if self._error is not None:
            raise self._error
        if self._final is None:
            raise RuntimeError("The stream was closed before completing.")
        return self._final

    async def get_final_message(self) -> ParsedChatCompletionMessage[ParsedT]:
        """Drains the stream if needed and returns the final assistant message of choice 0."""
        final = await self.get_final_completion()
        if not final.choices or final.choices[0].message is None:
            raise RuntimeError("The stream completed without a choice message.")
        return final.choices[0].message

    async def get_final_content(self) -> str | None:
        """Drains the stream if needed and returns the final text content of choice 0, or ``None``."""
        message = await self.get_final_message()
        return message.content if isinstance(message.content, str) else None

    async def get_final_usage(self) -> TokenUsage | None:
        """Drains the stream if needed and returns the final token usage, or ``None``."""
        await self.get_final_completion()
        return self._accumulator.usage

    async def get_final_devup(self) -> DevUpStreamBilling | None:
        """Drains the stream if needed and returns the final ``_devup`` stream metadata, or ``None``."""
        await self.get_final_completion()
        return self._accumulator.devup
