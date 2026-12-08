"""Chat completions: ``POST /chat/completions``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypeAlias, TypeVar, Unpack, cast, overload

from pydantic import BaseModel

from devupai._chat_stream import AsyncChatCompletionStream, ChatCompletionStream
from devupai._response import APIResponse
from devupai._schema import parse_completion_choices, resolve_response_format
from devupai._streaming import DEFAULT_STREAM_ERROR_MESSAGE, AsyncStream, Stream, debug_hook, stream_requested
from devupai._tool_runner import (
    DEFAULT_MAX_TOOL_ITERATIONS,
    ChatCompletionToolRunResult,
    RunnableTool,
    arun_chat_tools,
    run_chat_tools,
)
from devupai.resources._base import (
    AsyncAPIResource,
    SyncAPIResource,
    billed_post_retry,
    endpoint,
    json_body,
    options,
    with_data,
)
from devupai.types import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionTokenCountResponse,
    ParsedChatCompletion,
)
from devupai.types._base import parse_model

if TYPE_CHECKING:
    from devupai._client import AsyncDevupAI, DevupAI, RequestOptions
    from devupai.types import ChatCompletionCreateParams
    from devupai.types.chat import (
        ChatCompletionCreateParamsNonStreaming,
        ChatCompletionCreateParamsStreaming,
        ChatCompletionParseParams,
        ChatCompletionStreamParams,
        ChatCompletionToolRunParams,
    )

_ModelT = TypeVar("_ModelT", bound=BaseModel)

__all__ = [
    "Chat",
    "AsyncChat",
    "Completions",
    "AsyncCompletions",
    "CompletionsWithResponse",
    "AsyncCompletionsWithResponse",
]

_PATH = "/chat/completions"
_COUNT_TOKENS_PATH = "/chat/completions/count_tokens"

# What the ``with_response`` implementations return: one member per overload.
_SyncResult: TypeAlias = (
    APIResponse[ChatCompletion]
    | APIResponse[Stream[ChatCompletionChunk]]
    | APIResponse[ChatCompletion | Stream[ChatCompletionChunk]]
)
_AsyncResult: TypeAlias = (
    APIResponse[ChatCompletion]
    | APIResponse[AsyncStream[ChatCompletionChunk]]
    | APIResponse[ChatCompletion | AsyncStream[ChatCompletionChunk]]
)


def _str_or_none(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _error_frame(frame: object, event: str | None) -> tuple[str, str | None, str | None, str | None] | None:
    """Reads the error event of a chat completion stream: an object with an ``error`` object and no ``choices``.

    Any other frame is a regular chunk.
    """
    if not isinstance(frame, dict):
        return None
    record = cast("dict[str, object]", frame)
    error = record.get("error")
    if "choices" in record or not isinstance(error, dict):
        return None
    fields = cast("dict[str, object]", error)
    message = _str_or_none(fields.get("message"))
    return (
        DEFAULT_STREAM_ERROR_MESSAGE if message is None else message,
        _str_or_none(fields.get("code")),
        _str_or_none(fields.get("type")),
        _str_or_none(fields.get("param")),
    )


def _parse_chunk(frame: object) -> ChatCompletionChunk:
    return parse_model(ChatCompletionChunk, frame)


def _request_options(
    *,
    timeout: float | None,
    max_retries: int | None,
    extra_headers: Mapping[str, str] | None,
    stream_idle_timeout: float | None,
) -> RequestOptions:
    result = options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers)
    if stream_idle_timeout is not None:
        result["stream_idle_timeout"] = stream_idle_timeout
    return result


def _idle_timeout(client: DevupAI | AsyncDevupAI, request_options: RequestOptions) -> float | None:
    from devupai import _client

    return _client.effective_idle_timeout(client, request_options)


class CompletionsWithResponse(SyncAPIResource):
    """The methods of :class:`Completions`, returning the whole :class:`~devupai.APIResponse`."""

    # APIResponse is invariant in its data type, so this overload's result is not a subtype of the third one's; the
    # overloads are tried in order, and a stream=True call always gets this one.
    @overload
    def create(  # pyright: ignore[reportOverlappingOverload]
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        stream_idle_timeout: float | None = None,
        **params: Unpack[ChatCompletionCreateParamsStreaming],
    ) -> APIResponse[Stream[ChatCompletionChunk]]: ...
    @overload
    def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        stream_idle_timeout: float | None = None,
        **params: Unpack[ChatCompletionCreateParamsNonStreaming],
    ) -> APIResponse[ChatCompletion]: ...
    @overload
    def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        stream_idle_timeout: float | None = None,
        **params: Unpack[ChatCompletionCreateParams],
    ) -> APIResponse[ChatCompletion | Stream[ChatCompletionChunk]]: ...
    @endpoint("POST", _PATH, billed=True)
    def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        stream_idle_timeout: float | None = None,
        **params: Unpack[ChatCompletionCreateParams],
    ) -> _SyncResult:
        """Creates a model response for the given chat conversation; see :meth:`Completions.create`."""
        body = json_body(params, extra_body)
        streaming = stream_requested(params, body)
        request_options = _request_options(
            timeout=timeout,
            max_retries=max_retries,
            extra_headers=extra_headers,
            stream_idle_timeout=stream_idle_timeout,
        )
        if streaming:
            response = self._send(
                "POST", _PATH, body=body, retry=billed_post_retry(), kind="stream", options=request_options
            )
            stream = Stream(
                response.data,
                parse=_parse_chunk,
                error_frame=_error_frame,
                on_debug=debug_hook(self._client),
                idle_timeout=_idle_timeout(self._client, request_options),
            )
            return with_data(response, stream)
        response = self._send("POST", _PATH, body=body, retry=billed_post_retry(), options=request_options)
        return with_data(response, parse_model(ChatCompletion, response.data))

    @endpoint("POST", _COUNT_TOKENS_PATH, billed=False)
    def count_tokens(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        **params: Unpack[ChatCompletionCreateParams],
    ) -> APIResponse[ChatCompletionTokenCountResponse]:
        """Estimates input tokens and cost without running the model; see :meth:`Completions.count_tokens`."""
        response = self._send(
            "POST",
            _COUNT_TOKENS_PATH,
            body=json_body(params, extra_body),
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ChatCompletionTokenCountResponse, response.data))

    @overload
    def parse(
        self,
        *,
        response_format: type[_ModelT],
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        **params: Unpack[ChatCompletionParseParams],
    ) -> APIResponse[ParsedChatCompletion[_ModelT]]: ...
    @overload
    def parse(
        self,
        *,
        response_format: Mapping[str, object],
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        **params: Unpack[ChatCompletionParseParams],
    ) -> APIResponse[ParsedChatCompletion[Any]]: ...
    def parse(
        self,
        *,
        response_format: type[BaseModel] | Mapping[str, object],
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        **params: Unpack[ChatCompletionParseParams],
    ) -> APIResponse[ParsedChatCompletion[Any]]:
        """Creates a structured-output completion and parses ``message.parsed``; see :meth:`Completions.parse`."""
        body = json_body(params, extra_body)
        body["stream"] = False
        body["response_format"] = resolve_response_format(response_format)
        response = self._send(
            "POST",
            _PATH,
            body=body,
            retry=billed_post_retry(),
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        completion = parse_model(ChatCompletion, response.data)
        parsed = parse_completion_choices(
            completion,
            response_format,
            request_id=response.request_id,
            warnings=response.warnings,
        )
        return with_data(response, parsed)


class Completions(SyncAPIResource):
    """Chat completions: ``POST /chat/completions``."""

    @property
    def with_response(self) -> CompletionsWithResponse:
        """The same methods, returning the whole :class:`~devupai.APIResponse` (headers, request id, warnings)."""
        return CompletionsWithResponse(self._client)

    @overload
    def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        stream_idle_timeout: float | None = None,
        **params: Unpack[ChatCompletionCreateParamsStreaming],
    ) -> Stream[ChatCompletionChunk]: ...
    @overload
    def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        stream_idle_timeout: float | None = None,
        **params: Unpack[ChatCompletionCreateParamsNonStreaming],
    ) -> ChatCompletion: ...
    @overload
    def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        stream_idle_timeout: float | None = None,
        **params: Unpack[ChatCompletionCreateParams],
    ) -> ChatCompletion | Stream[ChatCompletionChunk]: ...
    @endpoint("POST", _PATH, billed=True)
    def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        stream_idle_timeout: float | None = None,
        **params: Unpack[ChatCompletionCreateParams],
    ) -> ChatCompletion | Stream[ChatCompletionChunk]:
        """Creates a model response for the given chat conversation.

        The body fields are passed as keyword arguments. ``extra_body`` adds fields to the JSON body (merged last),
        ``extra_headers`` adds request headers, and ``timeout`` and ``max_retries`` apply to this call only.

        With ``stream=True`` the result is a :class:`~devupai.Stream` of :class:`~devupai.types.ChatCompletionChunk`
        items; the last chunk has empty ``choices`` and carries ``usage``. ``timeout`` then covers the time until the
        response headers arrive, and ``stream_idle_timeout`` (seconds, ``0`` turns it off) ends the stream when no
        data arrives for that long; it overrides the client option. An error event inside the stream raises a
        :class:`~devupai.DevupAPIError` with its ``code`` and the stream's request id. Pass ``stream`` as an
        argument: ``stream`` inside ``extra_body`` raises ``ValueError`` before anything is sent.

        Example::

            completion = client.chat.completions.create(
                model="<model-id>",
                messages=[{"role": "user", "content": "Hello"}],
            )

            with client.chat.completions.create(model="<model-id>", messages=messages, stream=True) as stream:
                for chunk in stream:
                    print(chunk.choices[0].delta.content if chunk.choices else "", end="")
        """
        return self.with_response.create(
            extra_headers=extra_headers,
            timeout=timeout,
            max_retries=max_retries,
            extra_body=extra_body,
            stream_idle_timeout=stream_idle_timeout,
            **params,
        ).data

    @endpoint("POST", _COUNT_TOKENS_PATH, billed=False)
    def count_tokens(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        **params: Unpack[ChatCompletionCreateParams],
    ) -> ChatCompletionTokenCountResponse:
        """Estimates input tokens and cost in DZD without running the model (``POST /chat/completions/count_tokens``).

        This endpoint is not billed and uses ``DEFAULT_RETRY``.
        """
        return self.with_response.count_tokens(
            extra_headers=extra_headers,
            timeout=timeout,
            max_retries=max_retries,
            extra_body=extra_body,
            **params,
        ).data

    @overload
    def parse(
        self,
        *,
        response_format: type[_ModelT],
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        **params: Unpack[ChatCompletionParseParams],
    ) -> ParsedChatCompletion[_ModelT]: ...
    @overload
    def parse(
        self,
        *,
        response_format: Mapping[str, object],
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        **params: Unpack[ChatCompletionParseParams],
    ) -> ParsedChatCompletion[Any]: ...
    def parse(
        self,
        *,
        response_format: type[BaseModel] | Mapping[str, object],
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        **params: Unpack[ChatCompletionParseParams],
    ) -> ParsedChatCompletion[Any]:
        """Sends one chat completion request and parses the structured JSON reply into ``choices[].message.parsed``.

        Accepts a Pydantic v2 ``BaseModel`` subclass (converted to strict ``json_schema``) or a raw mapping.
        Never retries locally: one call is one billed request under ``BILLED_POST_RETRY``.
        """
        return self.with_response.parse(
            response_format=response_format,
            extra_headers=extra_headers,
            timeout=timeout,
            max_retries=max_retries,
            extra_body=extra_body,
            **params,
        ).data

    @overload
    def stream(
        self,
        *,
        response_format: type[_ModelT],
        stream_idle_timeout: float | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        **params: Unpack[ChatCompletionStreamParams],
    ) -> ChatCompletionStream[_ModelT]: ...
    @overload
    def stream(
        self,
        *,
        response_format: Mapping[str, object] | None = None,
        stream_idle_timeout: float | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        **params: Unpack[ChatCompletionStreamParams],
    ) -> ChatCompletionStream[Any]: ...
    def stream(
        self,
        *,
        response_format: type[BaseModel] | Mapping[str, object] | None = None,
        stream_idle_timeout: float | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        **params: Unpack[ChatCompletionStreamParams],
    ) -> ChatCompletionStream[Any]:
        """Opens a managed chat completion stream context manager with accumulation and final accessors.

        Always sets ``stream=True`` and ``stream_options={"include_usage": True}``, skips SSE comments,
        and raises the exact :class:`~devupai.DevupAPIError` for in-band stream errors after HTTP 200.
        """
        call_params: dict[str, object] = dict(params)
        existing_so = call_params.get("stream_options")
        merged_so: dict[str, object] = (
            dict(cast("Mapping[str, object]", existing_so)) if isinstance(existing_so, Mapping) else {}
        )
        merged_so["include_usage"] = True
        call_params["stream_options"] = merged_so
        call_params["stream"] = True
        if response_format is not None:
            call_params["response_format"] = resolve_response_format(response_format)
        stream_params = cast("ChatCompletionCreateParamsStreaming", call_params)

        def _open() -> Stream[ChatCompletionChunk]:
            return self.create(
                extra_headers=extra_headers,
                timeout=timeout,
                max_retries=max_retries,
                extra_body=extra_body,
                stream_idle_timeout=stream_idle_timeout,
                **stream_params,
            )

        return ChatCompletionStream(_open, response_format)

    def run_tools(
        self,
        *,
        tools: Sequence[RunnableTool | Mapping[str, object]],
        max_iterations: int = DEFAULT_MAX_TOOL_ITERATIONS,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        **params: Unpack[ChatCompletionToolRunParams],
    ) -> ChatCompletionToolRunResult:
        """Runs a bounded multi-turn tool-calling loop until no tool calls remain or ``max_iterations`` is reached.

        Every iteration sends a separate billed ``POST /v1/chat/completions`` request.
        """
        return run_chat_tools(
            self,
            tools=tools,
            max_iterations=max_iterations,
            extra_headers=extra_headers,
            timeout=timeout,
            max_retries=max_retries,
            extra_body=extra_body,
            params=params,
        )


class Chat(SyncAPIResource):
    """Chat resource."""

    completions: Completions
    """Chat completions."""

    def __init__(self, client: DevupAI) -> None:
        super().__init__(client)
        self.completions = Completions(client)


class AsyncCompletionsWithResponse(AsyncAPIResource):
    """The methods of :class:`AsyncCompletions`, returning the whole :class:`~devupai.APIResponse`."""

    @overload
    async def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        stream_idle_timeout: float | None = None,
        **params: Unpack[ChatCompletionCreateParamsStreaming],
    ) -> APIResponse[AsyncStream[ChatCompletionChunk]]: ...
    @overload
    async def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        stream_idle_timeout: float | None = None,
        **params: Unpack[ChatCompletionCreateParamsNonStreaming],
    ) -> APIResponse[ChatCompletion]: ...
    @overload
    async def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        stream_idle_timeout: float | None = None,
        **params: Unpack[ChatCompletionCreateParams],
    ) -> APIResponse[ChatCompletion | AsyncStream[ChatCompletionChunk]]: ...
    @endpoint("POST", _PATH, billed=True)
    async def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        stream_idle_timeout: float | None = None,
        **params: Unpack[ChatCompletionCreateParams],
    ) -> _AsyncResult:
        """Creates a model response for the given chat conversation; see :meth:`AsyncCompletions.create`."""
        body = json_body(params, extra_body)
        streaming = stream_requested(params, body)
        request_options = _request_options(
            timeout=timeout,
            max_retries=max_retries,
            extra_headers=extra_headers,
            stream_idle_timeout=stream_idle_timeout,
        )
        if streaming:
            response = await self._send(
                "POST", _PATH, body=body, retry=billed_post_retry(), kind="stream", options=request_options
            )
            stream = AsyncStream(
                response.data,
                parse=_parse_chunk,
                error_frame=_error_frame,
                on_debug=debug_hook(self._client),
                idle_timeout=_idle_timeout(self._client, request_options),
            )
            return with_data(response, stream)
        response = await self._send("POST", _PATH, body=body, retry=billed_post_retry(), options=request_options)
        return with_data(response, parse_model(ChatCompletion, response.data))

    @endpoint("POST", _COUNT_TOKENS_PATH, billed=False)
    async def count_tokens(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        **params: Unpack[ChatCompletionCreateParams],
    ) -> APIResponse[ChatCompletionTokenCountResponse]:
        """Estimates input tokens and cost without running the model; see :meth:`AsyncCompletions.count_tokens`."""
        response = await self._send(
            "POST",
            _COUNT_TOKENS_PATH,
            body=json_body(params, extra_body),
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ChatCompletionTokenCountResponse, response.data))

    @overload
    async def parse(
        self,
        *,
        response_format: type[_ModelT],
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        **params: Unpack[ChatCompletionParseParams],
    ) -> APIResponse[ParsedChatCompletion[_ModelT]]: ...
    @overload
    async def parse(
        self,
        *,
        response_format: Mapping[str, object],
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        **params: Unpack[ChatCompletionParseParams],
    ) -> APIResponse[ParsedChatCompletion[Any]]: ...
    async def parse(
        self,
        *,
        response_format: type[BaseModel] | Mapping[str, object],
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        **params: Unpack[ChatCompletionParseParams],
    ) -> APIResponse[ParsedChatCompletion[Any]]:
        """Creates a structured-output completion and parses ``message.parsed``; see :meth:`AsyncCompletions.parse`."""
        body = json_body(params, extra_body)
        body["stream"] = False
        body["response_format"] = resolve_response_format(response_format)
        response = await self._send(
            "POST",
            _PATH,
            body=body,
            retry=billed_post_retry(),
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        completion = parse_model(ChatCompletion, response.data)
        parsed = parse_completion_choices(
            completion,
            response_format,
            request_id=response.request_id,
            warnings=response.warnings,
        )
        return with_data(response, parsed)


class AsyncCompletions(AsyncAPIResource):
    """Chat completions: ``POST /chat/completions``."""

    @property
    def with_response(self) -> AsyncCompletionsWithResponse:
        """The same methods, returning the whole :class:`~devupai.APIResponse` (headers, request id, warnings)."""
        return AsyncCompletionsWithResponse(self._client)

    @overload
    async def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        stream_idle_timeout: float | None = None,
        **params: Unpack[ChatCompletionCreateParamsStreaming],
    ) -> AsyncStream[ChatCompletionChunk]: ...
    @overload
    async def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        stream_idle_timeout: float | None = None,
        **params: Unpack[ChatCompletionCreateParamsNonStreaming],
    ) -> ChatCompletion: ...
    @overload
    async def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        stream_idle_timeout: float | None = None,
        **params: Unpack[ChatCompletionCreateParams],
    ) -> ChatCompletion | AsyncStream[ChatCompletionChunk]: ...
    @endpoint("POST", _PATH, billed=True)
    async def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        stream_idle_timeout: float | None = None,
        **params: Unpack[ChatCompletionCreateParams],
    ) -> ChatCompletion | AsyncStream[ChatCompletionChunk]:
        """Creates a model response for the given chat conversation.

        The body fields are passed as keyword arguments. ``extra_body`` adds fields to the JSON body (merged last),
        ``extra_headers`` adds request headers, and ``timeout`` and ``max_retries`` apply to this call only.

        With ``stream=True`` the result is an :class:`~devupai.AsyncStream` of
        :class:`~devupai.types.ChatCompletionChunk` items, read with ``async for``; the rules of
        :meth:`Completions.create` apply.

        Example::

            completion = await client.chat.completions.create(
                model="<model-id>",
                messages=[{"role": "user", "content": "Hello"}],
            )
        """
        response = await self.with_response.create(
            extra_headers=extra_headers,
            timeout=timeout,
            max_retries=max_retries,
            extra_body=extra_body,
            stream_idle_timeout=stream_idle_timeout,
            **params,
        )
        return response.data

    @endpoint("POST", _COUNT_TOKENS_PATH, billed=False)
    async def count_tokens(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        **params: Unpack[ChatCompletionCreateParams],
    ) -> ChatCompletionTokenCountResponse:
        """Estimates input tokens and cost in DZD without running the model (``POST /chat/completions/count_tokens``).

        This endpoint is not billed and uses ``DEFAULT_RETRY``.
        """
        response = await self.with_response.count_tokens(
            extra_headers=extra_headers,
            timeout=timeout,
            max_retries=max_retries,
            extra_body=extra_body,
            **params,
        )
        return response.data

    @overload
    async def parse(
        self,
        *,
        response_format: type[_ModelT],
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        **params: Unpack[ChatCompletionParseParams],
    ) -> ParsedChatCompletion[_ModelT]: ...
    @overload
    async def parse(
        self,
        *,
        response_format: Mapping[str, object],
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        **params: Unpack[ChatCompletionParseParams],
    ) -> ParsedChatCompletion[Any]: ...
    async def parse(
        self,
        *,
        response_format: type[BaseModel] | Mapping[str, object],
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        **params: Unpack[ChatCompletionParseParams],
    ) -> ParsedChatCompletion[Any]:
        """Sends one chat completion request and parses the structured JSON reply into ``choices[].message.parsed``.

        Accepts a Pydantic v2 ``BaseModel`` subclass (converted to strict ``json_schema``) or a raw mapping.
        Never retries locally: one call is one billed request under ``BILLED_POST_RETRY``.
        """
        response = await self.with_response.parse(
            response_format=response_format,
            extra_headers=extra_headers,
            timeout=timeout,
            max_retries=max_retries,
            extra_body=extra_body,
            **params,
        )
        return response.data

    @overload
    def stream(
        self,
        *,
        response_format: type[_ModelT],
        stream_idle_timeout: float | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        **params: Unpack[ChatCompletionStreamParams],
    ) -> AsyncChatCompletionStream[_ModelT]: ...
    @overload
    def stream(
        self,
        *,
        response_format: Mapping[str, object] | None = None,
        stream_idle_timeout: float | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        **params: Unpack[ChatCompletionStreamParams],
    ) -> AsyncChatCompletionStream[Any]: ...
    def stream(
        self,
        *,
        response_format: type[BaseModel] | Mapping[str, object] | None = None,
        stream_idle_timeout: float | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        **params: Unpack[ChatCompletionStreamParams],
    ) -> AsyncChatCompletionStream[Any]:
        """Opens a managed async chat completion stream context manager with accumulation and final accessors.

        Always sets ``stream=True`` and ``stream_options={"include_usage": True}``, skips SSE comments,
        and raises the exact :class:`~devupai.DevupAPIError` for in-band stream errors after HTTP 200.
        """
        call_params: dict[str, object] = dict(params)
        existing_so = call_params.get("stream_options")
        merged_so: dict[str, object] = (
            dict(cast("Mapping[str, object]", existing_so)) if isinstance(existing_so, Mapping) else {}
        )
        merged_so["include_usage"] = True
        call_params["stream_options"] = merged_so
        call_params["stream"] = True
        if response_format is not None:
            call_params["response_format"] = resolve_response_format(response_format)
        stream_params = cast("ChatCompletionCreateParamsStreaming", call_params)

        async def _open() -> AsyncStream[ChatCompletionChunk]:
            return await self.create(
                extra_headers=extra_headers,
                timeout=timeout,
                max_retries=max_retries,
                extra_body=extra_body,
                stream_idle_timeout=stream_idle_timeout,
                **stream_params,
            )

        return AsyncChatCompletionStream(_open, response_format)

    async def run_tools(
        self,
        *,
        tools: Sequence[RunnableTool | Mapping[str, object]],
        max_iterations: int = DEFAULT_MAX_TOOL_ITERATIONS,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        extra_body: Mapping[str, object] | None = None,
        **params: Unpack[ChatCompletionToolRunParams],
    ) -> ChatCompletionToolRunResult:
        """Runs a bounded async multi-turn tool-calling loop until no tool calls remain or ``max_iterations`` is
        reached.

        Every iteration sends a separate billed ``POST /v1/chat/completions`` request.
        """
        return await arun_chat_tools(
            self,
            tools=tools,
            max_iterations=max_iterations,
            extra_headers=extra_headers,
            timeout=timeout,
            max_retries=max_retries,
            extra_body=extra_body,
            params=params,
        )


class AsyncChat(AsyncAPIResource):
    """Chat resource."""

    completions: AsyncCompletions
    """Chat completions."""

    def __init__(self, client: AsyncDevupAI) -> None:
        super().__init__(client)
        self.completions = AsyncCompletions(client)
