"""Types of ``POST /v1/chat/completions``: the request body, the response, and the stream chunks."""

from collections.abc import Mapping, Sequence
from typing import Generic, Literal, NotRequired, Required, TypeAlias, TypedDict, TypeVar

from pydantic import Field

from ._base import DevupModel
from .shared import DevUpBilling, DevUpStreamBilling, ErrorResponseError, TokenUsage

__all__ = [
    "ChatCompletion",
    "ChatCompletionChoice",
    "ChatCompletionChunk",
    "ChatCompletionChunkChoice",
    "ChatCompletionChunkDelta",
    "ChatCompletionChunkDeltaToolCall",
    "ChatCompletionChunkDeltaToolCallFunction",
    "ChatCompletionCostEstimate",
    "ChatCompletionCreateParams",
    "ChatCompletionCreateParamsBase",
    "ChatCompletionCreateParamsNonStreaming",
    "ChatCompletionCreateParamsReasoning",
    "ChatCompletionCreateParamsStreamOptions",
    "ChatCompletionCreateParamsStreaming",
    "ChatCompletionMessage",
    "ChatCompletionMessageParam",
    "ChatCompletionNotice",
    "ChatCompletionParseParams",
    "ChatCompletionPromptRetentionExplicit",
    "ChatCompletionPromptRetentionImplicit",
    "ChatCompletionStreamError",
    "ChatCompletionStreamParams",
    "ChatCompletionTokenCountResponse",
    "ChatCompletionToolRunParams",
    "ChatContentPart",
    "ChatContentPartFile",
    "ChatContentPartFileFile",
    "ChatContentPartFileParam",
    "ChatContentPartFileParamFile",
    "ChatContentPartImageUrl",
    "ChatContentPartImageUrlImageUrl",
    "ChatContentPartImageUrlParam",
    "ChatContentPartImageUrlParamImageUrl",
    "ChatContentPartParam",
    "ChatContentPartText",
    "ChatContentPartTextParam",
    "ParsedChatCompletion",
    "ParsedChatCompletionChoice",
    "ParsedChatCompletionMessage",
]

ParsedT = TypeVar("ParsedT")


# --------------------------------------------------------------------------------------------------- request side


class ChatContentPartTextParam(TypedDict, total=False):
    """A text part of a message."""

    type: Required[Literal["text"]]
    text: Required[str]


class ChatContentPartImageUrlParamImageUrl(TypedDict, total=False):
    """The image of an image part."""

    url: Required[str]
    """An ``https://`` URL or a ``data:`` URL of the image."""


class ChatContentPartImageUrlParam(TypedDict, total=False):
    """An image part of a message."""

    type: Required[Literal["image_url"]]
    image_url: Required[ChatContentPartImageUrlParamImageUrl]


class ChatContentPartFileParamFile(TypedDict, total=False):
    """The document of a file part."""

    filename: str
    file_data: Required[str]
    """The document as a ``data:application/pdf;base64,`` URL."""


class ChatContentPartFileParam(TypedDict, total=False):
    """A PDF document part of a message."""

    type: Required[Literal["file"]]
    file: Required[ChatContentPartFileParamFile]


ChatContentPartParam: TypeAlias = (
    ChatContentPartTextParam | ChatContentPartImageUrlParam | ChatContentPartFileParam | dict[str, object]
)
"""One part of a message: text, an image, a document, or another part type given as a plain object."""


class ChatCompletionMessageParam(TypedDict, total=False):
    """A message of the conversation."""

    role: Required[Literal["developer", "system", "user", "assistant", "tool"]]
    content: Required[str | Sequence[ChatContentPartParam] | None]
    reasoning_content: str | None
    refusal: str | None
    name: str
    tool_calls: Sequence[Mapping[str, object]]
    tool_call_id: str


class ChatCompletionPromptRetentionImplicit(TypedDict, total=False):
    """Implicit prefix reuse option."""

    mode: Required[Literal["implicit"]]
    ttl: str


class ChatCompletionPromptRetentionExplicit(TypedDict, total=False):
    """Explicit prefix retention option with a 5-minute or 1-hour lifetime."""

    mode: Required[Literal["explicit"]]
    ttl: Required[Literal["5m", "1h"]]


class ChatCompletionCreateParamsReasoning(TypedDict, total=False):
    """Reasoning settings of the request."""

    enabled: bool


class ChatCompletionCreateParamsStreamOptions(TypedDict, total=False):
    """Options of a streamed request."""

    include_usage: bool


class _ChatCompletionCommonParams(TypedDict, total=False):
    """Shared chat completion request fields excluding ``response_format`` and ``tools``."""

    model: Required[str]
    messages: Required[Sequence[ChatCompletionMessageParam]]
    max_tokens: int
    temperature: float
    top_p: float
    stop: str | Sequence[str]
    frequency_penalty: float
    presence_penalty: float
    tool_choice: str | Mapping[str, object]
    reasoning_effort: str
    reasoning: ChatCompletionCreateParamsReasoning
    service_tier: Literal["priority", "flex"]
    prompt_cache_key: str
    prompt_cache_options: ChatCompletionPromptRetentionImplicit | ChatCompletionPromptRetentionExplicit
    max_completion_tokens: int
    n: int | None
    stream_options: ChatCompletionCreateParamsStreamOptions
    parallel_tool_calls: bool
    seed: int
    user: str
    safety_identifier: str
    logprobs: bool
    top_logprobs: int
    logit_bias: Mapping[str, float]
    metadata: Mapping[str, str]
    verbosity: Literal["low", "medium", "high"]


class ChatCompletionParseParams(_ChatCompletionCommonParams, total=False):
    """Parameters accepted by ``chat.completions.parse()`` alongside its explicit ``response_format`` parameter."""

    tools: Sequence[Mapping[str, object]]
    stream: NotRequired[Literal[False]]


class ChatCompletionStreamParams(_ChatCompletionCommonParams, total=False):
    """Parameters accepted by ``chat.completions.stream()`` alongside its explicit ``response_format`` parameter."""

    tools: Sequence[Mapping[str, object]]


class ChatCompletionToolRunParams(_ChatCompletionCommonParams, total=False):
    """Parameters accepted by ``chat.completions.run_tools()`` alongside its explicit ``tools`` parameter."""

    response_format: Mapping[str, object]


class ChatCompletionCreateParamsBase(_ChatCompletionCommonParams, total=False):
    """The request body of ``POST /v1/chat/completions`` without ``stream``: the fields every form shares."""

    tools: Sequence[Mapping[str, object]]
    response_format: Mapping[str, object]


class ChatCompletionCreateParams(ChatCompletionCreateParamsBase, total=False):
    """The request body of ``POST /v1/chat/completions``."""

    stream: bool
    """``True`` returns a stream of :class:`ChatCompletionChunk` instead of one :class:`ChatCompletion`."""


class ChatCompletionCreateParamsStreaming(ChatCompletionCreateParamsBase, total=False):
    """The request body of a streamed chat completion (``stream=True``)."""

    stream: Required[Literal[True]]


class ChatCompletionCreateParamsNonStreaming(ChatCompletionCreateParamsBase, total=False):
    """The request body of a chat completion returned whole (``stream`` left out or ``False``)."""

    stream: NotRequired[Literal[False]]


# -------------------------------------------------------------------------------------------------- response side


class ChatContentPartText(DevupModel):
    """A text part of a message."""

    type: Literal["text"] | str
    text: str


class ChatContentPartImageUrlImageUrl(DevupModel):
    """The image of an image part."""

    url: str


class ChatContentPartImageUrl(DevupModel):
    """An image part of a message."""

    type: Literal["image_url"] | str
    image_url: ChatContentPartImageUrlImageUrl


class ChatContentPartFileFile(DevupModel):
    """The document of a file part."""

    filename: str | None = None
    file_data: str


class ChatContentPartFile(DevupModel):
    """A PDF document part of a message."""

    type: Literal["file"] | str
    file: ChatContentPartFileFile


ChatContentPart: TypeAlias = ChatContentPartText | ChatContentPartImageUrl | ChatContentPartFile | dict[str, object]
"""One part of a message: text, an image, a document, or another part type as a plain object."""


class ChatCompletionMessage(DevupModel):
    """A message returned by the model."""

    role: Literal["developer", "system", "user", "assistant", "tool"] | str
    content: str | list[ChatContentPart] | None
    reasoning_content: str | None = None
    refusal: str | None = None
    name: str | None = None
    tool_calls: list[dict[str, object]] | None = None
    tool_call_id: str | None = None


class ChatCompletionChoice(DevupModel):
    """One choice of a chat completion."""

    index: int | None = None
    message: ChatCompletionMessage | None = None
    logprobs: dict[str, object] | None = None
    finish_reason: Literal["stop", "length", "tool_calls", "content_filter"] | str | None = None


class ChatCompletion(DevupModel):
    """The response of ``POST /v1/chat/completions``."""

    id: str
    object: Literal["chat.completion"] | str
    created: int
    model: str
    service_tier: str | None = None
    choices: list[ChatCompletionChoice]
    system_fingerprint: str | None = None
    usage: TokenUsage | None = None
    devup: DevUpBilling | None = Field(default=None, alias="_devup")
    """Billing details of the request (``_devup`` on the wire)."""


class ChatCompletionChunkDeltaToolCallFunction(DevupModel):
    """The function part of a tool call delta."""

    name: str | None = None
    arguments: str | None = None


class ChatCompletionChunkDeltaToolCall(DevupModel):
    """A tool call delta."""

    index: int
    id: str | None = None
    type: Literal["function"] | str | None = None
    function: ChatCompletionChunkDeltaToolCallFunction | None = None


class ChatCompletionChunkDelta(DevupModel):
    """The new content of a choice in a chunk."""

    role: str | None = None
    content: str | None = None
    reasoning_content: str | None = None
    refusal: str | None = None
    tool_calls: list[ChatCompletionChunkDeltaToolCall] | None = None


class ChatCompletionChunkChoice(DevupModel):
    """One choice of a stream chunk."""

    index: int
    delta: ChatCompletionChunkDelta
    logprobs: dict[str, object] | None = None
    finish_reason: Literal["stop", "length", "tool_calls", "content_filter"] | str | None = None


class ChatCompletionChunk(DevupModel):
    """One chunk of a streamed chat completion."""

    id: str
    object: Literal["chat.completion.chunk"] | str
    created: int
    model: str
    choices: list[ChatCompletionChunkChoice]
    usage: TokenUsage | None = None
    service_tier: str | None = None
    system_fingerprint: str | None = None
    devup: DevUpStreamBilling | None = Field(default=None, alias="_devup")
    """Billing and timing metadata of the stream (``_devup`` on the wire)."""


class ChatCompletionStreamError(DevupModel):
    """The last event of a chat stream that could not be completed."""

    error: ErrorResponseError


class ChatCompletionNotice(DevupModel):
    """An informational notice returned by ``POST /v1/chat/completions/count_tokens``."""

    code: str
    message: str


class ChatCompletionCostEstimate(DevupModel):
    """Cost and output-token estimate returned by ``POST /v1/chat/completions/count_tokens``."""

    input_cost_dzd: float
    max_cost_dzd: float
    max_output_tokens: int


class ChatCompletionTokenCountResponse(DevupModel):
    """The response of ``POST /v1/chat/completions/count_tokens``."""

    object: Literal["chat.completion.token_count"] | str
    model: str
    input_tokens: int
    input_tokens_estimated: Literal[True] | bool
    media_not_tokenized: list[Literal["image", "file", "audio", "video"] | str] | None = None
    estimate: ChatCompletionCostEstimate
    notices: list[ChatCompletionNotice] | None = None


class ParsedChatCompletionMessage(ChatCompletionMessage, Generic[ParsedT]):
    """A chat completion message carrying the locally parsed structured output in ``parsed``."""

    parsed: ParsedT | None = None


class ParsedChatCompletionChoice(DevupModel, Generic[ParsedT]):
    """One choice of a parsed chat completion."""

    index: int | None = None
    message: ParsedChatCompletionMessage[ParsedT] | None = None
    logprobs: dict[str, object] | None = None
    finish_reason: Literal["stop", "length", "tool_calls", "content_filter"] | str | None = None


class ParsedChatCompletion(DevupModel, Generic[ParsedT]):
    """The response of ``chat.completions.parse()`` and schema-backed ``chat.completions.stream()``."""

    id: str
    object: Literal["chat.completion"] | str
    created: int
    model: str
    service_tier: str | None = None
    choices: list[ParsedChatCompletionChoice[ParsedT]]
    system_fingerprint: str | None = None
    usage: TokenUsage | None = None
    devup: DevUpBilling | DevUpStreamBilling | None = Field(default=None, alias="_devup")
    """Billing details of the request or stream (``_devup`` on the wire)."""
