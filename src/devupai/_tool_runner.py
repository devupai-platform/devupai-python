"""Bounded multi-turn tool-calling runner for sync and async chat completions."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeVar, cast

from anyio.lowlevel import checkpoint_if_cancelled
from pydantic import BaseModel

from devupai._errors import MaxToolIterationsError
from devupai._schema import is_pydantic_model_type, to_strict_json_schema
from devupai.types._base import DevupModel
from devupai.types.chat import ChatCompletion, ChatCompletionMessage, ChatCompletionMessageParam
from devupai.types.shared import (
    DevUpBilling,
    TokenUsage,
    TokenUsageCompletionTokensDetails,
    TokenUsagePromptTokensDetails,
)

if TYPE_CHECKING:
    from devupai.resources.chat import AsyncCompletions, Completions

__all__ = [
    "DEFAULT_MAX_TOOL_ITERATIONS",
    "ChatCompletionToolRunResult",
    "RunnableTool",
    "arun_chat_tools",
    "pydantic_function_tool",
    "run_chat_tools",
]

DEFAULT_MAX_TOOL_ITERATIONS: int = 10
"""Default upper bound on model turns executed by ``chat.completions.run_tools()``."""

_ModelT = TypeVar("_ModelT", bound=BaseModel)


@dataclass(frozen=True)
class RunnableTool:
    """A function tool definition paired with a local callable for ``chat.completions.run_tools()``."""

    name: str
    description: str | None = None
    parameters: dict[str, object] | None = None
    strict: bool = True
    function: Callable[..., Any] | None = None
    model: type[BaseModel] | None = None

    def to_wire_tool(self) -> dict[str, object]:
        fn: dict[str, object] = {"name": self.name}
        if self.description is not None:
            fn["description"] = self.description
        if self.parameters is not None:
            fn["parameters"] = self.parameters
        if self.strict:
            fn["strict"] = True
        return {"type": "function", "function": fn}


def _require_non_empty_name(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Tool name must be a non-empty string.")
    return value


def pydantic_function_tool(
    model: type[_ModelT],
    *,
    name: str | None = None,
    description: str | None = None,
    strict: bool = True,
    function: Callable[[_ModelT], Any] | None = None,
) -> RunnableTool:
    """Builds a :class:`RunnableTool` from a Pydantic v2 ``BaseModel`` class.

    The model's JSON Schema is sent as the tool's ``parameters``, and tool arguments returned by the model
    are validated into an instance of ``model`` before invoking ``function``.
    """
    if not is_pydantic_model_type(model):
        raise TypeError("model must be a Pydantic BaseModel subclass.")
    raw_schema = model.model_json_schema()
    schema: dict[str, object] = (
        cast("dict[str, object]", to_strict_json_schema(raw_schema))
        if strict
        else {k: v for k, v in raw_schema.items() if k != "$schema"}
    )
    resolved_name = _require_non_empty_name(name if name is not None else model.__name__)
    resolved_description = description
    if resolved_description is None and model.__doc__:
        stripped = model.__doc__.strip()
        if stripped:
            resolved_description = stripped
    return RunnableTool(
        name=resolved_name,
        description=resolved_description,
        parameters=schema,
        strict=strict,
        function=function,
        model=model,
    )


@dataclass(frozen=True)
class ChatCompletionToolRunResult:
    """Result returned by ``chat.completions.run_tools()``."""

    final_completion: ChatCompletion
    """The final completion without pending tool calls."""
    final_message: ChatCompletionMessage
    """The assistant message from the final completion."""
    final_content: str | None
    """The text content of ``final_message``, or ``None``."""
    messages: list[ChatCompletionMessageParam]
    """Full conversation history produced during the run."""
    completions: list[ChatCompletion]
    """Every chat completion returned across all iterations, in order."""
    iterations: int
    """Number of model iterations executed."""
    usage: TokenUsage
    """Aggregated token usage summed across all iterations."""
    devups: list[DevUpBilling]
    """Per-iteration ``_devup`` billing records, in order."""


def _empty_int_dict() -> dict[str, int]:
    return {}


def _as_str_mapping(value: object) -> Mapping[str, object] | None:
    if isinstance(value, Mapping):
        return cast("Mapping[str, object]", value)
    return None


@dataclass
class _UsageTotals:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    prompt_details: dict[str, int] = field(default_factory=_empty_int_dict)
    reasoning_tokens: int = 0
    has_reasoning_tokens: bool = False

    def add(self, usage: TokenUsage | None) -> None:
        if usage is None:
            return
        self.prompt_tokens += usage.prompt_tokens or 0
        self.completion_tokens += usage.completion_tokens or 0
        self.total_tokens += usage.total_tokens or 0
        if usage.prompt_tokens_details is not None:
            for key, value in usage.prompt_tokens_details.model_dump(exclude_none=True).items():
                if isinstance(value, int) and not isinstance(value, bool):
                    self.prompt_details[key] = self.prompt_details.get(key, 0) + value
        if usage.completion_tokens_details is not None and usage.completion_tokens_details.reasoning_tokens is not None:
            self.has_reasoning_tokens = True
            self.reasoning_tokens += usage.completion_tokens_details.reasoning_tokens

    def snapshot(self) -> TokenUsage:
        prompt_details = (
            TokenUsagePromptTokensDetails.model_validate(self.prompt_details) if self.prompt_details else None
        )
        completion_details = (
            TokenUsageCompletionTokensDetails(reasoning_tokens=self.reasoning_tokens)
            if self.has_reasoning_tokens
            else None
        )
        return TokenUsage(
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            total_tokens=self.total_tokens,
            prompt_tokens_details=prompt_details,
            completion_tokens_details=completion_details,
        )


def _check_max_iterations(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("max_iterations must be an integer >= 1.")
    if value < 1:
        raise ValueError("max_iterations must be an integer >= 1.")
    return value


def _normalize_tools(
    tools: Sequence[RunnableTool | Mapping[str, object]],
) -> tuple[dict[str, RunnableTool], list[dict[str, object]]]:
    tool_map: dict[str, RunnableTool] = {}
    wire_tools: list[dict[str, object]] = []
    for item in tools:
        if isinstance(item, RunnableTool):
            if item.function is None or not callable(item.function):
                raise TypeError(f'Tool "{item.name}" must provide a callable function.')
            tool_map[item.name] = item
            wire_tools.append(item.to_wire_tool())
            continue

        item_map = _as_str_mapping(item)
        if item_map is None:
            raise TypeError("Each tool must be a RunnableTool or a mapping.")
        raw_fn = _as_str_mapping(item_map.get("function"))
        if raw_fn is None:
            raise TypeError('Each mapping tool must contain a "function" mapping.')
        name = raw_fn.get("name")
        if not isinstance(name, str) or not name.strip():
            raise TypeError('Each tool function must have a non-empty string "name".')
        handler = item_map.get("run") or raw_fn.get("run")
        if not callable(handler):
            raise TypeError(f'Tool "{name}" must provide a callable "run" handler.')
        description = raw_fn.get("description")
        parameters = _as_str_mapping(raw_fn.get("parameters"))
        strict = bool(raw_fn.get("strict", False))
        runnable = RunnableTool(
            name=name,
            description=description if isinstance(description, str) else None,
            parameters=dict(parameters) if parameters is not None else None,
            strict=strict,
            function=handler,
            model=None,
        )
        tool_map[name] = runnable
        wire_fn: dict[str, object] = {
            k: v for k, v in raw_fn.items() if k not in ("run", "parse")
        }
        wire_tools.append({"type": "function", "function": wire_fn})

    return tool_map, wire_tools


def _serialize_tool_output(value: object) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    if isinstance(value, BaseModel):
        return value.model_dump_json()
    return json.dumps(value)


def _serialize_tool_error(error: Exception) -> str:
    return json.dumps({"error": str(error) or type(error).__name__})


def _extract_tool_calls(message: ChatCompletionMessage) -> list[tuple[str, str, str]]:
    raw_calls = message.tool_calls
    if not raw_calls:
        return []
    out: list[tuple[str, str, str]] = []
    for item in raw_calls:
        call_id = item.get("id")
        fn = _as_str_mapping(item.get("function"))
        fn_name = fn.get("name") if fn is not None else None
        raw_args = fn.get("arguments") if fn is not None else None
        out.append(
            (
                call_id if isinstance(call_id, str) else "",
                fn_name if isinstance(fn_name, str) else "",
                raw_args if isinstance(raw_args, str) else "{}",
            )
        )
    return out


def _assistant_message_param(message: ChatCompletionMessage) -> ChatCompletionMessageParam:
    content: object = message.content
    if isinstance(content, list):
        content = [item.to_dict() if isinstance(item, DevupModel) else item for item in content]
    param: dict[str, object] = {
        "role": message.role,
        "content": content,
    }
    if message.reasoning_content is not None:
        param["reasoning_content"] = message.reasoning_content
    if message.refusal is not None:
        param["refusal"] = message.refusal
    if message.name is not None:
        param["name"] = message.name
    if message.tool_calls is not None:
        param["tool_calls"] = message.tool_calls
    return cast("ChatCompletionMessageParam", param)


def _parse_tool_args(tool: RunnableTool, raw_args: str) -> Any:
    if tool.model is not None:
        return tool.model.model_validate_json(raw_args)
    trimmed = raw_args.strip()
    return json.loads(trimmed if trimmed else "{}")


def run_chat_tools(
    completions_api: Completions,
    *,
    tools: Sequence[RunnableTool | Mapping[str, object]],
    max_iterations: int = DEFAULT_MAX_TOOL_ITERATIONS,
    extra_headers: Mapping[str, str] | None = None,
    timeout: float | None = None,
    max_retries: int | None = None,
    extra_body: Mapping[str, object] | None = None,
    params: Mapping[str, object],
) -> ChatCompletionToolRunResult:
    """Runs a bounded synchronous multi-turn tool loop.

    Every iteration sends a separate billed ``POST /v1/chat/completions`` request under ``BILLED_POST_RETRY``.
    """
    bound = _check_max_iterations(max_iterations)
    tool_map, wire_tools = _normalize_tools(tools)

    raw_messages = params.get("messages")
    if not isinstance(raw_messages, Sequence) or isinstance(raw_messages, (str, bytes)):
        raise TypeError("messages must be a sequence of message dicts.")
    messages: list[ChatCompletionMessageParam] = list(cast("Sequence[ChatCompletionMessageParam]", raw_messages))
    base_params: dict[str, Any] = {
        k: v for k, v in params.items() if k not in ("messages", "tools", "stream")
    }

    completions: list[ChatCompletion] = []
    devups: list[DevUpBilling] = []
    totals = _UsageTotals()

    for iteration in range(1, bound + 1):
        completion = completions_api.create(
            extra_headers=extra_headers,
            timeout=timeout,
            max_retries=max_retries,
            extra_body=extra_body,
            messages=list(messages),
            tools=wire_tools,
            stream=False,
            **base_params,
        )
        completions.append(completion)
        if completion.devup is not None:
            devups.append(completion.devup)
        totals.add(completion.usage)

        assistant_message = (
            completion.choices[0].message
            if completion.choices and completion.choices[0].message is not None
            else ChatCompletionMessage.model_construct(role="assistant", content=None)
        )
        messages.append(_assistant_message_param(assistant_message))

        tool_calls = _extract_tool_calls(assistant_message)
        if not tool_calls:
            return ChatCompletionToolRunResult(
                final_completion=completion,
                final_message=assistant_message,
                final_content=assistant_message.content if isinstance(assistant_message.content, str) else None,
                messages=messages,
                completions=completions,
                iterations=iteration,
                usage=totals.snapshot(),
                devups=devups,
            )

        if iteration == bound:
            raise MaxToolIterationsError(
                max_iterations=bound,
                messages=messages,
                completions=completions,
                usage=totals.snapshot(),
                devups=devups,
            )

        for call_id, fn_name, raw_args in tool_calls:
            tool = tool_map.get(fn_name)
            if tool is None or tool.function is None:
                content = _serialize_tool_error(ValueError(f'Unknown tool "{fn_name}".'))
            else:
                try:
                    parsed_args = _parse_tool_args(tool, raw_args)
                    output = tool.function(parsed_args)
                    content = _serialize_tool_output(output)
                except Exception as exc:
                    content = _serialize_tool_error(exc)
            messages.append({"role": "tool", "tool_call_id": call_id, "content": content})

    raise MaxToolIterationsError(
        max_iterations=bound,
        messages=messages,
        completions=completions,
        usage=totals.snapshot(),
        devups=devups,
    )


async def arun_chat_tools(
    completions_api: AsyncCompletions,
    *,
    tools: Sequence[RunnableTool | Mapping[str, object]],
    max_iterations: int = DEFAULT_MAX_TOOL_ITERATIONS,
    extra_headers: Mapping[str, str] | None = None,
    timeout: float | None = None,
    max_retries: int | None = None,
    extra_body: Mapping[str, object] | None = None,
    params: Mapping[str, object],
) -> ChatCompletionToolRunResult:
    """Runs a bounded asynchronous multi-turn tool loop.

    Every iteration sends a separate billed ``POST /v1/chat/completions`` request under ``BILLED_POST_RETRY``.
    Cancellation propagates immediately without being swallowed as a tool error.
    """
    bound = _check_max_iterations(max_iterations)
    tool_map, wire_tools = _normalize_tools(tools)

    raw_messages = params.get("messages")
    if not isinstance(raw_messages, Sequence) or isinstance(raw_messages, (str, bytes)):
        raise TypeError("messages must be a sequence of message dicts.")
    messages: list[ChatCompletionMessageParam] = list(cast("Sequence[ChatCompletionMessageParam]", raw_messages))
    base_params: dict[str, Any] = {
        k: v for k, v in params.items() if k not in ("messages", "tools", "stream")
    }

    completions: list[ChatCompletion] = []
    devups: list[DevUpBilling] = []
    totals = _UsageTotals()

    for iteration in range(1, bound + 1):
        await checkpoint_if_cancelled()
        completion = await completions_api.create(
            extra_headers=extra_headers,
            timeout=timeout,
            max_retries=max_retries,
            extra_body=extra_body,
            messages=list(messages),
            tools=wire_tools,
            stream=False,
            **base_params,
        )
        completions.append(completion)
        if completion.devup is not None:
            devups.append(completion.devup)
        totals.add(completion.usage)

        assistant_message = (
            completion.choices[0].message
            if completion.choices and completion.choices[0].message is not None
            else ChatCompletionMessage.model_construct(role="assistant", content=None)
        )
        messages.append(_assistant_message_param(assistant_message))

        tool_calls = _extract_tool_calls(assistant_message)
        if not tool_calls:
            return ChatCompletionToolRunResult(
                final_completion=completion,
                final_message=assistant_message,
                final_content=assistant_message.content if isinstance(assistant_message.content, str) else None,
                messages=messages,
                completions=completions,
                iterations=iteration,
                usage=totals.snapshot(),
                devups=devups,
            )

        if iteration == bound:
            raise MaxToolIterationsError(
                max_iterations=bound,
                messages=messages,
                completions=completions,
                usage=totals.snapshot(),
                devups=devups,
            )

        for call_id, fn_name, raw_args in tool_calls:
            await checkpoint_if_cancelled()
            tool = tool_map.get(fn_name)
            if tool is None or tool.function is None:
                content = _serialize_tool_error(ValueError(f'Unknown tool "{fn_name}".'))
            else:
                try:
                    parsed_args = _parse_tool_args(tool, raw_args)
                    output = tool.function(parsed_args)
                    if inspect.isawaitable(output):
                        output = await output
                    content = _serialize_tool_output(output)
                except Exception as exc:
                    content = _serialize_tool_error(exc)
            messages.append({"role": "tool", "tool_call_id": call_id, "content": content})

    raise MaxToolIterationsError(
        max_iterations=bound,
        messages=messages,
        completions=completions,
        usage=totals.snapshot(),
        devups=devups,
    )
