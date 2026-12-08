"""Structured-output schema normalization and local response parsing for Pydantic v2 models."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, TypeGuard, TypeVar, cast

from pydantic import BaseModel, ValidationError

from devupai._errors import LengthFinishReasonError, StructuredOutputParseError
from devupai.types.chat import (
    ChatCompletion,
    ParsedChatCompletion,
    ParsedChatCompletionChoice,
    ParsedChatCompletionMessage,
)
from devupai.types.shared import DevUpBilling, DevUpStreamBilling

__all__ = [
    "is_pydantic_model_type",
    "is_schema_response_format",
    "parse_completion_choices",
    "resolve_response_format",
    "to_strict_json_schema",
]

ModelT = TypeVar("ModelT", bound=BaseModel)


def is_pydantic_model_type(value: object) -> TypeGuard[type[BaseModel]]:
    """True when ``value`` is a ``pydantic.BaseModel`` subclass."""
    return isinstance(value, type) and issubclass(value, BaseModel)


def is_schema_response_format(value: object) -> bool:
    """True when ``value`` requests JSON schema structured output."""
    if is_pydantic_model_type(value):
        return True
    if isinstance(value, Mapping):
        mapping = cast("Mapping[str, object]", value)
        return mapping.get("type") == "json_schema"
    return False


_SCHEMA_MAP_KEYWORDS = frozenset({"properties", "$defs", "definitions", "patternProperties", "dependentSchemas"})
_SCHEMA_VALUE_KEYWORDS = frozenset(
    {
        "items",
        "additionalProperties",
        "not",
        "if",
        "then",
        "else",
        "contains",
        "propertyNames",
        "unevaluatedProperties",
        "unevaluatedItems",
    }
)
_SCHEMA_LIST_KEYWORDS = frozenset({"anyOf", "oneOf", "allOf", "prefixItems"})


def _normalize_schema_node(node: object) -> Any:
    if not isinstance(node, dict):
        return node

    source = cast("dict[str, object]", node)
    out: dict[str, Any] = {}
    for key, value in source.items():
        if key == "$schema":
            continue
        if key in _SCHEMA_MAP_KEYWORDS and isinstance(value, dict):
            nested_map = cast("dict[str, object]", value)
            out[key] = {k: _normalize_schema_node(v) for k, v in nested_map.items()}
        elif key in _SCHEMA_LIST_KEYWORDS and isinstance(value, list):
            nested_list = cast("list[object]", value)
            out[key] = [_normalize_schema_node(item) for item in nested_list]
        elif key in _SCHEMA_VALUE_KEYWORDS and isinstance(value, dict):
            out[key] = _normalize_schema_node(cast("dict[str, object]", value))
        else:
            out[key] = value

    if out.get("type") == "object" or "properties" in out:
        out["additionalProperties"] = False
        props = out.get("properties")
        if isinstance(props, dict):
            out["required"] = list(cast("dict[str, object]", props).keys())

    return out


def to_strict_json_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Returns a strict-mode-compatible copy of a JSON Schema mapping.

    Recursively ensures ``additionalProperties: False`` and full ``required`` lists on object schemas,
    while preserving ``$defs`` and removing ``$schema``.
    """
    return cast("dict[str, Any]", _normalize_schema_node(dict(schema)))


def resolve_response_format(response_format: type[BaseModel] | Mapping[str, object]) -> dict[str, object]:
    """Converts a Pydantic v2 ``BaseModel`` class or raw mapping into the wire ``response_format`` dict."""
    if is_pydantic_model_type(response_format):
        strict_schema = to_strict_json_schema(response_format.model_json_schema())
        json_schema: dict[str, object] = {
            "name": response_format.__name__,
            "schema": strict_schema,
            "strict": True,
        }
        doc = (response_format.__doc__ or "").strip()
        if doc:
            json_schema["description"] = doc
        return {"type": "json_schema", "json_schema": json_schema}
    if isinstance(response_format, Mapping):
        return dict(response_format)
    raise TypeError("response_format must be a Pydantic BaseModel subclass or a mapping.")


def parse_completion_choices(
    completion: ChatCompletion,
    response_format: type[BaseModel] | Mapping[str, object] | None,
    *,
    request_id: str | None,
    warnings: list[str],
    devup_override: DevUpBilling | DevUpStreamBilling | None = None,
) -> ParsedChatCompletion[Any]:
    """Applies S-3 structured-output parsing rules to a :class:`ChatCompletion`.

    - ``finish_reason == "length"`` raises :class:`LengthFinishReasonError`.
    - Non-empty ``message.refusal`` sets ``message.parsed = None`` without raising.
    - Local JSON parse or Pydantic validation errors raise :class:`StructuredOutputParseError`.
    """
    effective_devup = devup_override if devup_override is not None else completion.devup
    resolved_request_id = request_id
    if resolved_request_id is None and effective_devup is not None:
        resolved_request_id = effective_devup.request_id
    notices: list[str] = list(effective_devup.warnings) if (effective_devup and effective_devup.warnings) else []

    parsed_choices: list[ParsedChatCompletionChoice[Any]] = []
    for choice in completion.choices:
        if choice.finish_reason == "length":
            raise LengthFinishReasonError(completion, request_id=resolved_request_id, warnings=warnings)

        message = choice.message
        if message is None:
            parsed_choices.append(
                ParsedChatCompletionChoice[Any].model_construct(
                    index=choice.index,
                    message=None,
                    logprobs=choice.logprobs,
                    finish_reason=choice.finish_reason,
                )
            )
            continue

        parsed_value: Any = None
        if isinstance(message.refusal, str) and message.refusal:
            parsed_value = None
        elif message.content is None and (choice.finish_reason == "tool_calls" or bool(message.tool_calls)):
            parsed_value = None
        elif response_format is not None:
            if not isinstance(message.content, str):
                raise StructuredOutputParseError(
                    "Could not parse structured output: assistant message has no text content.",
                    raw_content=None,
                    completion=completion,
                    request_id=resolved_request_id,
                    warnings=warnings,
                    notices=notices,
                )
            try:
                if is_pydantic_model_type(response_format):
                    parsed_value = response_format.model_validate_json(message.content)
                else:
                    parsed_value = json.loads(message.content)
            except (ValidationError, ValueError, TypeError) as exc:
                raise StructuredOutputParseError(
                    f"Could not parse structured output: {exc}",
                    raw_content=message.content,
                    completion=completion,
                    request_id=resolved_request_id,
                    warnings=warnings,
                    notices=notices,
                ) from exc

        parsed_message: ParsedChatCompletionMessage[Any] = ParsedChatCompletionMessage[Any].model_construct(
            role=message.role,
            content=message.content,
            reasoning_content=message.reasoning_content,
            refusal=message.refusal,
            name=message.name,
            tool_calls=message.tool_calls,
            tool_call_id=message.tool_call_id,
            parsed=parsed_value,
        )
        parsed_choices.append(
            ParsedChatCompletionChoice[Any].model_construct(
                index=choice.index,
                message=parsed_message,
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
        devup=effective_devup,
    )
