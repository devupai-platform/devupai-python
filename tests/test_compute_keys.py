"""The compute API key (1.2.0): where it comes from, where it goes, and where it never goes.

``compute_api_key=`` or ``DEVUP_COMPUTE_KEY`` (a blank value counts as no key). Each key goes only to its own
endpoints, with no fallback in either direction. A client with neither key is refused with the existing message; a
client with only a compute key is created, and a model call on it raises that message before anything is sent. A
compute call without a compute key raises ``MissingComputeKeyError`` before anything is sent. Neither key is shown by
``repr()``, and the compute key has no public getter.
"""

from __future__ import annotations

from typing import Any

import pytest
from helpers.mock_transport import COMPUTE_TEST_KEY, TEST_KEY, MockAPI, json_response, run_request, sequence
from helpers.samples import COMPUTE_LIMITS, COMPUTE_SAMPLES, call_sample, invoke, method_of, sample_response

import devupai
from devupai import AsyncDevupAI, DevupAI, MissingComputeKeyError

MISSING_KEY_MESSAGE = "DEVUP AI API key is missing. Pass api_key=... or set the DEVUP_API_KEY environment variable."
MISSING_COMPUTE_KEY_MESSAGE = (
    "DEVUP AI compute API key is missing. Pass compute_api_key=... or set the DEVUP_COMPUTE_KEY environment variable."
)
ENV_COMPUTE_KEY = "fixture-compute-key-from-env"


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    monkeypatch.delenv("DEVUP_API_KEY", raising=False)
    monkeypatch.delenv("DEVUPAI_API_KEY", raising=False)
    monkeypatch.delenv("DEVUP_COMPUTE_KEY", raising=False)
    return monkeypatch


def ok() -> MockAPI:
    return MockAPI(sequence(json_response(COMPUTE_LIMITS)))


def limits(client: DevupAI | AsyncDevupAI) -> Any:
    return invoke(method_of(client, "compute.limits.retrieve"))


# --- where the key comes from ------------------------------------------------------------------------------------


def test_the_error_class_is_a_public_value_error() -> None:
    assert issubclass(MissingComputeKeyError, ValueError)
    assert not issubclass(MissingComputeKeyError, devupai.DevupAPIError)
    assert "MissingComputeKeyError" in devupai.__all__


def test_neither_key_raises_the_existing_message(clean_env: pytest.MonkeyPatch, client_kind: str) -> None:
    with pytest.raises(ValueError) as info:
        ok().client(client_kind, api_key=None)
    assert type(info.value) is ValueError
    assert str(info.value) == MISSING_KEY_MESSAGE
    with pytest.raises(ValueError) as again:
        DevupAI() if client_kind == "sync" else AsyncDevupAI()
    assert str(again.value) == MISSING_KEY_MESSAGE


def test_the_argument_is_sent_to_compute_endpoints(clean_env: pytest.MonkeyPatch, client_kind: str) -> None:
    api = ok()
    limits(api.client(client_kind, compute_api_key=COMPUTE_TEST_KEY))
    assert api.calls[0].headers["authorization"] == f"Bearer {COMPUTE_TEST_KEY}"


def test_the_environment_variable_is_read(clean_env: pytest.MonkeyPatch, client_kind: str) -> None:
    clean_env.setenv("DEVUP_COMPUTE_KEY", ENV_COMPUTE_KEY)
    api = ok()
    limits(api.client(client_kind))
    assert api.calls[0].headers["authorization"] == f"Bearer {ENV_COMPUTE_KEY}"


def test_the_argument_wins_over_the_environment_variable(clean_env: pytest.MonkeyPatch, client_kind: str) -> None:
    clean_env.setenv("DEVUP_COMPUTE_KEY", ENV_COMPUTE_KEY)
    api = ok()
    limits(api.client(client_kind, compute_api_key=COMPUTE_TEST_KEY))
    assert api.calls[0].headers["authorization"] == f"Bearer {COMPUTE_TEST_KEY}"


@pytest.mark.parametrize("blank", ["", "   "], ids=["empty", "spaces"])
def test_a_blank_environment_variable_counts_as_no_key(
    clean_env: pytest.MonkeyPatch, client_kind: str, blank: str
) -> None:
    clean_env.setenv("DEVUP_COMPUTE_KEY", blank)
    api = ok()
    client = api.client(client_kind)
    with pytest.raises(MissingComputeKeyError) as info:
        limits(client)
    assert str(info.value) == MISSING_COMPUTE_KEY_MESSAGE
    assert api.calls == []
    with pytest.raises(ValueError) as refused:
        ok().client(client_kind, api_key=None)
    assert str(refused.value) == MISSING_KEY_MESSAGE


@pytest.mark.parametrize("blank", ["", "   "], ids=["empty", "spaces"])
def test_a_blank_argument_counts_as_no_key(clean_env: pytest.MonkeyPatch, client_kind: str, blank: str) -> None:
    clean_env.setenv("DEVUP_COMPUTE_KEY", ENV_COMPUTE_KEY)
    api = ok()
    client = api.client(client_kind, compute_api_key=blank)
    with pytest.raises(MissingComputeKeyError):
        limits(client)
    assert api.calls == []


def test_a_compute_key_that_is_not_a_string_raises_type_error(clean_env: pytest.MonkeyPatch, client_kind: str) -> None:
    with pytest.raises(TypeError) as info:
        ok().client(client_kind, compute_api_key=b"fixture-compute-key")
    assert str(info.value) == "compute_api_key must be a string."


@pytest.mark.parametrize("bad", ["fixture\nkey", "fixture\x00key", "fixture\rkey"], ids=["lf", "nul", "cr"])
def test_a_compute_key_argument_with_a_control_character_raises_without_the_key(
    clean_env: pytest.MonkeyPatch, client_kind: str, bad: str
) -> None:
    with pytest.raises(ValueError) as info:
        ok().client(client_kind, compute_api_key=bad)
    assert "fixture" not in str(info.value)


def test_a_compute_key_variable_with_a_control_character_raises_at_the_call_without_the_key(
    clean_env: pytest.MonkeyPatch, client_kind: str
) -> None:
    clean_env.setenv("DEVUP_COMPUTE_KEY", "fixture\nkey")
    api = ok()
    client = api.client(client_kind)  # a client is still created: only a compute call reads the value
    with pytest.raises(ValueError) as info:
        limits(client)
    assert "fixture" not in str(info.value)
    assert api.calls == []


# --- where the key goes ------------------------------------------------------------------------------------------


def test_a_compute_only_client_is_created_and_refuses_model_calls(
    clean_env: pytest.MonkeyPatch, client_kind: str
) -> None:
    api = MockAPI(sequence(json_response({"object": "list", "data": []}), json_response(COMPUTE_LIMITS)))
    client = api.client(client_kind, api_key=None, compute_api_key=COMPUTE_TEST_KEY)
    with pytest.raises(ValueError) as info:
        invoke(method_of(client, "models.list"))
    assert type(info.value) is ValueError
    assert str(info.value) == MISSING_KEY_MESSAGE
    assert api.calls == []
    with pytest.raises(ValueError) as getter:
        _ = client.api_key
    assert str(getter.value) == MISSING_KEY_MESSAGE
    limits(client)
    assert len(api.calls) == 1


def test_a_model_only_client_refuses_compute_calls(clean_env: pytest.MonkeyPatch, client_kind: str) -> None:
    for name in COMPUTE_SAMPLES:
        api = MockAPI(sequence(sample_response(name)))
        client = api.client(client_kind)
        with pytest.raises(MissingComputeKeyError) as info:
            call_sample(client, name)
        assert str(info.value) == MISSING_COMPUTE_KEY_MESSAGE, name
        assert api.calls == [], name
        assert client.api_key == TEST_KEY


def test_each_key_goes_only_to_its_own_endpoints(clean_env: pytest.MonkeyPatch, client_kind: str) -> None:
    api = MockAPI(sequence(json_response({"object": "list", "data": []}), json_response(COMPUTE_LIMITS)))
    client = api.client(client_kind, compute_api_key=COMPUTE_TEST_KEY)
    invoke(method_of(client, "models.list"))
    limits(client)
    model_call, compute_call = api.calls
    assert model_call.headers["authorization"] == f"Bearer {TEST_KEY}"
    assert compute_call.headers["authorization"] == f"Bearer {COMPUTE_TEST_KEY}"
    assert COMPUTE_TEST_KEY not in str(model_call.headers)
    assert TEST_KEY not in str(compute_call.headers)


def test_an_x_api_key_header_is_not_sent_to_compute_endpoints(clean_env: pytest.MonkeyPatch, client_kind: str) -> None:
    # A model key kept in the default headers, or passed in extra_headers, never reaches /compute/; model calls keep it.
    api = MockAPI(
        sequence(
            json_response(COMPUTE_LIMITS),
            json_response(COMPUTE_LIMITS),
            json_response({"object": "list", "data": []}),
        )
    )
    client = api.client(client_kind, compute_api_key=COMPUTE_TEST_KEY, default_headers={"X-Api-Key": TEST_KEY})
    limits(client)
    invoke(method_of(client, "compute.limits.retrieve"), extra_headers={"x-api-key": TEST_KEY})
    invoke(method_of(client, "models.list"))
    default_call, extra_call, model_call = api.calls
    for call in (default_call, extra_call):
        assert "x-api-key" not in call.headers
        assert call.headers["authorization"] == f"Bearer {COMPUTE_TEST_KEY}"
        assert TEST_KEY not in str(call.headers)
    assert model_call.headers["x-api-key"] == TEST_KEY


def test_the_model_key_never_reaches_a_compute_path(clean_env: pytest.MonkeyPatch, client_kind: str) -> None:
    api = ok()
    client = api.client(client_kind, compute_api_key=COMPUTE_TEST_KEY)
    with pytest.raises(RuntimeError):
        run_request(client, "GET", "/compute/limits")
    with pytest.raises(RuntimeError):
        run_request(client, "GET", url="https://api.example.test/v1/compute/limits")
    assert api.calls == []


def test_the_compute_key_never_reaches_another_path(clean_env: pytest.MonkeyPatch, client_kind: str) -> None:
    api = ok()
    client = api.client(client_kind, compute_api_key=COMPUTE_TEST_KEY)
    with pytest.raises(RuntimeError):
        run_request(client, "GET", "/models", credential="compute")
    with pytest.raises(RuntimeError):
        run_request(client, "GET", url="https://api.example.test/v1/compute/limits", credential="compute")
    assert api.calls == []


# --- where the key is never shown ----------------------------------------------------------------------------------


def test_repr_shows_neither_key(clean_env: pytest.MonkeyPatch, client_kind: str) -> None:
    client = ok().client(client_kind, compute_api_key=COMPUTE_TEST_KEY)
    for text in (repr(client), str(client)):
        assert TEST_KEY not in text
        assert COMPUTE_TEST_KEY not in text


def test_the_compute_key_has_no_public_getter(clean_env: pytest.MonkeyPatch, client_kind: str) -> None:
    client = ok().client(client_kind, compute_api_key=COMPUTE_TEST_KEY)
    public = [name for name in dir(client) if not name.startswith("_") and "compute" in name and "key" in name]
    assert public == []
    assert not hasattr(client, "compute_api_key")
    assert not any(COMPUTE_TEST_KEY == getattr(client, name, None) for name in dir(client) if not name.startswith("_"))


def test_the_missing_compute_key_message_never_holds_a_key(clean_env: pytest.MonkeyPatch, client_kind: str) -> None:
    client = ok().client(client_kind)
    with pytest.raises(MissingComputeKeyError) as info:
        limits(client)
    assert TEST_KEY not in str(info.value)
