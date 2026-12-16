"""The ``Idempotency-Key`` of the compute creates (1.2.0).

``instances.create()`` and ``volumes.create()`` choose one key per call (the caller's, checked with
``re.fullmatch(IDEMPOTENCY_KEY_PATTERN, key)``, or ``str(uuid.uuid4())``) and send it on every attempt; a key in
``extra_headers`` is replaced. No other method sends one. The key is on ``APIResponse.idempotency_key`` and on
every error the create raises (``DevupAPIError.idempotency_key``), connection errors and timeouts included. A 409 is
never sent again.
"""

from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from helpers.mock_transport import COMPUTE_TEST_KEY, MockAPI, error_response, sequence
from helpers.samples import COMPUTE_SAMPLES, call_sample, sample_response

from devupai import APIConnectionError, ConflictError, DevupAPIError, InternalServerError
from devupai._client import IDEMPOTENCY_KEY_PATTERN

SPEC_PATH = Path(__file__).resolve().parent.parent / "openapi" / "devupai-v1.yaml"
CREATES = ("compute.instances.create", "compute.volumes.create")
NOT_CREATES = sorted(set(COMPUTE_SAMPLES) - set(CREATES))


def make(kind: str, *entries: Any, **opts: Any) -> tuple[MockAPI, Any]:
    api = MockAPI(sequence(*entries))
    return api, api.client(kind, compute_api_key=COMPUTE_TEST_KEY, **opts)


def keys_sent(api: MockAPI) -> list[str | None]:
    return [call.headers.get("idempotency-key") for call in api.calls]


def test_the_pattern_is_the_spec_pattern() -> None:
    spec = yaml.safe_load(SPEC_PATH.read_bytes())
    parameter = spec["components"]["parameters"]["ComputeIdempotencyKey"]
    assert parameter["in"] == "header"
    assert parameter["name"] == "Idempotency-Key"
    assert IDEMPOTENCY_KEY_PATTERN == parameter["schema"]["pattern"]


@pytest.mark.parametrize("name", CREATES)
def test_a_create_sends_a_new_uuid4_key_per_call(client_kind: str, name: str) -> None:
    api, client = make(client_kind, sample_response(name))
    call_sample(client, name)
    call_sample(client, name)
    first, second = keys_sent(api)
    assert first is not None and second is not None
    assert first != second
    for key in (first, second):
        assert str(uuid.UUID(key)) == key
        assert uuid.UUID(key).version == 4
        assert re.fullmatch(IDEMPOTENCY_KEY_PATTERN, key)


@pytest.mark.parametrize("name", CREATES)
def test_a_caller_key_is_sent_as_given(client_kind: str, name: str) -> None:
    api, client = make(client_kind, sample_response(name))
    result = call_sample(client, name, with_response=True, idempotency_key="Order_42-a")
    assert keys_sent(api) == ["Order_42-a"]
    assert result.idempotency_key == "Order_42-a"


@pytest.mark.parametrize("name", CREATES)
@pytest.mark.parametrize(
    ("value", "error"),
    [
        (123, TypeError),
        (b"fixture-key", TypeError),
        ("", ValueError),
        ("has space", ValueError),
        ("fixture.key", ValueError),
        ("fixture/key", ValueError),
        ("x" * 129, ValueError),
        ("fixture-key\n", ValueError),
        ("ключ", ValueError),
    ],
    ids=["int", "bytes", "empty", "space", "dot", "slash", "too-long", "newline", "non-ascii"],
)
def test_a_caller_key_that_does_not_match_is_refused_before_any_request(
    client_kind: str, name: str, value: object, error: type[Exception]
) -> None:
    api, client = make(client_kind, sample_response(name))
    with pytest.raises(error) as info:
        call_sample(client, name, idempotency_key=value)
    assert type(info.value) is error
    message = str(info.value)
    assert message.startswith("idempotency_key must be")
    if isinstance(value, str) and value:
        assert value.strip() not in message
    assert api.calls == []


@pytest.mark.parametrize("name", CREATES)
def test_the_longest_key_is_accepted(client_kind: str, name: str) -> None:
    api, client = make(client_kind, sample_response(name))
    call_sample(client, name, idempotency_key="k" * 128)
    assert keys_sent(api) == ["k" * 128]


@pytest.mark.parametrize("name", CREATES)
def test_the_same_key_is_sent_on_every_retry(client_kind: str, name: str) -> None:
    def never_opened(request: httpx.Request) -> BaseException:
        return httpx.ConnectError("refused", request=request)

    api, client = make(
        client_kind,
        error_response(503),
        error_response(429, headers={"retry-after-ms": "0"}),
        never_opened,
        sample_response(name),
        max_retries=3,
    )
    call_sample(client, name)
    sent = keys_sent(api)
    assert len(sent) == 4
    assert sent[0] is not None
    assert sent == [sent[0]] * 4


@pytest.mark.parametrize("name", CREATES)
def test_a_caller_key_is_sent_on_every_retry(client_kind: str, name: str) -> None:
    api, client = make(client_kind, error_response(503), sample_response(name))
    call_sample(client, name, idempotency_key="fixture-key")
    assert keys_sent(api) == ["fixture-key", "fixture-key"]


@pytest.mark.parametrize("name", CREATES)
def test_a_key_in_extra_headers_is_replaced(client_kind: str, name: str) -> None:
    api, client = make(client_kind, sample_response(name), sample_response(name))
    call_sample(client, name, extra_headers={"Idempotency-Key": "from-extra-headers"})
    call_sample(client, name, extra_headers={"idempotency-key": "from-extra-headers"}, idempotency_key="fixture-key")
    first, second = keys_sent(api)
    assert first is not None and first != "from-extra-headers"
    assert uuid.UUID(first).version == 4
    assert second == "fixture-key"
    for call in api.calls:
        assert "from-extra-headers" not in str(call.headers)


@pytest.mark.parametrize("name", NOT_CREATES)
def test_no_other_method_sends_a_key(client_kind: str, name: str) -> None:
    api, client = make(client_kind, sample_response(name))
    result = call_sample(client, name, with_response=True)
    assert keys_sent(api) == [None]
    assert result.idempotency_key is None
    assert result.idempotent_replayed is False


@pytest.mark.parametrize("name", CREATES)
@pytest.mark.parametrize(
    ("value", "replayed"),
    [("true", True), ("TRUE", True), (" true ", True), ("false", False), ("1", False), (None, False)],
)
def test_idempotent_replayed_reads_the_answer_header(
    client_kind: str, name: str, value: str | None, replayed: bool
) -> None:
    headers = {} if value is None else {"Idempotent-Replayed": value}
    api, client = make(client_kind, sample_response(name, headers=headers))
    result = call_sample(client, name, with_response=True)
    assert result.idempotent_replayed is replayed
    assert result.idempotency_key == keys_sent(api)[0]


@pytest.mark.parametrize("name", CREATES)
@pytest.mark.parametrize(
    ("entry", "error_type"),
    [
        (error_response(409, "still running", code="duplicate_request"), ConflictError),
        (error_response(409, "pending", code="request_outcome_pending"), ConflictError),
        (error_response(502), InternalServerError),
        (error_response(400, code="invalid_request"), DevupAPIError),
    ],
    ids=["409-duplicate", "409-pending", "502", "400"],
)
def test_every_create_error_carries_the_key_and_a_409_is_never_retried(
    client_kind: str, name: str, entry: httpx.Response, error_type: type[Exception]
) -> None:
    api, client = make(client_kind, entry, sample_response(name))
    with pytest.raises(error_type) as info:
        call_sample(client, name, idempotency_key="fixture-key")
    assert isinstance(info.value, DevupAPIError)
    assert info.value.idempotency_key == "fixture-key"
    assert len(api.calls) == 1


@pytest.mark.parametrize("name", CREATES)
def test_a_connection_error_carries_the_generated_key(client_kind: str, name: str) -> None:
    def lost(request: httpx.Request) -> BaseException:
        return httpx.ReadError("connection lost", request=request)

    api, client = make(client_kind, lost, sample_response(name))
    with pytest.raises(APIConnectionError) as info:
        call_sample(client, name)
    assert len(api.calls) == 1
    assert info.value.idempotency_key == keys_sent(api)[0]
    assert info.value.idempotency_key is not None


def test_the_same_create_can_be_sent_again_with_the_key_of_the_error(client_kind: str) -> None:
    name = "compute.instances.create"
    api, client = make(client_kind, error_response(409, code="duplicate_request"), sample_response(name))
    with pytest.raises(ConflictError) as info:
        call_sample(client, name)
    call_sample(client, name, idempotency_key=info.value.idempotency_key)
    first, second = keys_sent(api)
    assert first == second


@pytest.mark.parametrize("name", NOT_CREATES)
def test_an_error_of_another_method_has_no_key(client_kind: str, name: str) -> None:
    api, client = make(client_kind, error_response(404, code="not_found"))
    with pytest.raises(DevupAPIError) as info:
        call_sample(client, name)
    assert info.value.idempotency_key is None
    assert len(api.calls) == 1


def test_the_key_attribute_exists_on_every_api_error() -> None:
    assert DevupAPIError(400, "fixture").idempotency_key is None
