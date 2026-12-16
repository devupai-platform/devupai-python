"""Every compute call has a finite deadline (1.2.0): the client ``timeout``, or ``timeout=`` for one call.

One hung answer per family (a catalog read, a quote, an instance create, an instance action, a DELETE, the
credential read, a volume create) ends in ``APITimeoutError`` with the fake clock, never in a wait without end. Each
attempt gets the time left as its httpx timeout, so no compute request is ever sent without a limit.
"""

from __future__ import annotations

import math
from typing import Any

import httpx
import pytest
from helpers.mock_transport import COMPUTE_TEST_KEY, MockAPI, json_response
from helpers.samples import COMPUTE_SAMPLES, call_sample, sample_response

from devupai import APIConnectionError, APITimeoutError, DevupAPIError

#: One method per family.
FAMILIES = {
    "catalog read": "compute.gpu_types.list",
    "quote": "compute.quotes.create",
    "instance create": "compute.instances.create",
    "instance action": "compute.instances.stop",
    "delete": "compute.instances.delete",
    "credentials": "compute.instances.credentials.retrieve",
    "volume create": "compute.volumes.create",
}
CREATES = ("compute.instances.create", "compute.volumes.create")


def timed_out(seconds: str) -> str:
    return f"The request timed out after {seconds} seconds."


def make(kind: str, handler: Any, **opts: Any) -> tuple[MockAPI, Any]:
    api = MockAPI(handler)
    return api, api.client(kind, compute_api_key=COMPUTE_TEST_KEY, **opts)


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_a_hung_answer_ends_in_api_timeout_error(client_kind: str, family: str, fake_clock: Any) -> None:
    name = FAMILIES[family]

    def handler(request: httpx.Request) -> httpx.Response:
        fake_clock.advance(11)
        raise httpx.ReadTimeout("no answer", request=request)

    api, client = make(client_kind, handler, timeout=10, max_retries=5)
    with pytest.raises(APITimeoutError) as info:
        call_sample(client, name)
    err = info.value
    assert isinstance(err, APIConnectionError)
    assert err.status == 0
    assert err.message == timed_out("10")
    assert len(api.calls) == 1
    assert fake_clock.sleeps == []
    if name in CREATES:
        assert err.idempotency_key == api.calls[0].headers["idempotency-key"]
    else:
        assert err.idempotency_key is None


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_the_per_call_timeout_applies(client_kind: str, family: str, fake_clock: Any) -> None:
    name = FAMILIES[family]

    def handler(request: httpx.Request) -> httpx.Response:
        fake_clock.advance(6)
        raise httpx.ReadTimeout("no answer", request=request)

    api, client = make(client_kind, handler)
    with pytest.raises(APITimeoutError) as info:
        call_sample(client, name, timeout=5)
    assert info.value.message == timed_out("5")
    assert len(api.calls) == 1


@pytest.mark.parametrize("name", sorted(COMPUTE_SAMPLES))
def test_every_attempt_has_a_finite_httpx_timeout(client_kind: str, name: str) -> None:
    seen: list[dict[str, float]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.extensions["timeout"]))
        return sample_response(name)

    make_api, client = make(client_kind, handler, timeout=30)
    call_sample(client, name)
    assert len(seen) == 1
    assert set(seen[0]) == {"connect", "read", "write", "pool"}
    assert all(value is not None and math.isfinite(value) and value > 0 for value in seen[0].values())
    assert seen[0]["read"] == pytest.approx(30.0)
    assert len(make_api.calls) == 1


def test_a_retry_gets_only_the_time_left(client_kind: str, fake_clock: Any) -> None:
    seen: list[dict[str, float]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.extensions["timeout"]))
        if len(seen) == 1:
            return json_response({"error": {"message": "busy"}}, status=503, headers={"retry-after": "5"})
        return sample_response("compute.instances.create")

    _, client = make(client_kind, handler, timeout=30)
    call_sample(client, "compute.instances.create")
    assert seen[0]["read"] == pytest.approx(30.0)
    assert seen[1]["read"] == pytest.approx(25.0)


def test_the_deadline_passing_during_a_create_is_never_retried(client_kind: str, fake_clock: Any) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        fake_clock.advance(11)
        raise httpx.ConnectError("refused", request=request)

    api, client = make(client_kind, handler, timeout=10)
    with pytest.raises(APITimeoutError) as info:
        call_sample(client, "compute.instances.create")
    assert isinstance(info.value, DevupAPIError)
    assert info.value.idempotency_key == api.calls[0].headers["idempotency-key"]
    assert len(api.calls) == 1
