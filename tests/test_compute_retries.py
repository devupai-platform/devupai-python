"""When the compute methods are sent again (1.2.0).

The reads and ``quotes.create()`` use ``DEFAULT_RETRY`` (408, 429, 502, 503, 504 and any connection error but a
read timeout). The two creates use ``BILLED_POST_RETRY`` and ``stop``, ``start`` and the two deletes
``NON_IDEMPOTENT_POST_RETRY``: 429, 503 and a connection that was never opened. ``x-should-retry: false`` stops any
retry; ``x-should-retry: true`` never adds one. ``max_retries`` (client or call) caps the attempts.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import httpx
import pytest
from helpers.mock_transport import COMPUTE_TEST_KEY, MockAPI, error_response, sequence
from helpers.samples import (
    COMPUTE_BILLED_POST_METHODS,
    COMPUTE_DELETE_METHODS,
    COMPUTE_GET_METHODS,
    COMPUTE_SAMPLES,
    call_sample,
    sample_response,
)

from devupai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError
from devupai._client import BILLED_POST_RETRY, DEFAULT_RETRY, NON_IDEMPOTENT_POST_RETRY, RetryPolicy

if TYPE_CHECKING:
    from conftest import FakeClock

READS = sorted(COMPUTE_GET_METHODS) + ["compute.quotes.create"]
CREATES = sorted(COMPUTE_BILLED_POST_METHODS)
NOT_RESENT = ["compute.instances.stop", "compute.instances.start", *sorted(COMPUTE_DELETE_METHODS)]
NOT_READS = CREATES + NOT_RESENT


def make(kind: str, *entries: Any, **opts: Any) -> tuple[MockAPI, Any]:
    api = MockAPI(sequence(*entries))
    return api, api.client(kind, compute_api_key=COMPUTE_TEST_KEY, **opts)


def read_error(request: httpx.Request) -> BaseException:
    return httpx.ReadError("connection reset", request=request)


def connect_error(request: httpx.Request) -> BaseException:
    return httpx.ConnectError("refused", request=request)


def read_timeout(request: httpx.Request) -> BaseException:
    return httpx.ReadTimeout("read timeout", request=request)


def test_the_method_groups_cover_every_compute_method() -> None:
    assert sorted(READS + NOT_READS) == sorted(COMPUTE_SAMPLES)
    assert len(READS) == 14
    assert len(CREATES) == 2
    assert len(NOT_RESENT) == 4


def test_the_three_constants_are_unchanged() -> None:
    assert DEFAULT_RETRY == RetryPolicy(frozenset({408, 429, 502, 503, 504}), "all")
    assert BILLED_POST_RETRY == RetryPolicy(frozenset({429, 503}), "not_sent")
    assert NON_IDEMPOTENT_POST_RETRY == RetryPolicy(frozenset({429, 503}), "not_sent")


@pytest.mark.parametrize("name", READS)
@pytest.mark.parametrize("status", [408, 429, 502, 503, 504])
def test_a_read_is_sent_again_after_a_passing_status(
    client_kind: str, fake_clock: FakeClock, name: str, status: int
) -> None:
    api, client = make(client_kind, error_response(status), sample_response(name), max_retries=2)
    call_sample(client, name)
    assert len(api.calls) == 2
    assert len(fake_clock.sleeps) == 1


@pytest.mark.parametrize("name", READS)
def test_a_read_is_sent_again_after_a_lost_connection(client_kind: str, fake_clock: FakeClock, name: str) -> None:
    api, client = make(client_kind, read_error, sample_response(name), max_retries=2)
    call_sample(client, name)
    assert len(api.calls) == 2


@pytest.mark.parametrize("name", READS)
def test_a_read_timeout_is_not_sent_again(client_kind: str, fake_clock: FakeClock, name: str) -> None:
    api, client = make(client_kind, read_timeout, sample_response(name), max_retries=2)
    with pytest.raises(APITimeoutError):
        call_sample(client, name)
    assert len(api.calls) == 1


@pytest.mark.parametrize("name", NOT_READS)
@pytest.mark.parametrize("status", [408, 500, 502, 504])
def test_the_other_methods_are_not_sent_again_after_a_status(
    client_kind: str, fake_clock: FakeClock, name: str, status: int
) -> None:
    api, client = make(client_kind, error_response(status), sample_response(name), max_retries=2)
    with pytest.raises(Exception) as info:
        call_sample(client, name)
    assert getattr(info.value, "status", None) == status
    assert len(api.calls) == 1
    assert fake_clock.sleeps == []


@pytest.mark.parametrize("name", NOT_READS)
def test_the_other_methods_are_not_sent_again_after_a_lost_connection(
    client_kind: str, fake_clock: FakeClock, name: str
) -> None:
    api, client = make(client_kind, read_error, sample_response(name), max_retries=2)
    with pytest.raises(APIConnectionError) as info:
        call_sample(client, name)
    assert type(info.value) is APIConnectionError
    assert len(api.calls) == 1


@pytest.mark.parametrize("name", NOT_READS)
@pytest.mark.parametrize("entry", ["429", "503", "connect"])
def test_the_other_methods_are_sent_again_when_nothing_ran(
    client_kind: str, fake_clock: FakeClock, name: str, entry: str
) -> None:
    first: Any = {
        "429": error_response(429, headers={"retry-after-ms": "0"}),
        "503": error_response(503),
        "connect": connect_error,
    }[entry]
    api, client = make(client_kind, first, sample_response(name), max_retries=2)
    call_sample(client, name)
    assert len(api.calls) == 2


@pytest.mark.parametrize("name", ["compute.gpu_types.list", "compute.quotes.create", *NOT_READS])
def test_x_should_retry_false_stops_the_retry(client_kind: str, fake_clock: FakeClock, name: str) -> None:
    api, client = make(
        client_kind, error_response(503, headers={"x-should-retry": "False "}), sample_response(name), max_retries=2
    )
    with pytest.raises(InternalServerError):
        call_sample(client, name)
    assert len(api.calls) == 1
    assert fake_clock.sleeps == []


@pytest.mark.parametrize("name", NOT_READS)
def test_x_should_retry_true_adds_no_retry(client_kind: str, fake_clock: FakeClock, name: str) -> None:
    api, client = make(
        client_kind, error_response(502, headers={"x-should-retry": "true"}), sample_response(name), max_retries=2
    )
    with pytest.raises(InternalServerError):
        call_sample(client, name)
    assert len(api.calls) == 1


@pytest.mark.parametrize("name", ["compute.instances.list", *CREATES, "compute.instances.stop"])
@pytest.mark.parametrize("max_retries", [0, 1, 3])
def test_the_client_max_retries_caps_the_attempts(
    client_kind: str, fake_clock: FakeClock, name: str, max_retries: int
) -> None:
    api, client = make(client_kind, error_response(503), max_retries=max_retries)
    with pytest.raises(InternalServerError):
        call_sample(client, name)
    assert len(api.calls) == max_retries + 1
    assert len(fake_clock.sleeps) == max_retries


@pytest.mark.parametrize("name", ["compute.instances.list", *CREATES, "compute.volumes.delete"])
def test_the_call_max_retries_overrides_the_client(client_kind: str, fake_clock: FakeClock, name: str) -> None:
    api, client = make(client_kind, error_response(429, headers={"retry-after-ms": "0"}), max_retries=5)
    with pytest.raises(RateLimitError):
        call_sample(client, name, max_retries=1)
    assert len(api.calls) == 2
