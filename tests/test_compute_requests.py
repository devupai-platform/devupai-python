"""What each compute method sends and returns (1.2.0), on both clients.

Every compute sample is sent to the mock: the HTTP method and path, the query, the JSON body (or no body), the
compute API key as the only credential, and the parsed return type of the plain method and of its ``with_response``
twin. Ids are encoded as one path segment and an id that is empty or not a ``str`` is refused before any request.
"""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import parse_qsl, urlsplit

import httpx
import pytest
from helpers.mock_transport import COMPUTE_TEST_KEY, TEST_KEY, MockAPI, json_response, sequence
from helpers.samples import (
    COMPUTE_INSTANCE,
    COMPUTE_RETURNS,
    COMPUTE_SAMPLES,
    COMPUTE_VOLUME,
    COMPUTE_VOLUME_QUOTE,
    INSTANCE_ID,
    ORIGIN,
    call_sample,
    invoke,
    method_of,
    return_type,
    sample_response,
)

from devupai import APIResponse, AsyncDevupAI, DevupAI

COMPUTE_NAMES = sorted(COMPUTE_SAMPLES)


def make(kind: str, *entries: Any, **opts: Any) -> tuple[MockAPI, DevupAI | AsyncDevupAI]:
    api = MockAPI(sequence(*entries) if entries else sequence(json_response({})))
    opts.setdefault("compute_api_key", COMPUTE_TEST_KEY)
    return api, api.client(kind, **opts)


def sent_query(url: str) -> list[tuple[str, str]]:
    return parse_qsl(urlsplit(url).query, keep_blank_values=True)


@pytest.mark.parametrize("name", COMPUTE_NAMES)
def test_each_method_sends_its_request_with_the_compute_key(client_kind: str, name: str) -> None:
    sample = COMPUTE_SAMPLES[name]
    api, client = make(client_kind, sample_response(name))
    call_sample(client, name)
    assert len(api.calls) == 1
    sent = api.calls[0]
    assert sent.method == sample.http_method
    assert sent.url == ORIGIN + sample.path
    assert sent.headers["authorization"] == f"Bearer {COMPUTE_TEST_KEY}"
    assert TEST_KEY not in json.dumps(sent.headers)
    assert sent.headers["accept"] == "application/json"
    if sample.http_method == "POST" and sample.kwargs:
        assert sent.headers["content-type"] == "application/json"
        assert sent.json() == sample.kwargs
    else:
        assert sent.content == b""
    is_create = name in ("compute.instances.create", "compute.volumes.create")
    assert ("idempotency-key" in sent.headers) is is_create


@pytest.mark.parametrize("name", COMPUTE_NAMES)
def test_each_method_returns_its_model_and_the_twin_the_whole_response(client_kind: str, name: str) -> None:
    _, client = make(client_kind, sample_response(name))
    expected = return_type(COMPUTE_RETURNS[name], client_kind)
    result = call_sample(client, name)
    assert isinstance(result, expected)
    _, client = make(client_kind, sample_response(name))
    whole = call_sample(client, name, with_response=True)
    assert isinstance(whole, APIResponse)
    assert isinstance(whole.data, expected)
    assert whole.data == result
    assert whole.response.status_code == 200


def test_a_volume_quote_returns_a_volume_quote(client_kind: str) -> None:
    api, client = make(client_kind, json_response(COMPUTE_VOLUME_QUOTE))
    quote = invoke(method_of(client, "compute.quotes.create"), type="volume", size_gb=1, volume_type="standard")
    assert type(quote).__name__ == "ComputeVolumeQuote"
    assert quote.size_gb == 1
    assert api.calls[0].json() == {"type": "volume", "size_gb": 1, "volume_type": "standard"}


def test_the_create_answer_is_a_201(client_kind: str) -> None:
    api, client = make(client_kind, json_response(COMPUTE_VOLUME, status=201))
    volume = invoke(method_of(client, "compute.volumes.create"), name="fixture-volume", size_gb=1, region="dc_fixture")
    assert volume.id == COMPUTE_VOLUME["id"]
    assert len(api.calls) == 1


@pytest.mark.parametrize(
    ("name", "kwargs", "expected"),
    [
        ("compute.gpu_types.list", {"include": "unavailable"}, [("include", "unavailable")]),
        ("compute.cpu_types.list", {"include": "unavailable"}, [("include", "unavailable")]),
        (
            "compute.templates.list",
            {"type": "gpu", "gpu_type": "fixture-gpu"},
            [("type", "gpu"), ("gpu_type", "fixture-gpu")],
        ),
        (
            "compute.usage.retrieve",
            {"start_time": "1", "end_time": "2", "granularity": "month", "type": "all"},
            [("start_time", "1"), ("end_time", "2"), ("granularity", "month"), ("type", "all")],
        ),
        (
            "compute.instances.list",
            {"limit": 3, "after": "gpu_fixture0002", "before": "gpu_fixture0003", "type": "cpu", "status": "failed"},
            [
                ("limit", "3"),
                ("after", "gpu_fixture0002"),
                ("before", "gpu_fixture0003"),
                ("type", "cpu"),
                ("status", "failed"),
            ],
        ),
        (
            "compute.instances.charges.list",
            {"start_time": "1", "end_time": "2", "limit": 2, "after": "chg_fixture0002"},
            [("start_time", "1"), ("end_time", "2"), ("limit", "2"), ("after", "chg_fixture0002")],
        ),
        (
            "compute.instances.load.retrieve",
            {"start_time": "1", "end_time": "2", "resolution": "1h"},
            [("start_time", "1"), ("end_time", "2"), ("resolution", "1h")],
        ),
        (
            "compute.volumes.list",
            {"limit": 1, "after": "vol_fixture0002", "before": "vol_fixture0003"},
            [("limit", "1"), ("after", "vol_fixture0002"), ("before", "vol_fixture0003")],
        ),
    ],
)
def test_the_query_parameters_are_sent_as_text(
    client_kind: str, name: str, kwargs: dict[str, object], expected: list[tuple[str, str]]
) -> None:
    api, client = make(client_kind, sample_response(name))
    call_sample(client, name, **kwargs)
    assert sent_query(api.calls[0].url) == expected


@pytest.mark.parametrize("name", [n for n in COMPUTE_NAMES if COMPUTE_SAMPLES[n].http_method == "GET"])
def test_a_read_without_options_sends_no_query(client_kind: str, name: str) -> None:
    api, client = make(client_kind, sample_response(name))
    call_sample(client, name)
    assert urlsplit(api.calls[0].url).query == ""


def test_a_create_body_holds_the_params_and_never_the_idempotency_key(client_kind: str) -> None:
    api, client = make(client_kind, sample_response("compute.instances.create"))
    params = {
        "type": "gpu",
        "gpu_type": "fixture-gpu",
        "template": "fixture-template",
        "template_inputs": {"model": "fixture/model-a"},
        "name": "fixture-instance",
        "gpu_count": 1,
        "container_disk_gb": 1,
        "volume_disk_gb": 1,
        "network_volume": "vol_fixture0001",
        "auto_terminate_after_minutes": 1,
    }
    invoke(method_of(client, "compute.instances.create"), idempotency_key="fixture-key-1", **params)
    assert api.calls[0].json() == params
    assert api.calls[0].headers["idempotency-key"] == "fixture-key-1"


@pytest.mark.parametrize("name", [n for n in COMPUTE_NAMES if COMPUTE_SAMPLES[n].args])
def test_an_id_is_sent_as_one_encoded_path_segment(client_kind: str, name: str) -> None:
    api, client = make(client_kind, sample_response(name))
    invoke(method_of(client, name), "fixture id/..")
    path = urlsplit(api.calls[0].url).path
    assert "fixture%20id%2F.." in path
    assert path.count("/") == len(COMPUTE_SAMPLES[name].path.split("/")) - 1


@pytest.mark.parametrize("name", [n for n in COMPUTE_NAMES if COMPUTE_SAMPLES[n].args])
@pytest.mark.parametrize(
    ("value", "error"),
    [("", ValueError), (None, TypeError), (7, TypeError), (b"gpu_fixture0001", TypeError)],
    ids=["empty", "none", "int", "bytes"],
)
def test_an_empty_or_non_string_id_is_refused_before_any_request(
    client_kind: str, name: str, value: object, error: type[Exception]
) -> None:
    api, client = make(client_kind, sample_response(name))
    with pytest.raises(error) as info:
        invoke(method_of(client, name), value)
    expected = "must not be empty." if error is ValueError else "must be a string."
    assert str(info.value) in (f"instance_id {expected}", f"volume_id {expected}")
    assert api.calls == []


def test_stop_start_and_delete_send_no_body(client_kind: str) -> None:
    for name in ("compute.instances.stop", "compute.instances.start", "compute.instances.delete"):
        api, client = make(client_kind, json_response(COMPUTE_INSTANCE))
        invoke(method_of(client, name), INSTANCE_ID)
        assert api.calls[0].content == b""
        assert "content-type" not in api.calls[0].headers


def test_no_cookie_is_sent_to_a_compute_endpoint_even_with_a_cookie_jar(client_kind: str) -> None:
    api = MockAPI(sequence(json_response(COMPUTE_INSTANCE)))
    jar = httpx.Cookies()
    jar.set("session", "fixture-cookie", domain="api.example.test")
    http_client: httpx.Client | httpx.AsyncClient
    if client_kind == "sync":
        http_client = httpx.Client(transport=httpx.MockTransport(api._handle), cookies=jar)
    else:
        http_client = httpx.AsyncClient(transport=httpx.MockTransport(api._handle), cookies=jar)
    client = api.client(client_kind, compute_api_key=COMPUTE_TEST_KEY, http_client=http_client)
    for name in ("compute.instances.stop", "compute.instances.delete"):
        invoke(method_of(client, name), INSTANCE_ID)
    invoke(method_of(client, "compute.volumes.create"), name="fixture-volume", size_gb=1, region="dc_fixture")
    assert len(api.calls) == 3
    assert all("cookie" not in call.headers for call in api.calls)


def test_extra_headers_cannot_replace_the_compute_key(client_kind: str) -> None:
    api, client = make(client_kind, sample_response("compute.limits.retrieve"))
    invoke(method_of(client, "compute.limits.retrieve"), extra_headers={"Authorization": f"Bearer {TEST_KEY}"})
    assert api.calls[0].headers["authorization"] == f"Bearer {COMPUTE_TEST_KEY}"


def test_the_compute_resources_are_wired_on_both_clients() -> None:
    _, sync_client = make("sync")
    _, async_client = make("async")
    assert type(sync_client.compute).__name__ == "Compute"
    assert type(async_client.compute).__name__ == "AsyncCompute"
    for path in ("gpu_types", "cpu_types", "regions", "templates", "quotes", "limits", "usage", "instances", "volumes"):
        sync_resource = getattr(sync_client.compute, path)
        async_resource = getattr(async_client.compute, path)
        assert type(async_resource).__name__ == "Async" + type(sync_resource).__name__
        assert sync_resource._client is sync_client
        assert async_resource._client is async_client
    for path in ("credentials", "charges", "load"):
        assert getattr(sync_client.compute.instances, path)._client is sync_client
        assert getattr(async_client.compute.instances, path)._client is async_client
