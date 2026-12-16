"""Compute lists: ``has_more``, ``first_id``, ``last_id`` and paging with ``after`` (1.2.0).

There is no paging helper: the caller sends ``after=page.last_id`` while ``page.has_more`` is ``True``. ``limit`` is
sent as text. Unknown fields, on the list and on its items, are kept.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from helpers.mock_transport import COMPUTE_TEST_KEY, MockAPI, json_response, sequence
from helpers.samples import (
    COMPUTE_CHARGE,
    COMPUTE_INSTANCE,
    COMPUTE_VOLUME,
    INSTANCE_ID,
    compute_list,
    invoke,
    method_of,
)

from devupai.types import ComputeChargeList, ComputeInstanceList, ComputeVolumeList

# name -> (positional arguments, item fixture, list type)
PAGED: dict[str, tuple[tuple[str, ...], dict[str, object], type[Any]]] = {
    "compute.instances.list": ((), COMPUTE_INSTANCE, ComputeInstanceList),
    "compute.volumes.list": ((), COMPUTE_VOLUME, ComputeVolumeList),
    "compute.instances.charges.list": ((INSTANCE_ID,), COMPUTE_CHARGE, ComputeChargeList),
}

RANGE = {"start_at": 1, "end_at": 2}


def page(item: dict[str, object], *ids: str, has_more: bool) -> dict[str, object]:
    return compute_list(*({**item, "id": value} for value in ids), has_more=has_more, range=RANGE)


def make(kind: str, *bodies: dict[str, object]) -> tuple[MockAPI, Any]:
    api = MockAPI(sequence(*(json_response(body) for body in bodies)))
    return api, api.client(kind, compute_api_key=COMPUTE_TEST_KEY)


def params(api: MockAPI, index: int) -> dict[str, str]:
    return dict(httpx.URL(api.calls[index].url).params)


@pytest.mark.parametrize("name", list(PAGED))
def test_a_loop_on_last_id_reads_every_page(client_kind: str, name: str) -> None:
    args, item, list_type = PAGED[name]
    api, client = make(
        client_kind,
        page(item, "fixture_a", "fixture_b", has_more=True),
        page(item, "fixture_c", has_more=True),
        page(item, "fixture_d", has_more=False),
    )
    method = method_of(client, name)
    seen: list[str] = []
    current = invoke(method, *args, limit=2)
    while True:
        assert type(current) is list_type
        seen.extend(entry.id for entry in current.data)
        if not current.has_more:
            break
        current = invoke(method, *args, limit=2, after=current.last_id)
    assert seen == ["fixture_a", "fixture_b", "fixture_c", "fixture_d"]
    assert [params(api, index) for index in range(3)] == [
        {"limit": "2"},
        {"limit": "2", "after": "fixture_b"},
        {"limit": "2", "after": "fixture_c"},
    ]


@pytest.mark.parametrize("name", list(PAGED))
def test_first_and_last_id_are_read(client_kind: str, name: str) -> None:
    args, item, _ = PAGED[name]
    _, client = make(client_kind, page(item, "fixture_a", "fixture_b", has_more=True))
    result = invoke(method_of(client, name), *args)
    assert result.has_more is True
    assert result.first_id == "fixture_a"
    assert result.last_id == "fixture_b"
    assert result.object == "list"


@pytest.mark.parametrize("name", list(PAGED))
def test_an_empty_page_has_no_ids(client_kind: str, name: str) -> None:
    args, item, _ = PAGED[name]
    _, client = make(client_kind, page(item, has_more=False))
    result = invoke(method_of(client, name), *args)
    assert result.data == []
    assert result.first_id is None
    assert result.last_id is None
    assert result.has_more is False


@pytest.mark.parametrize("name", list(PAGED))
def test_unknown_fields_are_kept(client_kind: str, name: str) -> None:
    args, item, _ = PAGED[name]
    body = page({**item, "fixture_item_field": "kept"}, "fixture_a", has_more=False)
    body["fixture_list_field"] = {"nested": True}
    _, client = make(client_kind, body)
    result = invoke(method_of(client, name), *args)
    assert result.to_dict()["fixture_list_field"] == {"nested": True}
    assert result.model_extra is not None
    assert result.model_extra["fixture_list_field"] == {"nested": True}
    assert result.data[0].to_dict()["fixture_item_field"] == "kept"


def test_the_charge_list_has_its_range(client_kind: str) -> None:
    api, client = make(client_kind, page(COMPUTE_CHARGE, "fixture_a", has_more=False))
    result = invoke(
        method_of(client, "compute.instances.charges.list"), INSTANCE_ID, start_time="1", end_time="2"
    )
    assert (result.range.start_at, result.range.end_at) == (1, 2)
    assert params(api, 0) == {"start_time": "1", "end_time": "2"}


def test_the_instance_list_sends_its_filters(client_kind: str) -> None:
    api, client = make(client_kind, page(COMPUTE_INSTANCE, has_more=False))
    invoke(method_of(client, "compute.instances.list"), before="fixture_z", type="gpu", status="running")
    assert params(api, 0) == {"before": "fixture_z", "type": "gpu", "status": "running"}


@pytest.mark.parametrize("name", ["compute.gpu_types.list", "compute.cpu_types.list", "compute.regions.list"])
def test_a_catalog_list_has_no_more_pages(client_kind: str, name: str) -> None:
    _, client = make(client_kind, compute_list())
    result = invoke(method_of(client, name))
    assert result.has_more is False
    assert result.data == []
