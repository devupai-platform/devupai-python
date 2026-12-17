"""The compute additions of 1.3.0, on both clients.

- ``instances.create(auto_terminate_after_minutes=...)`` (GPU and CPU) sends the value unchanged in the body;
- every instance answer carries ``auto_terminate_at`` (Unix seconds, or ``None`` when no time was set);
- ``limits.retrieve()`` returns ``idempotency_window_hours``, ``spending_cap_dzd`` and ``spending_cap_used_dzd``
  (both ``None`` when the key has no cap);
- ``instances.list(name=...)`` sends the exact-match ``name`` filter;
- a ``402 budget_exhausted`` (a compute API key at its spending cap) is a ``PaymentRequiredError``, never sent again;
- the README and the package never promise "no second instance" without "while the key is kept".

Every number here is a fixture value of the test, not a bound or a setting of the API.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlsplit

import pytest
import yaml
from helpers.mock_transport import COMPUTE_TEST_KEY, MockAPI, error_response, json_response, sequence
from helpers.samples import (
    COMPUTE_CREATED_INSTANCE,
    COMPUTE_INSTANCE,
    COMPUTE_LIMITS,
    COMPUTE_VOLUME,
    INSTANCE_ID,
    compute_list,
    invoke,
    method_of,
)

from devupai import ERROR_CODES, PaymentRequiredError
from devupai.types import (
    ComputeCpuInstanceCreateParams,
    ComputeCreatedInstance,
    ComputeGpuInstanceCreateParams,
    ComputeInstance,
    ComputeInstanceList,
    ComputeLimits,
)

ROOT = Path(__file__).resolve().parent.parent
SPEC_PATH = ROOT / "openapi" / "devupai-v1.yaml"

#: Fixture values of this test only.
FIXTURE_MINUTES = 7
FIXTURE_TERMINATE_AT = 1_900_000_000
FIXTURE_WINDOW_HOURS = 3
FIXTURE_CAP_DZD = 12.5
FIXTURE_CAP_USED_DZD = 0.123456

CREATE_BODIES: dict[str, dict[str, object]] = {
    "gpu": {"type": "gpu", "gpu_type": "fixture-gpu", "template": "fixture-template"},
    "cpu": {"type": "cpu", "cpu_type": "fixture-cpu", "vcpu_count": 1},
}

NEW_LIMITS = ("idempotency_window_hours", "spending_cap_dzd", "spending_cap_used_dzd")


def make(kind: str, *entries: Any, **opts: Any) -> tuple[MockAPI, Any]:
    api = MockAPI(sequence(*entries))
    return api, api.client(kind, compute_api_key=COMPUTE_TEST_KEY, **opts)


def spec() -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(SPEC_PATH.read_bytes())
    return data


# --- the create option -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("instance_type", sorted(CREATE_BODIES))
def test_the_create_sends_auto_terminate_after_minutes_unchanged(client_kind: str, instance_type: str) -> None:
    created = {**COMPUTE_CREATED_INSTANCE, "type": instance_type, "auto_terminate_at": FIXTURE_TERMINATE_AT}
    api, client = make(client_kind, json_response(created, status=201))
    body = {**CREATE_BODIES[instance_type], "auto_terminate_after_minutes": FIXTURE_MINUTES}
    instance = invoke(method_of(client, "compute.instances.create"), **body)
    assert api.calls[0].json() == body
    assert type(instance) is ComputeCreatedInstance
    assert instance.auto_terminate_at == FIXTURE_TERMINATE_AT


@pytest.mark.parametrize("instance_type", sorted(CREATE_BODIES))
def test_the_with_response_create_sends_it_too(client_kind: str, instance_type: str) -> None:
    api, client = make(client_kind, json_response(COMPUTE_CREATED_INSTANCE, status=201))
    body = {**CREATE_BODIES[instance_type], "auto_terminate_after_minutes": FIXTURE_MINUTES}
    response = invoke(method_of(client, "compute.instances.create", with_response=True), **body)
    assert api.calls[0].json() == body
    assert response.data.auto_terminate_at is None


@pytest.mark.parametrize("instance_type", sorted(CREATE_BODIES))
def test_a_create_without_the_option_sends_no_such_key(client_kind: str, instance_type: str) -> None:
    api, client = make(client_kind, json_response(COMPUTE_CREATED_INSTANCE, status=201))
    invoke(method_of(client, "compute.instances.create"), **CREATE_BODIES[instance_type])
    assert "auto_terminate_after_minutes" not in api.calls[0].json()


def test_the_option_is_an_optional_int_of_both_create_bodies() -> None:
    for params in (ComputeGpuInstanceCreateParams, ComputeCpuInstanceCreateParams):
        assert "auto_terminate_after_minutes" in params.__optional_keys__
        assert params.__annotations__["auto_terminate_after_minutes"] is int
    schemas = spec()["components"]["schemas"]
    for name in ("ComputeGpuInstanceCreateRequest", "ComputeCpuInstanceCreateRequest"):
        prop = schemas[name]["properties"]["auto_terminate_after_minutes"]
        assert prop["type"] == "integer"
        assert "auto_terminate_after_minutes" not in schemas[name].get("required", [])


# --- auto_terminate_at on every instance answer ----------------------------------------------------------------


@pytest.mark.parametrize("value", [FIXTURE_TERMINATE_AT, None])
@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("compute.instances.retrieve", (INSTANCE_ID,)),
        ("compute.instances.stop", (INSTANCE_ID,)),
        ("compute.instances.start", (INSTANCE_ID,)),
        ("compute.instances.delete", (INSTANCE_ID,)),
    ],
)
def test_an_instance_answer_carries_auto_terminate_at(
    client_kind: str, name: str, args: tuple[str, ...], value: int | None
) -> None:
    _, client = make(client_kind, json_response({**COMPUTE_INSTANCE, "auto_terminate_at": value}))
    instance = invoke(method_of(client, name), *args)
    assert type(instance) is ComputeInstance
    assert instance.auto_terminate_at == value
    assert instance.to_dict()["auto_terminate_at"] == value


def test_a_list_item_carries_auto_terminate_at(client_kind: str) -> None:
    body = compute_list(
        {**COMPUTE_INSTANCE, "id": "fixture_a", "auto_terminate_at": FIXTURE_TERMINATE_AT},
        {**COMPUTE_INSTANCE, "id": "fixture_b", "auto_terminate_at": None},
    )
    _, client = make(client_kind, json_response(body))
    page = invoke(method_of(client, "compute.instances.list"))
    assert type(page) is ComputeInstanceList
    assert [item.auto_terminate_at for item in page.data] == [FIXTURE_TERMINATE_AT, None]


def test_auto_terminate_at_is_a_required_nullable_int_on_both_instance_models() -> None:
    for model in (ComputeInstance, ComputeCreatedInstance):
        field = model.model_fields["auto_terminate_at"]
        assert field.is_required()
        assert field.annotation == (int | None)
    for name in ("ComputeInstance",):
        schema = spec()["components"]["schemas"][name]
        assert "auto_terminate_at" in schema["required"]
        assert schema["properties"]["auto_terminate_at"]["type"] == ["integer", "null"]


def test_an_answer_without_the_field_still_parses(client_kind: str) -> None:
    # An answer that does not carry the field (for example a stored answer of an earlier create) reads as None.
    body = {key: value for key, value in COMPUTE_INSTANCE.items() if key != "auto_terminate_at"}
    _, client = make(client_kind, json_response(body))
    instance = invoke(method_of(client, "compute.instances.retrieve"), INSTANCE_ID)
    assert instance.auto_terminate_at is None
    assert "auto_terminate_at" not in instance.to_dict()


# --- the limits ------------------------------------------------------------------------------------------------


def test_the_limits_carry_the_window_and_the_cap_of_the_key(client_kind: str) -> None:
    body = {
        **COMPUTE_LIMITS,
        "idempotency_window_hours": FIXTURE_WINDOW_HOURS,
        "spending_cap_dzd": FIXTURE_CAP_DZD,
        "spending_cap_used_dzd": FIXTURE_CAP_USED_DZD,
    }
    _, client = make(client_kind, json_response(body))
    limits = invoke(method_of(client, "compute.limits.retrieve"))
    assert type(limits) is ComputeLimits
    assert limits.idempotency_window_hours == FIXTURE_WINDOW_HOURS
    assert type(limits.idempotency_window_hours) is int
    assert limits.spending_cap_dzd == FIXTURE_CAP_DZD
    assert limits.spending_cap_used_dzd == FIXTURE_CAP_USED_DZD
    assert {key: limits.to_dict()[key] for key in NEW_LIMITS} == {key: body[key] for key in NEW_LIMITS}


def test_a_key_without_a_cap_reads_none(client_kind: str) -> None:
    body = {
        **COMPUTE_LIMITS,
        "idempotency_window_hours": FIXTURE_WINDOW_HOURS,
        "spending_cap_dzd": None,
        "spending_cap_used_dzd": None,
    }
    _, client = make(client_kind, json_response(body))
    limits = invoke(method_of(client, "compute.limits.retrieve"))
    assert limits.spending_cap_dzd is None
    assert limits.spending_cap_used_dzd is None


def test_the_new_limits_fields_are_required_as_in_the_spec() -> None:
    schema = spec()["components"]["schemas"]["ComputeLimits"]
    for name in NEW_LIMITS:
        assert name in schema["required"]
        assert ComputeLimits.model_fields[name].is_required()
    assert ComputeLimits.model_fields["idempotency_window_hours"].annotation is int
    assert ComputeLimits.model_fields["spending_cap_dzd"].annotation == (float | None)
    assert ComputeLimits.model_fields["spending_cap_used_dzd"].annotation == (float | None)


# --- the name filter -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("with_response", [False, True])
def test_the_list_sends_the_name_filter(client_kind: str, with_response: bool) -> None:
    api, client = make(client_kind, json_response(compute_list(COMPUTE_INSTANCE)))
    invoke(
        method_of(client, "compute.instances.list", with_response=with_response),
        name="fixture-instance",
        status="running",
    )
    assert parse_qsl(urlsplit(api.calls[0].url).query) == [("status", "running"), ("name", "fixture-instance")]


def test_a_name_with_spaces_is_sent_encoded_and_unchanged(client_kind: str) -> None:
    api, client = make(client_kind, json_response(compute_list()))
    invoke(method_of(client, "compute.instances.list"), name="fixture name/1")
    assert parse_qsl(urlsplit(api.calls[0].url).query) == [("name", "fixture name/1")]


def test_the_list_without_a_name_sends_no_name(client_kind: str) -> None:
    api, client = make(client_kind, json_response(compute_list()))
    invoke(method_of(client, "compute.instances.list"))
    assert urlsplit(api.calls[0].url).query == ""


def test_name_is_a_keyword_of_every_list_method() -> None:
    from devupai.resources.compute import (
        AsyncComputeInstances,
        AsyncComputeInstancesWithResponse,
        ComputeInstances,
        ComputeInstancesWithResponse,
    )

    classes = (ComputeInstances, ComputeInstancesWithResponse, AsyncComputeInstances, AsyncComputeInstancesWithResponse)
    for cls in classes:
        parameter = inspect.signature(cls.list).parameters["name"]
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert parameter.default is None
    names = [p["name"] for p in spec()["paths"]["/v1/compute/instances"]["get"]["parameters"] if "name" in p]
    assert "name" in names


# --- the spending cap error ------------------------------------------------------------------------------------


def cap_message() -> str:
    example = spec()["components"]["examples"]["ComputeErrorSpendingCapReached"]["value"]["error"]
    assert example["code"] == "budget_exhausted"
    message: str = example["message"]
    return message


@pytest.mark.parametrize(
    ("name", "args", "kwargs"),
    [
        ("compute.instances.create", (), CREATE_BODIES["cpu"]),
        ("compute.instances.start", (INSTANCE_ID,), {}),
        ("compute.volumes.create", (), {"name": "fixture-volume", "size_gb": 1, "region": "dc_fixture"}),
    ],
)
def test_budget_exhausted_is_a_payment_required_error_and_is_not_sent_again(
    client_kind: str, fake_clock: Any, name: str, args: tuple[str, ...], kwargs: dict[str, object]
) -> None:
    message = cap_message()
    api, client = make(client_kind, error_response(402, message, code="budget_exhausted"))
    with pytest.raises(PaymentRequiredError) as info:
        invoke(method_of(client, name), *args, **kwargs)
    assert info.value.status == 402
    assert info.value.code == "budget_exhausted"
    assert info.value.message == message
    assert len(api.calls) == 1
    assert fake_clock.sleeps == []


def test_budget_exhausted_is_a_known_code_and_the_table_is_unchanged() -> None:
    assert "budget_exhausted" in ERROR_CODES
    assert len(ERROR_CODES) == 110


def test_a_capped_create_error_carries_its_idempotency_key(client_kind: str) -> None:
    _, client = make(client_kind, error_response(402, cap_message(), code="budget_exhausted"))
    with pytest.raises(PaymentRequiredError) as info:
        invoke(method_of(client, "compute.instances.create"), idempotency_key="fixture-key-1", **CREATE_BODIES["gpu"])
    assert info.value.idempotency_key == "fixture-key-1"


def test_the_volume_fixture_is_untouched() -> None:
    # Volumes gain no field in 1.3.0.
    assert "auto_terminate_at" not in COMPUTE_VOLUME


# --- no promise of "never a second instance" without the time condition ----------------------------------------

_PROMISE = re.compile(r"never (?:creates|makes) a second|never a second|never created twice|starts nothing new", re.I)
_CONDITIONS = ("while the key is kept", "while it is kept")


def _sentences(text: str) -> list[str]:
    """The sentences of a text, with line breaks, indents and comment markers folded into single spaces."""
    flat = " ".join(line.strip().lstrip("#").strip() for line in text.splitlines())
    return [sentence for sentence in re.split(r"(?<=[.!?])\s+", " ".join(flat.split())) if sentence]


def _unconditional(text: str) -> list[str]:
    return [s for s in _sentences(text) if _PROMISE.search(s) and not any(c in s.lower() for c in _CONDITIONS)]


def test_the_scan_finds_an_unconditional_promise() -> None:
    assert _unconditional("Send it again with the same key. It never creates a second instance.") != []
    assert _unconditional("Send it again: while the key is kept, it never creates a second\n# instance.") == []


def test_no_unconditional_promise_in_the_readme_or_the_package() -> None:
    files = [ROOT / "README.md", *sorted((ROOT / "src" / "devupai").rglob("*.py"))]
    hits = [
        f"{path.relative_to(ROOT).as_posix()}: {sentence}"
        for path in files
        for sentence in _unconditional(path.read_text(encoding="utf-8"))
    ]
    assert hits == []
