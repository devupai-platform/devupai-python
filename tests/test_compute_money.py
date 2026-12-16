"""Compute money values (1.2.0): a JSON string stays the exact ``str``; a JSON number is a ``float``. No ``Decimal``.

The ``_dzd`` fields of prices and quotes are numbers; the amounts of charges and usage sums are 6-decimal strings.
"""

from __future__ import annotations

import inspect
import typing
from typing import Any

import pytest
from helpers.mock_transport import COMPUTE_TEST_KEY, MockAPI, json_response, sequence
from helpers.samples import (
    COMPUTE_CHARGE,
    COMPUTE_INSTANCE,
    COMPUTE_INSTANCE_QUOTE,
    COMPUTE_USAGE,
    COMPUTE_VOLUME,
    call_sample,
    compute_list,
)

import devupai.types.compute as compute_types
from devupai.types import DevupModel


def answer(kind: str, name: str, body: dict[str, object]) -> Any:
    api = MockAPI(sequence(json_response(body)))
    return call_sample(api.client(kind, compute_api_key=COMPUTE_TEST_KEY), name)


def compute_models() -> list[type[DevupModel]]:
    return [
        value
        for _, value in inspect.getmembers(compute_types, inspect.isclass)
        if issubclass(value, DevupModel) and value.__module__ == compute_types.__name__
    ]


def money_fields() -> list[tuple[str, str, Any]]:
    return [
        (model.__name__, name, field.annotation)
        for model in compute_models()
        for name, field in model.model_fields.items()
        if name.endswith("_dzd")
    ]


def test_the_money_fields_are_found() -> None:
    names = {f"{model}.{field}" for model, field, _ in money_fields()}
    assert "ComputeCharge.amount_dzd" in names
    assert "ComputeInstancePrice.compute_per_hour_dzd" in names
    assert "ComputeVolume.price_per_month_dzd" in names


@pytest.mark.parametrize(("model", "field", "annotation"), money_fields(), ids=lambda value: str(value))
def test_a_money_field_is_float_or_str(model: str, field: str, annotation: Any) -> None:
    assert "Decimal" not in repr(annotation)
    allowed = {float, str, type(None)}
    assert set(typing.get_args(annotation) or (annotation,)) <= allowed


def test_no_decimal_in_the_module() -> None:
    source = inspect.getsource(compute_types)
    assert "Decimal" not in source
    assert "import decimal" not in source
    assert "from decimal" not in source


def test_charge_amounts_stay_the_exact_text(client_kind: str) -> None:
    body = compute_list({**COMPUTE_CHARGE, "amount_dzd": "1.500000", "compute_dzd": "0.000001"})
    result = answer(client_kind, "compute.instances.charges.list", {**body, "range": {"start_at": 1, "end_at": 2}})
    charge = result.data[0]
    assert charge.amount_dzd == "1.500000"
    assert type(charge.amount_dzd) is str
    assert charge.compute_dzd == "0.000001"
    assert charge.rates.compute_per_hour_dzd == "1.500000"
    assert charge.to_dict()["amount_dzd"] == "1.500000"


def test_usage_sums_stay_the_exact_text(client_kind: str) -> None:
    usage = answer(client_kind, "compute.usage.retrieve", COMPUTE_USAGE)
    assert usage.totals.total_dzd == "1.500000"
    assert usage.buckets[0].credits_dzd == "0.000000"
    assert type(usage.totals.gpu_dzd) is str


def test_a_price_number_is_a_float(client_kind: str) -> None:
    price = {"compute_per_hour_dzd": 2, "running_per_hour_dzd": 2.25, "stopped_per_hour_dzd": 0}
    body = {**COMPUTE_INSTANCE, "price": {**price, "stopped_minimum_applies": False}}
    instance = answer(client_kind, "compute.instances.retrieve", body)
    assert type(instance.price.compute_per_hour_dzd) is float
    assert instance.price.compute_per_hour_dzd == 2.0
    assert instance.price.running_per_hour_dzd == 2.25
    assert type(instance.price.stopped_per_hour_dzd) is float


def test_a_volume_price_is_a_float_or_none(client_kind: str) -> None:
    volume = answer(client_kind, "compute.volumes.retrieve", {**COMPUTE_VOLUME, "price_per_month_dzd": 3})
    assert type(volume.price_per_month_dzd) is float
    assert volume.price_per_hour_dzd is None


def test_a_quote_has_float_prices(client_kind: str) -> None:
    body = {**COMPUTE_INSTANCE_QUOTE, "compute_per_hour_dzd": 1, "first_hour_hold_dzd": 2}
    quote = answer(client_kind, "compute.quotes.create", body)
    values = [(name, value) for name, value in [*quote, *quote.rates] if name.endswith("_dzd") and value is not None]
    assert len(values) == 8
    for name, value in values:
        assert type(value) is float, name
    assert quote.compute_per_hour_dzd == 1.0
