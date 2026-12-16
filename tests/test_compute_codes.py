"""The compute error codes (1.2.0): 34 codes added to ``KnownErrorCode`` and ``ERROR_CODES`` (76 -> 110).

A compute error is raised as the class of its status; its ``code`` is the code the API sent.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, get_args

import pytest
from helpers.mock_transport import COMPUTE_TEST_KEY, MockAPI, error_response, sequence
from helpers.samples import call_sample

from devupai import (
    ERROR_CODES,
    AuthenticationError,
    BadRequestError,
    ConflictError,
    DevupAPIError,
    InternalServerError,
    KnownErrorCode,
    NotFoundError,
    PaymentRequiredError,
    PermissionDeniedError,
    RateLimitError,
)

SPEC_TEXT = (Path(__file__).resolve().parent.parent / "openapi" / "devupai-v1.yaml").read_text(encoding="utf-8")

COMPUTE_CODES = (
    "compute_access_restricted",
    "compute_consent_required",
    "compute_instance_limit_reached",
    "compute_key_required",
    "compute_scope_insufficient",
    "compute_temporarily_unavailable",
    "compute_top_up_required",
    "compute_usage_unavailable",
    "compute_volume_limit_reached",
    "credential_not_available",
    "duplicate_request",
    "forbidden_origin",
    "idempotency_key_required",
    "idempotency_key_reused",
    "instance_terminated",
    "insufficient_capacity",
    "invalid_cursor",
    "invalid_date_range",
    "invalid_flavor",
    "invalid_gpu",
    "invalid_instance_state",
    "invalid_request",
    "invalid_ssh_public_key",
    "invalid_template",
    "invalid_template_input",
    "invalid_vcpu_count",
    "method_not_allowed",
    "network_volume_in_use",
    "network_volume_not_found",
    "not_found",
    "out_of_stock",
    "template_gpu_count",
    "template_not_compatible",
    "validation_error",
)


def test_the_literal_and_the_tuple_hold_the_same_codes() -> None:
    literal = get_args(KnownErrorCode)
    assert len(literal) == len(set(literal)) == 110
    assert len(ERROR_CODES) == len(set(ERROR_CODES)) == 110
    assert set(literal) == set(ERROR_CODES)
    assert tuple(literal) == ERROR_CODES


def test_the_34_compute_codes_close_the_tuple() -> None:
    assert len(COMPUTE_CODES) == len(set(COMPUTE_CODES)) == 34
    assert ERROR_CODES[-34:] == COMPUTE_CODES
    assert not set(COMPUTE_CODES) & set(ERROR_CODES[:-34])


@pytest.mark.parametrize("code", ["forbidden", "conflict"])
def test_generic_names_are_not_codes(code: str) -> None:
    assert code not in ERROR_CODES


@pytest.mark.parametrize("code", COMPUTE_CODES)
def test_every_compute_code_is_in_the_spec(code: str) -> None:
    assert code in SPEC_TEXT


@pytest.mark.parametrize(
    ("status", "code", "error_type", "name"),
    [
        (400, "invalid_template_input", BadRequestError, "compute.instances.create"),
        (401, "compute_key_required", AuthenticationError, "compute.instances.list"),
        (402, "compute_top_up_required", PaymentRequiredError, "compute.instances.create"),
        (402, "compute_top_up_required", PaymentRequiredError, "compute.instances.start"),
        (403, "compute_scope_insufficient", PermissionDeniedError, "compute.volumes.list"),
        (404, "network_volume_not_found", NotFoundError, "compute.volumes.retrieve"),
        (409, "duplicate_request", ConflictError, "compute.volumes.create"),
        (409, "invalid_instance_state", ConflictError, "compute.instances.stop"),
        (409, "network_volume_in_use", ConflictError, "compute.volumes.delete"),
        (429, "compute_instance_limit_reached", RateLimitError, "compute.quotes.create"),
        (503, "out_of_stock", InternalServerError, "compute.instances.delete"),
    ],
)
def test_a_compute_error_is_raised_as_the_class_of_its_status(
    client_kind: str, status: int, code: str, error_type: type[DevupAPIError], name: str
) -> None:
    api = MockAPI(sequence(error_response(status, "fixture message", code=code)))
    client: Any = api.client(client_kind, compute_api_key=COMPUTE_TEST_KEY, max_retries=0)
    with pytest.raises(DevupAPIError) as info:
        call_sample(client, name)
    assert type(info.value) is error_type
    assert info.value.status == status
    assert info.value.code == code
    assert code in ERROR_CODES


def test_a_code_added_later_is_kept_as_text(client_kind: str) -> None:
    api = MockAPI(sequence(error_response(400, code="fixture_new_code")))
    client: Any = api.client(client_kind, compute_api_key=COMPUTE_TEST_KEY)
    with pytest.raises(BadRequestError) as info:
        call_sample(client, "compute.instances.list")
    assert info.value.code == "fixture_new_code"
