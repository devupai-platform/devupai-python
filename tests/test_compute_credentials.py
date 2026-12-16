"""Instance credentials keep their secret out of ``repr()`` and ``str()`` (1.2.0).

``ComputeInstanceCredential`` (``instances.credentials.retrieve()``) and ``ComputeCreatedInstanceCredential`` (the
``credential`` of ``instances.create()``) show ``secret`` as ``'***'``. The attribute, ``model_dump()`` and
``to_dict()`` give the value. A ``None`` secret is shown as ``None``.
"""

from __future__ import annotations

from typing import Any

import pytest
from helpers.mock_transport import COMPUTE_TEST_KEY, MockAPI, json_response, sequence
from helpers.samples import (
    COMPUTE_CREATED_INSTANCE,
    COMPUTE_CREDENTIAL,
    FIXTURE_SECRET,
    INSTANCE_ID,
    call_sample,
)

from devupai.types import (
    ComputeCreatedInstance,
    ComputeCreatedInstanceCredential,
    ComputeInstance,
    ComputeInstanceCredential,
)


def make(kind: str, body: dict[str, object]) -> Any:
    api = MockAPI(sequence(json_response(body)))
    return api.client(kind, compute_api_key=COMPUTE_TEST_KEY)


def assert_masked(text: str) -> None:
    assert FIXTURE_SECRET not in text
    assert "secret='***'" in text


def test_a_retrieved_credential_masks_the_secret(client_kind: str) -> None:
    credential = call_sample(make(client_kind, COMPUTE_CREDENTIAL), "compute.instances.credentials.retrieve")
    assert type(credential) is ComputeInstanceCredential
    assert_masked(repr(credential))
    assert_masked(str(credential))
    assert_masked(f"{credential!r}")
    assert_masked(repr([credential]))
    assert credential.secret == FIXTURE_SECRET
    assert credential.model_dump()["secret"] == FIXTURE_SECRET
    assert credential.to_dict()["secret"] == FIXTURE_SECRET
    assert FIXTURE_SECRET in credential.model_dump_json()
    assert credential.instance_id == INSTANCE_ID


def test_the_whole_answer_masks_the_secret(client_kind: str) -> None:
    client = make(client_kind, COMPUTE_CREDENTIAL)
    result = call_sample(client, "compute.instances.credentials.retrieve", with_response=True)
    assert FIXTURE_SECRET not in repr(result)
    assert result.data.secret == FIXTURE_SECRET


def test_a_created_instance_masks_its_credential(client_kind: str) -> None:
    instance = call_sample(make(client_kind, COMPUTE_CREATED_INSTANCE), "compute.instances.create")
    assert type(instance) is ComputeCreatedInstance
    assert type(instance.credential) is ComputeCreatedInstanceCredential
    assert_masked(repr(instance))
    assert_masked(str(instance))
    assert_masked(repr(instance.credential))
    assert instance.credential.secret == FIXTURE_SECRET
    assert instance.model_dump()["credential"]["secret"] == FIXTURE_SECRET
    credential = instance.to_dict()["credential"]
    assert isinstance(credential, dict)
    assert credential["secret"] == FIXTURE_SECRET


@pytest.mark.parametrize(
    "body", [{"kind": "jupyter", "login": None, "secret": None}, {"kind": "jupyter", "login": None}]
)
def test_a_missing_secret_is_shown_as_none(body: dict[str, object]) -> None:
    credential = ComputeCreatedInstanceCredential.model_validate(body)
    assert credential.secret is None
    assert "secret=None" in repr(credential)
    assert "***" not in repr(credential)


def test_the_other_fields_are_shown() -> None:
    credential = ComputeInstanceCredential.model_validate({**COMPUTE_CREDENTIAL, "login": "fixture-login"})
    text = repr(credential)
    assert "login='fixture-login'" in text
    assert "kind='jupyter'" in text
    assert f"instance_id='{INSTANCE_ID}'" in text


def test_a_listed_instance_has_no_secret_field() -> None:
    instance = ComputeInstance.model_validate(COMPUTE_CREATED_INSTANCE | {"credential": {"kind": "jupyter"}})
    assert instance.credential is not None
    assert "secret" not in type(instance.credential).model_fields


def test_a_new_credential_field_is_kept_and_shown() -> None:
    credential = ComputeInstanceCredential.model_validate({**COMPUTE_CREDENTIAL, "fixture_new_field": "shown"})
    assert "fixture_new_field='shown'" in repr(credential)
    assert_masked(repr(credential))
