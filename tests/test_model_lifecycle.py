"""``ModelObject.lifecycle``: the retirement schedule of a model, present only when one is set."""

from __future__ import annotations

from helpers.mock_transport import MODEL_A, MockAPI, json_response, sequence
from helpers.samples import MODEL_OBJECT, invoke, method_of

import devupai.types as types_module
from devupai.types import ModelObject, ModelObjectLifecycle
from devupai.types._base import parse_model

SUNSET = "2027-01-31T00:00:00Z"
LIFECYCLE: dict[str, object] = {"status": "deprecated", "sunset_at": SUNSET}

#: A body that validates in full, so the tests below see the validated model and not the lenient fallback.
VALID_MODEL: dict[str, object] = {
    **MODEL_OBJECT,
    "supports": {
        "tools": True,
        "vision": False,
        "reasoning": False,
        "structured_output": True,
        "audio_input": False,
        "video_input": False,
        "reasoning_can_be_disabled": False,
        "pdf_input": False,
    },
}


def test_a_scheduled_retirement_is_parsed() -> None:
    model = ModelObject.model_validate({**VALID_MODEL, "lifecycle": LIFECYCLE})
    assert isinstance(model.lifecycle, ModelObjectLifecycle)
    assert model.lifecycle.status == "deprecated"
    assert model.lifecycle.sunset_at == SUNSET
    assert model.to_dict()["lifecycle"] == LIFECYCLE


def test_an_active_model_has_no_lifecycle() -> None:
    model = ModelObject.model_validate(VALID_MODEL)
    assert model.lifecycle is None
    assert "lifecycle" not in model.to_dict()


def test_a_null_lifecycle_reads_as_none() -> None:
    model = ModelObject.model_validate({**VALID_MODEL, "lifecycle": None})
    assert model.lifecycle is None


def test_a_new_status_value_is_kept() -> None:
    model = ModelObject.model_validate({**VALID_MODEL, "lifecycle": {"status": "retiring", "sunset_at": SUNSET}})
    assert model.lifecycle is not None
    assert model.lifecycle.status == "retiring"


def test_the_lenient_parser_builds_the_lifecycle_too() -> None:
    # MODEL_OBJECT alone does not validate in full (its ``supports`` is partial), so this takes the lenient path.
    model = parse_model(ModelObject, {**MODEL_OBJECT, "lifecycle": LIFECYCLE})
    assert isinstance(model.lifecycle, ModelObjectLifecycle)
    assert model.lifecycle.sunset_at == SUNSET


def test_models_retrieve_returns_the_lifecycle(client_kind: str) -> None:
    api = MockAPI(sequence(json_response({**VALID_MODEL, "lifecycle": LIFECYCLE})))
    client = api.client(client_kind)
    model = invoke(method_of(client, "models.retrieve"), MODEL_A)
    assert isinstance(model, ModelObject)
    assert isinstance(model.lifecycle, ModelObjectLifecycle)
    assert model.lifecycle.status == "deprecated"
    assert model.lifecycle.sunset_at == SUNSET


def test_the_lifecycle_type_is_exported() -> None:
    assert "ModelObjectLifecycle" in types_module.__all__
    assert types_module.ModelObjectLifecycle is ModelObjectLifecycle
