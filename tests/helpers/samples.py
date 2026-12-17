"""One sample call per public API method of the client (contract §6).

Each entry gives minimal arguments with synthetic ids, the request the SDK is expected to send (HTTP method, the URL
path after the host exactly as sent, the query of an absolute URL, the multipart parts of a form, whether the key is
sent), and a minimal answer that is valid for the return type: a JSON body, or the bytes of a file for a method that
returns a ``BinaryResponse``. Every method sends a request in this build; none is a placeholder any more (P3
contract §6).

This module never imports ``devupai`` at module level: the tests that use it are collected even when the package is
incomplete.
"""

from __future__ import annotations

import importlib
import inspect
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import anyio
import httpx

from helpers.mock_transport import MODEL_A, REQ_ID, RecordedRequest, json_response

#: Scheme and host of ``helpers.mock_transport.BASE``; a full request URL is ``ORIGIN + Sample.path``.
ORIGIN = "https://api.example.test"

#: The bytes of the file a binary sample answers with, and their content type.
BINARY_CONTENT = b"\x89PNG\r\n\x1a\nfixture-bytes"
BINARY_CONTENT_TYPE = "image/png"

#: The content type of a file part sent without one.
OCTET_STREAM = "application/octet-stream"


@dataclass(frozen=True)
class Part:
    """One part of a ``multipart/form-data`` body: a text part has no filename and no content type."""

    name: str
    filename: str | None
    content_type: str | None
    content: bytes


def text_part(name: str, value: str) -> Part:
    """A text part."""
    return Part(name, None, None, value.encode("utf-8"))


def file_part(name: str, content: bytes, filename: str = "upload", content_type: str = OCTET_STREAM) -> Part:
    """A file part (default filename ``upload``, decision Q19)."""
    return Part(name, filename, content_type, content)


@dataclass(frozen=True)
class Sample:
    """One sample call of an API method and the request it sends."""

    args: tuple[object, ...]
    kwargs: dict[str, object]
    http_method: str
    path: str  # as sent: the URL path after the host, e.g. "/v1/models/fixture%2Fmodel-a", "/health"
    response: object  # a minimal JSON body valid for the return model, or the file bytes when ``binary``
    query: str = ""  # the query sent, without "?" (an absolute URL given whole)
    binary: bool = False  # the method returns a ``BinaryResponse`` (``kind="raw"``)
    form: tuple[Part, ...] | None = None  # the multipart parts sent, in order (``None``: JSON or no body)
    auth: bool = True  # the key is sent


_BILLING: dict[str, object] = {"cost_dzd": 1.5, "balance_dzd": 98.5}

MODEL_OBJECT: dict[str, object] = {
    "id": MODEL_A,
    "object": "model",
    "name": "Fixture Model A",
    "created": 1,
    "owned_by": "fixture",
    "type": "chat",
    "context_window": None,
    "is_replaced": False,
    "pricing": {"unit": "1M tokens", "currency": "DZD", "input": 1.0},
    "supports": {"tools": True},
}

IMAGE_RESPONSE: dict[str, object] = {
    "data": [{"url": "https://cdn.example.test/fixture.png"}],
    "_devup": _BILLING,
}

VIDEO_RESPONSE: dict[str, object] = {"data": [{"url": "https://cdn.example.test/fixture.mp4"}], "_devup": _BILLING}

SAMPLES: dict[str, Sample] = {
    "chat.completions.create": Sample(
        args=(),
        kwargs={"model": MODEL_A, "messages": [{"role": "user", "content": "Hello"}]},
        http_method="POST",
        path="/v1/chat/completions",
        response={
            "id": "chatcmpl-fixture",
            "object": "chat.completion",
            "created": 1,
            "model": MODEL_A,
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "Hello back"}, "finish_reason": "stop"}
            ],
            "_devup": _BILLING,
        },
    ),
    "chat.completions.count_tokens": Sample(
        args=(),
        kwargs={"model": MODEL_A, "messages": [{"role": "user", "content": "Hello"}]},
        http_method="POST",
        path="/v1/chat/completions/count_tokens",
        response={
            "object": "chat.completion.token_count",
            "model": MODEL_A,
            "input_tokens": 5,
            "input_tokens_estimated": True,
            "estimate": {"input_cost_dzd": 0.01, "max_cost_dzd": 0.25, "max_output_tokens": 4096},
            "notices": [],
        },
    ),
    "responses.create": Sample(
        args=(),
        kwargs={"model": MODEL_A, "input": "Hello"},
        http_method="POST",
        path="/v1/responses",
        response={
            "id": "resp_fixture",
            "object": "response",
            "created_at": 1,
            "model": MODEL_A,
            "status": "completed",
            "output": [],
        },
    ),
    "models.list": Sample(
        args=(),
        kwargs={},
        http_method="GET",
        path="/v1/models",
        response={"object": "list", "data": [MODEL_OBJECT]},
    ),
    "models.retrieve": Sample(
        args=(MODEL_A,),
        kwargs={},
        http_method="GET",
        path="/v1/models/fixture%2Fmodel-a",
        response=MODEL_OBJECT,
    ),
    "images.generate": Sample(
        args=(),
        kwargs={"model": MODEL_A, "prompt": "A red square"},
        http_method="POST",
        path="/v1/images/generations",
        response=IMAGE_RESPONSE,
    ),
    "images.edit": Sample(
        args=(),
        kwargs={"model": MODEL_A, "prompt": "Make it blue", "image": "https://cdn.example.test/input.png"},
        http_method="POST",
        path="/v1/images/edits",
        response=IMAGE_RESPONSE,
    ),
    "images.download": Sample(
        # An absolute URL with the same origin as the base URL (Node's rule): sent byte-exact, without the key.
        args=("https://api.example.test/v1/images/proxy?url=https%3A%2F%2Fcdn.example.test%2Ffixture.png",),
        kwargs={},
        http_method="GET",
        path="/v1/images/proxy",
        query="url=https%3A%2F%2Fcdn.example.test%2Ffixture.png",
        response=BINARY_CONTENT,
        binary=True,
        auth=False,
    ),
    "embeddings.create": Sample(
        args=(),
        kwargs={"model": MODEL_A, "input": "Hello"},
        http_method="POST",
        path="/v1/embeddings",
        response={
            "object": "list",
            "data": [{"object": "embedding", "index": 0, "embedding": [0.0, 1.0]}],
            "model": MODEL_A,
        },
    ),
    "rerank.create": Sample(
        args=(),
        kwargs={"model": MODEL_A, "query": "fruit", "documents": ["apple", "stone"]},
        http_method="POST",
        path="/v1/rerank",
        response={
            "object": "list",
            "model": MODEL_A,
            "results": [{"index": 0, "relevance_score": 0.5}],
            "_devup": _BILLING,
        },
    ),
    "audio.speech.create": Sample(
        args=(),
        kwargs={"model": MODEL_A, "input": "Hello"},
        http_method="POST",
        path="/v1/audio/speech",
        response={"url": "https://cdn.example.test/fixture.mp3", "_devup": _BILLING},
    ),
    "audio.transcriptions.create": Sample(
        args=(),
        # Given model first: the parts still follow Node's order, file first.
        kwargs={"model": MODEL_A, "file": b"\x00\x01"},
        http_method="POST",
        path="/v1/audio/transcriptions",
        response={"text": "Hello", "_devup": _BILLING},
        form=(file_part("file", b"\x00\x01"), text_part("model", MODEL_A)),
    ),
    "audio.upload_reference": Sample(
        args=(),
        kwargs={"file": b"\x00\x01"},
        http_method="POST",
        path="/v1/audio/upload-reference",
        response={
            "url": "https://cdn.example.test/ref.wav",
            "expires_at": "2026-12-08T18:00:00Z",
            "size_bytes": 2,
            "content_type": "audio/wav",
        },
        form=(file_part("file", b"\x00\x01"),),
    ),
    "video.generations.create": Sample(
        args=(),
        kwargs={"model": MODEL_A, "prompt": "A slow pan"},
        http_method="POST",
        path="/v1/video/generations",
        response=VIDEO_RESPONSE,
    ),
    "video.edits.create": Sample(
        args=(),
        # Given model first: the parts still follow Node's fixed list, video first.
        kwargs={"model": MODEL_A, "video": b"\x00\x01"},
        http_method="POST",
        path="/v1/video/generations",
        response=VIDEO_RESPONSE,
        form=(file_part("video", b"\x00\x01"), text_part("model", MODEL_A)),
    ),
    "inference.run": Sample(
        args=("/fixture/model-a", {"inputs": "hello"}),
        kwargs={},
        http_method="POST",
        path="/v1/inference/fixture%2Fmodel-a",
        response={"ok": True},
    ),
    "balance.retrieve": Sample(
        args=(),
        kwargs={},
        http_method="GET",
        path="/v1/user/balance",
        response={"balance_dzd": 10.5},
    ),
    "me.retrieve": Sample(
        args=(),
        kwargs={},
        http_method="GET",
        path="/v1/me",
        response={
            "object": "account_profile",
            "display_name": "Fixture Name",
            "initial": "F",
            "email_hint": None,
            "avatar": None,
        },
    ),
    "me.avatar": Sample(
        args=(),
        kwargs={},
        http_method="GET",
        path="/v1/me/avatar",
        response=BINARY_CONTENT,
        binary=True,
    ),
    "health.check": Sample(
        args=(),
        kwargs={},
        http_method="GET",
        path="/health",
        response={"status": "ok"},
        auth=False,
    ),
}

#: The 11 billed POST methods of contract §3.3.
BILLED_POST_METHODS: frozenset[str] = frozenset(
    {
        "chat.completions.create",
        "responses.create",
        "images.generate",
        "images.edit",
        "embeddings.create",
        "rerank.create",
        "audio.speech.create",
        "audio.transcriptions.create",
        "video.generations.create",
        "video.edits.create",
        "inference.run",
    }
)

#: The 2 non-billed POST methods added in v1.1.0 (spec 1.7.0).
NON_BILLED_POST_METHODS: frozenset[str] = frozenset(
    {
        "chat.completions.count_tokens",
        "audio.upload_reference",
    }
)

#: The 7 GET methods of contract §3.3.
GET_METHODS: frozenset[str] = frozenset(
    {
        "models.list",
        "models.retrieve",
        "images.download",
        "balance.retrieve",
        "me.retrieve",
        "me.avatar",
        "health.check",
    }
)

#: The methods that send a request in this build: all of them (P3 removed the placeholders).
IMPLEMENTED: tuple[str, ...] = tuple(SAMPLES)

# --- compute (1.2.0) ------------------------------------------------------------------------------------------------
# Kept apart from ``SAMPLES``: those send the API key, these send the compute API key (``COMPUTE_TEST_KEY``), and the
# tests of the model methods pin ``SAMPLES`` to the model methods. Every value is an obvious fixture.

#: Synthetic compute ids.
INSTANCE_ID = "gpu_fixture0001"
VOLUME_ID = "vol_fixture0001"

COMPUTE_LIST_BASE: dict[str, object] = {"object": "list", "has_more": False, "first_id": None, "last_id": None}

COMPUTE_GPU_TYPE: dict[str, object] = {
    "id": "fixture-gpu",
    "object": "compute.gpu_type",
    "name": "Fixture GPU",
    "category": "fixture",
    "vram_gb": 1,
    "max_gpu_count": 1,
    "availability": "high",
    "offered": True,
    "countries": ["ZZ"],
    "price_per_hour_dzd": 1.5,
}

COMPUTE_CPU_TYPE: dict[str, object] = {
    "id": "fixture-cpu",
    "object": "compute.cpu_type",
    "name": "Fixture CPU",
    "category": "fixture",
    "memory_gb_per_vcpu": 1.0,
    "vcpu_min": 1,
    "vcpu_max": 2,
    "price_per_vcpu_hour_dzd": 1.5,
    "sizes": [{"vcpu_count": 1, "memory_gb": 1.0, "price_per_hour_dzd": 1.5}],
    "availability": "low",
    "offered": True,
    "countries": ["ZZ"],
}

COMPUTE_REGION: dict[str, object] = {
    "id": "dc_fixture",
    "object": "compute.region",
    "name": "Fixture Region",
    "country": "ZZ",
    "volume_types": ["standard"],
    "s3_compatible": False,
}

COMPUTE_TEMPLATE: dict[str, object] = {
    "id": "fixture-template",
    "object": "compute.template",
    "type": "gpu",
    "name": "Fixture Template",
    "category": "fixture",
    "author": "fixture",
    "logo_url": "https://cdn.example.test/logo.png",
    "source": "devup",
    "ssh": True,
    "jupyter": False,
    "web": False,
}

COMPUTE_INSTANCE_QUOTE: dict[str, object] = {
    "object": "compute.quote",
    "type": "gpu",
    "gpu_type": "fixture-gpu",
    "gpu_count": 1,
    "container_disk_gb": 1,
    "compute_per_hour_dzd": 1.5,
    "running_disk_per_hour_dzd": 0.5,
    "running_per_hour_dzd": 2.0,
    "stopped_per_hour_dzd": 0.5,
    "first_hour_hold_dzd": 2.0,
    "rates": {
        "disk_running_per_gb_month_dzd": 1.5,
        "disk_stopped_per_gb_month_dzd": 1.5,
        "volume_standard_per_gb_month_dzd": 1.5,
        "volume_large_per_gb_month_dzd": None,
        "volume_large_min_gb": 1,
    },
}

COMPUTE_VOLUME_QUOTE: dict[str, object] = {
    "object": "compute.quote",
    "type": "volume",
    "size_gb": 1,
    "volume_type": "standard",
    "per_month_dzd": 1.5,
    "per_gb_month_dzd": 1.5,
    "large_tier": None,
}

COMPUTE_LIMITS: dict[str, object] = {
    "object": "compute.limits",
    "max_live_instances": None,
    "live_instances": 0,
    "max_network_volumes": None,
    "network_volumes": 0,
    "consent": {"accepted": True, "version": None, "countries": ["ZZ"]},
    "top_up_ready": True,
    "access_restricted": False,
    "balance_dzd": 10.5,
    "ssh_key_set": False,
    "idempotency_window_hours": 1,
    "spending_cap_dzd": None,
    "spending_cap_used_dzd": None,
}

_USAGE_SUMS: dict[str, object] = {
    "gpu_dzd": "1.500000",
    "cpu_dzd": "0.000000",
    "volume_dzd": "0.000000",
    "credits_dzd": "0.000000",
    "total_dzd": "1.500000",
    "gpu_running_seconds": 1,
    "cpu_running_seconds": 0,
    "stopped_seconds": 0,
}

COMPUTE_USAGE: dict[str, object] = {
    "object": "compute.usage_totals",
    "granularity": "day",
    "range": {"start_at": 1, "end_at": 2},
    "buckets": [{**_USAGE_SUMS, "date": "fixture-day"}],
    "totals": _USAGE_SUMS,
}

COMPUTE_INSTANCE: dict[str, object] = {
    "id": INSTANCE_ID,
    "object": "compute.instance",
    "type": "gpu",
    "name": "fixture-instance",
    "status": "running",
    "gpu_type": "fixture-gpu",
    "gpu_count": 1,
    "cpu_type": None,
    "vcpu_count": None,
    "memory_gb": None,
    "container_disk_gb": 1,
    "volume_disk_gb": 0,
    "network_volume": None,
    "region": None,
    "template": {"id": "fixture-template", "name": "Fixture Template", "model": None},
    "access": {"ssh": True, "jupyter": False, "web": False},
    "credential": {"kind": "jupyter"},
    "connection": None,
    "web_url": None,
    "web_ready": False,
    "price": {
        "compute_per_hour_dzd": 1.5,
        "running_per_hour_dzd": 2.0,
        "stopped_per_hour_dzd": 0.5,
        "stopped_minimum_applies": False,
    },
    "hf_token_set": None,
    "created_at": 1,
    "started_at": 1,
    "ended_at": None,
    "auto_terminate_at": None,
}

#: The obviously fake secret of the credential fixtures.
FIXTURE_SECRET = "fixture-secret-value"

COMPUTE_CREATED_INSTANCE: dict[str, object] = {
    **COMPUTE_INSTANCE,
    "status": "pending",
    "credential": {"kind": "jupyter", "login": None, "secret": FIXTURE_SECRET},
}

COMPUTE_CREDENTIAL: dict[str, object] = {
    "object": "compute.instance_credential",
    "instance_id": INSTANCE_ID,
    "kind": "jupyter",
    "login": None,
    "secret": FIXTURE_SECRET,
}

COMPUTE_CHARGE: dict[str, object] = {
    "id": "chg_fixture0001",
    "object": "compute.usage_charge",
    "type": "charge",
    "billed_status": "running",
    "period_start_at": 1,
    "period_end_at": 2,
    "seconds": 1,
    "amount_dzd": "1.500000",
    "compute_dzd": "1.000000",
    "disk_dzd": "0.500000",
    "stopped_minimum_applied": False,
    "rates": {"compute_per_hour_dzd": "1.500000", "container_disk_gb": 1, "volume_disk_gb": 0},
    "trigger": "fixture",
}

COMPUTE_LOAD: dict[str, object] = {
    "object": "compute.load_series",
    "instance_id": INSTANCE_ID,
    "resolution": "5m",
    "gpu_count": 1,
    "points": [
        {
            "at": 1,
            "cpu": {"avg": 1, "max": 2},
            "memory": {"avg": 1, "max": 2},
            "gpus": [{"util": {"avg": 1, "max": 2}, "memory": {"avg": None, "max": None}}],
            "samples": 1,
        }
    ],
    "range": {"start_at": 1, "end_at": 2},
    "samples_since_at": None,
}

COMPUTE_VOLUME: dict[str, object] = {
    "id": VOLUME_ID,
    "object": "compute.volume",
    "name": "fixture-volume",
    "size_gb": 1,
    "type": "standard",
    "region": {"id": "dc_fixture", "name": "Fixture Region", "country": "ZZ"},
    "price_per_month_dzd": 1.5,
    "price_per_hour_dzd": None,
    "in_use": False,
    "created_at": 1,
}


def compute_list(*items: dict[str, object], **extra: object) -> dict[str, object]:
    """A compute list body holding ``items`` (``first_id`` and ``last_id`` from the items that have an ``id``)."""
    ids = [item["id"] for item in items if "id" in item]
    return {
        **COMPUTE_LIST_BASE,
        "data": list(items),
        "first_id": ids[0] if ids else None,
        "last_id": ids[-1] if ids else None,
        **extra,
    }


_INSTANCE_PATH = f"/v1/compute/instances/{INSTANCE_ID}"
_VOLUME_PATH = f"/v1/compute/volumes/{VOLUME_ID}"

COMPUTE_SAMPLES: dict[str, Sample] = {
    "compute.gpu_types.list": Sample((), {}, "GET", "/v1/compute/gpu-types", compute_list(COMPUTE_GPU_TYPE)),
    "compute.cpu_types.list": Sample((), {}, "GET", "/v1/compute/cpu-types", compute_list(COMPUTE_CPU_TYPE)),
    "compute.regions.list": Sample((), {}, "GET", "/v1/compute/regions", compute_list(COMPUTE_REGION)),
    "compute.templates.list": Sample((), {}, "GET", "/v1/compute/templates", compute_list(COMPUTE_TEMPLATE)),
    "compute.quotes.create": Sample(
        (),
        {"type": "gpu", "gpu_type": "fixture-gpu", "container_disk_gb": 1},
        "POST",
        "/v1/compute/quotes",
        COMPUTE_INSTANCE_QUOTE,
    ),
    "compute.limits.retrieve": Sample((), {}, "GET", "/v1/compute/limits", COMPUTE_LIMITS),
    "compute.usage.retrieve": Sample((), {}, "GET", "/v1/compute/usage", COMPUTE_USAGE),
    "compute.instances.create": Sample(
        (),
        {"type": "gpu", "gpu_type": "fixture-gpu", "template": "fixture-template"},
        "POST",
        "/v1/compute/instances",
        COMPUTE_CREATED_INSTANCE,
    ),
    "compute.instances.list": Sample((), {}, "GET", "/v1/compute/instances", compute_list(COMPUTE_INSTANCE)),
    "compute.instances.retrieve": Sample((INSTANCE_ID,), {}, "GET", _INSTANCE_PATH, COMPUTE_INSTANCE),
    "compute.instances.stop": Sample(
        (INSTANCE_ID,), {}, "POST", f"{_INSTANCE_PATH}/stop", {**COMPUTE_INSTANCE, "status": "stopping"}
    ),
    "compute.instances.start": Sample(
        (INSTANCE_ID,), {}, "POST", f"{_INSTANCE_PATH}/start", {**COMPUTE_INSTANCE, "status": "pending"}
    ),
    "compute.instances.delete": Sample(
        (INSTANCE_ID,), {}, "DELETE", _INSTANCE_PATH, {**COMPUTE_INSTANCE, "status": "terminating"}
    ),
    "compute.instances.credentials.retrieve": Sample(
        (INSTANCE_ID,), {}, "GET", f"{_INSTANCE_PATH}/credentials", COMPUTE_CREDENTIAL
    ),
    "compute.instances.charges.list": Sample(
        (INSTANCE_ID,),
        {},
        "GET",
        f"{_INSTANCE_PATH}/charges",
        compute_list(COMPUTE_CHARGE, range={"start_at": 1, "end_at": 2}),
    ),
    "compute.instances.load.retrieve": Sample((INSTANCE_ID,), {}, "GET", f"{_INSTANCE_PATH}/load", COMPUTE_LOAD),
    "compute.volumes.create": Sample(
        (),
        {"name": "fixture-volume", "size_gb": 1, "region": "dc_fixture"},
        "POST",
        "/v1/compute/volumes",
        COMPUTE_VOLUME,
    ),
    "compute.volumes.list": Sample((), {}, "GET", "/v1/compute/volumes", compute_list(COMPUTE_VOLUME)),
    "compute.volumes.retrieve": Sample((VOLUME_ID,), {}, "GET", _VOLUME_PATH, COMPUTE_VOLUME),
    "compute.volumes.delete": Sample(
        (VOLUME_ID,), {}, "DELETE", _VOLUME_PATH, {"id": VOLUME_ID, "object": "compute.volume", "deleted": True}
    ),
}

#: The 2 billed compute POSTs (creates): ``BILLED_POST_RETRY``, an ``Idempotency-Key`` on every attempt.
COMPUTE_BILLED_POST_METHODS: frozenset[str] = frozenset({"compute.instances.create", "compute.volumes.create"})

#: The 3 non-billed compute POSTs.
COMPUTE_NON_BILLED_POST_METHODS: frozenset[str] = frozenset(
    {"compute.quotes.create", "compute.instances.stop", "compute.instances.start"}
)

#: The 2 compute DELETEs.
COMPUTE_DELETE_METHODS: frozenset[str] = frozenset({"compute.instances.delete", "compute.volumes.delete"})

#: The 13 compute GETs.
COMPUTE_GET_METHODS: frozenset[str] = frozenset(
    name for name, sample in COMPUTE_SAMPLES.items() if sample.http_method == "GET"
)

#: The compute methods with ``NON_IDEMPOTENT_POST_RETRY``: stop, start and both deletes.
COMPUTE_NON_IDEMPOTENT_METHODS: frozenset[str] = frozenset(
    {"compute.instances.stop", "compute.instances.start"} | COMPUTE_DELETE_METHODS
)

#: The compute methods, in sample order.
COMPUTE_IMPLEMENTED: tuple[str, ...] = tuple(COMPUTE_SAMPLES)

#: Every sample: the model methods, then the compute methods.
ALL_SAMPLES: dict[str, Sample] = {**SAMPLES, **COMPUTE_SAMPLES}

#: The compute return types, by their name in ``devupai.types``.
COMPUTE_RETURNS: dict[str, str] = {
    "compute.gpu_types.list": "ComputeGpuTypeList",
    "compute.cpu_types.list": "ComputeCpuTypeList",
    "compute.regions.list": "ComputeRegionList",
    "compute.templates.list": "ComputeTemplateList",
    "compute.quotes.create": "ComputeInstanceQuote",
    "compute.limits.retrieve": "ComputeLimits",
    "compute.usage.retrieve": "ComputeUsageTotals",
    "compute.instances.create": "ComputeCreatedInstance",
    "compute.instances.list": "ComputeInstanceList",
    "compute.instances.retrieve": "ComputeInstance",
    "compute.instances.stop": "ComputeInstance",
    "compute.instances.start": "ComputeInstance",
    "compute.instances.delete": "ComputeInstance",
    "compute.instances.credentials.retrieve": "ComputeInstanceCredential",
    "compute.instances.charges.list": "ComputeChargeList",
    "compute.instances.load.retrieve": "ComputeLoadSeries",
    "compute.volumes.create": "ComputeVolume",
    "compute.volumes.list": "ComputeVolumeList",
    "compute.volumes.retrieve": "ComputeVolume",
    "compute.volumes.delete": "ComputeVolumeDeleted",
}

#: The return type of each method, by its name in ``devupai.types`` or ``devupai`` (``None``: plain parsed JSON).
#: ``BinaryResponse`` is ``AsyncBinaryResponse`` on the async client (see :func:`return_type`).
RETURNS: dict[str, str | None] = {
    "chat.completions.create": "ChatCompletion",
    "chat.completions.count_tokens": "ChatCompletionTokenCountResponse",
    "responses.create": "ResponseObject",
    "models.list": "ModelListResponse",
    "models.retrieve": "ModelObject",
    "images.generate": "ImageGenerateResponse",
    "images.edit": "ImageGenerateResponse",
    "images.download": "BinaryResponse",
    "embeddings.create": "EmbeddingCreateResponse",
    "rerank.create": "RerankCreateResponse",
    "audio.speech.create": "SpeechResponse",
    "audio.transcriptions.create": "TranscriptionResponse",
    "audio.upload_reference": "ReferenceAudioUploadResponse",
    "video.generations.create": "VideoGenerationResponse",
    "video.edits.create": "VideoGenerationResponse",
    "inference.run": None,
    "balance.retrieve": "BalanceResponse",
    "me.retrieve": "AccountProfile",
    "me.avatar": "BinaryResponse",
    "health.check": "HealthResponse",
}

#: Return types that have an ``Async`` twin on the async client.
ASYNC_TWIN_TYPES: frozenset[str] = frozenset({"Stream", "BinaryResponse"})


def return_type(type_name: str, client_kind: str) -> type[Any]:
    """The class named ``type_name`` (``Async`` + name for a stream or binary result on the async client)."""
    if client_kind == "async" and type_name in ASYNC_TWIN_TYPES:
        type_name = "Async" + type_name
    types = importlib.import_module("devupai.types")
    if hasattr(types, type_name):
        found: type[Any] = getattr(types, type_name)
        return found
    devupai = importlib.import_module("devupai")
    found = getattr(devupai, type_name)
    return found


def sample_url(name: str) -> str:
    """The full URL the sample call of ``name`` sends."""
    sample = ALL_SAMPLES[name]
    return ORIGIN + sample.path + (f"?{sample.query}" if sample.query else "")


def sample_accept(name: str) -> str:
    """The ``Accept`` header of the sample call: ``*/*`` for a binary result (``kind="raw"``)."""
    return "*/*" if ALL_SAMPLES[name].binary else "application/json"


def sample_kind(name: str) -> str:
    """The ``kind`` the sample call passes to the client's request entry."""
    return "raw" if ALL_SAMPLES[name].binary else "json"


def binary_response(
    content: bytes = BINARY_CONTENT, status: int = 200, headers: Mapping[str, str] | None = None
) -> httpx.Response:
    """A file answer: ``content-type: image/png`` and ``x-request-id: REQ_ID`` unless ``headers`` sets them."""
    merged = {"content-type": BINARY_CONTENT_TYPE, "x-request-id": REQ_ID}
    for key, value in (headers or {}).items():
        merged[key.lower()] = value
    return httpx.Response(status, headers=merged, content=content)


def sample_response(name: str, headers: Mapping[str, str] | None = None) -> httpx.Response:
    """A 200 answer valid for the sample of ``name``: its JSON body, or its file bytes."""
    sample = ALL_SAMPLES[name]
    if sample.binary:
        assert isinstance(sample.response, bytes)
        return binary_response(sample.response, headers=headers)
    return json_response(sample.response, headers=headers)


def expected_body(name: str) -> dict[str, object] | None:
    """The JSON body the sample call of ``name`` sends (``None`` for a GET or a multipart form)."""
    sample = SAMPLES[name]
    if sample.http_method == "GET" or sample.form is not None:
        return None
    if name == "inference.run":
        payload = sample.args[1]
        assert isinstance(payload, dict)
        return dict(payload)
    return dict(sample.kwargs)


#: The POST methods whose sample sends a JSON body (and so take ``extra_body``).
JSON_POST_METHODS: tuple[str, ...] = tuple(name for name in SAMPLES if expected_body(name) is not None)

#: The POST methods whose sample sends a multipart form (Node's fixed field list; no ``extra_body``).
FORM_POST_METHODS: tuple[str, ...] = tuple(name for name, sample in SAMPLES.items() if sample.form is not None)

_DISPOSITION_PARAM = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')


def multipart_parts(request: RecordedRequest) -> list[Part]:
    """The parts of a recorded ``multipart/form-data`` request, in order.

    Asserts the framing: the ``Content-Type`` carries the boundary, every part is delimited by it, and the body ends
    with the closing delimiter.
    """
    content_type = request.headers.get("content-type", "")
    assert content_type.startswith("multipart/form-data; boundary="), content_type
    boundary = content_type.split("boundary=", 1)[1].strip('"').encode("ascii")
    delimiter = b"--" + boundary
    body = request.content
    assert body.startswith(delimiter + b"\r\n"), body[:80]
    assert body.endswith(delimiter + b"--\r\n"), body[-80:]
    sections = body.split(delimiter)
    assert sections[0] == b"" and sections[-1] == b"--\r\n"
    parts: list[Part] = []
    for section in sections[1:-1]:
        assert section.startswith(b"\r\n") and section.endswith(b"\r\n"), section[:80]
        head, separator, content = section[2:-2].partition(b"\r\n\r\n")
        assert separator, "a part has no blank line after its headers"
        headers: dict[str, str] = {}
        for line in head.decode("utf-8").split("\r\n"):
            key, _, value = line.partition(":")
            headers[key.strip().lower()] = value.strip()
        disposition = headers.pop("content-disposition")
        assert disposition.startswith("form-data;"), disposition
        params = dict(_DISPOSITION_PARAM.findall(disposition))
        part_type = headers.pop("content-type", None)
        assert not headers, f"unexpected part headers: {headers}"
        parts.append(Part(params["name"], params.get("filename"), part_type, content))
    return parts


def split_name(name: str) -> tuple[str, str]:
    """``"audio.speech.create"`` → ``("audio.speech", "create")``."""
    resource, _, method = name.rpartition(".")
    return resource, method


def resolve(root: object, dotted: str) -> Any:
    """``getattr`` along a dotted path: ``resolve(client, "chat.completions")``."""
    value: Any = root
    for part in dotted.split("."):
        value = getattr(value, part)
    return value


def method_of(client: object, name: str, *, with_response: bool = False) -> Any:
    """The bound method ``name`` of ``client``, or its ``with_response`` twin."""
    resource_path, method = split_name(name)
    resource = resolve(client, resource_path)
    if with_response:
        resource = resource.with_response
    return getattr(resource, method)


def invoke(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Calls ``fn`` inside one event loop; an awaitable result (the async client) is awaited there.

    Exceptions propagate unchanged, whether they are raised by the call itself or by the awaited coroutine.
    """

    async def main() -> Any:
        result = fn(*args, **kwargs)
        if inspect.isawaitable(result):
            return await result
        return result

    return anyio.run(main)


def _classes(*names: str) -> tuple[type[Any], ...]:
    """The ``devupai`` classes among ``names`` that exist (an empty tuple matches nothing in ``isinstance``)."""
    devupai = importlib.import_module("devupai")
    return tuple(getattr(devupai, name) for name in names if hasattr(devupai, name))


async def drain(value: Any) -> Any:
    """Consumes a stream or a binary result in the running loop (the ``.data`` of an ``APIResponse`` too).

    Returns the list of items of a stream, the bytes of a binary result, and ``None`` for anything else.
    """
    target = value.data if isinstance(value, _classes("APIResponse")) else value
    if isinstance(target, _classes("AsyncStream")):
        return [item async for item in target]
    if isinstance(target, _classes("Stream")):
        return list(target)
    if isinstance(target, _classes("AsyncBinaryResponse")):
        return await target.read()
    if isinstance(target, _classes("BinaryResponse")):
        return target.read()
    return None


def invoke_and_read(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[Any, Any]:
    """Like :func:`invoke`, then :func:`drain` in the same loop: returns ``(result, what was read)``."""

    async def main() -> tuple[Any, Any]:
        result = fn(*args, **kwargs)
        if inspect.isawaitable(result):
            result = await result
        return result, await drain(result)

    return anyio.run(main)


@dataclass(frozen=True)
class Discovered:
    """One public API method found on a client by introspection (contract §6)."""

    name: str  # dotted, e.g. "chat.completions.create"
    resource: Any
    method: Any  # the bound method
    endpoint: Any  # its ``__devup_endpoint__``


def discover(client: object) -> dict[str, Discovered]:
    """Every public method carrying ``__devup_endpoint__`` on the public resources of ``client``.

    Resources are the public attributes that are ``SyncAPIResource`` / ``AsyncAPIResource`` instances, recursing
    into sub-resources. ``with_response`` twins are not walked here (the tests read them from each resource).
    """
    base = importlib.import_module("devupai.resources._base")
    resource_types = (base.SyncAPIResource, base.AsyncAPIResource)
    found: dict[str, Discovered] = {}
    seen: set[int] = set()

    def walk(obj: object, prefix: str) -> None:
        for attr in sorted(dir(obj)):
            if attr.startswith("_") or attr == "with_response":
                continue
            value = getattr(obj, attr)
            dotted = f"{prefix}{attr}"
            if isinstance(value, resource_types):
                if id(value) in seen:
                    continue
                seen.add(id(value))
                walk(value, f"{dotted}.")
            elif prefix and callable(value) and hasattr(value, "__devup_endpoint__"):
                found[dotted] = Discovered(dotted, obj, value, value.__devup_endpoint__)

    walk(client, "")
    return found


def call_sample(client: object, name: str, *, with_response: bool = False, **overrides: Any) -> Any:
    """Calls the sample of ``name`` (a model or a compute method) on ``client`` with ``overrides`` added to its keyword
    arguments.

    A binary result is read inside the same event loop, so its bytes are in ``result.response.content`` afterwards
    on both clients.
    """
    sample = ALL_SAMPLES[name]
    kwargs: dict[str, Any] = {**sample.kwargs, **overrides}
    result, _ = invoke_and_read(method_of(client, name, with_response=with_response), *sample.args, **kwargs)
    return result
