"""Red tests (STOP S0) for remaining IN rows of sdk-parity.md: spec sync (#1), VideoParams (#7), Responses (#6, #8),
changed operations (#10), audio.upload_reference (#11), and typed RateLimitInfo (#23)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, get_type_hints

import anyio
import httpx
import pytest
import yaml
from helpers.mock_transport import BASE, MODEL_A, REQ_ID, MockAPI, error_response, json_response, sequence

import devupai
import devupai.types as dt
from devupai import AsyncDevupAI, InternalServerError, RateLimitError

ROOT = Path(__file__).resolve().parent.parent


def _call(client: Any, fn: Any, *args: Any, **kwargs: Any) -> Any:
    if isinstance(client, AsyncDevupAI):

        async def _run() -> Any:
            return await fn(*args, **kwargs)

        return anyio.run(_run)
    return fn(*args, **kwargs)


def test_vendored_spec_is_synced_to_at_least_1_6_0() -> None:
    doc = yaml.safe_load((ROOT / "openapi" / "devupai-v1.yaml").read_text(encoding="utf-8"))
    version = doc["info"]["version"]
    major, minor, *_ = (int(p) for p in version.split("."))
    assert (major, minor) >= (1, 6), f"vendored spec version is still {version}"
    assert "/v1/chat/completions/count_tokens" in doc["paths"]
    assert "VideoParams" in doc["components"]["schemas"]
    assert "DevUpStreamBilling" in doc["components"]["schemas"]


def test_video_params_and_responses_parity_types() -> None:
    assert "video_params" in dt.ModelObject.model_fields, "ModelObject.video_params missing"
    for name in (
        "VideoParams",
        "VideoParamsResolution",
        "VideoParamsOption",
        "VideoParamsInputs",
        "VideoParamsReferenceKind",
    ):
        assert hasattr(dt, name), f"{name} missing from devupai.types"

    resp_req_hints = get_type_hints(dt.ResponseCreateParamsBase, include_extras=True)
    assert "prompt_cache_key" in resp_req_hints, "ResponseCreateParamsBase.prompt_cache_key missing"
    assert "devup" in dt.ResponseStreamEvent.model_fields, "ResponseStreamEvent.devup missing"


def test_rate_limit_headers_parsed_on_response_stream_and_error(client_kind: str) -> None:
    assert hasattr(devupai, "RateLimitInfo"), "RateLimitInfo missing"
    assert hasattr(devupai, "parse_rate_limit"), "parse_rate_limit missing"

    rl_headers = {
        "x-ratelimit-limit": "100",
        "x-ratelimit-remaining": "97",
        "x-ratelimit-reset": "1733600060000",
        "x-ratelimit-limit-tokens": "200000",
        "x-ratelimit-remaining-tokens": "195000",
        "x-ratelimit-reset-tokens": "1733600060000",
    }
    chunk_payload = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": MODEL_A,
        "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": "stop"}],
    }
    chunk_line = f"data: {json.dumps(chunk_payload)}\n\n"
    api = MockAPI(
        sequence(
            json_response(
                {
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": MODEL_A,
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
                    ],
                },
                headers=rl_headers,
            ),
            httpx.Response(
                200,
                headers={"content-type": "text/event-stream", "x-request-id": REQ_ID, **rl_headers},
                content=(chunk_line + "data: [DONE]\n\n").encode(),
            ),
            error_response(
                429,
                "Too many requests",
                code="rate_limit_exceeded",
                headers={**rl_headers, "x-ratelimit-remaining": "0", "retry-after": "2", "retry-after-ms": "2000"},
            ),
        )
    )
    client = api.client(client_kind, max_retries=0)

    wrapped = _call(
        client,
        client.chat.completions.with_response.create,
        model=MODEL_A,
        messages=[{"role": "user", "content": "hi"}],
    )
    assert wrapped.rate_limit is not None
    assert wrapped.rate_limit.limit == 100
    assert wrapped.rate_limit.remaining == 97
    assert wrapped.rate_limit.limit_tokens == 200000
    assert wrapped.rate_limit.remaining_tokens == 195000

    stream = _call(
        client, client.chat.completions.create, model=MODEL_A, messages=[{"role": "user", "content": "hi"}], stream=True
    )
    assert stream.rate_limit is not None
    assert stream.rate_limit.limit == 100
    if isinstance(client, AsyncDevupAI):
        anyio.run(stream.close)
    else:
        stream.close()

    with pytest.raises(RateLimitError) as exc_info:
        _call(client, client.chat.completions.create, model=MODEL_A, messages=[{"role": "user", "content": "hi"}])
    assert exc_info.value.rate_limit is not None
    assert exc_info.value.rate_limit.remaining == 0


def test_audio_upload_reference_multipart_and_no_502_retry(client_kind: str) -> None:
    upload_resp = {
        "url": "https://api.devupai.com/v1/audio/references/ref_00000000-0000-4000-8000-000000000001.wav",
        "filename": "ref_00000000-0000-4000-8000-000000000001.wav",
        "size": 12,
    }
    api = MockAPI(
        sequence(
            json_response(upload_resp),
            error_response(502, "Temporary error", code="DEVUP_COMPUTE_ERROR"),
        )
    )
    client = api.client(client_kind, max_retries=2)
    assert hasattr(client.audio, "upload_reference"), "audio.upload_reference missing"

    wav_bytes = b"RIFF\x24\x00\x00\x00WAVE"
    result = _call(client, client.audio.upload_reference, file=("clip.wav", wav_bytes, "audio/wav"))
    assert len(api.calls) == 1
    assert api.calls[0].method == "POST"
    assert api.calls[0].url == f"{BASE}/audio/upload-reference"
    assert result.url == upload_resp["url"]
    assert result.filename == upload_resp["filename"]
    assert result.size == 12

    with pytest.raises(InternalServerError):
        _call(client, client.audio.upload_reference, file=("clip.wav", wav_bytes, "audio/wav"))
    assert len(api.calls) == 2


def test_warnings_on_embeddings_and_504_no_retry_on_inference(client_kind: str) -> None:
    api = MockAPI(
        sequence(
            json_response(
                {
                    "object": "list",
                    "data": [{"object": "embedding", "index": 0, "embedding": [0.1]}],
                    "model": MODEL_A,
                    "_devup": {"request_id": REQ_ID},
                },
                headers={"x-devup-warnings": "parameter_not_supported"},
            ),
            error_response(504, "The model did not finish in time.", code="DEVUP_COMPUTE_ERROR"),
        )
    )
    client = api.client(client_kind, max_retries=2)
    emb = _call(client, client.embeddings.with_response.create, model=MODEL_A, input="hello")
    assert emb.warnings == ["parameter_not_supported"]
    assert emb.data.devup is not None and emb.data.devup.request_id == REQ_ID

    with pytest.raises(InternalServerError):
        _call(client, client.inference.run, MODEL_A, {"input": "hello"})
    assert len(api.calls) == 2
