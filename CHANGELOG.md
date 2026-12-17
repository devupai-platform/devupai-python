# Changelog

All notable changes to the `devupai` Python package are documented in this file.

## [1.3.0]

No breaking changes. Adds the automatic delete time of compute instances, the
spending cap of the compute API key, the idempotency window, and a `name`
filter for the instance list to `client.compute` on both `DevupAI` and
`AsyncDevupAI`. Upgrade with `pip install --upgrade devupai`.

### Added

- `auto_terminate_after_minutes` on `instances.create()` (GPU and CPU): the
  instance is deleted by itself that many minutes after its first start. It
  is deleted at this time or shortly after. Charges end when it is deleted.
  A value outside the allowed range raises `BadRequestError` with
  the code `validation_error`, and the message names the range.
- `auto_terminate_at` on every compute instance: Unix seconds, or `None` when
  the create set no time.
- `idempotency_window_hours`, `spending_cap_dzd`, and `spending_cap_used_dzd`
  on `limits.retrieve()`. The two spending cap fields are `None` when the
  compute API key has no cap.
- `name` on `instances.list()`: only the instances whose `name` is exactly
  this value.

### Docs

- README: the new create option, the `name` filter, the new limits fields,
  and how long an `Idempotency-Key` is kept (`idempotency_window_hours`).
- README: `budget_exhausted` (402, `PaymentRequiredError`) for a compute API
  key that has reached its spending cap. The key can no longer create or
  start instances or create volumes, the running instances created with the
  key are stopped shortly after, and stopped instances and network volumes
  are still charged.

## [1.2.0]

No breaking changes. Adds `client.compute` for DEVUP Compute (GPU and CPU
instances, network volumes, the catalog, quotes, limits, and usage) on both
`DevupAI` and `AsyncDevupAI`, with its own compute API key. Clients without a
compute API key work as before. Upgrade with `pip install --upgrade devupai`.

### Added

- `client.compute` with 20 methods: `gpu_types.list()`, `cpu_types.list()`,
  `regions.list()`, `templates.list()`, `quotes.create()`,
  `limits.retrieve()`, `usage.retrieve()`, `instances.create()`,
  `instances.list()`, `instances.retrieve()`, `instances.stop()`,
  `instances.start()`, `instances.delete()`,
  `instances.credentials.retrieve()`, `instances.charges.list()`,
  `instances.load.retrieve()`, `volumes.create()`, `volumes.list()`,
  `volumes.retrieve()`, and `volumes.delete()`. Each has a `with_response`
  twin.
- The `compute_api_key` client option and the `DEVUP_COMPUTE_KEY` environment
  variable. The compute API key is sent only to the compute endpoints, and the
  API key never is. A client can be created with only a compute API key.
- `MissingComputeKeyError` (a `ValueError`), raised before anything is sent
  when a compute method is called on a client without a compute API key.
- `instances.create()` and `volumes.create()` send the same `Idempotency-Key`
  on every attempt: the `idempotency_key` you pass, or a new UUID.
  `DevupAPIError.idempotency_key` gives the key of a create that raised, so
  the same create can be sent again safely. `APIResponse.idempotency_key` and
  `APIResponse.idempotent_replayed` show the key sent and whether the answer is
  the stored answer of an earlier create.
- The compute request and response types in `devupai.types` (`ComputeInstance`,
  `ComputeVolume`, `ComputeQuote`, and the others). `repr()` of an instance
  credential shows its secret as `'***'`.
- The 34 compute error codes in `ERROR_CODES` and `KnownErrorCode`.

## [1.1.2]

No breaking changes. Model objects now include the retirement schedule the
API returns. Upgrade with `pip install --upgrade devupai`.

### Added

- `ModelObject.lifecycle` on `client.models.list()` and
  `client.models.retrieve()`: a `ModelObjectLifecycle` with `status` and
  `sunset_at`, present only when the model is scheduled for retirement, and
  `None` otherwise. From `sunset_at` on, the model is no longer listed and
  requests to it return HTTP 410 `model_retired`. `ModelObjectLifecycle` is a
  public export of `devupai.types`.

### Docs

- Money figures in DZD (`cost_dzd`, `balance_dzd` and the others) are
  described as given to 6 decimals, and rerank `relevance_score` as returned
  as the model gives it.

## [1.1.1]

No breaking changes. Type hints of the 1.1.0 helpers (`parse`, `stream`,
`run_tools`, and `pydantic_function_tool`) are now complete for strict type
checkers such as pyright, with no runtime behaviour change. Upgrade with
`pip install --upgrade devupai`.

### Changed

- Type hints for `client.chat.completions.parse()`,
  `client.chat.completions.stream()`, `client.chat.completions.run_tools()`,
  and `pydantic_function_tool()` now pass strict pyright checks without
  partial unknowns or incompatible field overrides.
- `ChatCompletionParseParams`, `ChatCompletionStreamParams`, and
  `ChatCompletionToolRunParams` are now public exports of `devupai.types`.
- `pydantic_function_tool()` is now generic over its Pydantic model class so
  the `function` callback parameter is inferred automatically.

## [1.1.0]

No breaking changes. Adds chat preflight token counting, structured-output
parsing, managed streaming, a bounded tool-calling runner, reference audio
uploads, parsed rate-limit metadata, stable code tables, and the latest model
and chat fields on both `DevupAI` and `AsyncDevupAI`. Upgrade with
`pip install --upgrade devupai`.

### Added

- `client.chat.completions.count_tokens()` (and `with_response.count_tokens()`)
  for `POST /v1/chat/completions/count_tokens`, returning
  `ChatCompletionTokenCountResponse` with input token estimates, DZD cost
  estimates, and notices. This endpoint is not billed and uses `DEFAULT_RETRY`.
- `client.chat.completions.parse()` (and `with_response.parse()`) for
  structured outputs with Pydantic v2 `BaseModel` subclasses or raw
  `response_format` mappings, returning `ParsedChatCompletion` with
  `choices[].message.parsed` and raising `LengthFinishReasonError` or
  `StructuredOutputParseError` on truncation or validation failure.
- `client.chat.completions.stream()` returning a managed `ChatCompletionStream`
  / `AsyncChatCompletionStream` context manager with typed delta events,
  `.text_stream`, `.until_done()`, `.get_final_completion()`,
  `.get_final_message()`, `.get_final_content()`, `.get_final_usage()`, and
  `.get_final_devup()`, preserving typed `DevupAPIError` exceptions for in-band
  stream errors after HTTP 200.
- `client.chat.completions.run_tools()` and `pydantic_function_tool()` for
  bounded multi-turn tool execution (default `max_iterations=10`, raising
  `MaxToolIterationsError` with partial results when the bound is reached).
  Every iteration sends a separate billed `POST /v1/chat/completions` request.
- `client.audio.upload_reference()` (and `with_response.upload_reference()`)
  for `POST /v1/audio/upload-reference`, returning
  `ReferenceAudioUploadResponse` under a non-idempotent POST retry policy
  (429/503 and unopened connections only).
- `RateLimitInfo` and `parse_rate_limit()` exposed on `APIResponse.rate_limit`,
  `Stream.rate_limit`, `AsyncStream.rate_limit`, and `DevupAPIError.rate_limit`.
- `NOTICE_CODES`, `ERROR_CODES`, `KnownNoticeCode`, `NoticeCode`,
  `KnownErrorCode`, and `ErrorCode` exported from `devupai`.
- Full type coverage for the `"developer"` chat role, `refusal` on messages and
  stream deltas, `DevUpBilling.latency_ms`, `DevUpStreamBilling`, new chat
  request fields (`top_logprobs`, `logit_bias`, `metadata`, `verbosity`,
  `safety_identifier`, and prompt prefix reuse fields), and
  `ModelObject.video_params` (`VideoParams`).

## [1.0.1]

No breaking changes. A request whose answer carries `x-should-retry: false`
is not sent again. Upgrade with `pip install --upgrade devupai`.

### Changed

- `DevupAI` and `AsyncDevupAI` do not send a request again when its answer
  carries `x-should-retry: false`, whatever the status, the method or
  `max_retries`. This applies to every method, to `with_response` calls and
  to streams. The error you receive is the same as before, and its `headers`
  show the value. Any other value of the header, or no header, keeps the
  retries described in the README; `x-should-retry: true` adds no retries.

## [1.0.0]

The first stable release. Install it with `pip install devupai`; `--pre` is
no longer needed. No breaking changes from 1.0.0a1, except two checks that
now run before a request is sent: `client.inference.run()` raises
`ValueError` when `response_type` is anything other than `"json"` or
`"binary"` (1.0.0a1 sent such a call as a JSON request), and
`client.images.edit()` with a file input raises `TypeError` for an input
image, mask or markup it cannot send (1.0.0a1 sent the request without it).

### Changed

- `client.inference.run()`, on `DevupAI` and on `AsyncDevupAI`, raises
  `ValueError` for a `response_type` other than `"json"` or `"binary"`, and
  sends no request. A call with `"json"`, `"binary"` or no `response_type`
  works as before.
- `client.images.edit()` sent as `multipart/form-data` (at least one input is
  a file) raises `TypeError`, and sends no request, when an item of `image`,
  `images`, `mask` or `markup` is not a file, a URL or data URI string, or
  `{"image_url": "..."}`. Valid inputs are sent as before.
- The message of a webhook error with reason `invalid_json` now reads "The
  verified webhook payload is not valid JSON". The error class and its reason
  are unchanged.
- The package metadata gives the development status as Production/Stable.

### Docs

- The README has a short example for every resource, and covers streaming
  and binary results in a `with` block (`async with` on `AsyncDevupAI`), file
  uploads, `with_response`, errors and `request_id`, retries of billed
  requests, webhooks, which settings of an `http_client` you pass are kept,
  and when the SDK raises `TypeError` or `ValueError`.
- The repository has an `examples/` folder with runnable scripts. A script
  that sends a model id reads it from the `DEVUP_MODEL` environment variable;
  `examples/models_list.py` lists the ids you can use.

## [1.0.0a1]

The first pre-release of the official Python SDK for the DEVUP AI API, with a
synchronous client (`DevupAI`) and an asynchronous client (`AsyncDevupAI`).
It needs Python 3.11 or later. Install it with `pip install --pre devupai`.

### Added

- `client.chat.completions.create()` and `client.responses.create()`, with
  JSON responses and `stream=True`. A stream is an iterator (`async for` on
  `AsyncDevupAI`) that also works in a `with` block, and its `request_id` and
  `warnings` are readable before the first chunk.
- `client.models.list()` and `client.models.retrieve()`.
- `client.images.generate()`, `client.images.edit()` and
  `client.images.download()`.
- `client.embeddings.create()` and `client.rerank.create()`.
- `client.audio.speech.create()` and `client.audio.transcriptions.create()`.
- `client.video.generations.create()` and `client.video.edits.create()`.
- `client.inference.run()`, with JSON or binary results.
- `client.balance.retrieve()`, `client.me.retrieve()`, `client.me.avatar()`
  and `client.health.check()`.
- File uploads from `bytes`, a binary file object, a `pathlib.Path` or a
  `(filename, content, content_type)` tuple. The SDK closes the files it opens
  from a path and never closes a file object you pass.
- `BinaryResponse` and `AsyncBinaryResponse` for binary results, with
  `read()`, `iter_bytes()` and `write_to_file()`.
- `with_response` on each resource that calls the API, to read the status
  code, headers and `request_id` together with the parsed result.
- Webhook signature verification: `client.webhooks.verify_signature()`,
  `client.webhooks.construct_event()`, `verify_webhook_signature()` and
  `construct_webhook_event()`.
- Error classes for each HTTP status the API documents, all subclasses of
  `DevupAPIError`, plus `APIConnectionError` and `APITimeoutError`.
  `error.code` names the reason, and `error.request_id` identifies the request.
- Retries with backoff for requests that are safe to send again. A billed
  request is sent again only after a 429 or 503 answer, or when the
  connection could not be opened.
- Type hints for every request and response (`py.typed`).
