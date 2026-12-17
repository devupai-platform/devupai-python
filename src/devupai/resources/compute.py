"""DEVUP Compute: ``/compute/*`` (the catalog, quotes, limits, usage, instances and network volumes).

Every compute method sends the compute API key (``compute_api_key=`` or ``DEVUP_COMPUTE_KEY``), never the model API
key; without a compute key it raises :class:`~devupai.MissingComputeKeyError` before any request. The creates send one
``Idempotency-Key`` (a new UUID, or the ``idempotency_key`` you pass) on every attempt; when a create raises an error,
its key is on the error as ``error.idempotency_key``, so you can send the same create again safely.
"""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable, Mapping
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, Unpack, cast, overload

from devupai._response import APIResponse
from devupai.resources._base import (
    AsyncAPIResource,
    SyncAPIResource,
    billed_post_retry,
    encode_path_segment,
    endpoint,
    non_idempotent_post_retry,
    options,
    with_data,
)
from devupai.types._base import parse_model
from devupai.types.compute import (
    ComputeChargeList,
    ComputeCpuTypeList,
    ComputeCreatedInstance,
    ComputeGpuTypeList,
    ComputeInstance,
    ComputeInstanceCredential,
    ComputeInstanceList,
    ComputeInstanceQuote,
    ComputeLimits,
    ComputeLoadSeries,
    ComputeRegionList,
    ComputeTemplateList,
    ComputeUsageTotals,
    ComputeVolume,
    ComputeVolumeDeleted,
    ComputeVolumeList,
    ComputeVolumeQuote,
)

if TYPE_CHECKING:
    from devupai._client import AsyncDevupAI, DevupAI
    from devupai.types.compute import (
        ComputeCpuInstanceCreateParams,
        ComputeCpuQuoteParams,
        ComputeGpuInstanceCreateParams,
        ComputeGpuQuoteParams,
        ComputeInstanceName,
        ComputeInstanceStatusFilter,
        ComputeVolumeCreateParams,
        ComputeVolumeQuoteParams,
    )

__all__ = [
    "Compute",
    "AsyncCompute",
    "ComputeGpuTypes",
    "ComputeGpuTypesWithResponse",
    "AsyncComputeGpuTypes",
    "AsyncComputeGpuTypesWithResponse",
    "ComputeCpuTypes",
    "ComputeCpuTypesWithResponse",
    "AsyncComputeCpuTypes",
    "AsyncComputeCpuTypesWithResponse",
    "ComputeRegions",
    "ComputeRegionsWithResponse",
    "AsyncComputeRegions",
    "AsyncComputeRegionsWithResponse",
    "ComputeTemplates",
    "ComputeTemplatesWithResponse",
    "AsyncComputeTemplates",
    "AsyncComputeTemplatesWithResponse",
    "ComputeQuotes",
    "ComputeQuotesWithResponse",
    "AsyncComputeQuotes",
    "AsyncComputeQuotesWithResponse",
    "ComputeLimitsResource",
    "ComputeLimitsResourceWithResponse",
    "AsyncComputeLimitsResource",
    "AsyncComputeLimitsResourceWithResponse",
    "ComputeUsage",
    "ComputeUsageWithResponse",
    "AsyncComputeUsage",
    "AsyncComputeUsageWithResponse",
    "ComputeInstances",
    "ComputeInstancesWithResponse",
    "AsyncComputeInstances",
    "AsyncComputeInstancesWithResponse",
    "ComputeInstanceCredentials",
    "ComputeInstanceCredentialsWithResponse",
    "AsyncComputeInstanceCredentials",
    "AsyncComputeInstanceCredentialsWithResponse",
    "ComputeInstanceCharges",
    "ComputeInstanceChargesWithResponse",
    "AsyncComputeInstanceCharges",
    "AsyncComputeInstanceChargesWithResponse",
    "ComputeInstanceLoad",
    "ComputeInstanceLoadWithResponse",
    "AsyncComputeInstanceLoad",
    "AsyncComputeInstanceLoadWithResponse",
    "ComputeVolumes",
    "ComputeVolumesWithResponse",
    "AsyncComputeVolumes",
    "AsyncComputeVolumesWithResponse",
]

_GPU_TYPES_PATH = "/compute/gpu-types"
_CPU_TYPES_PATH = "/compute/cpu-types"
_REGIONS_PATH = "/compute/regions"
_TEMPLATES_PATH = "/compute/templates"
_QUOTES_PATH = "/compute/quotes"
_LIMITS_PATH = "/compute/limits"
_USAGE_PATH = "/compute/usage"
_INSTANCES_PATH = "/compute/instances"
# The path templates name the id ``{id}``, as the API reference does.
_INSTANCE_PATH = "/compute/instances/{id}"
_INSTANCE_STOP_PATH = "/compute/instances/{id}/stop"
_INSTANCE_START_PATH = "/compute/instances/{id}/start"
_INSTANCE_CREDENTIALS_PATH = "/compute/instances/{id}/credentials"
_INSTANCE_CHARGES_PATH = "/compute/instances/{id}/charges"
_INSTANCE_LOAD_PATH = "/compute/instances/{id}/load"
_VOLUMES_PATH = "/compute/volumes"
_VOLUME_PATH = "/compute/volumes/{id}"


def _path_id(value: object, name: str) -> str:
    """``value`` encoded as one path segment. A non-string or empty id is refused before any request; the message
    never repeats the value."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    if not value:
        raise ValueError(f"{name} must not be empty.")
    return encode_path_segment(value)


def _instance_path(instance_id: object, action: str = "") -> str:
    """The path of an instance, or of one of its actions (``"/stop"``)."""
    return f"/compute/instances/{_path_id(instance_id, 'instance_id')}{action}"


def _volume_path(volume_id: object) -> str:
    """The path of a network volume."""
    return f"/compute/volumes/{_path_id(volume_id, 'volume_id')}"


def _query(**values: str | int | None) -> dict[str, str | None]:
    """The query of a call: each value as text, the values that are not set left out."""
    return {name: (None if value is None else str(value)) for name, value in values.items()}


def _idempotency_key(value: str | None) -> str:
    """The ``Idempotency-Key`` of one create: the caller's key (checked when the request is built), else a new UUID.

    The key is chosen once per call, so every attempt of the call sends the same one.
    """
    return str(uuid.uuid4()) if value is None else value


_QuoteResponse: TypeAlias = "APIResponse[ComputeInstanceQuote] | APIResponse[ComputeVolumeQuote]"
_CreatedResponse: TypeAlias = "APIResponse[ComputeCreatedInstance]"


def _parse_quote(params: Mapping[str, object], response: APIResponse[Any]) -> _QuoteResponse:
    """The quote of ``response``: a volume quote for ``type="volume"``, an instance quote otherwise."""
    if params.get("type") == "volume":
        return with_data(response, parse_model(ComputeVolumeQuote, response.data))
    return with_data(response, parse_model(ComputeInstanceQuote, response.data))


# ===================================================================================================================
# Sync
# ===================================================================================================================


class ComputeGpuTypesWithResponse(SyncAPIResource):
    """The methods of :class:`ComputeGpuTypes`, returning the whole :class:`~devupai.APIResponse`."""

    @endpoint("GET", _GPU_TYPES_PATH, billed=False)
    def list(
        self,
        *,
        include: Literal["unavailable"] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeGpuTypeList]:
        """Lists the GPU types; see :meth:`ComputeGpuTypes.list`."""
        response = self._send(
            "GET",
            _GPU_TYPES_PATH,
            query=_query(include=include),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeGpuTypeList, response.data))


class ComputeGpuTypes(SyncAPIResource):
    """GPU types: ``GET /compute/gpu-types``."""

    @property
    def with_response(self) -> ComputeGpuTypesWithResponse:
        """The same methods, returning the whole :class:`~devupai.APIResponse` (headers, request id, warnings)."""
        return ComputeGpuTypesWithResponse(self._client)

    @endpoint("GET", _GPU_TYPES_PATH, billed=False)
    def list(
        self,
        *,
        include: Literal["unavailable"] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeGpuTypeList:
        """Lists the GPU types you can deploy now; ``include="unavailable"`` adds the others.

        Example::

            gpu_types = client.compute.gpu_types.list()
        """
        return self.with_response.list(
            include=include, extra_headers=extra_headers, timeout=timeout, max_retries=max_retries
        ).data


class ComputeCpuTypesWithResponse(SyncAPIResource):
    """The methods of :class:`ComputeCpuTypes`, returning the whole :class:`~devupai.APIResponse`."""

    @endpoint("GET", _CPU_TYPES_PATH, billed=False)
    def list(
        self,
        *,
        include: Literal["unavailable"] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeCpuTypeList]:
        """Lists the CPU types; see :meth:`ComputeCpuTypes.list`."""
        response = self._send(
            "GET",
            _CPU_TYPES_PATH,
            query=_query(include=include),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeCpuTypeList, response.data))


class ComputeCpuTypes(SyncAPIResource):
    """CPU types: ``GET /compute/cpu-types``."""

    @property
    def with_response(self) -> ComputeCpuTypesWithResponse:
        """The same methods, returning the whole :class:`~devupai.APIResponse` (headers, request id, warnings)."""
        return ComputeCpuTypesWithResponse(self._client)

    @endpoint("GET", _CPU_TYPES_PATH, billed=False)
    def list(
        self,
        *,
        include: Literal["unavailable"] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeCpuTypeList:
        """Lists the CPU types you can deploy now, with their sizes; ``include="unavailable"`` adds the others.

        Example::

            cpu_types = client.compute.cpu_types.list()
        """
        return self.with_response.list(
            include=include, extra_headers=extra_headers, timeout=timeout, max_retries=max_retries
        ).data


class ComputeRegionsWithResponse(SyncAPIResource):
    """The methods of :class:`ComputeRegions`, returning the whole :class:`~devupai.APIResponse`."""

    @endpoint("GET", _REGIONS_PATH, billed=False)
    def list(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeRegionList]:
        """Lists the regions; see :meth:`ComputeRegions.list`."""
        response = self._send(
            "GET",
            _REGIONS_PATH,
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeRegionList, response.data))


class ComputeRegions(SyncAPIResource):
    """Regions: ``GET /compute/regions``."""

    @property
    def with_response(self) -> ComputeRegionsWithResponse:
        """The same methods, returning the whole :class:`~devupai.APIResponse` (headers, request id, warnings)."""
        return ComputeRegionsWithResponse(self._client)

    @endpoint("GET", _REGIONS_PATH, billed=False)
    def list(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeRegionList:
        """Lists the regions where network volumes can be created.

        Example::

            regions = client.compute.regions.list()
        """
        return self.with_response.list(extra_headers=extra_headers, timeout=timeout, max_retries=max_retries).data


class ComputeTemplatesWithResponse(SyncAPIResource):
    """The methods of :class:`ComputeTemplates`, returning the whole :class:`~devupai.APIResponse`."""

    @endpoint("GET", _TEMPLATES_PATH, billed=False)
    def list(
        self,
        *,
        type: Literal["gpu", "cpu"] | None = None,
        gpu_type: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeTemplateList]:
        """Lists the templates; see :meth:`ComputeTemplates.list`."""
        response = self._send(
            "GET",
            _TEMPLATES_PATH,
            query=_query(type=type, gpu_type=gpu_type),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeTemplateList, response.data))


class ComputeTemplates(SyncAPIResource):
    """Templates: ``GET /compute/templates``."""

    @property
    def with_response(self) -> ComputeTemplatesWithResponse:
        """The same methods, returning the whole :class:`~devupai.APIResponse` (headers, request id, warnings)."""
        return ComputeTemplatesWithResponse(self._client)

    @endpoint("GET", _TEMPLATES_PATH, billed=False)
    def list(
        self,
        *,
        type: Literal["gpu", "cpu"] | None = None,
        gpu_type: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeTemplateList:
        """Lists the templates an instance can start from. With ``gpu_type``, each template says whether it supports
        that GPU type (``compatible``).

        Example::

            templates = client.compute.templates.list(type="gpu")
        """
        return self.with_response.list(
            type=type, gpu_type=gpu_type, extra_headers=extra_headers, timeout=timeout, max_retries=max_retries
        ).data


class ComputeQuotesWithResponse(SyncAPIResource):
    """The methods of :class:`ComputeQuotes`, returning the whole :class:`~devupai.APIResponse`."""

    @overload
    def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: Unpack[ComputeGpuQuoteParams],
    ) -> APIResponse[ComputeInstanceQuote]: ...
    @overload
    def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: Unpack[ComputeCpuQuoteParams],
    ) -> APIResponse[ComputeInstanceQuote]: ...
    @overload
    def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: Unpack[ComputeVolumeQuoteParams],
    ) -> APIResponse[ComputeVolumeQuote]: ...
    @endpoint("POST", _QUOTES_PATH, billed=False)
    def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: object,
    ) -> APIResponse[ComputeInstanceQuote] | APIResponse[ComputeVolumeQuote]:
        """Prices a configuration; see :meth:`ComputeQuotes.create`."""
        response = self._send(
            "POST",
            _QUOTES_PATH,
            body=dict(params),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return _parse_quote(params, response)


class ComputeQuotes(SyncAPIResource):
    """Quotes: ``POST /compute/quotes``. A quote creates nothing."""

    @property
    def with_response(self) -> ComputeQuotesWithResponse:
        """The same methods, returning the whole :class:`~devupai.APIResponse` (headers, request id, warnings)."""
        return ComputeQuotesWithResponse(self._client)

    @overload
    def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: Unpack[ComputeGpuQuoteParams],
    ) -> ComputeInstanceQuote: ...
    @overload
    def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: Unpack[ComputeCpuQuoteParams],
    ) -> ComputeInstanceQuote: ...
    @overload
    def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: Unpack[ComputeVolumeQuoteParams],
    ) -> ComputeVolumeQuote: ...
    @endpoint("POST", _QUOTES_PATH, billed=False)
    def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: object,
    ) -> ComputeInstanceQuote | ComputeVolumeQuote:
        """Prices a GPU instance, a CPU instance or a network volume (``type``), in DZD. Nothing is created.

        Example::

            quote = client.compute.quotes.create(type="gpu", gpu_type="<gpu-type-id>", container_disk_gb=disk_gb)
        """
        # The implementation behind the overloads takes any fields: the call goes through its plain signature.
        create = cast("Callable[..., _QuoteResponse]", self.with_response.create)
        return create(extra_headers=extra_headers, timeout=timeout, max_retries=max_retries, **params).data


class ComputeLimitsResourceWithResponse(SyncAPIResource):
    """The methods of :class:`ComputeLimitsResource`, returning the whole :class:`~devupai.APIResponse`."""

    @endpoint("GET", _LIMITS_PATH, billed=False)
    def retrieve(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeLimits]:
        """Retrieves what the account can start now; see :meth:`ComputeLimitsResource.retrieve`."""
        response = self._send(
            "GET",
            _LIMITS_PATH,
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeLimits, response.data))


class ComputeLimitsResource(SyncAPIResource):
    """Limits: ``GET /compute/limits``."""

    @property
    def with_response(self) -> ComputeLimitsResourceWithResponse:
        """The same methods, returning the whole :class:`~devupai.APIResponse` (headers, request id, warnings)."""
        return ComputeLimitsResourceWithResponse(self._client)

    @endpoint("GET", _LIMITS_PATH, billed=False)
    def retrieve(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeLimits:
        """Retrieves what the account can start now: live instances and network volumes against their limits, the
        compute data terms, the first top-up and the balance. It also gives how long an ``Idempotency-Key`` is kept
        (``idempotency_window_hours``), and the spending cap of the compute API key that sends the request, with how
        much of it is used.

        Example::

            limits = client.compute.limits.retrieve()
        """
        return self.with_response.retrieve(extra_headers=extra_headers, timeout=timeout, max_retries=max_retries).data


class ComputeUsageWithResponse(SyncAPIResource):
    """The methods of :class:`ComputeUsage`, returning the whole :class:`~devupai.APIResponse`."""

    @endpoint("GET", _USAGE_PATH, billed=False)
    def retrieve(
        self,
        *,
        start_time: str | None = None,
        end_time: str | None = None,
        granularity: Literal["day", "month"] | None = None,
        type: Literal["gpu", "cpu", "volume", "all"] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeUsageTotals]:
        """Retrieves the compute charge sums; see :meth:`ComputeUsage.retrieve`."""
        response = self._send(
            "GET",
            _USAGE_PATH,
            query=_query(start_time=start_time, end_time=end_time, granularity=granularity, type=type),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeUsageTotals, response.data))


class ComputeUsage(SyncAPIResource):
    """Usage: ``GET /compute/usage``."""

    @property
    def with_response(self) -> ComputeUsageWithResponse:
        """The same methods, returning the whole :class:`~devupai.APIResponse` (headers, request id, warnings)."""
        return ComputeUsageWithResponse(self._client)

    @endpoint("GET", _USAGE_PATH, billed=False)
    def retrieve(
        self,
        *,
        start_time: str | None = None,
        end_time: str | None = None,
        granularity: Literal["day", "month"] | None = None,
        type: Literal["gpu", "cpu", "volume", "all"] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeUsageTotals:
        """Retrieves the compute charge sums by day or by month. ``start_time`` and ``end_time`` are Unix seconds as
        strings of digits; the amounts are 6-decimal strings in DZD.

        Example::

            usage = client.compute.usage.retrieve(granularity="day")
        """
        return self.with_response.retrieve(
            start_time=start_time,
            end_time=end_time,
            granularity=granularity,
            type=type,
            extra_headers=extra_headers,
            timeout=timeout,
            max_retries=max_retries,
        ).data


class ComputeInstanceCredentialsWithResponse(SyncAPIResource):
    """The methods of :class:`ComputeInstanceCredentials`, returning the whole :class:`~devupai.APIResponse`."""

    @endpoint("GET", _INSTANCE_CREDENTIALS_PATH, billed=False)
    def retrieve(
        self,
        instance_id: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeInstanceCredential]:
        """Reads the sign-in credential of an instance; see :meth:`ComputeInstanceCredentials.retrieve`."""
        response = self._send(
            "GET",
            _instance_path(instance_id, "/credentials"),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeInstanceCredential, response.data))


class ComputeInstanceCredentials(SyncAPIResource):
    """Instance credentials: ``GET /compute/instances/{id}/credentials``."""

    @property
    def with_response(self) -> ComputeInstanceCredentialsWithResponse:
        """The same methods, returning the whole :class:`~devupai.APIResponse` (headers, request id, warnings)."""
        return ComputeInstanceCredentialsWithResponse(self._client)

    @endpoint("GET", _INSTANCE_CREDENTIALS_PATH, billed=False)
    def retrieve(
        self,
        instance_id: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeInstanceCredential:
        """Reads the sign-in credential of an instance. ``repr()`` shows ``secret`` as ``'***'``; the attribute gives
        the value. Store it safely and never log it.

        Example::

            credential = client.compute.instances.credentials.retrieve("<instance-id>")
        """
        return self.with_response.retrieve(
            instance_id, extra_headers=extra_headers, timeout=timeout, max_retries=max_retries
        ).data


class ComputeInstanceChargesWithResponse(SyncAPIResource):
    """The methods of :class:`ComputeInstanceCharges`, returning the whole :class:`~devupai.APIResponse`."""

    @endpoint("GET", _INSTANCE_CHARGES_PATH, billed=False)
    def list(
        self,
        instance_id: str,
        *,
        start_time: str | None = None,
        end_time: str | None = None,
        limit: int | None = None,
        after: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeChargeList]:
        """Lists the charge and credit lines of an instance; see :meth:`ComputeInstanceCharges.list`."""
        response = self._send(
            "GET",
            _instance_path(instance_id, "/charges"),
            query=_query(start_time=start_time, end_time=end_time, limit=limit, after=after),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeChargeList, response.data))


class ComputeInstanceCharges(SyncAPIResource):
    """Instance charges: ``GET /compute/instances/{id}/charges``."""

    @property
    def with_response(self) -> ComputeInstanceChargesWithResponse:
        """The same methods, returning the whole :class:`~devupai.APIResponse` (headers, request id, warnings)."""
        return ComputeInstanceChargesWithResponse(self._client)

    @endpoint("GET", _INSTANCE_CHARGES_PATH, billed=False)
    def list(
        self,
        instance_id: str,
        *,
        start_time: str | None = None,
        end_time: str | None = None,
        limit: int | None = None,
        after: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeChargeList:
        """Lists the charge and credit lines of an instance, newest first. Page with ``after=page.last_id`` while
        ``page.has_more`` is ``True``.

        Example::

            charges = client.compute.instances.charges.list("<instance-id>")
        """
        return self.with_response.list(
            instance_id,
            start_time=start_time,
            end_time=end_time,
            limit=limit,
            after=after,
            extra_headers=extra_headers,
            timeout=timeout,
            max_retries=max_retries,
        ).data


class ComputeInstanceLoadWithResponse(SyncAPIResource):
    """The methods of :class:`ComputeInstanceLoad`, returning the whole :class:`~devupai.APIResponse`."""

    @endpoint("GET", _INSTANCE_LOAD_PATH, billed=False)
    def retrieve(
        self,
        instance_id: str,
        *,
        start_time: str | None = None,
        end_time: str | None = None,
        resolution: Literal["auto", "5m", "1h"] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeLoadSeries]:
        """Retrieves the load series of an instance; see :meth:`ComputeInstanceLoad.retrieve`."""
        response = self._send(
            "GET",
            _instance_path(instance_id, "/load"),
            query=_query(start_time=start_time, end_time=end_time, resolution=resolution),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeLoadSeries, response.data))


class ComputeInstanceLoad(SyncAPIResource):
    """Instance load: ``GET /compute/instances/{id}/load``."""

    @property
    def with_response(self) -> ComputeInstanceLoadWithResponse:
        """The same methods, returning the whole :class:`~devupai.APIResponse` (headers, request id, warnings)."""
        return ComputeInstanceLoadWithResponse(self._client)

    @endpoint("GET", _INSTANCE_LOAD_PATH, billed=False)
    def retrieve(
        self,
        instance_id: str,
        *,
        start_time: str | None = None,
        end_time: str | None = None,
        resolution: Literal["auto", "5m", "1h"] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeLoadSeries:
        """Retrieves the CPU, memory and GPU load of an instance over time, in percent.

        Example::

            load = client.compute.instances.load.retrieve("<instance-id>")
        """
        return self.with_response.retrieve(
            instance_id,
            start_time=start_time,
            end_time=end_time,
            resolution=resolution,
            extra_headers=extra_headers,
            timeout=timeout,
            max_retries=max_retries,
        ).data


class ComputeInstancesWithResponse(SyncAPIResource):
    """The methods of :class:`ComputeInstances`, returning the whole :class:`~devupai.APIResponse`."""

    @overload
    def create(
        self,
        *,
        idempotency_key: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: Unpack[ComputeGpuInstanceCreateParams],
    ) -> APIResponse[ComputeCreatedInstance]: ...
    @overload
    def create(
        self,
        *,
        idempotency_key: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: Unpack[ComputeCpuInstanceCreateParams],
    ) -> APIResponse[ComputeCreatedInstance]: ...
    @endpoint("POST", _INSTANCES_PATH, billed=True)
    def create(
        self,
        *,
        idempotency_key: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: object,
    ) -> APIResponse[ComputeCreatedInstance]:
        """Creates an instance; see :meth:`ComputeInstances.create`. ``response.idempotency_key`` is the key sent."""
        response = self._send(
            "POST",
            _INSTANCES_PATH,
            body=dict(params),
            retry=billed_post_retry(),
            credential="compute",
            idempotency_key=_idempotency_key(idempotency_key),
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeCreatedInstance, response.data))

    @endpoint("GET", _INSTANCES_PATH, billed=False)
    def list(
        self,
        *,
        limit: int | None = None,
        after: str | None = None,
        before: str | None = None,
        type: Literal["gpu", "cpu"] | None = None,
        status: ComputeInstanceStatusFilter | None = None,
        name: ComputeInstanceName | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeInstanceList]:
        """Lists the instances; see :meth:`ComputeInstances.list`."""
        response = self._send(
            "GET",
            _INSTANCES_PATH,
            query=_query(limit=limit, after=after, before=before, type=type, status=status, name=name),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeInstanceList, response.data))

    @endpoint("GET", _INSTANCE_PATH, billed=False)
    def retrieve(
        self,
        instance_id: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeInstance]:
        """Retrieves an instance; see :meth:`ComputeInstances.retrieve`."""
        response = self._send(
            "GET",
            _instance_path(instance_id),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeInstance, response.data))

    @endpoint("POST", _INSTANCE_STOP_PATH, billed=False)
    def stop(
        self,
        instance_id: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeInstance]:
        """Stops an instance; see :meth:`ComputeInstances.stop`."""
        response = self._send(
            "POST",
            _instance_path(instance_id, "/stop"),
            retry=non_idempotent_post_retry(),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeInstance, response.data))

    @endpoint("POST", _INSTANCE_START_PATH, billed=False)
    def start(
        self,
        instance_id: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeInstance]:
        """Starts a stopped instance; see :meth:`ComputeInstances.start`."""
        response = self._send(
            "POST",
            _instance_path(instance_id, "/start"),
            retry=non_idempotent_post_retry(),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeInstance, response.data))

    @endpoint("DELETE", _INSTANCE_PATH, billed=False)
    def delete(
        self,
        instance_id: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeInstance]:
        """Terminates an instance; see :meth:`ComputeInstances.delete`."""
        response = self._send(
            "DELETE",
            _instance_path(instance_id),
            retry=non_idempotent_post_retry(),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeInstance, response.data))


class ComputeInstances(SyncAPIResource):
    """Instances: ``/compute/instances``, with their credentials, charges and load."""

    def __init__(self, client: DevupAI) -> None:
        super().__init__(client)
        self.credentials: ComputeInstanceCredentials = ComputeInstanceCredentials(client)
        """The sign-in credential of an instance."""
        self.charges: ComputeInstanceCharges = ComputeInstanceCharges(client)
        """The charge and credit lines of an instance."""
        self.load: ComputeInstanceLoad = ComputeInstanceLoad(client)
        """The load series of an instance."""

    @property
    def with_response(self) -> ComputeInstancesWithResponse:
        """The same methods, returning the whole :class:`~devupai.APIResponse` (headers, request id, warnings)."""
        return ComputeInstancesWithResponse(self._client)

    @overload
    def create(
        self,
        *,
        idempotency_key: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: Unpack[ComputeGpuInstanceCreateParams],
    ) -> ComputeCreatedInstance: ...
    @overload
    def create(
        self,
        *,
        idempotency_key: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: Unpack[ComputeCpuInstanceCreateParams],
    ) -> ComputeCreatedInstance: ...
    @endpoint("POST", _INSTANCES_PATH, billed=True)
    def create(
        self,
        *,
        idempotency_key: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: object,
    ) -> ComputeCreatedInstance:
        """Creates a GPU or a CPU instance (``type``). The answer carries the sign-in credential once.

        Every attempt sends the same ``Idempotency-Key``: ``idempotency_key`` when given (letters, digits, ``_`` and
        ``-``), else a new UUID. After a timeout or a ``409 duplicate_request``, send the same create again with
        ``idempotency_key=error.idempotency_key``: while the key is kept (``idempotency_window_hours`` in
        ``compute.limits.retrieve()``), it never creates a second instance.

        ``auto_terminate_after_minutes`` deletes the instance by itself that many minutes after its first start; the
        answer gives the time as ``auto_terminate_at``. It is deleted at this time or shortly after. Charges end when
        it is deleted. A compute API key that has reached its spending cap raises
        :class:`~devupai.PaymentRequiredError` with the code ``budget_exhausted``.

        Example::

            instance = client.compute.instances.create(type="gpu", gpu_type="<gpu-type-id>", template="<template-id>")
        """
        # The implementation behind the overloads takes any fields: the call goes through its plain signature.
        create = cast("Callable[..., _CreatedResponse]", self.with_response.create)
        return create(
            idempotency_key=idempotency_key,
            extra_headers=extra_headers,
            timeout=timeout,
            max_retries=max_retries,
            **params,
        ).data

    @endpoint("GET", _INSTANCES_PATH, billed=False)
    def list(
        self,
        *,
        limit: int | None = None,
        after: str | None = None,
        before: str | None = None,
        type: Literal["gpu", "cpu"] | None = None,
        status: ComputeInstanceStatusFilter | None = None,
        name: ComputeInstanceName | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeInstanceList:
        """Lists the instances, newest first. Page with ``after=page.last_id`` while ``page.has_more`` is ``True``.

        ``name`` lists only the instances whose ``name`` is exactly this value: give each create its own ``name`` to
        find its instance after an answer that did not reach you.

        Example::

            page = client.compute.instances.list(status="running")
        """
        return self.with_response.list(
            limit=limit,
            after=after,
            before=before,
            type=type,
            status=status,
            name=name,
            extra_headers=extra_headers,
            timeout=timeout,
            max_retries=max_retries,
        ).data

    @endpoint("GET", _INSTANCE_PATH, billed=False)
    def retrieve(
        self,
        instance_id: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeInstance:
        """Retrieves an instance by its id.

        Example::

            instance = client.compute.instances.retrieve("<instance-id>")
        """
        return self.with_response.retrieve(
            instance_id, extra_headers=extra_headers, timeout=timeout, max_retries=max_retries
        ).data

    @endpoint("POST", _INSTANCE_STOP_PATH, billed=False)
    def stop(
        self,
        instance_id: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeInstance:
        """Stops a running instance. A stopped instance keeps its disks, at the stopped price.

        Example::

            instance = client.compute.instances.stop("<instance-id>")
        """
        return self.with_response.stop(
            instance_id, extra_headers=extra_headers, timeout=timeout, max_retries=max_retries
        ).data

    @endpoint("POST", _INSTANCE_START_PATH, billed=False)
    def start(
        self,
        instance_id: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeInstance:
        """Starts a stopped instance.

        Example::

            instance = client.compute.instances.start("<instance-id>")
        """
        return self.with_response.start(
            instance_id, extra_headers=extra_headers, timeout=timeout, max_retries=max_retries
        ).data

    @endpoint("DELETE", _INSTANCE_PATH, billed=False)
    def delete(
        self,
        instance_id: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeInstance:
        """Terminates an instance and deletes its disks. A network volume it uses is kept.

        Example::

            instance = client.compute.instances.delete("<instance-id>")
        """
        return self.with_response.delete(
            instance_id, extra_headers=extra_headers, timeout=timeout, max_retries=max_retries
        ).data


class ComputeVolumesWithResponse(SyncAPIResource):
    """The methods of :class:`ComputeVolumes`, returning the whole :class:`~devupai.APIResponse`."""

    @endpoint("POST", _VOLUMES_PATH, billed=True)
    def create(
        self,
        *,
        idempotency_key: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: Unpack[ComputeVolumeCreateParams],
    ) -> APIResponse[ComputeVolume]:
        """Creates a network volume; see :meth:`ComputeVolumes.create`. ``response.idempotency_key`` is the key
        sent."""
        response = self._send(
            "POST",
            _VOLUMES_PATH,
            body=dict(params),
            retry=billed_post_retry(),
            credential="compute",
            idempotency_key=_idempotency_key(idempotency_key),
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeVolume, response.data))

    @endpoint("GET", _VOLUMES_PATH, billed=False)
    def list(
        self,
        *,
        limit: int | None = None,
        after: str | None = None,
        before: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeVolumeList]:
        """Lists the network volumes; see :meth:`ComputeVolumes.list`."""
        response = self._send(
            "GET",
            _VOLUMES_PATH,
            query=_query(limit=limit, after=after, before=before),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeVolumeList, response.data))

    @endpoint("GET", _VOLUME_PATH, billed=False)
    def retrieve(
        self,
        volume_id: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeVolume]:
        """Retrieves a network volume; see :meth:`ComputeVolumes.retrieve`."""
        response = self._send(
            "GET",
            _volume_path(volume_id),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeVolume, response.data))

    @endpoint("DELETE", _VOLUME_PATH, billed=False)
    def delete(
        self,
        volume_id: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeVolumeDeleted]:
        """Deletes a network volume; see :meth:`ComputeVolumes.delete`."""
        response = self._send(
            "DELETE",
            _volume_path(volume_id),
            retry=non_idempotent_post_retry(),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeVolumeDeleted, response.data))


class ComputeVolumes(SyncAPIResource):
    """Network volumes: ``/compute/volumes``."""

    @property
    def with_response(self) -> ComputeVolumesWithResponse:
        """The same methods, returning the whole :class:`~devupai.APIResponse` (headers, request id, warnings)."""
        return ComputeVolumesWithResponse(self._client)

    @endpoint("POST", _VOLUMES_PATH, billed=True)
    def create(
        self,
        *,
        idempotency_key: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: Unpack[ComputeVolumeCreateParams],
    ) -> ComputeVolume:
        """Creates a network volume in a region from ``compute.regions.list()``.

        Every attempt sends the same ``Idempotency-Key``: ``idempotency_key`` when given, else a new UUID. After a
        timeout or a ``409 duplicate_request``, send the same create again with
        ``idempotency_key=error.idempotency_key``.

        Example::

            volume = client.compute.volumes.create(name="<volume-name>", size_gb=size_gb, region="<region-id>")
        """
        return self.with_response.create(
            idempotency_key=idempotency_key,
            extra_headers=extra_headers,
            timeout=timeout,
            max_retries=max_retries,
            **params,
        ).data

    @endpoint("GET", _VOLUMES_PATH, billed=False)
    def list(
        self,
        *,
        limit: int | None = None,
        after: str | None = None,
        before: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeVolumeList:
        """Lists the network volumes, newest first. Page with ``after=page.last_id`` while ``page.has_more`` is
        ``True``.

        Example::

            page = client.compute.volumes.list()
        """
        return self.with_response.list(
            limit=limit,
            after=after,
            before=before,
            extra_headers=extra_headers,
            timeout=timeout,
            max_retries=max_retries,
        ).data

    @endpoint("GET", _VOLUME_PATH, billed=False)
    def retrieve(
        self,
        volume_id: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeVolume:
        """Retrieves a network volume by its id.

        Example::

            volume = client.compute.volumes.retrieve("<volume-id>")
        """
        return self.with_response.retrieve(
            volume_id, extra_headers=extra_headers, timeout=timeout, max_retries=max_retries
        ).data

    @endpoint("DELETE", _VOLUME_PATH, billed=False)
    def delete(
        self,
        volume_id: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeVolumeDeleted:
        """Deletes a network volume that no instance uses.

        Example::

            deleted = client.compute.volumes.delete("<volume-id>")
        """
        return self.with_response.delete(
            volume_id, extra_headers=extra_headers, timeout=timeout, max_retries=max_retries
        ).data


class Compute(SyncAPIResource):
    """DEVUP Compute: the catalog, quotes, limits, usage, instances and network volumes.

    Every method sends the compute API key (``compute_api_key=`` or ``DEVUP_COMPUTE_KEY``). Use it server-side only.
    """

    def __init__(self, client: DevupAI) -> None:
        super().__init__(client)
        self.gpu_types: ComputeGpuTypes = ComputeGpuTypes(client)
        self.cpu_types: ComputeCpuTypes = ComputeCpuTypes(client)
        self.regions: ComputeRegions = ComputeRegions(client)
        self.templates: ComputeTemplates = ComputeTemplates(client)
        self.quotes: ComputeQuotes = ComputeQuotes(client)
        self.limits: ComputeLimitsResource = ComputeLimitsResource(client)
        self.usage: ComputeUsage = ComputeUsage(client)
        self.instances: ComputeInstances = ComputeInstances(client)
        self.volumes: ComputeVolumes = ComputeVolumes(client)


# ===================================================================================================================
# Async
# ===================================================================================================================


class AsyncComputeGpuTypesWithResponse(AsyncAPIResource):
    """The methods of :class:`AsyncComputeGpuTypes`, returning the whole :class:`~devupai.APIResponse`."""

    @endpoint("GET", _GPU_TYPES_PATH, billed=False)
    async def list(
        self,
        *,
        include: Literal["unavailable"] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeGpuTypeList]:
        """Lists the GPU types; see :meth:`AsyncComputeGpuTypes.list`."""
        response = await self._send(
            "GET",
            _GPU_TYPES_PATH,
            query=_query(include=include),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeGpuTypeList, response.data))


class AsyncComputeGpuTypes(AsyncAPIResource):
    """GPU types: ``GET /compute/gpu-types``."""

    @property
    def with_response(self) -> AsyncComputeGpuTypesWithResponse:
        """The same methods, returning the whole :class:`~devupai.APIResponse` (headers, request id, warnings)."""
        return AsyncComputeGpuTypesWithResponse(self._client)

    @endpoint("GET", _GPU_TYPES_PATH, billed=False)
    async def list(
        self,
        *,
        include: Literal["unavailable"] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeGpuTypeList:
        """Lists the GPU types you can deploy now; ``include="unavailable"`` adds the others.

        Example::

            gpu_types = await client.compute.gpu_types.list()
        """
        response = await self.with_response.list(
            include=include, extra_headers=extra_headers, timeout=timeout, max_retries=max_retries
        )
        return response.data


class AsyncComputeCpuTypesWithResponse(AsyncAPIResource):
    """The methods of :class:`AsyncComputeCpuTypes`, returning the whole :class:`~devupai.APIResponse`."""

    @endpoint("GET", _CPU_TYPES_PATH, billed=False)
    async def list(
        self,
        *,
        include: Literal["unavailable"] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeCpuTypeList]:
        """Lists the CPU types; see :meth:`AsyncComputeCpuTypes.list`."""
        response = await self._send(
            "GET",
            _CPU_TYPES_PATH,
            query=_query(include=include),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeCpuTypeList, response.data))


class AsyncComputeCpuTypes(AsyncAPIResource):
    """CPU types: ``GET /compute/cpu-types``."""

    @property
    def with_response(self) -> AsyncComputeCpuTypesWithResponse:
        """The same methods, returning the whole :class:`~devupai.APIResponse` (headers, request id, warnings)."""
        return AsyncComputeCpuTypesWithResponse(self._client)

    @endpoint("GET", _CPU_TYPES_PATH, billed=False)
    async def list(
        self,
        *,
        include: Literal["unavailable"] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeCpuTypeList:
        """Lists the CPU types you can deploy now, with their sizes; ``include="unavailable"`` adds the others.

        Example::

            cpu_types = await client.compute.cpu_types.list()
        """
        response = await self.with_response.list(
            include=include, extra_headers=extra_headers, timeout=timeout, max_retries=max_retries
        )
        return response.data


class AsyncComputeRegionsWithResponse(AsyncAPIResource):
    """The methods of :class:`AsyncComputeRegions`, returning the whole :class:`~devupai.APIResponse`."""

    @endpoint("GET", _REGIONS_PATH, billed=False)
    async def list(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeRegionList]:
        """Lists the regions; see :meth:`AsyncComputeRegions.list`."""
        response = await self._send(
            "GET",
            _REGIONS_PATH,
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeRegionList, response.data))


class AsyncComputeRegions(AsyncAPIResource):
    """Regions: ``GET /compute/regions``."""

    @property
    def with_response(self) -> AsyncComputeRegionsWithResponse:
        """The same methods, returning the whole :class:`~devupai.APIResponse` (headers, request id, warnings)."""
        return AsyncComputeRegionsWithResponse(self._client)

    @endpoint("GET", _REGIONS_PATH, billed=False)
    async def list(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeRegionList:
        """Lists the regions where network volumes can be created.

        Example::

            regions = await client.compute.regions.list()
        """
        response = await self.with_response.list(extra_headers=extra_headers, timeout=timeout, max_retries=max_retries)
        return response.data


class AsyncComputeTemplatesWithResponse(AsyncAPIResource):
    """The methods of :class:`AsyncComputeTemplates`, returning the whole :class:`~devupai.APIResponse`."""

    @endpoint("GET", _TEMPLATES_PATH, billed=False)
    async def list(
        self,
        *,
        type: Literal["gpu", "cpu"] | None = None,
        gpu_type: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeTemplateList]:
        """Lists the templates; see :meth:`AsyncComputeTemplates.list`."""
        response = await self._send(
            "GET",
            _TEMPLATES_PATH,
            query=_query(type=type, gpu_type=gpu_type),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeTemplateList, response.data))


class AsyncComputeTemplates(AsyncAPIResource):
    """Templates: ``GET /compute/templates``."""

    @property
    def with_response(self) -> AsyncComputeTemplatesWithResponse:
        """The same methods, returning the whole :class:`~devupai.APIResponse` (headers, request id, warnings)."""
        return AsyncComputeTemplatesWithResponse(self._client)

    @endpoint("GET", _TEMPLATES_PATH, billed=False)
    async def list(
        self,
        *,
        type: Literal["gpu", "cpu"] | None = None,
        gpu_type: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeTemplateList:
        """Lists the templates an instance can start from. With ``gpu_type``, each template says whether it supports
        that GPU type (``compatible``).

        Example::

            templates = await client.compute.templates.list(type="gpu")
        """
        response = await self.with_response.list(
            type=type, gpu_type=gpu_type, extra_headers=extra_headers, timeout=timeout, max_retries=max_retries
        )
        return response.data


class AsyncComputeQuotesWithResponse(AsyncAPIResource):
    """The methods of :class:`AsyncComputeQuotes`, returning the whole :class:`~devupai.APIResponse`."""

    @overload
    async def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: Unpack[ComputeGpuQuoteParams],
    ) -> APIResponse[ComputeInstanceQuote]: ...
    @overload
    async def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: Unpack[ComputeCpuQuoteParams],
    ) -> APIResponse[ComputeInstanceQuote]: ...
    @overload
    async def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: Unpack[ComputeVolumeQuoteParams],
    ) -> APIResponse[ComputeVolumeQuote]: ...
    @endpoint("POST", _QUOTES_PATH, billed=False)
    async def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: object,
    ) -> APIResponse[ComputeInstanceQuote] | APIResponse[ComputeVolumeQuote]:
        """Prices a configuration; see :meth:`AsyncComputeQuotes.create`."""
        response = await self._send(
            "POST",
            _QUOTES_PATH,
            body=dict(params),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return _parse_quote(params, response)


class AsyncComputeQuotes(AsyncAPIResource):
    """Quotes: ``POST /compute/quotes``. A quote creates nothing."""

    @property
    def with_response(self) -> AsyncComputeQuotesWithResponse:
        """The same methods, returning the whole :class:`~devupai.APIResponse` (headers, request id, warnings)."""
        return AsyncComputeQuotesWithResponse(self._client)

    @overload
    async def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: Unpack[ComputeGpuQuoteParams],
    ) -> ComputeInstanceQuote: ...
    @overload
    async def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: Unpack[ComputeCpuQuoteParams],
    ) -> ComputeInstanceQuote: ...
    @overload
    async def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: Unpack[ComputeVolumeQuoteParams],
    ) -> ComputeVolumeQuote: ...
    @endpoint("POST", _QUOTES_PATH, billed=False)
    async def create(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: object,
    ) -> ComputeInstanceQuote | ComputeVolumeQuote:
        """Prices a GPU instance, a CPU instance or a network volume (``type``), in DZD. Nothing is created.

        Example::

            quote = await client.compute.quotes.create(type="volume", size_gb=size_gb)
        """
        # The implementation behind the overloads takes any fields: the call goes through its plain signature.
        create = cast("Callable[..., Awaitable[_QuoteResponse]]", self.with_response.create)
        response = await create(extra_headers=extra_headers, timeout=timeout, max_retries=max_retries, **params)
        return response.data


class AsyncComputeLimitsResourceWithResponse(AsyncAPIResource):
    """The methods of :class:`AsyncComputeLimitsResource`, returning the whole :class:`~devupai.APIResponse`."""

    @endpoint("GET", _LIMITS_PATH, billed=False)
    async def retrieve(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeLimits]:
        """Retrieves what the account can start now; see :meth:`AsyncComputeLimitsResource.retrieve`."""
        response = await self._send(
            "GET",
            _LIMITS_PATH,
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeLimits, response.data))


class AsyncComputeLimitsResource(AsyncAPIResource):
    """Limits: ``GET /compute/limits``."""

    @property
    def with_response(self) -> AsyncComputeLimitsResourceWithResponse:
        """The same methods, returning the whole :class:`~devupai.APIResponse` (headers, request id, warnings)."""
        return AsyncComputeLimitsResourceWithResponse(self._client)

    @endpoint("GET", _LIMITS_PATH, billed=False)
    async def retrieve(
        self,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeLimits:
        """Retrieves what the account can start now: live instances and network volumes against their limits, the
        compute data terms, the first top-up and the balance. It also gives how long an ``Idempotency-Key`` is kept
        (``idempotency_window_hours``), and the spending cap of the compute API key that sends the request, with how
        much of it is used.

        Example::

            limits = await client.compute.limits.retrieve()
        """
        response = await self.with_response.retrieve(
            extra_headers=extra_headers, timeout=timeout, max_retries=max_retries
        )
        return response.data


class AsyncComputeUsageWithResponse(AsyncAPIResource):
    """The methods of :class:`AsyncComputeUsage`, returning the whole :class:`~devupai.APIResponse`."""

    @endpoint("GET", _USAGE_PATH, billed=False)
    async def retrieve(
        self,
        *,
        start_time: str | None = None,
        end_time: str | None = None,
        granularity: Literal["day", "month"] | None = None,
        type: Literal["gpu", "cpu", "volume", "all"] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeUsageTotals]:
        """Retrieves the compute charge sums; see :meth:`AsyncComputeUsage.retrieve`."""
        response = await self._send(
            "GET",
            _USAGE_PATH,
            query=_query(start_time=start_time, end_time=end_time, granularity=granularity, type=type),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeUsageTotals, response.data))


class AsyncComputeUsage(AsyncAPIResource):
    """Usage: ``GET /compute/usage``."""

    @property
    def with_response(self) -> AsyncComputeUsageWithResponse:
        """The same methods, returning the whole :class:`~devupai.APIResponse` (headers, request id, warnings)."""
        return AsyncComputeUsageWithResponse(self._client)

    @endpoint("GET", _USAGE_PATH, billed=False)
    async def retrieve(
        self,
        *,
        start_time: str | None = None,
        end_time: str | None = None,
        granularity: Literal["day", "month"] | None = None,
        type: Literal["gpu", "cpu", "volume", "all"] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeUsageTotals:
        """Retrieves the compute charge sums by day or by month. ``start_time`` and ``end_time`` are Unix seconds as
        strings of digits; the amounts are 6-decimal strings in DZD.

        Example::

            usage = await client.compute.usage.retrieve(granularity="day")
        """
        response = await self.with_response.retrieve(
            start_time=start_time,
            end_time=end_time,
            granularity=granularity,
            type=type,
            extra_headers=extra_headers,
            timeout=timeout,
            max_retries=max_retries,
        )
        return response.data


class AsyncComputeInstanceCredentialsWithResponse(AsyncAPIResource):
    """The methods of :class:`AsyncComputeInstanceCredentials`, returning the whole :class:`~devupai.APIResponse`."""

    @endpoint("GET", _INSTANCE_CREDENTIALS_PATH, billed=False)
    async def retrieve(
        self,
        instance_id: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeInstanceCredential]:
        """Reads the sign-in credential of an instance; see :meth:`AsyncComputeInstanceCredentials.retrieve`."""
        response = await self._send(
            "GET",
            _instance_path(instance_id, "/credentials"),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeInstanceCredential, response.data))


class AsyncComputeInstanceCredentials(AsyncAPIResource):
    """Instance credentials: ``GET /compute/instances/{id}/credentials``."""

    @property
    def with_response(self) -> AsyncComputeInstanceCredentialsWithResponse:
        """The same methods, returning the whole :class:`~devupai.APIResponse` (headers, request id, warnings)."""
        return AsyncComputeInstanceCredentialsWithResponse(self._client)

    @endpoint("GET", _INSTANCE_CREDENTIALS_PATH, billed=False)
    async def retrieve(
        self,
        instance_id: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeInstanceCredential:
        """Reads the sign-in credential of an instance. ``repr()`` shows ``secret`` as ``'***'``; the attribute gives
        the value. Store it safely and never log it.

        Example::

            credential = await client.compute.instances.credentials.retrieve("<instance-id>")
        """
        response = await self.with_response.retrieve(
            instance_id, extra_headers=extra_headers, timeout=timeout, max_retries=max_retries
        )
        return response.data


class AsyncComputeInstanceChargesWithResponse(AsyncAPIResource):
    """The methods of :class:`AsyncComputeInstanceCharges`, returning the whole :class:`~devupai.APIResponse`."""

    @endpoint("GET", _INSTANCE_CHARGES_PATH, billed=False)
    async def list(
        self,
        instance_id: str,
        *,
        start_time: str | None = None,
        end_time: str | None = None,
        limit: int | None = None,
        after: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeChargeList]:
        """Lists the charge and credit lines of an instance; see :meth:`AsyncComputeInstanceCharges.list`."""
        response = await self._send(
            "GET",
            _instance_path(instance_id, "/charges"),
            query=_query(start_time=start_time, end_time=end_time, limit=limit, after=after),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeChargeList, response.data))


class AsyncComputeInstanceCharges(AsyncAPIResource):
    """Instance charges: ``GET /compute/instances/{id}/charges``."""

    @property
    def with_response(self) -> AsyncComputeInstanceChargesWithResponse:
        """The same methods, returning the whole :class:`~devupai.APIResponse` (headers, request id, warnings)."""
        return AsyncComputeInstanceChargesWithResponse(self._client)

    @endpoint("GET", _INSTANCE_CHARGES_PATH, billed=False)
    async def list(
        self,
        instance_id: str,
        *,
        start_time: str | None = None,
        end_time: str | None = None,
        limit: int | None = None,
        after: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeChargeList:
        """Lists the charge and credit lines of an instance, newest first. Page with ``after=page.last_id`` while
        ``page.has_more`` is ``True``.

        Example::

            charges = await client.compute.instances.charges.list("<instance-id>")
        """
        response = await self.with_response.list(
            instance_id,
            start_time=start_time,
            end_time=end_time,
            limit=limit,
            after=after,
            extra_headers=extra_headers,
            timeout=timeout,
            max_retries=max_retries,
        )
        return response.data


class AsyncComputeInstanceLoadWithResponse(AsyncAPIResource):
    """The methods of :class:`AsyncComputeInstanceLoad`, returning the whole :class:`~devupai.APIResponse`."""

    @endpoint("GET", _INSTANCE_LOAD_PATH, billed=False)
    async def retrieve(
        self,
        instance_id: str,
        *,
        start_time: str | None = None,
        end_time: str | None = None,
        resolution: Literal["auto", "5m", "1h"] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeLoadSeries]:
        """Retrieves the load series of an instance; see :meth:`AsyncComputeInstanceLoad.retrieve`."""
        response = await self._send(
            "GET",
            _instance_path(instance_id, "/load"),
            query=_query(start_time=start_time, end_time=end_time, resolution=resolution),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeLoadSeries, response.data))


class AsyncComputeInstanceLoad(AsyncAPIResource):
    """Instance load: ``GET /compute/instances/{id}/load``."""

    @property
    def with_response(self) -> AsyncComputeInstanceLoadWithResponse:
        """The same methods, returning the whole :class:`~devupai.APIResponse` (headers, request id, warnings)."""
        return AsyncComputeInstanceLoadWithResponse(self._client)

    @endpoint("GET", _INSTANCE_LOAD_PATH, billed=False)
    async def retrieve(
        self,
        instance_id: str,
        *,
        start_time: str | None = None,
        end_time: str | None = None,
        resolution: Literal["auto", "5m", "1h"] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeLoadSeries:
        """Retrieves the CPU, memory and GPU load of an instance over time, in percent.

        Example::

            load = await client.compute.instances.load.retrieve("<instance-id>")
        """
        response = await self.with_response.retrieve(
            instance_id,
            start_time=start_time,
            end_time=end_time,
            resolution=resolution,
            extra_headers=extra_headers,
            timeout=timeout,
            max_retries=max_retries,
        )
        return response.data


class AsyncComputeInstancesWithResponse(AsyncAPIResource):
    """The methods of :class:`AsyncComputeInstances`, returning the whole :class:`~devupai.APIResponse`."""

    @overload
    async def create(
        self,
        *,
        idempotency_key: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: Unpack[ComputeGpuInstanceCreateParams],
    ) -> APIResponse[ComputeCreatedInstance]: ...
    @overload
    async def create(
        self,
        *,
        idempotency_key: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: Unpack[ComputeCpuInstanceCreateParams],
    ) -> APIResponse[ComputeCreatedInstance]: ...
    @endpoint("POST", _INSTANCES_PATH, billed=True)
    async def create(
        self,
        *,
        idempotency_key: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: object,
    ) -> APIResponse[ComputeCreatedInstance]:
        """Creates an instance; see :meth:`AsyncComputeInstances.create`. ``response.idempotency_key`` is the key
        sent."""
        response = await self._send(
            "POST",
            _INSTANCES_PATH,
            body=dict(params),
            retry=billed_post_retry(),
            credential="compute",
            idempotency_key=_idempotency_key(idempotency_key),
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeCreatedInstance, response.data))

    @endpoint("GET", _INSTANCES_PATH, billed=False)
    async def list(
        self,
        *,
        limit: int | None = None,
        after: str | None = None,
        before: str | None = None,
        type: Literal["gpu", "cpu"] | None = None,
        status: ComputeInstanceStatusFilter | None = None,
        name: ComputeInstanceName | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeInstanceList]:
        """Lists the instances; see :meth:`AsyncComputeInstances.list`."""
        response = await self._send(
            "GET",
            _INSTANCES_PATH,
            query=_query(limit=limit, after=after, before=before, type=type, status=status, name=name),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeInstanceList, response.data))

    @endpoint("GET", _INSTANCE_PATH, billed=False)
    async def retrieve(
        self,
        instance_id: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeInstance]:
        """Retrieves an instance; see :meth:`AsyncComputeInstances.retrieve`."""
        response = await self._send(
            "GET",
            _instance_path(instance_id),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeInstance, response.data))

    @endpoint("POST", _INSTANCE_STOP_PATH, billed=False)
    async def stop(
        self,
        instance_id: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeInstance]:
        """Stops an instance; see :meth:`AsyncComputeInstances.stop`."""
        response = await self._send(
            "POST",
            _instance_path(instance_id, "/stop"),
            retry=non_idempotent_post_retry(),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeInstance, response.data))

    @endpoint("POST", _INSTANCE_START_PATH, billed=False)
    async def start(
        self,
        instance_id: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeInstance]:
        """Starts a stopped instance; see :meth:`AsyncComputeInstances.start`."""
        response = await self._send(
            "POST",
            _instance_path(instance_id, "/start"),
            retry=non_idempotent_post_retry(),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeInstance, response.data))

    @endpoint("DELETE", _INSTANCE_PATH, billed=False)
    async def delete(
        self,
        instance_id: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeInstance]:
        """Terminates an instance; see :meth:`AsyncComputeInstances.delete`."""
        response = await self._send(
            "DELETE",
            _instance_path(instance_id),
            retry=non_idempotent_post_retry(),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeInstance, response.data))


class AsyncComputeInstances(AsyncAPIResource):
    """Instances: ``/compute/instances``, with their credentials, charges and load."""

    def __init__(self, client: AsyncDevupAI) -> None:
        super().__init__(client)
        self.credentials: AsyncComputeInstanceCredentials = AsyncComputeInstanceCredentials(client)
        """The sign-in credential of an instance."""
        self.charges: AsyncComputeInstanceCharges = AsyncComputeInstanceCharges(client)
        """The charge and credit lines of an instance."""
        self.load: AsyncComputeInstanceLoad = AsyncComputeInstanceLoad(client)
        """The load series of an instance."""

    @property
    def with_response(self) -> AsyncComputeInstancesWithResponse:
        """The same methods, returning the whole :class:`~devupai.APIResponse` (headers, request id, warnings)."""
        return AsyncComputeInstancesWithResponse(self._client)

    @overload
    async def create(
        self,
        *,
        idempotency_key: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: Unpack[ComputeGpuInstanceCreateParams],
    ) -> ComputeCreatedInstance: ...
    @overload
    async def create(
        self,
        *,
        idempotency_key: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: Unpack[ComputeCpuInstanceCreateParams],
    ) -> ComputeCreatedInstance: ...
    @endpoint("POST", _INSTANCES_PATH, billed=True)
    async def create(
        self,
        *,
        idempotency_key: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: object,
    ) -> ComputeCreatedInstance:
        """Creates a GPU or a CPU instance (``type``). The answer carries the sign-in credential once.

        Every attempt sends the same ``Idempotency-Key``: ``idempotency_key`` when given (letters, digits, ``_`` and
        ``-``), else a new UUID. After a timeout or a ``409 duplicate_request``, send the same create again with
        ``idempotency_key=error.idempotency_key``: while the key is kept (``idempotency_window_hours`` in
        ``compute.limits.retrieve()``), it never creates a second instance.

        ``auto_terminate_after_minutes`` deletes the instance by itself that many minutes after its first start; the
        answer gives the time as ``auto_terminate_at``. It is deleted at this time or shortly after. Charges end when
        it is deleted. A compute API key that has reached its spending cap raises
        :class:`~devupai.PaymentRequiredError` with the code ``budget_exhausted``.

        Example::

            instance = await client.compute.instances.create(type="cpu", cpu_type="<cpu-type-id>", vcpu_count=vcpus)
        """
        # The implementation behind the overloads takes any fields: the call goes through its plain signature.
        create = cast("Callable[..., Awaitable[_CreatedResponse]]", self.with_response.create)
        response = await create(
            idempotency_key=idempotency_key,
            extra_headers=extra_headers,
            timeout=timeout,
            max_retries=max_retries,
            **params,
        )
        return response.data

    @endpoint("GET", _INSTANCES_PATH, billed=False)
    async def list(
        self,
        *,
        limit: int | None = None,
        after: str | None = None,
        before: str | None = None,
        type: Literal["gpu", "cpu"] | None = None,
        status: ComputeInstanceStatusFilter | None = None,
        name: ComputeInstanceName | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeInstanceList:
        """Lists the instances, newest first. Page with ``after=page.last_id`` while ``page.has_more`` is ``True``.

        ``name`` lists only the instances whose ``name`` is exactly this value: give each create its own ``name`` to
        find its instance after an answer that did not reach you.

        Example::

            page = await client.compute.instances.list(status="running")
        """
        response = await self.with_response.list(
            limit=limit,
            after=after,
            before=before,
            type=type,
            status=status,
            name=name,
            extra_headers=extra_headers,
            timeout=timeout,
            max_retries=max_retries,
        )
        return response.data

    @endpoint("GET", _INSTANCE_PATH, billed=False)
    async def retrieve(
        self,
        instance_id: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeInstance:
        """Retrieves an instance by its id.

        Example::

            instance = await client.compute.instances.retrieve("<instance-id>")
        """
        response = await self.with_response.retrieve(
            instance_id, extra_headers=extra_headers, timeout=timeout, max_retries=max_retries
        )
        return response.data

    @endpoint("POST", _INSTANCE_STOP_PATH, billed=False)
    async def stop(
        self,
        instance_id: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeInstance:
        """Stops a running instance. A stopped instance keeps its disks, at the stopped price.

        Example::

            instance = await client.compute.instances.stop("<instance-id>")
        """
        response = await self.with_response.stop(
            instance_id, extra_headers=extra_headers, timeout=timeout, max_retries=max_retries
        )
        return response.data

    @endpoint("POST", _INSTANCE_START_PATH, billed=False)
    async def start(
        self,
        instance_id: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeInstance:
        """Starts a stopped instance.

        Example::

            instance = await client.compute.instances.start("<instance-id>")
        """
        response = await self.with_response.start(
            instance_id, extra_headers=extra_headers, timeout=timeout, max_retries=max_retries
        )
        return response.data

    @endpoint("DELETE", _INSTANCE_PATH, billed=False)
    async def delete(
        self,
        instance_id: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeInstance:
        """Terminates an instance and deletes its disks. A network volume it uses is kept.

        Example::

            instance = await client.compute.instances.delete("<instance-id>")
        """
        response = await self.with_response.delete(
            instance_id, extra_headers=extra_headers, timeout=timeout, max_retries=max_retries
        )
        return response.data


class AsyncComputeVolumesWithResponse(AsyncAPIResource):
    """The methods of :class:`AsyncComputeVolumes`, returning the whole :class:`~devupai.APIResponse`."""

    @endpoint("POST", _VOLUMES_PATH, billed=True)
    async def create(
        self,
        *,
        idempotency_key: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: Unpack[ComputeVolumeCreateParams],
    ) -> APIResponse[ComputeVolume]:
        """Creates a network volume; see :meth:`AsyncComputeVolumes.create`. ``response.idempotency_key`` is the
        key sent."""
        response = await self._send(
            "POST",
            _VOLUMES_PATH,
            body=dict(params),
            retry=billed_post_retry(),
            credential="compute",
            idempotency_key=_idempotency_key(idempotency_key),
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeVolume, response.data))

    @endpoint("GET", _VOLUMES_PATH, billed=False)
    async def list(
        self,
        *,
        limit: int | None = None,
        after: str | None = None,
        before: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeVolumeList]:
        """Lists the network volumes; see :meth:`AsyncComputeVolumes.list`."""
        response = await self._send(
            "GET",
            _VOLUMES_PATH,
            query=_query(limit=limit, after=after, before=before),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeVolumeList, response.data))

    @endpoint("GET", _VOLUME_PATH, billed=False)
    async def retrieve(
        self,
        volume_id: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeVolume]:
        """Retrieves a network volume; see :meth:`AsyncComputeVolumes.retrieve`."""
        response = await self._send(
            "GET",
            _volume_path(volume_id),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeVolume, response.data))

    @endpoint("DELETE", _VOLUME_PATH, billed=False)
    async def delete(
        self,
        volume_id: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> APIResponse[ComputeVolumeDeleted]:
        """Deletes a network volume; see :meth:`AsyncComputeVolumes.delete`."""
        response = await self._send(
            "DELETE",
            _volume_path(volume_id),
            retry=non_idempotent_post_retry(),
            credential="compute",
            options=options(timeout=timeout, max_retries=max_retries, extra_headers=extra_headers),
        )
        return with_data(response, parse_model(ComputeVolumeDeleted, response.data))


class AsyncComputeVolumes(AsyncAPIResource):
    """Network volumes: ``/compute/volumes``."""

    @property
    def with_response(self) -> AsyncComputeVolumesWithResponse:
        """The same methods, returning the whole :class:`~devupai.APIResponse` (headers, request id, warnings)."""
        return AsyncComputeVolumesWithResponse(self._client)

    @endpoint("POST", _VOLUMES_PATH, billed=True)
    async def create(
        self,
        *,
        idempotency_key: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        **params: Unpack[ComputeVolumeCreateParams],
    ) -> ComputeVolume:
        """Creates a network volume in a region from ``compute.regions.list()``.

        Every attempt sends the same ``Idempotency-Key``: ``idempotency_key`` when given, else a new UUID. After a
        timeout or a ``409 duplicate_request``, send the same create again with
        ``idempotency_key=error.idempotency_key``.

        Example::

            volume = await client.compute.volumes.create(name="<volume-name>", size_gb=size_gb, region="<region-id>")
        """
        response = await self.with_response.create(
            idempotency_key=idempotency_key,
            extra_headers=extra_headers,
            timeout=timeout,
            max_retries=max_retries,
            **params,
        )
        return response.data

    @endpoint("GET", _VOLUMES_PATH, billed=False)
    async def list(
        self,
        *,
        limit: int | None = None,
        after: str | None = None,
        before: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeVolumeList:
        """Lists the network volumes, newest first. Page with ``after=page.last_id`` while ``page.has_more`` is
        ``True``.

        Example::

            page = await client.compute.volumes.list()
        """
        response = await self.with_response.list(
            limit=limit,
            after=after,
            before=before,
            extra_headers=extra_headers,
            timeout=timeout,
            max_retries=max_retries,
        )
        return response.data

    @endpoint("GET", _VOLUME_PATH, billed=False)
    async def retrieve(
        self,
        volume_id: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeVolume:
        """Retrieves a network volume by its id.

        Example::

            volume = await client.compute.volumes.retrieve("<volume-id>")
        """
        response = await self.with_response.retrieve(
            volume_id, extra_headers=extra_headers, timeout=timeout, max_retries=max_retries
        )
        return response.data

    @endpoint("DELETE", _VOLUME_PATH, billed=False)
    async def delete(
        self,
        volume_id: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> ComputeVolumeDeleted:
        """Deletes a network volume that no instance uses.

        Example::

            deleted = await client.compute.volumes.delete("<volume-id>")
        """
        response = await self.with_response.delete(
            volume_id, extra_headers=extra_headers, timeout=timeout, max_retries=max_retries
        )
        return response.data


class AsyncCompute(AsyncAPIResource):
    """DEVUP Compute: the catalog, quotes, limits, usage, instances and network volumes.

    Every method sends the compute API key (``compute_api_key=`` or ``DEVUP_COMPUTE_KEY``). Use it server-side only.
    """

    def __init__(self, client: AsyncDevupAI) -> None:
        super().__init__(client)
        self.gpu_types: AsyncComputeGpuTypes = AsyncComputeGpuTypes(client)
        self.cpu_types: AsyncComputeCpuTypes = AsyncComputeCpuTypes(client)
        self.regions: AsyncComputeRegions = AsyncComputeRegions(client)
        self.templates: AsyncComputeTemplates = AsyncComputeTemplates(client)
        self.quotes: AsyncComputeQuotes = AsyncComputeQuotes(client)
        self.limits: AsyncComputeLimitsResource = AsyncComputeLimitsResource(client)
        self.usage: AsyncComputeUsage = AsyncComputeUsage(client)
        self.instances: AsyncComputeInstances = AsyncComputeInstances(client)
        self.volumes: AsyncComputeVolumes = AsyncComputeVolumes(client)
