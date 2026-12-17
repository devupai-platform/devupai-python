"""Types of DEVUP Compute: ``/v1/compute/*`` (instances, network volumes, the catalog, quotes, limits and usage).

Ids and type ids are plain strings; a state, status or kind field also accepts a value added later. Every ``_dzd``
figure is passed through as the API sends it: a JSON number stays a ``float``, and the 6-decimal strings of usage and
charges stay ``str``.
"""

# No ``from __future__ import annotations`` here: it would empty ``__required_keys__`` of the TypedDicts.

from collections.abc import Iterator
from typing import Any, Literal, Required, TypeAlias, TypedDict

from devupai.types._base import DevupModel

__all__ = [
    # ids and enums
    "ComputeAvailability",
    "ComputeChargeId",
    "ComputeInstanceId",
    "ComputeInstanceName",
    "ComputeInstanceStatus",
    "ComputeInstanceStatusFilter",
    "ComputeRegionId",
    "ComputeTypeId",
    "ComputeVolumeId",
    # lists
    "ComputeListBase",
    # catalog
    "ComputeCpuSize",
    "ComputeCpuType",
    "ComputeCpuTypeList",
    "ComputeGpuType",
    "ComputeGpuTypeList",
    "ComputeRegion",
    "ComputeRegionList",
    "ComputeTemplate",
    "ComputeTemplateInput",
    "ComputeTemplateList",
    "ComputeTemplateModelInput",
    "ComputeTemplatePort",
    "ComputeTemplateTokenInput",
    # quotes
    "ComputeCpuQuoteParams",
    "ComputeGpuQuoteParams",
    "ComputeInstanceQuote",
    "ComputeInstanceQuoteRates",
    "ComputeQuote",
    "ComputeQuoteParams",
    "ComputeVolumeQuote",
    "ComputeVolumeQuoteLargeTier",
    "ComputeVolumeQuoteParams",
    # limits and usage
    "ComputeLimits",
    "ComputeLimitsConsent",
    "ComputeUsageBucket",
    "ComputeUsageRange",
    "ComputeUsageSums",
    "ComputeUsageTotals",
    # instances
    "ComputeCpuInstanceCreateParams",
    "ComputeCreatedInstance",
    "ComputeCreatedInstanceCredential",
    "ComputeGpuInstanceCreateParams",
    "ComputeInstance",
    "ComputeInstanceAccess",
    "ComputeInstanceConnection",
    "ComputeInstanceConnectionPort",
    "ComputeInstanceConnectionSsh",
    "ComputeInstanceCreateParams",
    "ComputeInstanceCredential",
    "ComputeInstanceCredentialInfo",
    "ComputeInstanceList",
    "ComputeInstancePrice",
    "ComputeInstanceTemplate",
    "ComputeRegionSummary",
    "ComputeTemplateInputsParam",
    # charges and load
    "ComputeCharge",
    "ComputeChargeList",
    "ComputeChargeRates",
    "ComputeLoadGpu",
    "ComputeLoadPoint",
    "ComputeLoadSeries",
    "ComputeLoadValue",
    # volumes
    "ComputeVolume",
    "ComputeVolumeCreateParams",
    "ComputeVolumeDeleted",
    "ComputeVolumeList",
]

_SECRET_MASK = "***"

# --- ids and enums -------------------------------------------------------------------------------------------------

ComputeInstanceId: TypeAlias = str
"""An instance id: ``gpu_…`` for a GPU instance, ``cpu_…`` for a CPU instance."""
ComputeVolumeId: TypeAlias = str
"""A network volume id: ``vol_…``."""
ComputeChargeId: TypeAlias = str
"""A charge line id: ``chg_…``."""
ComputeRegionId: TypeAlias = str
"""A region id from ``compute.regions.list()``: ``dc_…``."""
ComputeTypeId: TypeAlias = str
"""A GPU type id or a CPU type id, as the catalog lists it."""
ComputeInstanceName: TypeAlias = str
"""A name for an instance: printable ASCII without ``"``, ``\\``, ``{``, ``}``, ``(`` or ``)``, and no space at either
end."""

ComputeAvailability: TypeAlias = Literal["high", "medium", "low", "unavailable"] | str
"""How available a type is now. A value added later is kept as the string."""

ComputeInstanceStatus: TypeAlias = (
    Literal["pending", "running", "stopping", "stopped", "terminating", "terminated", "failed"] | str
)
"""The state of an instance. A value added later is kept as the string."""

ComputeInstanceStatusFilter: TypeAlias = Literal["pending", "running", "stopped", "terminating", "terminated", "failed"]
"""The ``status`` filter of ``compute.instances.list()``."""


# --- lists ---------------------------------------------------------------------------------------------------------


class ComputeListBase(DevupModel):
    """The fields every compute list has. Page with ``after=page.last_id`` while ``has_more`` is ``True``."""

    object: Literal["list"] | str
    has_more: bool
    """Whether more items follow in the direction of travel. Always ``False`` on the catalog lists."""
    first_id: str | None
    """The id of the first item of ``data``, or ``None`` when ``data`` is empty."""
    last_id: str | None
    """The id of the last item of ``data``, or ``None`` when ``data`` is empty."""


# --- catalog -------------------------------------------------------------------------------------------------------


class ComputeGpuType(DevupModel):
    """A GPU type of the catalog."""

    id: ComputeTypeId
    object: Literal["compute.gpu_type"] | str
    name: str
    category: str
    vram_gb: int
    """The memory of one GPU, in GB."""
    max_gpu_count: int
    """The largest number of GPUs of this type one instance can have."""
    availability: ComputeAvailability
    offered: bool
    """Whether the type can be deployed now."""
    countries: list[str]
    """The countries (ISO 3166-1 alpha-2 codes) where an instance of this type can be placed."""
    price_per_hour_dzd: float | None
    """The price of one GPU per running hour, in DZD; ``None`` when the type is not offered now."""


class ComputeGpuTypeList(ComputeListBase):
    """The answer of ``compute.gpu_types.list()``."""

    data: list[ComputeGpuType]


class ComputeCpuSize(DevupModel):
    """A size of a CPU type. Send its ``vcpu_count`` to create a CPU instance."""

    vcpu_count: int
    memory_gb: float
    price_per_hour_dzd: float | None
    """The price of this size per running hour, in DZD."""


class ComputeCpuType(DevupModel):
    """A CPU type of the catalog."""

    id: ComputeTypeId
    object: Literal["compute.cpu_type"] | str
    name: str
    category: str
    memory_gb_per_vcpu: float
    vcpu_min: int
    vcpu_max: int
    price_per_vcpu_hour_dzd: float | None
    """The price of one vCPU per running hour, in DZD; ``None`` when the type is not offered now."""
    sizes: list[ComputeCpuSize]
    """The sizes you can create; empty when the type is not offered now."""
    availability: ComputeAvailability
    offered: bool
    """Whether the type can be deployed now."""
    countries: list[str]
    """The countries (ISO 3166-1 alpha-2 codes) where an instance of this type can be placed."""


class ComputeCpuTypeList(ComputeListBase):
    """The answer of ``compute.cpu_types.list()``."""

    data: list[ComputeCpuType]


class ComputeRegion(DevupModel):
    """A region where network volumes can be created."""

    id: ComputeRegionId
    object: Literal["compute.region"] | str
    name: str
    country: str
    """The country of the region (ISO 3166-1 alpha-2 code)."""
    volume_types: list[Literal["standard", "high_performance"] | str]
    """The network volume types this region offers."""
    s3_compatible: bool


class ComputeRegionList(ComputeListBase):
    """The answer of ``compute.regions.list()``."""

    data: list[ComputeRegion]


class ComputeTemplatePort(DevupModel):
    """A port a template serves on inside the instance."""

    port: int
    protocol: Literal["http", "tcp"] | str


class ComputeTemplateModelInput(DevupModel):
    """The ``model`` input of a template: the model the template starts."""

    name: Literal["model"] | str
    label: str
    required: Literal[False] | bool
    default: str
    """The model the template starts when ``template_inputs["model"]`` is not sent."""
    pattern: str
    """The pattern a ``template_inputs["model"]`` value must match."""
    max_length: int
    hint: str


class ComputeTemplateTokenInput(DevupModel):
    """A secret input of a template. Its value is never returned by the API."""

    name: Literal["hf_token"] | str
    label: str
    required: Literal[False] | bool
    secret: Literal[True] | bool
    hint: str


ComputeTemplateInput: TypeAlias = ComputeTemplateModelInput | ComputeTemplateTokenInput
"""A value you can send in ``template_inputs`` when you create an instance with the template."""


class ComputeTemplate(DevupModel):
    """A template an instance starts from. Send its ``id`` as ``template`` when you create an instance."""

    id: str
    object: Literal["compute.template"] | str
    type: Literal["gpu", "cpu"] | str
    name: str
    category: str
    author: str
    logo_url: str
    source: Literal["devup", "third_party"] | str
    ssh: bool
    jupyter: bool
    web: bool
    description: str | None = None
    group: str | None = None
    image: str | None = None
    framework: str | None = None
    default: bool | None = None
    cuda: str | None = None
    python: str | None = None
    os: str | None = None
    compatible: bool | None = None
    """Sent when you list with ``gpu_type``: whether the template supports that GPU type."""
    reason: str | None = None
    ports: list[ComputeTemplatePort] | None = None
    inputs: list[ComputeTemplateInput] | None = None
    auth: str | None = None
    gpu_counts: list[int] | None = None
    """The GPU counts this template accepts; absent when it accepts every count of the GPU type."""
    credential_kind: Literal["jupyter", "api_key", "admin_password"] | str | None = None


class ComputeTemplateList(ComputeListBase):
    """The answer of ``compute.templates.list()``."""

    data: list[ComputeTemplate]


# --- quotes --------------------------------------------------------------------------------------------------------


class ComputeGpuQuoteParams(TypedDict, total=False):
    """The body of ``compute.quotes.create(type="gpu", ...)``."""

    type: Required[Literal["gpu"]]
    gpu_type: Required[ComputeTypeId]
    gpu_count: int
    container_disk_gb: Required[int]
    volume_disk_gb: int


class ComputeCpuQuoteParams(TypedDict, total=False):
    """The body of ``compute.quotes.create(type="cpu", ...)``."""

    type: Required[Literal["cpu"]]
    cpu_type: Required[ComputeTypeId]
    vcpu_count: Required[int]
    container_disk_gb: Required[int]


class ComputeVolumeQuoteParams(TypedDict, total=False):
    """The body of ``compute.quotes.create(type="volume", ...)``."""

    type: Required[Literal["volume"]]
    size_gb: Required[int]
    volume_type: Literal["standard", "high_performance"]


ComputeQuoteParams: TypeAlias = ComputeGpuQuoteParams | ComputeCpuQuoteParams | ComputeVolumeQuoteParams
"""The body of ``compute.quotes.create(...)``, chosen by ``type``."""


class ComputeInstanceQuoteRates(DevupModel):
    """The disk and network volume rates a quote uses, in DZD."""

    disk_running_per_gb_month_dzd: float
    disk_stopped_per_gb_month_dzd: float
    volume_standard_per_gb_month_dzd: float
    volume_large_per_gb_month_dzd: float | None
    volume_large_min_gb: int


class ComputeInstanceQuote(DevupModel):
    """The prices of a GPU or CPU instance configuration, in DZD."""

    object: Literal["compute.quote"] | str
    type: Literal["gpu", "cpu"] | str
    gpu_type: str | None = None
    gpu_count: int | None = None
    volume_disk_gb: int | None = None
    cpu_type: str | None = None
    vcpu_count: int | None = None
    container_disk_gb: int
    compute_per_hour_dzd: float
    running_disk_per_hour_dzd: float
    running_per_hour_dzd: float
    """The price per running hour (compute and disks)."""
    stopped_per_hour_dzd: float
    """The price per hour while the instance is stopped."""
    first_hour_hold_dzd: float
    """The balance a create or a start needs: one hour of this configuration."""
    rates: ComputeInstanceQuoteRates


class ComputeVolumeQuoteLargeTier(DevupModel):
    """The price per GB per month from a size on, for large volumes."""

    min_gb: int
    per_gb_month_dzd: float


class ComputeVolumeQuote(DevupModel):
    """The prices of a network volume, in DZD."""

    object: Literal["compute.quote"] | str
    type: Literal["volume"] | str
    size_gb: int
    volume_type: Literal["standard", "high_performance"] | str
    per_month_dzd: float
    """The price of this volume per month. A create needs this balance."""
    per_gb_month_dzd: float
    large_tier: ComputeVolumeQuoteLargeTier | None


ComputeQuote: TypeAlias = ComputeInstanceQuote | ComputeVolumeQuote
"""The answer of ``compute.quotes.create(...)``: an instance quote, or a volume quote for ``type="volume"``."""


# --- limits and usage ----------------------------------------------------------------------------------------------


class ComputeLimitsConsent(DevupModel):
    """The compute data terms. Accept them in the DEVUP AI dashboard."""

    accepted: bool
    version: str | None
    countries: list[str]


class ComputeLimits(DevupModel):
    """The answer of ``compute.limits.retrieve()``: what the account can start now."""

    object: Literal["compute.limits"] | str
    max_live_instances: int | None
    """The most instances that can be starting or running at once; ``None`` when no limit is set."""
    live_instances: int
    max_network_volumes: int | None
    """The most network volumes the account can have; ``None`` when no limit is set."""
    network_volumes: int
    consent: ComputeLimitsConsent
    top_up_ready: bool
    """Whether the first top-up is done."""
    access_restricted: bool
    balance_dzd: float
    ssh_key_set: bool
    idempotency_window_hours: int
    """How long an ``Idempotency-Key`` of a create is kept after its first use, in hours. A create sent again with the
    same key and body within this time returns the first answer."""
    spending_cap_dzd: float | None
    """The spending cap of the compute API key that sent the request, in DZD; ``None`` when the key has no cap."""
    spending_cap_used_dzd: float | None
    """The charges, less refunds, of the instances and volumes this key created, in DZD, counted against
    ``spending_cap_dzd``; ``None`` when the key has no cap."""


class ComputeUsageRange(DevupModel):
    """The period an answer covers, in Unix seconds."""

    start_at: int
    end_at: int


class ComputeUsageSums(DevupModel):
    """Charge sums, in DZD as 6-decimal strings, and running and stopped seconds."""

    gpu_dzd: str
    cpu_dzd: str
    volume_dzd: str
    credits_dzd: str
    total_dzd: str
    """The charges less the credits."""
    gpu_running_seconds: int
    cpu_running_seconds: int
    stopped_seconds: int


class ComputeUsageBucket(ComputeUsageSums):
    """The sums of one day or one month."""

    date: str
    """The day (``YYYY-MM-DD``) or the month (``YYYY-MM``)."""


class ComputeUsageTotals(DevupModel):
    """The answer of ``compute.usage.retrieve()``."""

    object: Literal["compute.usage_totals"] | str
    granularity: Literal["day", "month"] | str
    range: ComputeUsageRange
    buckets: list[ComputeUsageBucket]
    totals: ComputeUsageSums


# --- instances -----------------------------------------------------------------------------------------------------


class ComputeRegionSummary(DevupModel):
    """Where an instance or a network volume is placed."""

    id: ComputeRegionId
    name: str
    country: str


class ComputeInstanceTemplate(DevupModel):
    """The template an instance started from."""

    id: str | None
    name: str
    model: str | None
    """The model the template started, when it takes one."""


class ComputeInstanceAccess(DevupModel):
    """How an instance can be reached."""

    ssh: bool
    jupyter: bool
    web: bool


class ComputeInstanceCredentialInfo(DevupModel):
    """The kind of sign-in credential an instance has. Read it with ``compute.instances.credentials.retrieve()``."""

    kind: Literal["jupyter", "api_key", "admin_password"] | str


class ComputeInstanceConnectionSsh(DevupModel):
    """The SSH address of a running instance."""

    host: str
    port: int
    user: Literal["root"] | str


class ComputeInstanceConnectionPort(DevupModel):
    """A public port of a running instance."""

    ip: str
    private_port: int
    public_port: int
    protocol: Literal["tcp"] | str
    is_public: Literal[True] | bool


class ComputeInstanceConnection(DevupModel):
    """How to reach a running instance."""

    ssh: ComputeInstanceConnectionSsh | None
    ports: list[ComputeInstanceConnectionPort]


class ComputeInstancePrice(DevupModel):
    """The prices of an instance, in DZD."""

    compute_per_hour_dzd: float
    running_per_hour_dzd: float
    stopped_per_hour_dzd: float
    stopped_minimum_applies: bool


class _ComputeInstanceFields(DevupModel):
    """The fields an instance and a created instance share."""

    id: ComputeInstanceId
    object: Literal["compute.instance"] | str
    type: Literal["gpu", "cpu"] | str
    name: str
    status: ComputeInstanceStatus
    gpu_type: str | None
    gpu_count: int | None
    cpu_type: str | None
    vcpu_count: int | None
    memory_gb: float | None
    container_disk_gb: int
    volume_disk_gb: int
    network_volume: ComputeVolumeId | None
    region: ComputeRegionSummary | None
    template: ComputeInstanceTemplate | None
    access: ComputeInstanceAccess
    connection: ComputeInstanceConnection | None
    """How to reach the instance while it is ``running``; ``None`` otherwise."""
    web_url: str | None
    endpoint_url: str | None = None
    web_ready: bool
    price: ComputeInstancePrice
    hf_token_set: bool | None
    created_at: int
    """Unix seconds."""
    started_at: int | None
    ended_at: int | None
    auto_terminate_at: int | None
    """When the instance is deleted by itself, in Unix seconds, from ``auto_terminate_after_minutes`` of the create;
    ``None`` when the create set no time. It is deleted at this time or shortly after. Charges end when it is
    deleted."""


class ComputeInstance(_ComputeInstanceFields):
    """A GPU or CPU instance."""

    credential: ComputeInstanceCredentialInfo | None


class ComputeInstanceList(ComputeListBase):
    """The answer of ``compute.instances.list()``."""

    data: list[ComputeInstance]


def _masked_repr_args(args: Iterator[tuple[str | None, Any]]) -> Iterator[tuple[str | None, Any]]:
    """The repr arguments of a credential, with ``secret`` shown as ``'***'``."""
    for name, value in args:
        yield name, (_SECRET_MASK if name == "secret" and value is not None else value)


class ComputeCreatedInstanceCredential(DevupModel):
    """The sign-in credential of a created instance. ``repr()`` shows ``secret`` as ``'***'``; the attribute,
    ``model_dump()`` and ``to_dict()`` give the value. ``secret`` is ``None`` when it cannot be read now: read it
    later with ``compute.instances.credentials.retrieve()``."""

    kind: Literal["jupyter", "api_key", "admin_password"] | str
    login: str | None
    secret: str | None = None

    def __repr_args__(self) -> Iterator[tuple[str | None, Any]]:
        return _masked_repr_args(iter(super().__repr_args__()))


class ComputeCreatedInstance(_ComputeInstanceFields):
    """The answer of ``compute.instances.create()``: the instance, with its sign-in credential once."""

    credential: ComputeCreatedInstanceCredential | None


class ComputeInstanceCredential(DevupModel):
    """The answer of ``compute.instances.credentials.retrieve()``. ``repr()`` shows ``secret`` as ``'***'``; the
    attribute, ``model_dump()`` and ``to_dict()`` give the value. Store it safely and never log it."""

    object: Literal["compute.instance_credential"] | str
    instance_id: ComputeInstanceId
    kind: Literal["jupyter", "api_key", "admin_password"] | str
    login: str | None
    secret: str

    def __repr_args__(self) -> Iterator[tuple[str | None, Any]]:
        return _masked_repr_args(iter(super().__repr_args__()))


class ComputeTemplateInputsParam(TypedDict, total=False):
    """Values for the template's ``inputs``. Send only the inputs the template lists."""

    model: str
    hf_token: str
    """A secret; it is never returned by the API."""


class ComputeGpuInstanceCreateParams(TypedDict, total=False):
    """The body of ``compute.instances.create(type="gpu", ...)``."""

    type: Required[Literal["gpu"]]
    name: ComputeInstanceName
    gpu_type: Required[ComputeTypeId]
    gpu_count: int
    template: Required[str]
    template_inputs: ComputeTemplateInputsParam
    container_disk_gb: int
    volume_disk_gb: int
    network_volume: ComputeVolumeId
    auto_terminate_after_minutes: int
    """Delete the instance by itself this many minutes after its first start (see ``auto_terminate_at``). A value
    outside the allowed range raises a 400 ``validation_error`` whose message names the range."""


class ComputeCpuInstanceCreateParams(TypedDict, total=False):
    """The body of ``compute.instances.create(type="cpu", ...)``."""

    type: Required[Literal["cpu"]]
    name: ComputeInstanceName
    cpu_type: Required[ComputeTypeId]
    vcpu_count: Required[int]
    template: str
    container_disk_gb: int
    network_volume: ComputeVolumeId
    auto_terminate_after_minutes: int
    """Delete the instance by itself this many minutes after its first start (see ``auto_terminate_at``). A value
    outside the allowed range raises a 400 ``validation_error`` whose message names the range."""


ComputeInstanceCreateParams: TypeAlias = ComputeGpuInstanceCreateParams | ComputeCpuInstanceCreateParams
"""The body of ``compute.instances.create(...)``, chosen by ``type``."""


# --- charges and load ----------------------------------------------------------------------------------------------


class ComputeChargeRates(DevupModel):
    """The rates a charge line used."""

    compute_per_hour_dzd: str | None
    container_disk_gb: int | None
    volume_disk_gb: int | None


class ComputeCharge(DevupModel):
    """A charge or credit line of an instance. Amounts are 6-decimal strings in DZD."""

    id: ComputeChargeId
    object: Literal["compute.usage_charge"] | str
    type: Literal["charge", "credit"] | str
    billed_status: Literal["running", "stopped"] | str | None
    period_start_at: int | None
    period_end_at: int | None
    seconds: int | None
    amount_dzd: str
    compute_dzd: str | None
    disk_dzd: str | None
    stopped_minimum_applied: bool | None
    rates: ComputeChargeRates
    trigger: str


class ComputeChargeList(ComputeListBase):
    """The answer of ``compute.instances.charges.list()``."""

    data: list[ComputeCharge]
    range: ComputeUsageRange


class ComputeLoadValue(DevupModel):
    """An average and a peak, in percent; ``None`` when no sample covers the step."""

    avg: int | None
    max: int | None


class ComputeLoadGpu(DevupModel):
    """The load of one GPU in a step."""

    util: ComputeLoadValue
    memory: ComputeLoadValue


class ComputeLoadPoint(DevupModel):
    """One step of a load series."""

    at: int
    """Unix seconds at the start of the step."""
    cpu: ComputeLoadValue
    memory: ComputeLoadValue
    gpus: list[ComputeLoadGpu]
    samples: int


class ComputeLoadSeries(DevupModel):
    """The answer of ``compute.instances.load.retrieve()``."""

    object: Literal["compute.load_series"] | str
    instance_id: ComputeInstanceId
    resolution: Literal["5m", "1h"] | str
    gpu_count: int
    points: list[ComputeLoadPoint]
    range: ComputeUsageRange
    samples_since_at: int | None


# --- volumes -------------------------------------------------------------------------------------------------------


class ComputeVolume(DevupModel):
    """A network volume."""

    id: ComputeVolumeId
    object: Literal["compute.volume"] | str
    name: str
    size_gb: int
    type: Literal["standard", "high_performance"] | str
    region: ComputeRegionSummary | None
    price_per_month_dzd: float
    price_per_hour_dzd: float | None
    in_use: bool
    """Whether an instance uses the volume."""
    created_at: int


class ComputeVolumeList(ComputeListBase):
    """The answer of ``compute.volumes.list()``."""

    data: list[ComputeVolume]


class ComputeVolumeCreateParams(TypedDict, total=False):
    """The body of ``compute.volumes.create(...)``."""

    name: Required[str]
    size_gb: Required[int]
    region: Required[ComputeRegionId]
    volume_type: Literal["standard", "high_performance"]


class ComputeVolumeDeleted(DevupModel):
    """The answer of ``compute.volumes.delete()``."""

    id: ComputeVolumeId
    object: Literal["compute.volume"] | str
    deleted: Literal[True] | bool
