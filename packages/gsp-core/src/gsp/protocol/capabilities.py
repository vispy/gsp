"""Capability and adaptation models for GSP servers."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
import hashlib
import json
from collections.abc import Iterable
from typing import Literal, TypeVar

from .extensions import ExtensionManifest, validate_extension_manifest
from .layout import ConformanceTier
from .navigation import NavigationPlacement
from .query import QueryCoordinateSpace, QueryHitPolicy, QueryPayload, QueryRequest, QueryScope
from .ids import validate_id
from .transforms import TransformPlacement


class TransportKind(str, Enum):
    """Known transport classes."""

    INPROC = "inproc"
    DEBUG_JSON = "debug-json"
    BINARY_IPC = "binary-ipc"
    NETWORK = "network"


_T = TypeVar("_T")


class AdaptationOutcome(str, Enum):
    """How a server plans to handle a requested feature."""

    ACCEPT = "accept"
    SIMPLIFY = "simplify"
    DEACTIVATE = "deactivate"
    REJECT = "reject"


@dataclass(frozen=True, slots=True)
class AdaptationDecision:
    """Decision for one planned feature or command."""

    outcome: AdaptationOutcome
    diagnostic: str | None = None

    def __post_init__(self) -> None:
        if self.outcome != AdaptationOutcome.ACCEPT and not self.diagnostic:
            raise ValueError("non-accept adaptation decisions require a diagnostic")


class QueryOrderingGuarantee(str, Enum):
    """Ordering guarantees for query hits within or across scopes."""

    NONE = "none"
    SCOPE_RENDER_ORDER = "scope-render-order"
    GLOBAL_RENDER_ORDER = "global-render-order"


class QueryTargetKind(str, Enum):
    """Kind of target covered by one query capability entry."""

    VISUAL_FAMILY = "visual-family"
    GUIDE_ROLE = "guide-role"
    EXTENSION_VISUAL = "extension-visual"


@dataclass(frozen=True, slots=True)
class QueryTargetCapability:
    """Capability for querying one visual family, guide role, or extension target."""

    target_kind: QueryTargetKind
    target: str
    payloads: tuple[QueryPayload, ...] = ()
    payload_sets: tuple[tuple[QueryPayload, ...], ...] = ()
    extension_payload_kinds: tuple[str, ...] = ()
    supports_text_query: bool = False
    diagnostics: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.target:
            raise ValueError("query target must not be empty")
        for payload_set in self.payload_sets:
            if not payload_set:
                raise ValueError("query payload_sets must not contain empty sets")
        for kind in self.extension_payload_kinds:
            if not kind:
                raise ValueError("extension payload kinds must not be empty")

    def supports_payloads(self, requested: tuple[QueryPayload, ...]) -> bool:
        """Return whether this target supports the requested applicable payloads."""
        if not requested:
            return True
        requested_set = set(requested)
        if self.payload_sets:
            return any(
                requested_set.issubset(set(payload_set)) for payload_set in self.payload_sets
            )
        if self.payloads:
            return requested_set.issubset(set(self.payloads))
        return True

    def supports_extension_payloads(self, requested: tuple[str, ...]) -> bool:
        """Return whether this target supports all requested extension payload kinds."""
        return set(requested).issubset(set(self.extension_payload_kinds))


@dataclass(frozen=True, slots=True)
class QueryScopeCapability:
    """Capability for querying a contribution scope."""

    scope: QueryScope
    coordinate_spaces: tuple[QueryCoordinateSpace, ...] = (
        QueryCoordinateSpace.PANEL,
        QueryCoordinateSpace.DATA,
    )
    hit_policies: tuple[QueryHitPolicy, ...] = (QueryHitPolicy.FRONTMOST,)
    targets: tuple[QueryTargetCapability, ...] = ()
    ordering: QueryOrderingGuarantee = QueryOrderingGuarantee.NONE
    definitive_miss: bool = True
    provider_ids: tuple[str, ...] = ()
    diagnostics: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.coordinate_spaces:
            raise ValueError("query scope capability requires at least one coordinate space")
        if not self.hit_policies:
            raise ValueError("query scope capability requires at least one hit policy")
        for provider_id in self.provider_ids:
            if not provider_id:
                raise ValueError("query provider ids must not be empty")

    def supports_request(self, request: QueryRequest) -> AdaptationDecision:
        """Return whether this scope capability can satisfy a query request."""
        if request.scope != self.scope:
            return AdaptationDecision(
                AdaptationOutcome.REJECT,
                f"query scope {request.scope.value!r} is not covered by {self.scope.value!r}",
            )
        if request.coordinate_space not in self.coordinate_spaces:
            return AdaptationDecision(
                AdaptationOutcome.REJECT,
                f"query coordinate space {request.coordinate_space.value!r} is not supported for scope {self.scope.value!r}",
            )
        if request.hit_policy not in self.hit_policies:
            return AdaptationDecision(
                AdaptationOutcome.REJECT,
                f"query hit policy {request.hit_policy.value!r} is not supported for scope {self.scope.value!r}",
            )
        if (
            request.hit_policy == QueryHitPolicy.ALL
            and self.ordering == QueryOrderingGuarantee.NONE
        ):
            return AdaptationDecision(
                AdaptationOutcome.REJECT,
                f"query hit policy 'all' requires an ordering guarantee for scope {self.scope.value!r}",
            )
        if (
            request.scope == QueryScope.ALL_RENDERED
            and self.ordering != QueryOrderingGuarantee.GLOBAL_RENDER_ORDER
        ):
            return AdaptationDecision(
                AdaptationOutcome.REJECT,
                "query scope 'all-rendered' requires a global render-order guarantee",
            )
        unsupported_targets = tuple(
            target
            for target in self.targets
            if not target.supports_payloads(request.requested_payload)
            or not target.supports_extension_payloads(request.requested_extension_payload_kinds)
        )
        if unsupported_targets:
            target = unsupported_targets[0]
            return AdaptationDecision(
                AdaptationOutcome.REJECT,
                f"query target {target.target!r} cannot satisfy requested payloads for scope {self.scope.value!r}",
            )
        return AdaptationDecision(AdaptationOutcome.ACCEPT)


AxisProviderStatus = Literal["strict", "adapted", "experimental", "unsupported"]
AxisProviderPolicy = Literal[
    "auto",
    "prefer_native",
    "require_native",
    "require_strict_gsp",
    "generated_primitives_only",
    "disabled",
]
AxisTickAuthority = Literal["gsp_resolved", "backend_resolved", "explicit_only"]
AxisQueryScopeRequirement = Literal["none", "data_only", "guides", "all_rendered"]
LayoutSupportLevel = Literal["none", "partial", "full"]
GuideRealizationStatus = Literal["native", "resolved", "adapted", "unsupported"]
TextMeasurementMode = Literal["none", "backend", "reference"]
FontMetricsProfile = Literal["none", "backend_defined", "gsp_reference"]


@dataclass(frozen=True, slots=True)
class AxisProviderCapability:
    """Capability declaration for one axis realization provider."""

    provider_id: str
    backend_id: str
    provider_status: AxisProviderStatus
    dimensions: tuple[str, ...] = ("x", "y")
    scales: tuple[str, ...] = ("linear",)
    supports_explicit_ticks: bool = False
    supports_auto_ticks_gsp_policy: bool = False
    supports_backend_auto_ticks: bool = False
    supports_tick_labels: bool = False
    supports_axis_labels: bool = False
    supports_title: bool = False
    supports_grid: bool = False
    supports_style_basic: bool = False
    supports_units: bool = False
    supports_datetime: bool = False
    supports_guide_query: bool = False
    supports_text_query: bool = False
    supports_visible_domain_readback: bool = False
    diagnostics: tuple[str, ...] = ()
    # GSP-SCENE-020: AxisGuide.tick_marks_visible / tick_labels_visible realized.
    supports_tick_visibility: bool = False
    # GSP-SCENE-025: AxisGuide.tick_label_rotation_rad realized on x guides.
    supports_tick_label_rotation: bool = False
    # GSP-SCENE-028: AxisGuideStyle grid_dash / spine_dash / tick_dash realized.
    supports_grid_dash: bool = False
    supports_spine_dash: bool = False
    supports_tick_dash: bool = False
    # GSP-SCENE-030: TickSpec auto-log-v1 decades and their minor ticks realized.
    supports_auto_log_ticks: bool = False
    supports_minor_ticks: bool = False
    # GSP-SCENE-032: AxisGuideStyle.tick_direction realized.
    supports_tick_direction: bool = False
    # GSP-SCENE-034: TickSpec auto-symlog-v1 ticks and TickSpec.minor kinds realized
    # (MinorTickKind values).
    supports_auto_symlog_ticks: bool = False
    minor_tick_kinds: tuple[str, ...] = ()
    # GSP-SCENE-035: AxisGuideStyle minor tick sizes and tick colours realized.
    supports_minor_tick_style: bool = False
    supports_tick_colors: bool = False
    supports_grid_spine_style: bool = False
    # GSP-SCENE-036: tick-label and axis-label colours, and the minor grid realized.
    supports_label_colors: bool = False
    supports_minor_grid: bool = False
    # GSP-SCENE-037: AxisGuide.grid_z_order realized.
    supports_grid_z_order: bool = False
    # GSP-SCENE-025: mirrored anchors for the primary top x axis.
    supports_top_tick_label_rotation: bool = False
    # Detached calendar records do not imply a provider implementation.
    supports_calendar_descriptor: bool = False
    supports_calendar_regeneration: bool = False
    supports_calendar_offset_reading: bool = False
    supports_calendar_coordinate_rebase: bool = False
    calendar_zones: tuple[str, ...] = ()
    calendar_formatter_kinds: tuple[str, ...] = ()
    calendar_algorithms: tuple[str, ...] = ()
    calendar_max_ticks: int = 0
    calendar_runtime: str = "none"
    calendar_frequencies: tuple[int, ...] = ()
    calendar_interval_multiples: tuple[bool, ...] = ()

    def __post_init__(self) -> None:
        if not self.provider_id:
            raise ValueError("provider_id must not be empty")
        if not self.backend_id:
            raise ValueError("backend_id must not be empty")
        if self.provider_status == "unsupported" and not self.diagnostics:
            raise ValueError("unsupported axis providers require diagnostics")
        for dimension in self.dimensions:
            if dimension not in ("x", "y"):
                raise ValueError("axis provider dimensions must be 'x' and/or 'y'")
        for scale in self.scales:
            if scale != "linear":
                raise ValueError("only linear axis scales are supported in this slice")
        from .calendar import CALENDAR_ALGORITHM, FREQUENCIES

        for name in ("descriptor", "regeneration", "offset_reading", "coordinate_rebase"):
            if type(getattr(self, f"supports_calendar_{name}")) is not bool:
                raise ValueError(f"supports_calendar_{name} must be bool")
        for name, known in (
            ("calendar_zones", ("utc",)),
            ("calendar_formatter_kinds", ("date-format", "concise-date", "auto-date")),
            ("calendar_algorithms", (CALENDAR_ALGORITHM,)),
            ("calendar_frequencies", FREQUENCIES),
            ("calendar_interval_multiples", (True, False)),
        ):
            values = getattr(self, name)
            if (type(values) is not tuple and type(values) is not list) or len(values) > len(known):
                raise ValueError(f"{name} must be a bounded sequence")
            expected_type = type(known[0])
            if any(type(value) is not expected_type or value not in known for value in values):
                raise ValueError(f"{name} has unsupported values")
            if len(set(values)) != len(values):
                raise ValueError(f"{name} has duplicate values")
            object.__setattr__(self, name, tuple(values))
        if type(self.calendar_max_ticks) is not int or not 0 <= self.calendar_max_ticks <= 64:
            raise ValueError("calendar_max_ticks must be an integer in [0, 64]")
        if self.calendar_runtime not in ("none", "host", "native", "wasm"):
            raise ValueError("unknown calendar runtime")
        object.__setattr__(self, "minor_tick_kinds", tuple(self.minor_tick_kinds))
        from .guides import MinorTickKind

        minor_kinds = {kind.value for kind in MinorTickKind}
        if any(kind not in minor_kinds for kind in self.minor_tick_kinds):
            raise ValueError(
                f"minor_tick_kinds must be MinorTickKind values: {sorted(minor_kinds)}"
            )

    @property
    def native(self) -> bool:
        """Return whether this provider is backend-native."""
        return self.provider_id in {"matplotlib.native.axes.v0", "datoviz.v04.panel_axis.wip"}


@dataclass(frozen=True, slots=True)
class AxisProviderRequest:
    """Request used to select an axis realization provider."""

    policy: AxisProviderPolicy = "auto"
    tick_authority: AxisTickAuthority = "gsp_resolved"
    query_scope_requirement: AxisQueryScopeRequirement = "none"


@dataclass(frozen=True, slots=True)
class QueryPlanningContext:
    """Scene/provider context needed to validate a query request."""

    selected_axis_provider: "AxisProviderCapability | None" = None
    guides_visible: bool = False
    text_query_required: bool = False


@dataclass(frozen=True, slots=True)
class LayoutCapability:
    """Capability declaration for resolved layout support."""

    semantic_guides: bool = False
    resolved_layout_produce: LayoutSupportLevel = "none"
    resolved_layout_consume: LayoutSupportLevel = "none"
    layout_strict: bool = False
    raster_pixel_parity: bool = False
    diagnostics: tuple[str, ...] = ()
    # GSP-SCENE-019 fixed-aspect View2D realization: native (live through resize and
    # navigation), adapted (resolved at render; see adapter diagnostics) or unsupported.
    view2d_fixed_aspect: GuideRealizationStatus = "unsupported"
    # GSP-SCENE-021 View2D range links: native (navigation keeps linked ranges equal)
    # or unsupported.
    view2d_links: GuideRealizationStatus = "unsupported"
    # GSP-SCENE-023 TextVisual in CoordinateSpace.AXES (plot-rectangle fraction).
    axes_text: bool = False
    # GSP-SCENE-026: ClipScope.PANEL realized for 2D DATA TextVisual attachments.
    panel_clip_text: bool = False
    # GSP-SCENE-024 View2D.box_aspect: native (live on resize), adapted (resolved at
    # render) or unsupported.
    view2d_box_aspect: GuideRealizationStatus = "unsupported"
    # GSP-SCENE-029 View2D axis scales realized, as capability ids
    # (view2d.scale.log.v1, view2d.scale.symlog.v1); linear needs none.
    view2d_scales: tuple[str, ...] = ()
    # GSP-VIEW-013 View2D.plot_background_rgba: "rgba" (any alpha), "opaque" (alpha 1
    # only) or "unsupported".
    view2d_plot_background: str = "unsupported"
    # ARCH-AXES-2 (GSP-SCENE-055) realized, as capability ids: view2d.multi_axis.v1,
    # view2d.secondary_axis.v1 and guide.axis.sides.v1.
    view2d_axes: tuple[str, ...] = ()
    # ARCH-XFORM-1 (GSP-VIEW-022) View2D projections realized, one capability id per
    # registry entry (transform.polar.v1); a scene needing a missing id is refused by name.
    view2d_transforms: tuple[str, ...] = ()
    # ARCH-POLAR-1 P6 (GSP-SCENE-059) guides of projected views realized, as capability ids
    # (guide.polar.v1); a scene with a PolarAxisGuide needs it besides transform.polar.v1.
    view2d_projected_guides: tuple[str, ...] = ()
    # GSP-SCENE-026: panel clipping for plot-fraction text is independent of DATA.
    panel_clip_axes_text: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.panel_clip_axes_text, bool):
            raise TypeError("panel_clip_axes_text must be a bool")
        if self.view2d_plot_background not in ("rgba", "opaque", "unsupported"):
            raise ValueError("view2d_plot_background must be rgba, opaque or unsupported")
        object.__setattr__(self, "view2d_scales", tuple(self.view2d_scales))
        if any(not isinstance(item, str) or not item for item in self.view2d_scales):
            raise ValueError("view2d_scales must contain non-empty capability ids")
        object.__setattr__(self, "view2d_axes", tuple(self.view2d_axes))
        if any(not isinstance(item, str) or not item for item in self.view2d_axes):
            raise ValueError("view2d_axes must contain non-empty capability ids")
        object.__setattr__(self, "view2d_transforms", tuple(self.view2d_transforms))
        if any(not isinstance(item, str) or not item for item in self.view2d_transforms):
            raise ValueError("view2d_transforms must contain non-empty capability ids")
        object.__setattr__(self, "view2d_projected_guides", tuple(self.view2d_projected_guides))
        if any(not isinstance(item, str) or not item for item in self.view2d_projected_guides):
            raise ValueError("view2d_projected_guides must contain non-empty capability ids")
        if self.view2d_fixed_aspect not in ("native", "resolved", "adapted", "unsupported"):
            raise ValueError(
                "view2d_fixed_aspect must be native, resolved, adapted, or unsupported"
            )
        if self.view2d_box_aspect not in ("native", "adapted", "unsupported"):
            raise ValueError("view2d_box_aspect must be native, adapted, or unsupported")
        if self.view2d_links not in ("native", "unsupported"):
            raise ValueError("view2d_links must be native or unsupported")
        if self.resolved_layout_produce not in ("none", "partial", "full"):
            raise ValueError("resolved_layout_produce must be none, partial, or full")
        if self.resolved_layout_consume not in ("none", "partial", "full"):
            raise ValueError("resolved_layout_consume must be none, partial, or full")
        if (
            self.layout_strict
            and self.resolved_layout_produce == "none"
            and self.resolved_layout_consume == "none"
        ):
            raise ValueError("layout_strict requires producing or consuming resolved layout")
        for diagnostic in self.diagnostics:
            if not diagnostic:
                raise ValueError("layout capability diagnostics must not contain empty strings")

    def supports_tier(self, tier: ConformanceTier) -> bool:
        """Return whether this layout capability can claim a conformance tier."""
        if tier == ConformanceTier.SEMANTIC_STRICT:
            return self.semantic_guides
        if tier == ConformanceTier.LAYOUT_STRICT:
            return self.layout_strict
        if tier == ConformanceTier.RASTER_TOLERANT:
            return self.layout_strict
        if tier == ConformanceTier.PIXEL_PARITY:
            return self.raster_pixel_parity
        return False


@dataclass(frozen=True, slots=True)
class GuideLayoutCapability:
    """Capability declaration for guide layout and guide query behavior."""

    axis_native: bool = False
    axis_explicit_ticks: bool = False
    axis_deterministic_gsp_ticks: bool = False
    axis_labels: bool = False
    axis_grid: bool = False
    axis_grid_clip_to_plot_rect: bool = False
    axis_query: bool = False
    panel_text_title: GuideRealizationStatus = "unsupported"
    panel_text_participates_in_layout: bool = False
    panel_text_query: bool = False
    colorbar: GuideRealizationStatus = "unsupported"
    colorbar_query: bool = False
    legend: GuideRealizationStatus = "unsupported"
    legend_query: bool = False
    diagnostics: tuple[str, ...] = ()
    # GSP-SCENE-022: left/right title alignment and up to one title per alignment.
    panel_text_title_alignment: bool = False

    def __post_init__(self) -> None:
        for value in (self.panel_text_title, self.colorbar, self.legend):
            if value not in ("native", "resolved", "adapted", "unsupported"):
                raise ValueError(
                    "guide realization status must be native, resolved, adapted, or unsupported"
                )
        for diagnostic in self.diagnostics:
            if not diagnostic:
                raise ValueError("guide layout diagnostics must not contain empty strings")


@dataclass(frozen=True, slots=True)
class FontLayoutCapability:
    """Capability declaration for font sizing and metrics behavior."""

    logical_font_size_px: bool = False
    font_family_request: bool = False
    font_fallback_report: bool = False
    text_measurement: TextMeasurementMode = "none"
    font_metrics_profile: FontMetricsProfile = "none"
    rasterization_parity: bool = False
    diagnostics: tuple[str, ...] = ()
    # PLAN-MATH-1 M4 (GSP-SCENE-056): text markups realized, as capability ids
    # (text.markup.mathtext.v1); PLAIN needs none.
    text_markups: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "text_markups", tuple(self.text_markups))
        if any(not isinstance(item, str) or not item for item in self.text_markups):
            raise ValueError("text_markups must contain non-empty capability ids")
        if self.text_measurement not in ("none", "backend", "reference"):
            raise ValueError("text_measurement must be none, backend, or reference")
        if self.font_metrics_profile not in ("none", "backend_defined", "gsp_reference"):
            raise ValueError("font_metrics_profile must be none, backend_defined, or gsp_reference")
        for diagnostic in self.diagnostics:
            if not diagnostic:
                raise ValueError("font layout diagnostics must not contain empty strings")


@dataclass(frozen=True, slots=True)
class RenderTargetCapability:
    """Capability declaration for render target interpretation."""

    logical_pixels: bool = False
    device_scale: bool = False
    dpi_metadata: bool = False
    physical_framebuffer_scale: bool = False
    diagnostics: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for diagnostic in self.diagnostics:
            if not diagnostic:
                raise ValueError("render target diagnostics must not contain empty strings")


@dataclass(frozen=True, slots=True)
class QueryLayoutCapability:
    """Capability declaration for layout-aware query behavior."""

    screen_logical_px: bool = False
    data_readout_uses_view_snapshot: bool = False
    guide_query: bool = False
    all_rendered_guides: bool = False
    reports_layout_snapshot_id: bool = False
    diagnostics: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for diagnostic in self.diagnostics:
            if not diagnostic:
                raise ValueError("query layout diagnostics must not contain empty strings")


def query_scope_for_axis_requirement(requirement: AxisQueryScopeRequirement) -> QueryScope | None:
    """Map axis-provider query requirements to the unified query scope model."""
    if requirement == "none":
        return None
    if requirement == "data_only":
        return QueryScope.DATA
    if requirement == "guides":
        return QueryScope.GUIDES
    if requirement == "all_rendered":
        return QueryScope.ALL_RENDERED
    raise ValueError(f"unknown axis query scope requirement: {requirement!r}")


def select_axis_provider(
    providers: tuple[AxisProviderCapability, ...],
    request: AxisProviderRequest | None = None,
) -> AxisProviderCapability | None:
    """Select an axis provider using the small v0.2 policy surface."""
    request = request or AxisProviderRequest()
    supported = tuple(
        provider for provider in providers if provider.provider_status != "unsupported"
    )
    if request.policy == "disabled":
        return None
    if request.policy == "generated_primitives_only":
        return _find_provider(supported, "gsp.reference.generated_primitives.v0")
    if request.policy == "require_native":
        return _first(provider for provider in supported if provider.native)
    if request.policy == "require_strict_gsp":
        return _first(provider for provider in supported if provider.provider_status == "strict")
    if request.policy == "prefer_native":
        native = _first(provider for provider in supported if provider.native)
        return native or _first(iter(supported))
    return _first(iter(supported))


# dataclasses.replace carries init fields forward. Reserve this namespace so
# copies of generated snapshots are fingerprinted again, including nested limits.
_GENERATED_PREFIX = "capabilities:v1:"


def _capability_record(value: object) -> dict[str, object]:
    if not is_dataclass(value) or isinstance(value, type):
        raise TypeError("capability snapshot metadata must be JSON serializable")
    return {f.name: getattr(value, f.name) for f in fields(value)}


@dataclass(frozen=True, slots=True)
class CapabilitySnapshot:
    """Renderer/server capabilities used before planning commands."""

    server_name: str
    protocol_versions: tuple[str, ...]
    transports: tuple[TransportKind, ...]
    buffer_dtypes: tuple[str, ...] = ()
    texture_formats: tuple[str, ...] = ()
    visual_families: tuple[str, ...] = ()
    transform_placements: tuple[str, ...] = ()
    transform_capabilities: tuple[str, ...] = ()
    view3d_capabilities: tuple[str, ...] = ()
    navigation_placements: tuple[str, ...] = ()
    navigation_capabilities: tuple[str, ...] = ()
    query_modes: tuple[str, ...] = ()
    query_capabilities: tuple[QueryScopeCapability, ...] = ()
    output_formats: tuple[str, ...] = ()
    extensions: tuple[str, ...] = ()
    supports_extension_manifests: bool = False
    supports_virtual_data_sources: bool = False
    supports_tiled_image_sources: bool = False
    supports_in_memory_data_sources: bool = False
    supports_synthetic_data_sources: bool = False
    supports_local_file_data_sources: bool = False
    supports_client_fetch_data_sources: bool = False
    supports_server_fetch_data_sources: bool = False
    supports_remote_handle_data_sources: bool = False
    supported_data_source_localities: tuple[str, ...] = ()
    supported_credential_policies: tuple[str, ...] = ()
    supports_remote_fetch_descriptors: bool = False
    supports_server_side_fetch: bool = False
    supports_dynamic_extension_loading: bool = False
    supports_package_entry_points: bool = False
    supports_executable_extension_hooks: bool = False
    supports_custom_decoders: bool = False
    supports_runtime_shaders: bool = False
    cache_modes: tuple[str, ...] = ()
    security_redaction_profile: str | None = "gsp.s020.no-network"
    diagnostic_redaction: bool = True
    max_tiles_per_request: int = 0
    max_mosaic_pixels: int = 0
    max_buffer_bytes: int | None = None
    deterministic: bool | None = None
    axis_providers: tuple[AxisProviderCapability, ...] = ()
    layout_capability: LayoutCapability = field(default_factory=LayoutCapability)
    guide_layout_capability: GuideLayoutCapability = field(default_factory=GuideLayoutCapability)
    font_layout_capability: FontLayoutCapability = field(default_factory=FontLayoutCapability)
    render_target_capability: RenderTargetCapability = field(default_factory=RenderTargetCapability)
    query_layout_capability: QueryLayoutCapability = field(default_factory=QueryLayoutCapability)
    metadata: dict[str, object] = field(default_factory=dict)
    snapshot_id: str = ""

    def __post_init__(self) -> None:
        if not self.server_name:
            raise ValueError("server_name must not be empty")
        if not self.protocol_versions:
            raise ValueError("at least one protocol version is required")
        if not self.transports:
            raise ValueError("at least one transport kind is required")
        if not self.snapshot_id or (
            isinstance(self.snapshot_id, str) and self.snapshot_id.startswith(_GENERATED_PREFIX)
        ):
            contents = _capability_record(self)
            del contents["snapshot_id"]
            payload = json.dumps(
                contents,
                default=_capability_record,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
            object.__setattr__(self, "snapshot_id", _GENERATED_PREFIX + digest)
        validate_id(self.snapshot_id)
        if self.max_buffer_bytes is not None and self.max_buffer_bytes < 0:
            raise ValueError("max_buffer_bytes must be non-negative")
        if self.max_tiles_per_request < 0:
            raise ValueError("max_tiles_per_request must be non-negative")
        if self.max_mosaic_pixels < 0:
            raise ValueError("max_mosaic_pixels must be non-negative")
        if not self.diagnostic_redaction:
            raise ValueError("S020 capability snapshots require diagnostic redaction")
        if self.supports_dynamic_extension_loading:
            raise ValueError("dynamic extension loading is not supported in S020")

    def supports_visual(self, family: str) -> bool:
        """Return whether a visual family is advertised."""
        return family in self.visual_families

    def supports_buffer_dtype(self, dtype: str) -> bool:
        """Return whether a buffer dtype is advertised."""
        return dtype in self.buffer_dtypes

    def supports_query_mode(self, mode: str) -> bool:
        """Return whether a query/readback mode is advertised."""
        return mode in self.query_modes

    def supports_transform_placement(self, placement: TransformPlacement | str) -> bool:
        """Return whether a transform placement is advertised."""
        value = placement.value if isinstance(placement, TransformPlacement) else placement
        return value in self.transform_placements

    def supports_transform_capability(self, capability: str) -> bool:
        """Return whether a semantic transform capability is advertised."""
        return capability in self.transform_capabilities

    def supports_view3d_capability(self, capability: str) -> bool:
        """Return whether a semantic View3D capability is advertised."""
        return capability in self.view3d_capabilities

    def supports_navigation_placement(self, placement: NavigationPlacement | str) -> bool:
        """Return whether a navigation update placement is advertised."""
        value = placement.value if isinstance(placement, NavigationPlacement) else placement
        return value in self.navigation_placements

    def supports_navigation_capability(self, capability: str) -> bool:
        """Return whether a semantic navigation capability is advertised."""
        return capability in self.navigation_capabilities

    def supports_layout_tier(self, tier: ConformanceTier | str) -> bool:
        """Return whether the renderer can claim a layout conformance tier."""
        tier_value = tier if isinstance(tier, ConformanceTier) else ConformanceTier(tier)
        return self.layout_capability.supports_tier(tier_value)

    def query_capability(self, scope: QueryScope) -> QueryScopeCapability | None:
        """Return an advertised typed query capability by scope."""
        return _first(
            capability for capability in self.query_capabilities if capability.scope == scope
        )

    def supports_query_scope(self, scope: QueryScope) -> bool:
        """Return whether a typed query scope is advertised."""
        return self.query_capability(scope) is not None

    def supports_extension(self, extension: str) -> bool:
        """Return whether an extension capability is advertised."""
        return extension in self.extensions

    def axis_provider(self, provider_id: str) -> AxisProviderCapability | None:
        """Return an advertised axis provider by id."""
        return _find_provider(self.axis_providers, provider_id)

    def select_axis_provider(
        self, request: AxisProviderRequest | None = None
    ) -> AxisProviderCapability | None:
        """Select an advertised axis provider."""
        return select_axis_provider(self.axis_providers, request)

    def adapt_visual(self, family: str) -> AdaptationDecision:
        """Return a minimal adaptation decision for a visual family."""
        if self.supports_visual(family):
            return AdaptationDecision(AdaptationOutcome.ACCEPT)
        return AdaptationDecision(
            AdaptationOutcome.REJECT,
            f"visual family {family!r} is not supported by {self.server_name}",
        )

    def adapt_query_mode(self, mode: str) -> AdaptationDecision:
        """Return a minimal adaptation decision for a query/readback mode."""
        if self.supports_query_mode(mode):
            return AdaptationDecision(AdaptationOutcome.ACCEPT)
        return AdaptationDecision(
            AdaptationOutcome.REJECT,
            f"query mode {mode!r} is not supported by {self.server_name}",
        )

    def adapt_transform_capability(self, capability: str) -> AdaptationDecision:
        """Return a minimal adaptation decision for a semantic transform capability."""
        if self.supports_transform_capability(capability):
            return AdaptationDecision(AdaptationOutcome.ACCEPT)
        return AdaptationDecision(
            AdaptationOutcome.REJECT,
            f"transform capability {capability!r} is not supported by {self.server_name}",
        )

    def adapt_view3d_capability(self, capability: str) -> AdaptationDecision:
        """Return a minimal adaptation decision for a semantic View3D capability."""
        if self.supports_view3d_capability(capability):
            return AdaptationDecision(AdaptationOutcome.ACCEPT)
        return AdaptationDecision(
            AdaptationOutcome.REJECT,
            f"View3D capability {capability!r} is not supported by {self.server_name}",
        )

    def adapt_navigation_capability(self, capability: str) -> AdaptationDecision:
        """Return a minimal adaptation decision for a semantic navigation capability."""
        if self.supports_navigation_capability(capability):
            return AdaptationDecision(AdaptationOutcome.ACCEPT)
        return AdaptationDecision(
            AdaptationOutcome.REJECT,
            f"navigation capability {capability!r} is not supported by {self.server_name}",
        )

    def adapt_layout_tier(self, tier: ConformanceTier | str) -> AdaptationDecision:
        """Return an adaptation decision for a requested layout conformance tier."""
        tier_value = tier if isinstance(tier, ConformanceTier) else ConformanceTier(tier)
        if self.supports_layout_tier(tier_value):
            return AdaptationDecision(AdaptationOutcome.ACCEPT)
        return AdaptationDecision(
            AdaptationOutcome.REJECT,
            f"layout conformance tier {tier_value.value!r} is not supported by {self.server_name}",
        )

    def adapt_query_request(self, request: QueryRequest) -> AdaptationDecision:
        """Return an adaptation decision for a typed query request."""
        capability = self.query_capability(request.scope)
        if capability is None:
            return AdaptationDecision(
                AdaptationOutcome.REJECT,
                f"query scope {request.scope.value!r} is not supported by {self.server_name}",
            )
        return capability.supports_request(request)

    def adapt_query_request_for_scene(
        self,
        request: QueryRequest,
        context: QueryPlanningContext | None = None,
    ) -> AdaptationDecision:
        """Return a query decision after composing scene/provider constraints."""
        decision = self.adapt_query_request(request)
        if decision.outcome != AdaptationOutcome.ACCEPT:
            return decision

        context = context or QueryPlanningContext()
        if request.scope == QueryScope.GUIDES:
            return _adapt_guide_query_provider(request, context)
        if request.scope == QueryScope.ALL_RENDERED and context.guides_visible:
            return _adapt_guide_query_provider(request, context)
        return decision

    def adapt_extension(self, extension: str) -> AdaptationDecision:
        """Return a minimal adaptation decision for an extension capability."""
        if self.supports_extension(extension):
            return AdaptationDecision(AdaptationOutcome.ACCEPT)
        return AdaptationDecision(
            AdaptationOutcome.REJECT,
            f"extension {extension!r} is not supported by {self.server_name}",
        )

    def adapt_extension_manifest(self, manifest: ExtensionManifest) -> AdaptationDecision:
        """Return an adaptation decision for a static extension manifest."""
        try:
            validate_extension_manifest(manifest)
        except ValueError as exc:
            return AdaptationDecision(AdaptationOutcome.REJECT, str(exc))
        if not self.supports_extension_manifests:
            return AdaptationDecision(
                AdaptationOutcome.REJECT,
                f"extension manifests are not supported by {self.server_name}",
            )
        return self.adapt_extension(manifest.capability)


def _find_provider(
    providers: tuple[AxisProviderCapability, ...], provider_id: str
) -> AxisProviderCapability | None:
    return _first(provider for provider in providers if provider.provider_id == provider_id)


def _first(items: Iterable[_T]) -> _T | None:
    for item in items:
        return item
    return None


def _adapt_guide_query_provider(
    request: QueryRequest, context: QueryPlanningContext
) -> AdaptationDecision:
    provider = context.selected_axis_provider
    if provider is None:
        return AdaptationDecision(
            AdaptationOutcome.REJECT,
            f"query scope {request.scope.value!r} requires a selected axis provider for guide contributions",
        )
    if not provider.supports_guide_query:
        return AdaptationDecision(
            AdaptationOutcome.REJECT,
            f"query scope {request.scope.value!r} requires guide query support from axis provider {provider.provider_id!r}",
        )
    if context.text_query_required and not provider.supports_text_query:
        return AdaptationDecision(
            AdaptationOutcome.REJECT,
            f"query scope {request.scope.value!r} requires text query support from axis provider {provider.provider_id!r}",
        )
    return AdaptationDecision(AdaptationOutcome.ACCEPT)
