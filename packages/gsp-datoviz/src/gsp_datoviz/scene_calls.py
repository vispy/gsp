"""GPU-free export of a GSP scene as a Datoviz scene-call build packet (``output.scene_calls.v1``).

Stage 1 of the browser scene-call transport: ``export_scene_calls(scene)`` lowers ``scene``
through the ordinary ``DatovizSession`` path, with the Datoviz facade of that one session
replaced by a per-export ``datoviz.scene_calls.Recorder``. The recorder runs every allow-listed
call natively on a scene that has no app, view, canvas or GPU device, and records it. The result
is one ``DVSCALL`` build packet plus its arena, which a native or WASM scene-call player applies.

Boundaries:

- Datoviz is loaded lazily. A runtime without ``datoviz.scene_calls``, with an incompatible API
  or with a schema digest GSP has not reviewed reports ``SceneCallsUnavailable`` with a stable
  ``code``; ``scene_calls_status()`` reports the same without raising. Importing this module
  never imports Datoviz.
- Nothing is patched globally. The recorder is attached to one session instance that the export
  owns and closes; the caller's scene is not mutated.
- Scenes outside the stage-1 subset are refused before a packet exists (``SceneCallsExport
  Unsupported`` with a stable ``code``). The preflight refuses families stage 1 does not cover;
  any other Datoviz call outside the allow-list is refused by the recorder. A refusal the adapter
  catches or rewraps still fails the export: no partial packet is returned.
- File fonts are not available to the player and GSP text font roles other than the default
  sans face are refused, never mapped to another face.
- MATHTEXT is outside stage 1, even when the native session supports formulas. Every formula
  site is refused before loading Datoviz; ordinary PLAIN strings keep their literal dollars.

This module does not advertise the capability by itself; the capability snapshot can include
``scene_calls_capability_extensions(dvz)``.
"""

from __future__ import annotations

import hashlib
import importlib
import math
import struct
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType, ModuleType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from gsp import Scene
    from gsp.backends import SessionRequest

SCENE_CALLS_CAPABILITY = "output.scene_calls.v1"
EXPORT_SCHEMA = "gsp.datoviz.scene_calls_export.v1"
PACKET_SCHEMA = "datoviz.scene_calls.v1"
PACKET_MAGIC = b"DVSCALL\x00"
PACKET_VERSION = (1, 0)
PACKET_KIND_BUILD = 1
PACKET_HEADER_SIZE = 56
RECORD_PREFIX_SIZE = 32
SESSION_INFO_CALL_ID = 0xFFFF0001
SESSION_INFO_BODY_SIZE = 80
_NULL_OFFSET = 0xFFFFFFFFFFFFFFFF

# Schema digests whose packet contract GSP has reviewed. The digest covers the allow-list, every
# call signature in wire order, every struct layout and the limits below; a Datoviz build with
# another digest is reported unavailable until its contract is reviewed and added here.
REVIEWED_SCHEMA_DIGESTS = frozenset(
    {
        # PLAN-BROWSER-1 stage 1 on the integrated Datoviz 10eb592f5: the audited
        # 17e32465a contract (a68a6d1a..., 43 calls, 20 structs, 2 groups, 10-slot
        # SessionInfo) with only appended fields in DvzAxisStyle, DvzAxisTickPolicy and
        # DvzTextPlacement. Call ids, groups, flag masks and SessionInfo are unchanged.
        "a88a2a8c4f2786571d4c0c530264bf0c01d8a32a1e6ad8dff9dfffccf50078a7",
        # Approved native math adds only markup and reserved0 to DvzTextStyle. The
        # 43 calls, 20 structs, 2 groups and SessionInfo contract are unchanged.
        # Stage 1 still refuses MATHTEXT before calling the recorder.
        "509e84410da387d559248c2783efb072e809ae5d4e4fdf9533c4deb5e6916697",
        # GSP-VIS-023 adds the mixed attachment setter (17). Old calls and structs are unchanged.
        "8fcf42c5286185225089de45fbecccabaa6efacd57248056ba4fac763624bd5d",
    }
)

# SessionInfo capability-group mask, bit order fixed by the reviewed schema.
CAPABILITY_GROUPS = ("scene_calls.core2d", "scene_calls.visuals2d")

# Limits the recorder enforces per call (reviewed with the digest); reported, not negotiable.
RECORDER_LIMITS: Mapping[str, int] = MappingProxyType(
    {"max_objects": 65536, "max_string_bytes": 65536, "max_struct_array_items": 65536}
)

_SUPPORTED_FONT_ROLES = frozenset({"default", "sans"})

# Optional native APIs outside the stage-1 allow-list that the adapter probes and calls even
# for scenes that do not use them (to clear or query state). The recorder facade hides them, so
# the adapter takes its path for a runtime without the API: unchanged output when the scene does
# not use the feature, a named GSP refusal when it does. Every other unlisted call is refused by
# the recorder with its function name.
# - GSP-SCENE-037 grid placement (``dvz_axis_set_grid_paint``): PLAN-GRID-ORDER-1, accepted when
#   equivalent to the default, otherwise refused; see ``_preflight_grid_placement``.
# - GSP-SCENE-034 minor ticks (``dvz_axis_set_minor_ticks``, ``dvz_axis_minor_tick_state``):
#   minor-tick scenes are refused with GSP_AXIS_MINOR_TICKS_UNSUPPORTED.
_UNROUTED_GRID_PAINT = frozenset(
    {"dvz_axis_set_grid_paint", "dvz_grid_paint_desc", "dvz_axis_grid_paint_state"}
)
_UNROUTED_MINOR_TICKS = frozenset({"dvz_axis_set_minor_ticks", "dvz_axis_minor_tick_state"})
# Stage 1 transports the rendered scene only. Keep native picking policy local.
_UNROUTED = _UNROUTED_GRID_PAINT | _UNROUTED_MINOR_TICKS | {"dvz_marker_set_pick_radius"}
_MAX_F32 = 3.4028234663852886e38


class SceneCallsCode(str, Enum):
    """Stable machine-readable reasons for unavailability and refusals."""

    DATOVIZ_UNAVAILABLE = "datoviz_unavailable"
    API_ABSENT = "scene_calls_api_absent"
    API_IMPORT_FAILED = "scene_calls_import_failed"
    API_INCOMPATIBLE = "scene_calls_api_incompatible"
    SCHEMA_UNREVIEWED = "scene_calls_schema_unreviewed"
    UNSUPPORTED_VIEW3D = "unsupported_view3d"
    UNSUPPORTED_VISUAL_FAMILY = "unsupported_visual_family"
    UNSUPPORTED_FONT_ROLE = "unsupported_font_role"
    UNSUPPORTED_CANVAS_POLICY = "unsupported_canvas_policy"
    UNSUPPORTED_SCENE_FEATURE = "unsupported_scene_feature"
    UNSUPPORTED_GRID_PLACEMENT = "unsupported_grid_placement"
    UNSUPPORTED_CALL = "unsupported_call"
    UNENCODABLE_VALUE = "unencodable_value"
    ADAPTER_UNSUPPORTED = "adapter_unsupported"
    LIMIT_EXCEEDED = "limit_exceeded"
    ADAPTER_SEAM_CHANGED = "adapter_seam_changed"
    PACKET_CONTRACT_VIOLATION = "packet_contract_violation"


class SceneCallsExportError(RuntimeError):
    """Base error of the scene-call export; ``code`` is a ``SceneCallsCode`` value."""

    def __init__(self, code: SceneCallsCode, detail: str) -> None:
        super().__init__(f"{code.value}: {detail}")
        self.code = code
        self.detail = detail


class SceneCallsUnavailable(SceneCallsExportError):
    """The selected Datoviz runtime cannot produce ``output.scene_calls.v1``."""


class SceneCallsExportUnsupported(SceneCallsExportError):
    """The scene, or a setting it needs, is outside the stage-1 scene-call subset."""


def _check_limit(name: str, value: object, maximum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"SceneCallsLimits.{name} must be an int")
    if not 1 <= value <= maximum:
        raise ValueError(f"SceneCallsLimits.{name} must be in [1, {maximum}], got {value}")


_CONTRACT_MAX_PACKET_BYTES = 64 * 1024 * 1024
_CONTRACT_MAX_ARENA_BYTES = 1024 * 1024 * 1024
_CONTRACT_MAX_RECORDS = 1024 * 1024


@dataclass(frozen=True, slots=True)
class SceneCallsLimits:
    """Packet limits; callers may only tighten the reviewed player limits."""

    max_packet_bytes: int = _CONTRACT_MAX_PACKET_BYTES
    max_arena_bytes: int = _CONTRACT_MAX_ARENA_BYTES
    max_records: int = _CONTRACT_MAX_RECORDS

    def __post_init__(self) -> None:
        _check_limit("max_packet_bytes", self.max_packet_bytes, _CONTRACT_MAX_PACKET_BYTES)
        _check_limit("max_arena_bytes", self.max_arena_bytes, _CONTRACT_MAX_ARENA_BYTES)
        _check_limit("max_records", self.max_records, _CONTRACT_MAX_RECORDS)

    def as_dict(self) -> dict[str, int]:
        return {
            "max_packet_bytes": self.max_packet_bytes,
            "max_arena_bytes": self.max_arena_bytes,
            "max_records": self.max_records,
        }


CONTRACT_LIMITS = SceneCallsLimits()


@dataclass(frozen=True, slots=True)
class SceneCallsStatus:
    """Whether the selected Datoviz runtime can produce ``output.scene_calls.v1``."""

    available: bool
    code: str | None
    detail: str
    schema_digest: str | None
    capability: str = SCENE_CALLS_CAPABILITY
    packet_schema: str = PACKET_SCHEMA
    packet_version: tuple[int, int] = PACKET_VERSION

    @property
    def capability_groups(self) -> tuple[str, ...]:
        return CAPABILITY_GROUPS if self.available else ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "capability": self.capability,
            "available": self.available,
            "code": self.code,
            "detail": self.detail,
            "packet_schema": self.packet_schema,
            "packet_version": list(self.packet_version),
            "schema_digest": self.schema_digest,
            "capability_groups": list(self.capability_groups),
            "limits": CONTRACT_LIMITS.as_dict() if self.available else None,
            "recorder_limits": dict(RECORDER_LIMITS) if self.available else None,
        }


@dataclass(frozen=True, slots=True)
class SceneCallsExport:
    """One stage-1 build packet, its arena and the facts read back from the packet itself."""

    packet: bytes
    arena: bytes
    schema_digest: str
    logical_size: tuple[int, int]
    device_scale: float
    reference_dpi: float
    capability_groups: tuple[str, ...]
    record_count: int
    epoch: int
    sequence: int
    calls: tuple[str, ...]
    call_counts: Mapping[str, int]
    scene_id: str
    diagnostics: tuple[str, ...]
    limits: SceneCallsLimits
    capability: str = SCENE_CALLS_CAPABILITY
    packet_schema: str = PACKET_SCHEMA
    packet_version: tuple[int, int] = PACKET_VERSION
    export_schema: str = EXPORT_SCHEMA
    datoviz_version: tuple[int, int, int] = (0, 0, 0)

    @property
    def packet_sha256(self) -> str:
        return hashlib.sha256(self.packet).hexdigest()

    @property
    def arena_sha256(self) -> str:
        return hashlib.sha256(self.arena).hexdigest()

    def manifest(self) -> dict[str, Any]:
        """Return a JSON-compatible description of the export (without the bytes)."""
        return {
            "export_schema": self.export_schema,
            "capability": self.capability,
            "packet_schema": self.packet_schema,
            "packet_version": list(self.packet_version),
            "packet_kind": "build",
            "schema_digest": self.schema_digest,
            "scene_id": self.scene_id,
            "logical_size": list(self.logical_size),
            "device_scale": self.device_scale,
            "reference_dpi": self.reference_dpi,
            "capability_groups": list(self.capability_groups),
            "datoviz_version": list(self.datoviz_version),
            "epoch": self.epoch,
            "sequence": self.sequence,
            "record_count": self.record_count,
            "packet_bytes": len(self.packet),
            "arena_bytes": len(self.arena),
            "packet_sha256": self.packet_sha256,
            "arena_sha256": self.arena_sha256,
            "call_counts": dict(self.call_counts),
            "diagnostics": list(self.diagnostics),
            "limits": self.limits.as_dict(),
        }


# -------------------------------------------------------------------------------------------------
# Runtime negotiation
# -------------------------------------------------------------------------------------------------


def _load_scene_calls(dvz: Any | None) -> tuple[Any, ModuleType, str]:
    """Return ``(scene_calls module, datoviz module, digest)`` or raise SceneCallsUnavailable."""
    if dvz is None:
        from ._state import DatovizV04Unavailable
        from .native_api import import_datoviz_v04

        try:
            dvz = import_datoviz_v04()
        except DatovizV04Unavailable as exc:
            raise SceneCallsUnavailable(SceneCallsCode.DATOVIZ_UNAVAILABLE, str(exc)) from exc
    if not isinstance(dvz, ModuleType):
        raise SceneCallsUnavailable(
            SceneCallsCode.API_ABSENT,
            f"the Datoviz facade is a {type(dvz).__name__}, not the datoviz module",
        )
    if getattr(dvz, "__path__", None) is None:
        raise SceneCallsUnavailable(
            SceneCallsCode.API_ABSENT, f"{dvz.__name__!r} is not a Datoviz package"
        )
    name = f"{dvz.__name__}.scene_calls"
    try:
        sc = importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name == name:
            raise SceneCallsUnavailable(
                SceneCallsCode.API_ABSENT, f"{name} is not provided by this Datoviz build"
            ) from exc
        raise SceneCallsUnavailable(
            SceneCallsCode.API_IMPORT_FAILED, f"{type(exc).__name__}: {exc}"
        ) from exc
    except Exception as exc:  # A broken optional module must not break GSP imports.
        raise SceneCallsUnavailable(
            SceneCallsCode.API_IMPORT_FAILED, f"{type(exc).__name__}: {exc}"
        ) from exc
    problems = _api_problems(sc)
    if problems:
        raise SceneCallsUnavailable(SceneCallsCode.API_INCOMPATIBLE, "; ".join(problems))
    try:
        digest = sc.schema_digest()
    except Exception as exc:
        raise SceneCallsUnavailable(
            SceneCallsCode.API_INCOMPATIBLE, f"schema_digest() failed: {exc}"
        ) from exc
    if digest not in REVIEWED_SCHEMA_DIGESTS:
        raise SceneCallsUnavailable(
            SceneCallsCode.SCHEMA_UNREVIEWED,
            f"schema digest {digest!r} is not a reviewed {PACKET_SCHEMA} contract",
        )
    return sc, dvz, digest


def _api_problems(sc: Any) -> list[str]:
    problems = []
    for attr in ("Recorder", "schema_digest"):
        if not callable(getattr(sc, attr, None)):
            problems.append(f"missing {attr}")
    error = getattr(sc, "SceneCallError", None)
    unsupported = getattr(sc, "SceneCallUnsupported", None)
    if not (
        isinstance(error, type)
        and issubclass(error, Exception)
        and isinstance(unsupported, type)
        and issubclass(unsupported, error)
    ):
        problems.append("missing SceneCallError/SceneCallUnsupported")
    if getattr(sc, "MAGIC", None) != PACKET_MAGIC:
        problems.append("packet magic differs")
    if tuple(getattr(sc, "VERSION", ())) != PACKET_VERSION:
        problems.append(f"packet version is not {PACKET_VERSION}")
    if getattr(sc, "PACKET_BUILD", None) != PACKET_KIND_BUILD:
        problems.append("build packet kind differs")
    return problems


def scene_calls_status(dvz: Any | None = None) -> SceneCallsStatus:
    """Report, without raising, whether ``output.scene_calls.v1`` can be produced.

    ``dvz`` is the Datoviz facade a capability probe already holds; ``None`` imports the
    selected Datoviz runtime. Facades that are not the ``datoviz`` module are unavailable.
    """
    try:
        _, _, digest = _load_scene_calls(dvz)
    except SceneCallsUnavailable as exc:
        return SceneCallsStatus(False, exc.code.value, exc.detail, None)
    return SceneCallsStatus(True, None, "", digest)


def scene_calls_available(dvz: Any | None = None) -> bool:
    """Return whether ``output.scene_calls.v1`` can be produced with the selected Datoviz."""
    return scene_calls_status(dvz).available


def scene_calls_capability_extensions(dvz: Any | None) -> tuple[str, ...]:
    """Capability-snapshot extensions for the facade ``dvz`` a snapshot was built from.

    Returns ``(SCENE_CALLS_CAPABILITY,)`` only for the real ``datoviz`` module with a reviewed
    ``datoviz.scene_calls``; ``None`` (no runtime) and stand-in facades give ``()``. Never raises.
    """
    if dvz is None:
        return ()
    return (SCENE_CALLS_CAPABILITY,) if scene_calls_status(dvz).available else ()


# -------------------------------------------------------------------------------------------------
# Preflight
# -------------------------------------------------------------------------------------------------


def _preflight(scene: Scene) -> None:
    from gsp.protocol import (
        CanvasSizePolicy,
        GuideLabelPosition,
        MarkerVisual,
        PathVisual,
        PointVisual,
        PrimitiveVisual,
        SegmentVisual,
        TextVisual,
        scene_markup_items,
    )

    unsupported = SceneCallsExportUnsupported
    if scene.views3d:
        raise unsupported(
            SceneCallsCode.UNSUPPORTED_VIEW3D,
            f"View3D {[v.id for v in scene.views3d]!r}: stage 1 covers 2D panels only",
        )
    from gsp.protocol import AxisGuide, ColorbarGuide

    guides: tuple[AxisGuide | ColorbarGuide, ...] = (*scene.axis_guides, *scene.colorbar_guides)
    for guide in guides:
        if guide.label_position is not GuideLabelPosition.CENTER:
            raise unsupported(
                SceneCallsCode.UNSUPPORTED_SCENE_FEATURE,
                f"guide.label_position.v1: {guide.id!r} label_position="
                f"{guide.label_position.value!r} is outside the stage-1 subset",
            )
    formula = next(scene_markup_items(scene), None)
    if formula is not None:
        raise unsupported(
            SceneCallsCode.UNSUPPORTED_SCENE_FEATURE,
            f"MATHTEXT {formula.kind} {formula.owner_id!r} is outside the stage-1 subset; "
            "native formula support does not enable a browser scene-call route",
        )
    for name in ("figure_layers", "textures", "colorbar_guides"):
        items = getattr(scene, name)
        if items:
            raise unsupported(
                SceneCallsCode.UNSUPPORTED_SCENE_FEATURE,
                f"{name} {[item.id for item in items]!r} are outside the stage-1 subset",
            )
    if scene.canvas_size is not None and scene.canvas_size.policy is not (
        CanvasSizePolicy.PIXEL_EXACT
    ):
        raise unsupported(
            SceneCallsCode.UNSUPPORTED_CANVAS_POLICY,
            f"canvas policy {scene.canvas_size.policy.value!r} needs host metrics; "
            "stage 1 records pixel_exact canvases only",
        )
    families = (PointVisual, MarkerVisual, SegmentVisual, PathVisual, PrimitiveVisual, TextVisual)
    for visual in scene.visuals:
        if isinstance(visual, MarkerVisual) and visual.symbol is not None:
            raise unsupported(
                SceneCallsCode.UNSUPPORTED_VISUAL_FAMILY,
                "vector marker symbols require a live or offscreen renderer",
            )
        if isinstance(visual, TextVisual) and (visual.box is not None or visual.arrow is not None):
            raise unsupported(
                SceneCallsCode.UNSUPPORTED_VISUAL_FAMILY,
                "decorated text requires a live or offscreen renderer",
            )
        if isinstance(visual, PrimitiveVisual) and visual.offsets_px is not None:
            raise unsupported(
                SceneCallsCode.UNSUPPORTED_VISUAL_FAMILY,
                "screen-space triangles require a live or offscreen renderer",
            )
        if isinstance(visual, SegmentVisual) and visual.start_offsets_px is not None:
            raise unsupported(
                SceneCallsCode.UNSUPPORTED_VISUAL_FAMILY,
                "screen-space strokes require a live or offscreen renderer",
            )
        if not isinstance(visual, families):
            raise unsupported(
                SceneCallsCode.UNSUPPORTED_VISUAL_FAMILY,
                f"{type(visual).__name__} {visual.id!r} is outside the stage-1 subset",
            )
        if isinstance(visual, TextVisual) and visual.font_role.value not in _SUPPORTED_FONT_ROLES:
            raise unsupported(
                SceneCallsCode.UNSUPPORTED_FONT_ROLE,
                f"TextVisual {visual.id!r} font role {visual.font_role.value!r}: the scene-call "
                "player has embedded sans fonts only",
            )


def _preflight_grid_placement(scene: Scene) -> None:
    """Refuse a placed grid that would draw above data (GSP-SCENE-037, PLAN-GRID-ORDER-1).

    The browser route cannot place grid lines: ``dvz_axis_set_grid_paint`` is not a stage-1
    scene call. A placement that still puts the grid below every attachment of its panel is
    equivalent to the default and is exported with the adapter's ``grid_order_equivalent_below``
    diagnostic; any other placement is refused here, before Datoviz is loaded.
    """
    from ._grid_order import GRID_ORDER_UNSUPPORTED, panel_grid_cuts, placed_guides

    for panel in scene.panels:
        cuts = panel_grid_cuts(scene, panel.id)
        if not cuts:
            continue
        covered = sorted(
            item.visual_id
            for item in scene.attachments
            if item.panel_id == panel.id and item.z_order <= cuts[-1]
        )
        if not covered:
            continue
        view = scene.primary_view_for_panel(panel.id)
        guides = (
            ()
            if view is None
            else placed_guides(tuple(g for g in scene.axis_guides if g.view_id == view.id))
        )
        placements = ", ".join(f"{guide.id} grid_z_order={guide.grid_z_order}" for guide in guides)
        raise SceneCallsExportUnsupported(
            SceneCallsCode.UNSUPPORTED_GRID_PLACEMENT,
            f"{GRID_ORDER_UNSUPPORTED}: panel {panel.id!r} places its grid ({placements}) at or "
            f"above {covered!r}; the scene-call route cannot place grid lines "
            "(dvz_axis_set_grid_paint is outside the stage-1 allow-list)",
        )


def _device_scale(scene: Scene, device_scale: float | None) -> float:
    requested = scene.canvas_size.requested_device_scale if scene.canvas_size else None
    if device_scale is None:
        return float(requested) if requested is not None else 1.0
    if isinstance(device_scale, bool) or not isinstance(device_scale, (int, float)):
        raise TypeError("device_scale must be a number")
    value = float(device_scale)
    if not math.isfinite(value) or value <= 0.0 or value > _MAX_F32:
        raise ValueError(
            f"device_scale must be finite, positive and a float32, got {device_scale!r}"
        )
    if requested is not None and float(requested) != value:
        raise ValueError(
            f"device_scale {value} conflicts with the scene canvas requested_device_scale "
            f"{requested}"
        )
    return value


# -------------------------------------------------------------------------------------------------
# Recording
# -------------------------------------------------------------------------------------------------


class _ObservedFacade:
    """Per-export view of a recorder that remembers refused and unencodable calls.

    The adapter may catch or rewrap a refusal; the export still fails because the refusal was
    seen here. Module-valued attributes are hidden so no call can bypass the recorder.

    ``gsp_probe_runtime`` names the Datoviz module the recorder runs on: GSP behaviour probes
    build their throwaway scenes there, never in the recording. The ``_UNROUTED`` APIs are
    hidden, so the adapter sees a route without grid placement or minor ticks.
    """

    __slots__ = (
        "_recorder",
        "_error_type",
        "_unsupported_type",
        "_cache",
        "refusals",
        "gsp_probe_runtime",
    )

    def __init__(
        self,
        recorder: Any,
        error_type: type[Exception],
        unsupported_type: type[Exception],
        runtime: ModuleType | None = None,
    ) -> None:
        self._recorder = recorder
        self._error_type = error_type
        self._unsupported_type = unsupported_type
        self._cache: dict[str, Callable[..., Any]] = {}
        self.refusals: list[SceneCallsExportUnsupported] = []
        self.gsp_probe_runtime = runtime

    def __getattr__(self, name: str) -> Any:
        cached = self._cache.get(name)
        if cached is not None:
            return cached
        if name in _UNROUTED:
            raise AttributeError(f"{name} is not routed by the stage-1 scene-call recorder")
        value = getattr(self._recorder, name)
        if isinstance(value, ModuleType):
            raise AttributeError(f"{name} is not available through the scene-call recorder")
        if name.startswith("dvz_") and callable(value):
            value = self._observe(name, value)
            self._cache[name] = value
        return value

    def __dir__(self) -> list[str]:
        return [name for name in dir(self._recorder) if name not in _UNROUTED]

    def _observe(self, name: str, func: Callable[..., Any]) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            try:
                return func(*args, **kwargs)
            except self._error_type as exc:
                code = (
                    SceneCallsCode.UNSUPPORTED_CALL
                    if isinstance(exc, self._unsupported_type)
                    else SceneCallsCode.UNENCODABLE_VALUE
                )
                self.refusals.append(SceneCallsExportUnsupported(code, str(exc)))
                raise

        call.__name__ = name
        call.__doc__ = getattr(func, "__doc__", None)
        return call


def export_scene_calls(
    scene: Scene,
    *,
    request: SessionRequest | None = None,
    device_scale: float | None = None,
    limits: SceneCallsLimits | None = None,
) -> SceneCallsExport:
    """Record ``scene`` as one stage-1 scene-call build packet without creating any GPU object.

    ``device_scale`` defaults to the scene canvas ``requested_device_scale`` (else 1.0) and is
    carried in the packet's SessionInfo record. ``limits`` may tighten the player limits.
    Raises ``SceneCallsUnavailable`` when the runtime cannot record, and
    ``SceneCallsExportUnsupported`` when the scene is outside the stage-1 subset.
    """
    from gsp import Scene
    from gsp.backends import SessionRequest

    if not isinstance(scene, Scene):
        raise TypeError("export_scene_calls() requires a gsp.Scene")
    if request is None:
        request = SessionRequest()
    elif not isinstance(request, SessionRequest):
        raise TypeError("request must be a gsp.backends.SessionRequest")
    if limits is None:
        limits = CONTRACT_LIMITS
    elif not isinstance(limits, SceneCallsLimits):
        raise TypeError("limits must be a SceneCallsLimits")
    scale = _device_scale(scene, device_scale)
    reference_dpi = float(scene.canvas_size.reference_dpi) if scene.canvas_size else 96.0
    _preflight(scene)
    _preflight_grid_placement(scene)
    sc, dvz, digest = _load_scene_calls(None)

    from ._state import DatovizV04Unsupported
    from .session import DatovizSession

    # The recorder's default facade is the same array-aware facade ``import datoviz`` exposes.
    with sc.Recorder(device_scale=scale, reference_dpi=reference_dpi) as recorder:
        facade = _ObservedFacade(recorder, sc.SceneCallError, sc.SceneCallUnsupported, dvz)
        with DatovizSession(request=request, dvz_facade=facade) as session:
            try:
                session.render(scene)
            except Exception as exc:
                if facade.refusals:
                    raise facade.refusals[0] from exc
                if isinstance(exc, DatovizV04Unsupported):
                    raise SceneCallsExportUnsupported(
                        SceneCallsCode.ADAPTER_UNSUPPORTED, str(exc)
                    ) from exc
                raise
            if facade.refusals:
                # The adapter swallowed a refusal: the recorded calls are incomplete.
                raise facade.refusals[0]
            records = recorder.records
            if not {"dvz_scene", "dvz_figure"} <= {record.name for record in records}:
                raise SceneCallsExportError(
                    SceneCallsCode.ADAPTER_SEAM_CHANGED,
                    "the adapter rendered without going through the recorder",
                )
            try:
                packet, arena = recorder.build_packet()
            except sc.SceneCallError as exc:
                raise SceneCallsExportUnsupported(
                    SceneCallsCode.UNENCODABLE_VALUE, str(exc)
                ) from exc
            diagnostics = tuple(session.diagnostics)
    calls = tuple(record.name for record in records)
    info = _inspect_packet(packet, arena, records, digest, limits)
    counts: dict[str, int] = {}
    for name in calls:
        counts[name] = counts.get(name, 0) + 1
    return SceneCallsExport(
        packet=packet,
        arena=arena,
        schema_digest=digest,
        logical_size=info["logical_size"],
        device_scale=info["device_scale"],
        reference_dpi=info["reference_dpi"],
        capability_groups=info["capability_groups"],
        datoviz_version=info["datoviz_version"],
        record_count=info["record_count"],
        epoch=info["epoch"],
        sequence=info["sequence"],
        calls=calls,
        call_counts=MappingProxyType(dict(sorted(counts.items()))),
        scene_id=scene.id,
        diagnostics=diagnostics,
        limits=limits,
    )


# -------------------------------------------------------------------------------------------------
# Packet self-check (framing and SessionInfo only; call bodies are the player's job)
# -------------------------------------------------------------------------------------------------

_HEADER = struct.Struct("<8sHHHHIIQQQQ")
_PREFIX = struct.Struct("<IIIIQQ")


def _violation(detail: str) -> SceneCallsExportError:
    return SceneCallsExportError(SceneCallsCode.PACKET_CONTRACT_VIOLATION, detail)


def _inspect_packet(
    packet: bytes, arena: bytes, records: list[Any], digest: str, limits: SceneCallsLimits
) -> dict[str, Any]:
    over = [
        f"{what} {size} > {limit}"
        for what, size, limit in (
            ("packet bytes", len(packet), limits.max_packet_bytes),
            ("arena bytes", len(arena), limits.max_arena_bytes),
            ("records", len(records) + 1, limits.max_records),
        )
        if size > limit
    ]
    if over:
        raise SceneCallsExportUnsupported(SceneCallsCode.LIMIT_EXCEEDED, "; ".join(over))
    if len(packet) < PACKET_HEADER_SIZE:
        raise _violation("packet shorter than its header")
    (
        magic,
        header_size,
        major,
        minor,
        kind,
        flags,
        record_count,
        body_size,
        arena_size,
        epoch,
        sequence,
    ) = _HEADER.unpack_from(packet, 0)
    if magic != PACKET_MAGIC or header_size != PACKET_HEADER_SIZE:
        raise _violation("bad magic or header size")
    if (major, minor) != PACKET_VERSION or kind != PACKET_KIND_BUILD or flags != 0:
        raise _violation(f"not a v{PACKET_VERSION} build packet")
    if body_size != len(packet) - PACKET_HEADER_SIZE or arena_size != len(arena):
        raise _violation("header sizes do not match the packet and arena")
    if record_count != len(records) + 1:
        raise _violation("record count does not match the recorded calls")
    pos = PACKET_HEADER_SIZE
    expected_ids = [SESSION_INFO_CALL_ID, *(int(record.call_id) for record in records)]
    for expected in expected_ids:
        if pos + RECORD_PREFIX_SIZE > len(packet):
            raise _violation("truncated record prefix")
        call_id, record_flags, size, reserved, payload_offset, payload_size = _PREFIX.unpack_from(
            packet, pos
        )
        if call_id != expected:
            raise _violation(f"record call id {call_id:#x} != recorded {expected:#x}")
        if record_flags or reserved or payload_offset != _NULL_OFFSET or payload_size:
            raise _violation(f"record {call_id:#x} uses stage-2 prefix fields")
        if size % 8 or pos + RECORD_PREFIX_SIZE + size > len(packet):
            raise _violation(f"record {call_id:#x} body size {size} is invalid")
        pos += RECORD_PREFIX_SIZE + size
    if pos != len(packet):
        raise _violation("trailing bytes after the last record")

    start = PACKET_HEADER_SIZE + RECORD_PREFIX_SIZE
    if _PREFIX.unpack_from(packet, PACKET_HEADER_SIZE)[2] != SESSION_INFO_BODY_SIZE:
        raise _violation("SessionInfo body size differs from the reviewed layout")
    slots = struct.unpack_from("<10Q", packet, start)
    packet_digest = struct.pack("<4Q", *slots[:4]).hex()
    if packet_digest != digest:
        raise _violation("SessionInfo digest differs from the runtime schema digest")
    width, height = int(slots[4]), int(slots[5])
    if width <= 0 or height <= 0:
        raise _violation("SessionInfo logical size is not positive")
    device_scale = struct.unpack("<f", struct.pack("<I", slots[6] & 0xFFFFFFFF))[0]
    reference_dpi = struct.unpack("<f", struct.pack("<I", slots[7] & 0xFFFFFFFF))[0]
    if slots[6] >> 32 or slots[7] >> 32:
        raise _violation("SessionInfo float slots carry high bits")
    mask = int(slots[8])
    if mask >> len(CAPABILITY_GROUPS):
        raise _violation(f"SessionInfo requires unknown capability groups (mask {mask:#x})")
    groups = tuple(group for bit, group in enumerate(CAPABILITY_GROUPS) if mask >> bit & 1)
    version = int(slots[9])
    if version == 0 or version >> 48:
        raise _violation("SessionInfo Datoviz version is missing or malformed")
    return {
        "logical_size": (width, height),
        "device_scale": float(device_scale),
        "reference_dpi": float(reference_dpi),
        "capability_groups": groups,
        "datoviz_version": (version >> 32, (version >> 16) & 0xFFFF, version & 0xFFFF),
        "record_count": int(record_count),
        "epoch": int(epoch),
        "sequence": int(sequence),
    }
