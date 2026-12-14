"""Lazy backend discovery and session selection."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from importlib import metadata
from typing import Any, Protocol, runtime_checkable
from .frames import FrameOutcomeHandler, FramePreparer, FrameReceipt, FrameReason, FrameSubscription
from .path_rendering import PathRenderingOptions

from .protocol import (
    PROTOCOL_VERSION,
    CapabilitySnapshot,
    CanvasSize,
    View2D,
    FigureImageLayer,
    QueryRequest,
    QueryResult,
    PointVisual,
    ResolvedLayoutSnapshot,
    View3DMeshTrianglePickRequest,
)

BACKEND_ENTRY_POINT_GROUP = "gsp.backends"
PLUGIN_API_VERSION = 1


class BackendError(RuntimeError):
    """Base backend discovery or selection error."""


class BackendSelectionRequired(BackendError):
    """Raised when no explicit backend policy was provided."""


class BackendUnavailable(BackendError):
    """Raised when a requested backend is missing or cannot run."""


class BackendCompatibilityError(BackendError):
    """Raised when plugin or protocol versions do not match."""


class DuplicateBackendError(BackendError):
    """Raised when multiple installed distributions claim one backend name."""


class BackendCapabilityError(BackendError):
    """Raised when a selected backend lacks required semantic capabilities."""


@dataclass(frozen=True, slots=True)
class BackendDescriptor:
    name: str
    plugin_api_version: int
    protocol_versions: tuple[str, ...]
    declared_capabilities: frozenset[str]


@dataclass(frozen=True, slots=True)
class BackendInfo:
    name: str
    installed: bool
    available: bool | None = None
    descriptor: BackendDescriptor | None = None
    capabilities: frozenset[str] = frozenset()
    diagnostics: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SessionRequest:
    require: frozenset[str] = frozenset()
    adaptation: frozenset[str] = frozenset()
    path_rendering: PathRenderingOptions = PathRenderingOptions()

    def __post_init__(self) -> None:
        if not isinstance(self.path_rendering, PathRenderingOptions):
            raise TypeError("path_rendering must be PathRenderingOptions")
        _validate_session_capability_ids(self.require)
        _validate_session_capability_ids(self.adaptation)


@runtime_checkable
class BackendSession(Protocol):
    backend_name: str
    capabilities: CapabilitySnapshot

    @property
    def diagnostics(self) -> tuple[str, ...]: ...
    def render(
        self,
        scene: Any,
        *,
        layout_snapshot: ResolvedLayoutSnapshot | None = None,
        **kwargs: Any,
    ) -> Any: ...
    def display(
        self,
        scene: Any,
        *,
        layout_snapshot: ResolvedLayoutSnapshot | None = None,
        **kwargs: Any,
    ) -> Any: ...
    def query(self, request: QueryRequest, *, scene_id: str | None = None) -> QueryResult: ...
    def run(self) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> "BackendSession": ...
    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None: ...


HOST_EVENTS_CAPABILITY = "host.events.v1"


CAPTURE_PNG_CAPABILITY = "output.capture.png.v1"


@runtime_checkable
class CaptureSession(Protocol):
    """Optional completed PNG screenshot readback of an accepted scene."""

    def capture(self, *, scene_id: str | None = None) -> bytes: ...


@runtime_checkable
class HostedSession(Protocol):
    """Optional owner-thread window exposure and bounded event processing."""

    def show(self, *, scene_id: str | None = None) -> Any: ...
    def process_events(self) -> bool: ...


@runtime_checkable
class FrameUpdateSession(Protocol):
    """Optional synchronous complete-frame preparation and update boundary."""

    def on_prepare_frame(
        self,
        handler: FramePreparer,
        *,
        scene_id: str | None = None,
    ) -> FrameSubscription: ...
    def refresh_frame(
        self,
        *,
        expected_revision: int,
        source_generation: int,
        scene_id: str | None = None,
        views2d: tuple[View2D, ...] | None = None,
        canvas_size: CanvasSize | None = None,
        reason: FrameReason | None = None,
    ) -> FrameReceipt | None: ...


@runtime_checkable
class FrameOutcomeSession(FrameUpdateSession, Protocol):
    """Optional paired preparation/outcome subscription advertised separately."""

    def on_prepare_frame(
        self,
        handler: FramePreparer,
        *,
        on_outcome: FrameOutcomeHandler | None = None,
        scene_id: str | None = None,
    ) -> FrameSubscription: ...


@runtime_checkable
class FigureLayerSession(Protocol):
    """Optional same-target layer update extension; no navigation transaction."""

    def update_figure_layers(
        self,
        layers: tuple[FigureImageLayer, ...],
        *,
        expected_revision: int,
        scene_id: str | None = None,
    ) -> int: ...
    def scene_revision(self, scene_id: str | None = None) -> int: ...


@runtime_checkable
class PointUpdateSession(Protocol):
    """Optional local extension advertised as ``scene.update.points.v1``."""

    def update_point(self, visual: PointVisual, *, scene_id: str | None = None) -> int: ...
    def scene_revision(self, scene_id: str | None = None) -> int: ...


@runtime_checkable
class Retained2DSession(Protocol):
    """Optional owner-thread ordinary point/image/path/primitive/marker scene value transactions.

    Revisions count authored commits, not native input events. Snapshots expose
    current native limits without invoking a source producer or exposing handles.
    """

    def view2d_snapshot(self, *, scene_id: str | None = None) -> tuple[View2D, ...]: ...
    def update_scene_2d(
        self, scene: Any, *, expected_revision: int, scene_id: str | None = None
    ) -> int: ...
    def scene_revision(self, scene_id: str | None = None) -> int: ...


@runtime_checkable
class MeshPickSession(Protocol):
    """Optional bounded native extension advertised as ``query.mesh.single.v1``."""

    def pick_mesh(
        self, request: View3DMeshTrianglePickRequest, *, scene_id: str | None = None
    ) -> QueryResult: ...


@runtime_checkable
class BackendProvider(Protocol):
    def describe(self) -> BackendDescriptor: ...
    def probe(self) -> BackendInfo: ...
    def open_session(self, request: SessionRequest) -> BackendSession: ...


def _entry_points() -> tuple[metadata.EntryPoint, ...]:
    return tuple(metadata.entry_points(group=BACKEND_ENTRY_POINT_GROUP))


def _entry_points_by_name() -> dict[str, metadata.EntryPoint]:
    result: dict[str, metadata.EntryPoint] = {}
    for entry_point in _entry_points():
        if entry_point.name in result:
            raise DuplicateBackendError(
                f"multiple installed plugins claim backend {entry_point.name!r}"
            )
        result[entry_point.name] = entry_point
    return result


def _load_provider(
    entry_point: metadata.EntryPoint, *, verified_factory: Any = None
) -> BackendProvider:
    # A pinned loader can supply its verified callable to avoid a second
    # mutable import between the provenance check and the ordinary API check.
    factory = entry_point.load() if verified_factory is None else verified_factory
    provider = factory()
    if not isinstance(provider, BackendProvider):
        raise BackendCompatibilityError(
            f"backend {entry_point.name!r} does not implement BackendProvider"
        )
    descriptor = provider.describe()
    if descriptor.name != entry_point.name:
        raise BackendCompatibilityError(
            f"backend entry point {entry_point.name!r} describes {descriptor.name!r}"
        )
    if descriptor.plugin_api_version != PLUGIN_API_VERSION:
        raise BackendCompatibilityError(
            f"backend {descriptor.name!r} uses plugin API {descriptor.plugin_api_version}; "
            f"expected {PLUGIN_API_VERSION}"
        )
    if PROTOCOL_VERSION not in descriptor.protocol_versions:
        raise BackendCompatibilityError(
            f"backend {descriptor.name!r} does not support GSP {PROTOCOL_VERSION}"
        )
    return provider


def discover_backends(*, probe: bool = False) -> tuple[BackendInfo, ...]:
    """Discover installed plugins, optionally loading each lightweight provider."""
    entries = _entry_points_by_name()
    if not probe:
        return tuple(BackendInfo(name=name, installed=True) for name in sorted(entries))
    infos: list[BackendInfo] = []
    for name in sorted(entries):
        provider = _load_provider(entries[name])
        info = provider.probe()
        if info.name != name or not info.installed:
            raise BackendCompatibilityError(f"backend {name!r} returned inconsistent probe data")
        infos.append(info)
    return tuple(infos)


def open_session(
    backend: str | None = None,
    *,
    require: Collection[str] = (),
    prefer: tuple[str, ...] = (),
    adaptation: Collection[str] = (),
    path_rendering: PathRenderingOptions | None = None,
) -> BackendSession:
    """Open a backend session using an explicit name or ordered caller policy."""
    if backend is not None and prefer:
        raise ValueError("backend and prefer are mutually exclusive")
    if backend is None and not prefer:
        raise BackendSelectionRequired("provide backend= or a non-empty prefer= policy")
    if path_rendering is None:
        path_rendering = PathRenderingOptions()
    elif not isinstance(path_rendering, PathRenderingOptions):
        raise TypeError("path_rendering must be PathRenderingOptions or None")
    candidates = (backend,) if backend is not None else prefer
    entries = _entry_points_by_name()
    required = frozenset(require)
    _validate_session_capability_ids(required)
    _validate_session_capability_ids(adaptation)
    failures: list[str] = []
    for candidate in candidates:
        assert candidate is not None
        entry_point = entries.get(candidate)
        if entry_point is None:
            failures.append(f"backend {candidate!r} is not installed")
            if backend is not None:
                break
            continue
        provider = _load_provider(entry_point)
        info = provider.probe()
        if not info.available:
            failures.append(f"backend {candidate!r} is unavailable: " + "; ".join(info.diagnostics))
            if backend is not None:
                break
            continue
        missing = required - info.capabilities
        if missing:
            failures.append(
                f"backend {candidate!r} lacks required capabilities: {sorted(missing)!r}"
            )
            if backend is not None:
                raise BackendCapabilityError(failures[-1])
            continue
        return provider.open_session(
            SessionRequest(
                require=required,
                adaptation=frozenset(adaptation),
                path_rendering=path_rendering,
            )
        )
    raise BackendUnavailable("; ".join(failures))


def _validate_session_capability_ids(capabilities: Collection[str]) -> None:
    forbidden = sorted(
        capability
        for capability in capabilities
        if capability.startswith("gsp_vispy2.producer.") or capability.startswith("vispy2.emit.")
    )
    if forbidden:
        raise ValueError(
            f"producer emission features are not GSP session capabilities: {forbidden!r}"
        )
