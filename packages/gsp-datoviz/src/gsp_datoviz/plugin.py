"""Lazy Datoviz backend provider entry point."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .figure_composition import DatovizFigureCompositionSession
from gsp.backends import (
    PLUGIN_API_VERSION,
    BackendDescriptor,
    BackendInfo,
    BackendProvider,
    BackendSession,
    SessionRequest,
)

_DECLARED_CAPABILITIES = frozenset(
    {
        "display.interactive",
        "output.file",
        "visual.image",
        "visual.markers",
        "visual.mesh",
        "visual.paths",
        "visual.pixels",
        "visual.points",
        "visual.diameter_zoom_scale.v1",
        "query.points.zoom_scale.identity.v1",
        "visual.segments",
        "visual.sphere",
        "visual.vector",
        "visual.primitive",
        "visual.text",
        "texture.rgba8",
        "texture.filter.nearest",
        "texture.filter.linear",
        "query.panel",
        "scene.update.points.v1",
        "query.mesh.single.v1",
        "output.scene_calls.v1",
    }
)


class DatovizProvider:
    def describe(self) -> BackendDescriptor:
        return BackendDescriptor(
            name="datoviz",
            plugin_api_version=PLUGIN_API_VERSION,
            protocol_versions=("0.2",),
            declared_capabilities=_DECLARED_CAPABILITIES,
        )

    def probe(self) -> BackendInfo:
        try:
            from .protocol_renderer import import_datoviz_v04

            dvz = import_datoviz_v04()
        except Exception as exc:
            return BackendInfo(
                name="datoviz",
                installed=True,
                available=False,
                descriptor=self.describe(),
                diagnostics=(f"{type(exc).__name__}: {exc}",),
            )

        from .capabilities import datoviz_v04_capability_snapshot
        from .latest_api_contract import datoviz_current_api_contract_diagnostics

        diagnostics = datoviz_current_api_contract_diagnostics(dvz)
        if diagnostics:
            return BackendInfo(
                name="datoviz",
                installed=True,
                available=False,
                descriptor=self.describe(),
                diagnostics=diagnostics,
            )
        snapshot = datoviz_v04_capability_snapshot(dvz)
        capabilities = set(_DECLARED_CAPABILITIES)
        from .query import datoviz_v04_query_binding_ready

        if not (
            datoviz_v04_query_binding_ready(dvz)
            and callable(getattr(dvz, "dvz_point_set_size_scale", None))
            and callable(getattr(dvz, "dvz_marker_set_pick_radius", None))
        ):
            capabilities.discard("query.points.zoom_scale.identity.v1")
        if not all(
            callable(getattr(dvz, name, None))
            for name in ("dvz_point_set_size_scale", "dvz_marker_set_size_scale")
        ):
            capabilities.discard("visual.diameter_zoom_scale.v1")
        if not getattr(snapshot, "supports_extension", lambda _kind: False)("query.mesh.single.v1"):
            capabilities.discard("query.mesh.single.v1")
        capabilities.update(snapshot.transform_capabilities)
        capabilities.update(snapshot.navigation_capabilities)
        capabilities.update(snapshot.view3d_capabilities)
        if not snapshot.supports_visual("sphere"):
            capabilities.discard("visual.sphere")
        if not snapshot.supports_visual("vector"):
            capabilities.discard("visual.vector")
        if not snapshot.supports_visual("primitive"):
            capabilities.discard("visual.primitive")
        if not snapshot.supports_visual("text"):
            capabilities.discard("visual.text")
        if not getattr(snapshot, "supports_query_mode", lambda _mode: False)("panel-query"):
            capabilities.discard("query.panel")
        if "output.scene_calls.v1" not in getattr(snapshot, "extensions", ()):
            capabilities.discard("output.scene_calls.v1")
        return BackendInfo(
            name="datoviz",
            installed=True,
            available=True,
            descriptor=self.describe(),
            capabilities=frozenset(capabilities),
            diagnostics=(),
        )

    def _composition_type(self) -> type[DatovizFigureCompositionSession]:
        from .figure_composition import DatovizFigureCompositionSession

        return DatovizFigureCompositionSession

    def open_scene_session(self, request: SessionRequest) -> BackendSession:
        """Create a scene-only session for an external presentation host."""
        from .session import DatovizSession

        return DatovizSession.for_scene_only(request=request)

    def open_session(self, request: SessionRequest) -> BackendSession:
        from .session import DatovizSession

        return DatovizSession(request=request)


def get_provider() -> BackendProvider:
    return DatovizProvider()
