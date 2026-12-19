"""Backend-neutral session wrapper for the Datoviz v0.4 renderer."""

from __future__ import annotations


from dataclasses import replace
from threading import get_ident

from collections.abc import Callable

from pathlib import Path
from typing import Any

from gsp import Scene
from gsp._source_rows import source_item_ids
from gsp.scene import SceneVisual
from gsp.protocol.query import ScalarColorQueryPayload
from gsp.frames import (
    FrameCoordinator,
    FrameHeldError,
    FramePreparer,
    FrameOutcomeHandler,
    FrameReceipt,
    FrameReason,
    FrameSubscription,
)
from ._axes2 import (
    attach_domains_for,
    configure_axes2_panel,
    primary_axis_guides,
    refuse_unrealized_axes2,
)
from ._axes3d import (
    VIEW3D_TRANSLUCENT_WBOIT_ADAPTATION,
    configure_axes3d_panel,
    refuse_unrealized_axes3d,
    refuse_unrealized_translucent_view3d,
    translucent_view3d_meshes,
)
from ._label_position import AXIS_SETTER, COLORBAR_SETTER, require_position, require_title_direction
from ._text_markup import refuse_unrealized_text_markup
from .figure_layers import frame_updates_ready
from gsp.backends import SessionRequest
from gsp.path_rendering import PathRenderingOptions, PathRenderingReport
from gsp.updates import prepare_point_update, prepare_figure_layer_update, FIGURE_LAYERS_CAPABILITY
from .figure_layers import add_phase, update_layers
from gsp.protocol.color_mapping import resolve_color_scale
from ._color_plan import check_color_plan
from gsp.color_updates import (
    COLOR_SCENE_UPDATE_CAPABILITY,
    ColorSceneUpdate,
    required_color_capabilities,
    validate_color_capabilities,
    prepare_color_scene_update,
    validate_color_scene_update,
    measured_guide_query,
)
from gsp.protocol import (
    COLOR_PLAN_CAPABILITY,
    COLORBAR_TITLE_DIRECTION_CAPABILITY,
    COLORBAR_QUERY_V2_KIND,
    COLORBAR_QUERY_V2_CAPABILITY,
)
from gsp.protocol import (
    PATH_SINGLE_PAINT_RECTANGLE_CAPABILITY,
    SCALAR_COLOR_QUERY_PAYLOAD_KIND,
    SCALAR_COLOR_QUERY_V2_KIND,
    SURFACE_QUAD_CAPABILITY,
    CapabilitySnapshot,
    ScalarColorQueryV2,
    FigureImageLayer,
    TransformDiagnosticCode,
    view2d_scale_capabilities,
    FigureLayerPhase,
    VIEW3D_NAVIGATION_ORBIT_PAN_ZOOM_CAPABILITY,
    VIEW3D_QUERY_PAYLOAD_KIND,
    AdaptationOutcome,
    AxisDimension,
    AxisSide,
    CanvasSize,
    ClipScope,
    CoordinateSpace,
    QueryDiagnostic,
    QueryDiagnosticSeverity,
    View3DMeshPickDiagnosticCode,
    View3DMeshTrianglePickPayload,
    View3DMeshTrianglePickRequest,
    GuideQueryPolicy,
    ImageVisual,
    MarkerVisual,
    MeshVisual,
    SurfaceQuadVisual,
    StockMarkerBatchV1,
    Panel,
    PanelTextRole,
    PathVisual,
    PixelVisual,
    PointVisual,
    PrimitiveVisual,
    QueryRequest,
    QueryScope,
    QueryPayload,
    QueryResult,
    QueryStatus,
    ResolvedLayoutSnapshot,
    SegmentVisual,
    SphereVisual,
    TextVisual,
    TickSpecKind,
    VectorVisual,
    View2D,
    View3D,
    resolve_panel_layout_intent,
)

from . import path_lines
from ._consumed_axes import (
    configure_consumed_axes,
    validate_consumed_axes,
    assert_consumed_axes_geometry,
    require_consumed_axes_api,
)
from ._figure_title import FIGURE_TITLE_ADAPTATION, add_figure_title
from ._fixed_aspect import FIXED_ASPECT_ADAPTATION, apply_fixed_aspect
from ._panel_msaa import plan_panel_msaa, view3d_msaa_pass_problem
from ._polar_guides import (
    configure_polar_guide_panel,
    polar_guide_diagnostics,
    query_projected_panel,
    refuse_unrealized_polar_guides,
)
from ._xform import (
    attach_interpolation_for,
    projected_attachment_diagnostics,
    refuse_unrealized_xform,
)
from ._titles import (
    TITLE_ADAPTATION,
    TITLE_UNSUPPORTED,
    add_panel_title,
    title_alignment_ready,
    title_api_ready,
)
from gsp.scene import DEFAULT_SCENE_BACKGROUND_RGBA, is_panel_clippable_text
from .text import axes_text_ready, panel_clip_text_ready
from .legends import LEGEND_ADAPTATION, add_legend_guide, validate_legend_guide
from .capabilities import datoviz_single_mesh_pick_ready, datoviz_v04_capability_snapshot
from ._state import DEFAULT_MARKER_PICK_RADIUS_PX, DatovizV04Unsupported
from ._grid_order import (
    apply_grid_paint,
    attachment_z_orders,
    grid_band,
    native_grid_cuts,
    placed_guides,
    require_grid_orders,
)
from ._text_batches import flush_native_text_batches
from .guides import TICK_DIRECTION_ADAPTATION, tick_direction_ready
from ._marker_query import configure_marker_pick
from .capture_execution import _validate_consumed_axis_frames
from .native_api import (
    SceneOnlyFacade,
    plot_background_ready,
    require_desktop_runtime,
    scene_only_facade,
    set_plot_background,
)
from ._aligned_grid import (
    aligned_layout_adaptations,
    aligned_plot_aspect,
    has_aligned_grids,
    legends_need_layout_frame,
    render_layout_frame,
    require_aligned_grid_api,
)
from ._axis_scales import (
    auto_log_spec,
    auto_log_ticks_ready,
    refuse_explicit_tick_overflow,
    refuse_unrealized_minor_ticks,
    refuse_unscaled_visuals,
)
from .navigation import _DatovizLiveView2DNavigation, _DatovizLiveView3DNavigation
from .protocol_renderer import DatovizV04ProtocolRenderer, import_datoviz_v04
from ._stock_live import live_stock_scene


def require_plot_backgrounds(dvz: Any, views: tuple[View2D, ...]) -> None:
    """Refuse a GSP-VIEW-013 plot face the runtime cannot paint."""
    for view in views:
        face = view.plot_background_rgba
        if face is None:
            continue
        if not plot_background_ready(dvz):
            raise DatovizV04Unsupported(
                f"GSP_VIEW2D_PLOT_BACKGROUND_UNSUPPORTED: the Datoviz runtime cannot paint "
                f"{view.id} plot_background_rgba (GSP-VIEW-013 "
                "needs dvz_panel_set_plot_background_color)"
            )
        if face[3] != 1.0:
            raise DatovizV04Unsupported(
                f"GSP_VIEW2D_PLOT_BACKGROUND_UNSUPPORTED: Datoviz paints an opaque plot face "
                f"only; {view.id} plot_background_rgba "
                f"has alpha {face[3]:g} (GSP-VIEW-013)"
            )


def require_scene_background(dvz: Any, scene: Scene) -> None:
    """Refuse a non-white GSP-SCENE-033 background the runtime cannot paint."""
    if scene.background_rgba != DEFAULT_SCENE_BACKGROUND_RGBA and not callable(
        getattr(dvz, "dvz_panel_set_background_color", None)
    ):
        raise DatovizV04Unsupported(
            "Datoviz runtime cannot paint a non-white Scene.background_rgba (GSP-SCENE-033)"
        )


_DATOVIZ_ITEM_QUERY_VISUAL_TYPES = (
    StockMarkerBatchV1,
    PointVisual,
    PixelVisual,
    MarkerVisual,
    SphereVisual,
    VectorVisual,
    SegmentVisual,
    PathVisual,
    PrimitiveVisual,
    MeshVisual,
    ImageVisual,
)


def _encode_window_title(title: str) -> bytes:
    if not isinstance(title, str):
        raise TypeError("window_title must be a string")
    if "\0" in title:
        raise ValueError("window_title cannot contain NUL")
    return title.encode("utf-8")


class DatovizSession:
    marker_pick_radius_px = DEFAULT_MARKER_PICK_RADIUS_PX
    backend_name = "datoviz"
    _path_rendering = PathRenderingOptions()

    def __init__(
        self,
        *,
        request: SessionRequest,
        dvz_facade: Any | None = None,
        marker_pick_radius_px: float = DEFAULT_MARKER_PICK_RADIUS_PX,
    ) -> None:
        """Open a session; ``dvz_facade`` replaces the Datoviz facade every renderer uses.

        The runtime is still resolved and checked first (path policy, capabilities). A
        facade must expose the Datoviz v0.4 names the renderers call, e.g. a scene-call
        recorder that runs and records each call.

        marker_pick_radius_px sets a minimum circular hit radius in logical pixels
        for points and markers. Use zero for half the nominal diameter. Hollow centers
        count as hits. The frontmost eligible item wins even when another is nearer.
        """
        from math import isfinite

        if not isfinite(marker_pick_radius_px) or not 0 <= marker_pick_radius_px <= float.fromhex(
            "0x1.fffffep127"
        ):
            raise ValueError("marker_pick_radius_px must be a nonnegative logical pixel radius")
        self.marker_pick_radius_px = float(marker_pick_radius_px)
        self._track_retirement_failed: bool
        self._host_owner = get_ident()
        self.request = request
        self._path_rendering = request.path_rendering
        scene_only = isinstance(dvz_facade, SceneOnlyFacade)
        self._dvz: Any = dvz_facade if scene_only else import_datoviz_v04()
        path_lines.require_policy(self._dvz, request.path_rendering)
        self.capabilities = datoviz_v04_capability_snapshot(self._dvz)
        if scene_only:
            self.capabilities = _without_capture_backed_extensions(self.capabilities)
        elif dvz_facade is not None:
            self._dvz = dvz_facade
        self._diagnostics: list[str] = []
        self._renderers: list[DatovizV04ProtocolRenderer] = []
        self._renderer_scenes: dict[int, Scene] = {}
        self._scene_renderers: dict[str, tuple[Scene, DatovizV04ProtocolRenderer]] = {}
        self._scene_revisions: dict[str, int] = {}
        self._frame_coordinators: dict[str, FrameCoordinator] = {}
        self._latest_scene_id: str | None = None
        self._interactive_view2d_renderers: set[int] = set()
        self._interactive_view3d_renderers: set[int] = set()
        self._closed = False

    @classmethod
    def for_scene_only(
        cls,
        *,
        request: SessionRequest,
        dvz_facade: Any | None = None,
        marker_pick_radius_px: float = DEFAULT_MARKER_PICK_RADIUS_PX,
    ) -> "DatovizSession":
        """Open a session that builds retained scenes for a host that emits the frames.

        ``dvz_facade`` (default: the importable ``datoviz``) needs only the Datoviz v0.4
        scene functions, not the app, view, canvas, window or GUI ones. After ``render()``,
        pass ``scene_figure()`` to ``dvz_figure_emit_frame``. Operations that need a Datoviz
        view raise ``DatovizV04Unsupported``, even when the facade has those functions.
        """
        return cls(
            request=request,
            dvz_facade=scene_only_facade(dvz_facade),
            marker_pick_radius_px=marker_pick_radius_px,
        )

    @property
    def _scene_only(self) -> bool:
        return isinstance(getattr(self, "_dvz", None), SceneOnlyFacade)

    def _require_desktop(self, operation: str) -> None:
        require_desktop_runtime(getattr(self, "_dvz", None), operation)

    def dispatch_scene_pointer(self, event: Any | None, *, scene_id: str | None = None) -> None:
        """Route a logical DvzPointerEvent, or pass None to reset every navigable panel.

        A View3D panel navigates only when the session advertises View3D navigation.
        """
        self._require_open()
        if not self._scene_only or get_ident() != self._host_owner:
            raise DatovizV04Unsupported("dispatch_scene_pointer requires a scene-only owner")
        self._route_pointer(event, scene_id)

    def prepare_offscreen_navigation(self, *, scene_id: str | None = None) -> bool:
        """Attach external pointer controllers without opening a native window.

        Returns False for scenes with no supported navigable views. Use a separate
        session if the scene also needs to appear in a native window.
        """
        scene, renderer = self._offscreen_target(scene_id)
        if scene.views3d and not self.capabilities.supports_view3d_capability(
            VIEW3D_NAVIGATION_ORBIT_PAN_ZOOM_CAPABILITY
        ):
            return False
        if not (scene.views2d or scene.views3d) or any(v.projected for v in scene.views2d):
            return False
        renderer.external_input = True
        self._enable_interactive_view2d(renderer, scene)
        self._enable_interactive_view3d(renderer, scene)
        return bool(renderer.live_navigations or renderer.live_view3d_navigations)

    def navigate_offscreen(
        self,
        kind: str,
        x: float = 0.5,
        y: float = 0.5,
        *,
        origin: tuple[float, float] | None = None,
        steps: float = 0,
        right: bool = False,
        scene_id: str | None = None,
    ) -> None:
        """Route normalized, top-left pointer coordinates through the retained controllers."""
        from math import isfinite

        _, renderer = self._offscreen_target(scene_id)
        if not renderer.external_input:
            raise RuntimeError("Call prepare_offscreen_navigation() before sending events")
        if kind == "reset":
            self._route_pointer(None, scene_id)
            return
        names = {
            "press": ("PRESS", "DRAG_START"),
            "move": ("DRAG",),
            "release": ("DRAG_STOP", "RELEASE"),
            "zoom": ("WHEEL",),
        }
        if kind not in names:
            raise ValueError("Unknown pointer action")
        if origin is None:
            if kind in {"move", "release"}:
                raise ValueError("Drag requires its press position")
            origin = (x, y)
        if not all(isfinite(v) and abs(v) <= 16 for v in (x, y, *origin, steps)):
            raise ValueError("Invalid pointer coordinates or zoom")
        size = renderer.resolved_canvas
        w, h = size.host_logical_width, size.host_logical_height
        dvz = self._dvz
        for name in names[kind]:
            event = dvz.DvzPointerEvent()
            event.type = int(getattr(dvz, f"DVZ_POINTER_EVENT_{name}"))
            event.pos[0], event.pos[1] = x * w, y * h
            event.window_size[0], event.window_size[1] = w, h
            event.button = int(
                dvz.DVZ_POINTER_BUTTON_RIGHT if right else dvz.DVZ_POINTER_BUTTON_LEFT
            )
            if name == "WHEEL":
                event.content.w.dir[1] = steps
            elif name.startswith("DRAG"):
                d = event.content.d
                d.press_pos[0], d.press_pos[1] = origin[0] * w, origin[1] * h
                d.shift[0], d.shift[1] = (x - origin[0]) * w, (y - origin[1]) * h
                d.is_press_valid = True
            self._route_pointer(event, scene_id)

    def _route_pointer(self, event: Any | None, scene_id: str | None) -> None:
        scene, renderer = self._query_target(scene_id)
        self._enable_interactive_view2d(renderer, scene)
        self._enable_interactive_view3d(renderer, scene)
        # A retained panel has a View2D or a View3D, never both.
        navigations: dict[str, _DatovizLiveView2DNavigation | _DatovizLiveView3DNavigation] = {
            **renderer.live_navigations,
            **renderer.live_view3d_navigations,
        }
        for panel_id, navigation in navigations.items():
            renderer.activate_panel(panel_id)
            if event is None:
                navigation.reset_view()
            else:
                navigation.handle_pointer_event(None, event, None)

    def scene_figure(self, *, scene_id: str | None = None, interactive: bool = False) -> Any:
        """Return the native figure pointer of a rendered scene, for external frame emission.

        The session owns the figure: never destroy it, and drop it when the session closes.
        Call this again before each frame, since ``render()`` creates a new figure. The figure
        has the canvas logical size; the host's emit config sets target size and device scale.
        Pass interactive=True before the first frame to reserve space for moving tick labels.
        """
        self._require_open()
        if not self._scene_only:
            raise DatovizV04Unsupported(
                "scene_figure() requires a session from DatovizSession.for_scene_only()"
            )
        if get_ident() != self._host_owner:
            raise RuntimeError("scene_figure() requires the session owner thread")
        if self._latest_scene_id is None:
            raise RuntimeError("scene_figure() requires a rendered scene")
        scene, renderer = self._query_target(scene_id)
        if interactive:
            self._enable_interactive_view2d(renderer, scene)
            self._enable_interactive_view3d(renderer, scene)
        flush_native_text_batches(renderer)  # labels added since the build
        return renderer.figure

    @property
    def diagnostics(self) -> tuple[str, ...]:
        diagnostics = list(self._diagnostics)
        for renderer in self._renderers:
            diagnostics.extend(getattr(renderer, "live_layout_diagnostics", ()))
            # GSP-SCENE-060: fallbacks found when a view reported its device limits.
            diagnostics.extend(
                item
                for item in getattr(renderer, "panel_msaa_diagnostics", ())
                if item not in diagnostics
            )
            # Aligned-grid flags are read from the latest solved frame.
            if not self._closed:
                diagnostics.extend(
                    item for item in aligned_layout_adaptations(renderer) if item not in diagnostics
                )
        if any(
            getattr(navigation, "layout_stale", False)
            for renderer in self._renderers
            for navigation in (
                *getattr(renderer, "live_navigations", {}).values(),
                *getattr(renderer, "live_view3d_navigations", {}).values(),
            )
        ):
            diagnostics.append(
                "consumed_layout_stale_after_resize: rerender with a new layout before navigation or queries"
            )
        return tuple(diagnostics)

    def render(
        self,
        scene: Scene,
        *,
        target: str | Path | None = None,
        _color_update: ColorSceneUpdate | None = None,
        layout_snapshot: ResolvedLayoutSnapshot | None = None,
        **kwargs: Any,
    ) -> DatovizV04ProtocolRenderer:
        self._require_open()
        if not isinstance(scene, Scene):
            raise TypeError("render() requires a gsp.Scene")
        if target is not None:
            self._require_desktop("render(target=...)")
            if Path(target).suffix.lower() not in ("", ".png"):
                raise DatovizV04Unsupported(
                    "Datoviz file output supports PNG only. Use a .png path."
                )
        from gsp.protocol import (
            negotiate_surface_quad_capabilities,
            prepare_surface_quad_replacement,
        )
        from gsp.protocol.mixed_coordinates import mixed_coordinate_capabilities

        from gsp.protocol.plot_tracks import PlotTrackLayoutV1

        if any(
            isinstance(old.panel_layout, PlotTrackLayoutV1) and old.id != scene.id
            for old, _ in getattr(self, "_scene_renderers", {}).values()
        ):
            raise ValueError("plot tracks require an isolated session")
        from gsp.protocol import negotiate_path_rectangle_capabilities

        extensions = getattr(self.capabilities, "extensions", ())
        missing = negotiate_path_rectangle_capabilities(scene, extensions)
        if missing:
            raise DatovizV04Unsupported("; ".join(missing))

        missing = negotiate_surface_quad_capabilities(scene, extensions)
        if missing:
            raise DatovizV04Unsupported("; ".join(missing))
        previous_scene = getattr(self, "_scene_renderers", {}).get(scene.id)
        if isinstance(scene.panel_layout, PlotTrackLayoutV1) or (
            previous_scene is not None
            and isinstance(previous_scene[0].panel_layout, PlotTrackLayoutV1)
        ):
            from ._plot_tracks import publish

            if kwargs or _color_update is not None or layout_snapshot is not None:
                raise DatovizV04Unsupported("unsupported plot-track request")
            return publish(self, scene, previous_scene, target)
        from gsp._stock_session import preflight_stock_scene

        try:
            stock = preflight_stock_scene(
                scene, previous_scene[0] if previous_scene else None, extensions
            )
        except ValueError as exc:
            raise DatovizV04Unsupported(str(exc)) from exc
        if stock:
            if get_ident() != self._host_owner:
                raise RuntimeError("stock markers require the session owner thread")
            stock_revision = self._scene_revisions.get(scene.id)
        quads = [v for v in scene.visuals if isinstance(v, SurfaceQuadVisual)]
        from gsp._rectangle_query import check_paint_replacement

        rectangles, prior_rectangles = check_paint_replacement(
            scene, previous_scene[0] if previous_scene else None
        )
        if rectangles and get_ident() != self._host_owner:
            raise RuntimeError("rectangle scenes require the session owner thread")
        prior_quads = (
            {v.id: v for v in previous_scene[0].visuals if isinstance(v, SurfaceQuadVisual)}
            if previous_scene
            else {}
        )
        for quad in quads:
            if previous_scene is not None and quad.id in prior_quads:
                prepare_surface_quad_replacement(previous_scene[0], quad)
        if quads and (scene.figure_layers or layout_snapshot is not None):
            raise DatovizV04Unsupported("surface_quad_unsupported: requires a live View3D scene")
        for visual in scene.visuals:
            if getattr(visual, "infinite_line", None) is not None:
                from gsp.protocol.infinite_lines import infinite_line_capabilities

                if layout_snapshot is not None:
                    raise ValueError("infinite lines require a live plot rectangle")
                infinite_missing = set(infinite_line_capabilities(visual)) - set(
                    self.capabilities.extensions
                )
                if infinite_missing:
                    raise ValueError(f"unsupported infinite line: {sorted(infinite_missing)}")
            if getattr(visual, "coordinate_mapping", None) is None:
                continue
            if layout_snapshot is not None:
                raise ValueError("mixed coordinates require a live plot rectangle")
            panel_id = scene.attachment_for_visual(visual.id).panel_id
            view = scene.primary_view_for_panel(panel_id)
            assert isinstance(visual, (PathVisual, PrimitiveVisual)) and isinstance(view, View2D)
            required = mixed_coordinate_capabilities(visual, view)
            mixed_missing = set(required) - set(self.capabilities.extensions)
            if mixed_missing:
                raise ValueError(f"unsupported mixed coordinates: {sorted(mixed_missing)}")
        if {COLOR_PLAN_CAPABILITY, COLORBAR_TITLE_DIRECTION_CAPABILITY}.intersection(
            required_color_capabilities(scene)
        ):
            validate_color_capabilities(
                scene,
                supported=(
                    *self.capabilities.extensions,
                    *self.capabilities.font_layout_capability.text_markups,
                ),
                max_labeled_ticks=16,
                max_unlabeled_minor_ticks=256,
            )
        if _color_update is not None and _color_update.scene is not scene:
            raise ValueError("color update must publish exactly its validated scene")

        for axis in scene.axis_guides:
            require_position(self._dvz, AXIS_SETTER, axis.label_position)
        scales = {scale.id: scale for scale in scene.color_scales}
        bands = {b.id: b for b in scene.contour_bands}
        for colorbar in scene.colorbar_guides:
            check_color_plan(
                self._dvz,
                colorbar,
                resolve_color_scale(scales, colorbar.color_scale_id),
                bands.get(colorbar.body.bands_id) if colorbar.body.bands_id is not None else None,
            )
            require_position(self._dvz, COLORBAR_SETTER, colorbar.label_position)
            require_title_direction(self._dvz, colorbar.title_direction)
        axes_ids = {
            v.id
            for v in scene.visuals
            if getattr(v, "coordinate_space", None) is CoordinateSpace.AXES
        }
        layout = getattr(self.capabilities, "layout_capability", None)
        if any(
            a.clip_scope is ClipScope.PANEL and a.visual_id in axes_ids for a in scene.attachments
        ) and not (
            getattr(layout, "panel_clip_axes_text", False)
            and getattr(layout, "axes_text", False)
            and layout_snapshot is None
            and axes_text_ready(self._dvz)
        ):
            raise ValueError(
                "AXES text with PANEL clip scope requires panel_clip_axes_text "
                "and adapter-resolved layout (GSP-SCENE-026)"
            )
        unsupported_clip_scopes = {
            attachment.clip_scope
            for attachment in scene.attachments
            if attachment.clip_scope is not ClipScope.PLOT
            and not (
                attachment.clip_scope is ClipScope.PANEL
                and (attachment.visual_id in axes_ids or panel_clip_text_ready(self._dvz))
                and is_panel_clippable_text(scene, attachment)
            )
        }
        if unsupported_clip_scopes:
            raise ValueError(
                "Datoviz adapter does not support attachment clip scopes "
                f"{sorted(scope.value for scope in unsupported_clip_scopes)!r}"
            )
        self._refuse_unrealized_view2d_scales(scene.views2d)
        refuse_unrealized_axes3d(scene, getattr(self.capabilities, "view3d_capabilities", ()))
        refuse_unrealized_translucent_view3d(
            scene, getattr(self.capabilities, "view3d_capabilities", ())
        )
        refuse_unrealized_axes2(
            scene,
            getattr(getattr(self.capabilities, "layout_capability", None), "view2d_axes", ()),
            consumed_layout=layout_snapshot is not None,
            dvz=self._dvz,
        )
        refuse_unscaled_visuals(scene, self._dvz)
        refuse_unrealized_text_markup(
            self._dvz,
            scene,
            getattr(getattr(self.capabilities, "font_layout_capability", None), "text_markups", ()),
            canvas_size=(
                _canvas_size_for_consumed_layout(layout_snapshot)
                if layout_snapshot is not None
                else scene.canvas_size
            ),
        )
        refuse_unrealized_xform(
            scene,
            getattr(getattr(self.capabilities, "layout_capability", None), "view2d_transforms", ()),
            self._dvz,
            consumed_layout=layout_snapshot is not None,
        )
        # ARCH-POLAR-1 P6 (F7): a PolarAxisGuide needs guide.polar.v1.
        refuse_unrealized_polar_guides(
            scene,
            getattr(
                getattr(self.capabilities, "layout_capability", None),
                "view2d_projected_guides",
                (),
            ),
            self._dvz,
        )
        if not auto_log_ticks_ready(self._dvz) and any(
            guide.tick_spec.kind is TickSpecKind.AUTO_LOG_V1 for guide in scene.axis_guides
        ):
            raise DatovizV04Unsupported(
                f"{TransformDiagnosticCode.VIEW2D_UNSUPPORTED_SCALE.value}: the Datoviz "
                "runtime cannot generate auto-log-v1 ticks"
            )
        refuse_unrealized_minor_ticks(self._dvz, scene.axis_guides)
        refuse_explicit_tick_overflow(scene.axis_guides)
        _validate_consumed_layout_scene(scene, layout_snapshot)
        if layout_snapshot is None:
            require_aligned_grid_api(self._dvz, scene.panel_layout)
            if (
                self._scene_only
                and scene.legend_guides
                and getattr(scene.panel_layout, "aligned_grids", ())
            ):
                raise DatovizV04Unsupported(
                    "datoviz_scene_only: legends in aligned grids require offscreen layout"
                )
        require_scene_background(self._dvz, scene)
        require_plot_backgrounds(self._dvz, scene.views2d)
        for diagnostic in require_grid_orders(self._dvz, scene):
            if diagnostic not in self._diagnostics:
                self._diagnostics.append(diagnostic)
        if scene.figure_layers and FIGURE_LAYERS_CAPABILITY not in self.capabilities.extensions:
            raise ValueError("Datoviz runtime does not support figure layers")
        if scene.panel_text_guides:
            self._diagnostics.append(
                TITLE_ADAPTATION if title_api_ready(self._dvz) else TITLE_UNSUPPORTED
            )
        if scene.legend_guides:
            for legend_guide in scene.legend_guides:
                validate_legend_guide(legend_guide)
            self._diagnostics.append(LEGEND_ADAPTATION)
        if scene.figure_title_guides and FIGURE_TITLE_ADAPTATION not in self._diagnostics:
            self._diagnostics.append(FIGURE_TITLE_ADAPTATION)
        if (
            not tick_direction_ready(self._dvz)
            and any(g.visible and g.tick_marks_visible for g in scene.axis_guides)
            and TICK_DIRECTION_ADAPTATION not in self._diagnostics
        ):
            self._diagnostics.append(TICK_DIRECTION_ADAPTATION)
        if layout_snapshot is not None and axes_ids:
            raise ValueError(
                "Datoviz AXES text (GSP-SCENE-023) requires adapter-resolved layout, "
                "not a consumed layout snapshot"
            )
        if scene.view2d_links and layout_snapshot is not None:
            raise ValueError(
                "Datoviz view links (GSP-SCENE-021) require adapter-resolved layout, "
                "not a consumed layout snapshot"
            )
        if any(view.constrains_plot_box for view in scene.views2d):
            if layout_snapshot is not None or scene.figure_layers:
                raise ValueError(
                    "GSP_VIEW2D_ASPECT_UNSUPPORTED: fixed-aspect View2D requires "
                    "adapter-resolved layout (not consumed layout or figure layers)"
                )
            if FIXED_ASPECT_ADAPTATION not in self._diagnostics:
                self._diagnostics.append(FIXED_ASPECT_ADAPTATION)
        if kwargs:
            raise TypeError(f"unsupported Datoviz render options: {sorted(kwargs)!r}")
        renderer = (
            self._build_renderer(scene)
            if layout_snapshot is None
            else self._build_renderer(scene, layout_snapshot=layout_snapshot)
        )
        try:
            if (
                target is not None
                or _color_update is not None
                or prior_quads
                or quads
                or rectangles
                or prior_rectangles
                or stock
            ):
                png = renderer.capture_png_bytes()
                if quads and getattr(renderer, "surface_budget", None) is not None:
                    from ._surface_runs import verify_surface_budget

                    verify_surface_budget(renderer)
                self._record_projected_states(renderer, scene)
                if layout_snapshot is not None and scene.axis_guides:
                    active = renderer.panel_id
                    try:
                        for panel_id in renderer._panel_states:
                            renderer.activate_panel(panel_id)
                            assert_consumed_axes_geometry(renderer)
                    finally:
                        renderer.activate_panel(active)
                if rectangles:
                    from ._rectangle_slots import finish_rectangles

                    finish_rectangles(renderer)
                    from ._rectangle_query import bind_rectangles

                    renderer.rectangle_state = bind_rectangles(
                        renderer, scene, self._scene_revisions.get(scene.id, -1) + 1
                    )
                if stock:
                    from ._stock_markers import realize_stock_scene

                    png = realize_stock_scene(renderer, scene, png)
                    renderer.stock_scene = any(
                        isinstance(v, StockMarkerBatchV1) for v in scene.visuals
                    )
                    if (
                        self._closed
                        or self._scene_renderers.get(scene.id) is not previous_scene
                        or self._scene_revisions.get(scene.id) != stock_revision
                    ):
                        raise RuntimeError("stale stock marker candidate")
                if target is not None and not stock:
                    Path(target).write_bytes(png)
            if _color_update is not None:
                self._colorbar_rects(scene, renderer)
                current, _ = self._query_target(scene.id)
                validate_color_scene_update(
                    _color_update, current, current_revision=self.scene_revision(scene.id)
                )

            if stock and target is not None:
                from tempfile import TemporaryDirectory

                destination = Path(target)
                with TemporaryDirectory(dir=destination.parent) as tmp:
                    staged = Path(tmp) / "candidate.png"
                    staged.write_bytes(png)
                    if (
                        self._closed
                        or self._scene_renderers.get(scene.id) is not previous_scene
                        or self._scene_revisions.get(scene.id) != stock_revision
                    ):
                        raise RuntimeError("stale stock marker candidate")
                    staged.replace(destination)
        except BaseException:
            renderer.close()
            raise
        previous = self._scene_renderers.get(scene.id)
        self._renderers.append(renderer)
        self._renderer_scenes[id(renderer)] = scene
        self._scene_renderers[scene.id] = (scene, renderer)
        self._scene_revisions[scene.id] = self._scene_revisions.get(scene.id, -1) + 1
        self._latest_scene_id = scene.id
        if scene.id in self._frame_coordinators:
            self._frame_coordinators.pop(scene.id).close()
        if previous is not None and (
            _color_update is not None
            or scene.figure_layers
            or previous[0].figure_layers
            or prior_quads
            or prior_rectangles
            or stock
            or rectangles
            or quads
        ):
            _, superseded = previous
            superseded.close()
            self._renderers[:] = [r for r in self._renderers if r is not superseded]
            self._renderer_scenes.pop(id(superseded), None)
            self._interactive_view2d_renderers.discard(id(superseded))
            self._interactive_view3d_renderers.discard(id(superseded))
        if scene.figure_layers and frame_updates_ready(self._dvz):
            from .frames import install

            self._frame_coordinators[scene.id] = install(self, scene, renderer)
        return renderer

    @staticmethod
    def _colorbar_rects(
        scene: Scene, renderer: DatovizV04ProtocolRenderer
    ) -> dict[str, tuple[float, float, float, float]]:
        from .native_api import _ctypes_pointer_arg

        rects = {}
        for guide in scene.colorbar_guides:
            box = renderer.dvz.DvzRect()
            bar = renderer.colorbars[guide.id]
            if not renderer.dvz.dvz_colorbar_body_rect_px(bar, _ctypes_pointer_arg(box)):
                raise ValueError("native colorbar has no measured body")
            rects[guide.id] = (box.x, box.y, box.width, box.height)
        return rects

    def update_color_scene(self, scene: Scene, *, expected_revision: int) -> int:
        """Stage a complete offscreen color replacement and publish only after a successful draw."""
        self._require_open()
        current, previous = self._query_target(scene.id)
        if COLOR_SCENE_UPDATE_CAPABILITY not in self.capabilities.extensions:
            raise ValueError("session does not support color replacements")
        if (
            current.figure_layers
            or previous.consumed_layout_snapshot is not None
            or previous.live_view is not None
        ):
            raise ValueError("color replacements require an adapter-resolved offscreen layout")
        update = prepare_color_scene_update(
            current,
            scene,
            expected_revision=expected_revision,
            current_revision=self.scene_revision(scene.id),
        )
        if update.revision == update.base_revision:
            return update.revision
        self.render(
            scene,
            _color_update=update,
        )
        return self.scene_revision(scene.id)

    def inspect_scalar_color(
        self, visual_id: str, *, index: int | tuple[int, int], scene_id: str | None = None
    ) -> ScalarColorQueryPayload | ScalarColorQueryV2:
        """Read a known source address, independently of visible picking and occlusion."""
        from gsp.protocol.color_mapping import inspect_scalar_color

        self._require_open()
        scene, _ = self._query_target(scene_id)
        visual = next((v for v in scene.visuals if v.id == visual_id), None)
        if visual is None:
            raise ValueError("unknown scalar visual")
        return inspect_scalar_color(
            visual,
            {s.id: s for s in scene.color_scales},
            index=index,
            bands={b.id: b for b in scene.contour_bands},
            scene_revision=self.scene_revision(scene.id),
        )

    def scene_revision(self, scene_id: str | None = None) -> int:
        """Return the revision of a successfully rendered or updated scene."""
        self._require_open()
        scene, _ = self._query_target(scene_id)
        return self._scene_revisions[scene.id]

    def on_prepare_frame(
        self,
        handler: FramePreparer,
        *,
        on_outcome: FrameOutcomeHandler | None = None,
        scene_id: str | None = None,
    ) -> FrameSubscription:
        self._require_open()
        scene, _ = self._query_target(scene_id)
        if scene.id not in self._frame_coordinators:
            raise ValueError("native runtime or scene lacks coordinated frame support")
        return self._frame_coordinators[scene.id].subscribe(handler, on_outcome=on_outcome)

    def refresh_frame(
        self,
        *,
        expected_revision: int,
        source_generation: int,
        scene_id: str | None = None,
        views2d: tuple[View2D, ...] | None = None,
        canvas_size: CanvasSize | None = None,
        reason: FrameReason | None = None,
    ) -> FrameReceipt | None:
        self._require_open()
        scene, _ = self._query_target(scene_id)
        if scene.id not in self._frame_coordinators:
            raise ValueError("native runtime or scene lacks coordinated frame support")
        if views2d is not None:
            self._refuse_unrealized_view2d_scales(views2d)
        return self._frame_coordinators[scene.id].refresh(
            expected_revision=expected_revision,
            source_generation=source_generation,
            views2d=views2d,
            canvas_size=canvas_size,
            reason=FrameReason.SOURCE if reason is None else reason,
        )

    def update_figure_layers(
        self,
        layers: tuple[FigureImageLayer, ...],
        *,
        expected_revision: int,
        scene_id: str | None = None,
    ) -> int:
        """Replace complete layer values without replacing native visuals or fields."""
        self._require_open()
        scene, renderer = self._query_target(scene_id)
        canvas = renderer.resolved_canvas
        updated = prepare_figure_layer_update(
            scene,
            layers,
            expected_revision=expected_revision,
            current_revision=self._scene_revisions[scene.id],
            width=canvas.framebuffer_width,
            height=canvas.framebuffer_height,
        )
        update_layers(renderer, updated.figure_layers)
        self._renderer_scenes[id(renderer)] = updated
        self._scene_renderers[scene.id] = (updated, renderer)
        self._scene_revisions[scene.id] += 1
        return self._scene_revisions[scene.id]

    def update_point(self, visual: PointVisual, *, scene_id: str | None = None) -> int:
        """Replace bounded point values without recreating native resources."""
        self._require_open()
        scene, renderer = self._query_target(scene_id)
        updated = prepare_point_update(scene, visual)
        renderer.activate_panel(scene.attachment_for_visual(visual.id).panel_id)
        try:
            renderer.update_point_visual(visual)
        except Exception:
            # A native upload can fail after another attribute was uploaded.
            # Close the session rather than exposing divergent semantic state.
            self.close()
            raise
        self._renderer_scenes[id(renderer)] = updated
        self._scene_renderers[scene.id] = (updated, renderer)
        self._scene_revisions[scene.id] += 1
        return self._scene_revisions[scene.id]

    def path_rendering_reports(
        self, *, scene_id: str | None = None
    ) -> tuple[PathRenderingReport, ...]:
        """Report cached per-path decisions with the current native status."""
        self._require_open()
        if get_ident() != self._host_owner:
            raise RuntimeError("path rendering reports require the owning GUI thread")
        scene, renderer = self._query_target(scene_id)
        return path_lines.reports(renderer, scene)

    def view3d_snapshot(self, *, scene_id: str | None = None) -> tuple[View3D, ...]:
        """Return the retained scene's 3D views with current navigation applied."""
        self._require_open()
        if get_ident() != self._host_owner:
            raise DatovizV04Unsupported("view3d_snapshot requires the session owner")
        scene, renderer = self._query_target(scene_id)
        navigations = renderer.live_view3d_navigations
        return tuple(
            navigations[view.panel_id].view3d if view.panel_id in navigations else view
            for view in scene.views3d
        )

    def view2d_snapshot(self, *, scene_id: str | None = None) -> tuple[View2D, ...]:
        """Return current retained limits without source callbacks or native handles."""
        from .retained import snapshot

        return snapshot(self, scene_id)

    def update_scene_2d(
        self, scene: Scene, *, expected_revision: int, scene_id: str | None = None
    ) -> int:
        """Commit a preflighted ordinary 2D value update, preserving native resources.

        Unsupported changes leave the last scene intact. A runtime mutation failure
        closes the session, as with retained point uploads, rather than exposing
        a partly updated scene. Explicit range changes cancel an active gesture.
        """
        from .retained import update

        return update(self, scene, expected_revision, scene_id)

    def set_initial_window_title(self, title: str, *, scene_id: str | None = None) -> None:
        """Set a desktop caption before showing a rendered scene for the first time."""
        self._require_open()
        _, renderer = self._query_target(scene_id)
        if renderer.live_view is not None:
            raise RuntimeError("window already open")
        renderer.window_title = _encode_window_title(title)

    def display(
        self,
        scene: Scene,
        *,
        block: bool = True,
        frame_count: int = 1,
        window_title: str | None = None,
        layout_snapshot: ResolvedLayoutSnapshot | None = None,
        layout_provider: Callable[[Scene], ResolvedLayoutSnapshot] | None = None,
        frame_preparer: FramePreparer | None = None,
        frame_outcome: FrameOutcomeHandler | None = None,
        **kwargs: Any,
    ) -> DatovizV04ProtocolRenderer:
        from gsp.protocol.plot_tracks import PlotTrackLayoutV1

        self._require_desktop("display()")
        if isinstance(scene.panel_layout, PlotTrackLayoutV1):
            raise ValueError("plot tracks require offscreen rendering")
        if frame_outcome is not None and (frame_preparer is None or not callable(frame_outcome)):
            raise ValueError("frame_outcome requires a frame_preparer and callable observer")
        if scene.figure_layers and frame_preparer is None:
            raise ValueError("figure layers v1 are offscreen-only until coordinated frame updates")
        if frame_preparer is not None and (not callable(frame_preparer) or not scene.figure_layers):
            raise ValueError("frame_preparer requires figure layers and a synchronous callable")
        if frame_preparer is not None and layout_provider is not None:
            raise ValueError("frame_preparer owns layout; do not combine with layout_provider")
        if kwargs:
            raise TypeError(f"unsupported Datoviz display options: {sorted(kwargs)!r}")
        if frame_count < 1:
            raise ValueError("frame_count must be positive")
        if any(isinstance(v, StockMarkerBatchV1) for v in scene.visuals) and (
            layout_snapshot is not None or layout_provider is not None
        ):
            raise DatovizV04Unsupported("live stock markers require adapter-resolved layout")
        title = _encode_window_title(window_title) if window_title is not None else None
        renderer = self.render(scene, layout_snapshot=layout_snapshot)
        try:
            renderer.window_title = title
            if frame_preparer is not None:
                renderer.frame_subscription = self.on_prepare_frame(
                    frame_preparer, on_outcome=frame_outcome, scene_id=scene.id
                )
                renderer.frame_live_enabled = True
                renderer._ensure_live_view()
                from .frames import install_input

                install_input(renderer)
                if renderer.frame_resize is not None:
                    renderer.frame_resize(None)
            if layout_provider is not None:
                from .live_layout import install_live_layout_provider

                install_live_layout_provider(renderer, scene, layout_provider)
            with live_stock_scene(renderer, scene):
                self._enable_interactive_view2d(renderer, scene)
            self._enable_interactive_view3d(renderer, scene)
            if frame_preparer is not None:
                self._frame_coordinators[scene.id].require_ready()
        except BaseException:
            if renderer.frame_subscription is not None:
                renderer.frame_subscription.close()
            coordinator = self._frame_coordinators.get(scene.id)
            if coordinator is not None and coordinator.state == "ready":
                coordinator.invalidate()
            raise
        if block:
            renderer.show(frame_count=frame_count)
        return renderer

    def query(
        self,
        request: QueryRequest,
        *,
        scene_id: str | None = None,
    ) -> QueryResult:
        """Query the latest live renderer for one session-rendered scene."""
        self._require_open()
        if not isinstance(request, QueryRequest):
            raise TypeError("query() requires a QueryRequest")
        scene, renderer = self._query_target(scene_id)
        from gsp.zoom_scale import has_zoom_scale

        if has_zoom_scale(scene):
            from ._scaled_point_query import diagnostic

            reason = diagnostic(scene, request, renderer)
            if reason is None and (
                renderer.consumed_layout_snapshot is not None
                or renderer.resolved_canvas.device_scale_x != 1
                or renderer.resolved_canvas.device_scale_y != 1
            ):
                reason = "scaled point picking requires native layout and unit device scale"
            if reason is not None:
                return _unsupported_query_result(request, reason)
        if getattr(renderer, "track_proof", None) is not None:
            return _unsupported_query_result(request, "plot tracks have no query capability")
        if request.panel_id not in _scene_panel_ids(scene):
            return _unsupported_query_result(
                request,
                f"panel {request.panel_id!r} is not present in scene {scene.id!r}",
            )

        if request.scope is not QueryScope.GUIDES and not callable(
            getattr(getattr(renderer, "dvz", None), "dvz_marker_set_pick_radius", None)
        ):
            for visual in scene.visuals_for_panel(request.panel_id):
                if isinstance(visual, (MarkerVisual, StockMarkerBatchV1)):
                    kind = "stock_marker" if isinstance(visual, StockMarkerBatchV1) else "marker"
                    return _unsupported_query_result(
                        request,
                        f"{kind}_query_unsupported: runtime lacks dvz_marker_set_pick_radius",
                    )
        if request.scope is not QueryScope.GUIDES and any(
            isinstance(v, SurfaceQuadVisual) for v in scene.visuals_for_panel(request.panel_id)
        ):
            return _unsupported_query_result(
                request, "surface_quad_query_unsupported: no identity-bearing surface pass"
            )
        from gsp.protocol import PathCoverage

        if request.scope is not QueryScope.GUIDES and any(
            isinstance(v, PathVisual) and v.coverage is PathCoverage.SINGLE_PAINT_RECTANGLE
            for v in scene.visuals_for_panel(request.panel_id)
        ):
            from ._rectangle_query import query_rectangles

            self._rectangle_read = renderer._rectangle_read = True
            try:
                return query_rectangles(renderer, scene, request, self.capabilities.extensions)
            finally:
                self._rectangle_read = renderer._rectangle_read = False

        if scene.figure_layers:
            return _unsupported_query_result(request, "figure layer picking is unsupported")
        if getattr(renderer, "live_layout_stale", False):
            return QueryResult(
                request_id=request.id,
                status=QueryStatus.STALE,
                hit=False,
                panel_coordinate=request.coordinate,
                diagnostic="consumed layout refresh has not been accepted",
            )
        for navigations in (
            getattr(renderer, "live_navigations", {}),
            getattr(renderer, "live_view3d_navigations", {}),
        ):
            navigation = navigations.get(request.panel_id)
            if navigation is not None and navigation.layout_stale:
                return QueryResult(
                    request_id=request.id,
                    status=QueryStatus.STALE,
                    hit=False,
                    panel_coordinate=request.coordinate,
                    diagnostic="consumed layout changed after resize; rerender with a new layout",
                )

        if COLORBAR_QUERY_V2_KIND in request.requested_extension_payload_kinds:
            if COLORBAR_QUERY_V2_CAPABILITY not in self.capabilities.extensions:
                return _unsupported_query_result(request, "measured colorbar queries unavailable")
            if renderer.live_view is None and not self._scene_only:
                renderer._ensure_offscreen_view()
                renderer._render_offscreen_frame()
            try:
                rects = self._colorbar_rects(scene, renderer)
            except ValueError as exc:
                return _unsupported_query_result(request, str(exc))
            return measured_guide_query(
                scene, request, body_rects=rects, scene_revision=self.scene_revision(scene.id)
            )
        panel_view = scene.primary_view_for_panel(request.panel_id)
        if isinstance(panel_view, View2D) and panel_view.projected:
            # ARCH-POLAR-1 P6: native hit on drawn geometry, exact native (theta, r) read-out.
            return source_item_ids(
                scene, query_projected_panel(renderer, scene, panel_view, request)
            )
        if isinstance(panel_view, View3D) and (
            VIEW3D_QUERY_PAYLOAD_KIND in request.requested_extension_payload_kinds
        ):
            layout_getter = getattr(renderer, "authoritative_layout_snapshot", None)
            effective_layout = layout_getter() if layout_getter is not None else None
            return renderer.query_view3d_ray_context(
                request,
                layout_snapshot_id=(
                    effective_layout.snapshot_id
                    if effective_layout is not None
                    else "layout:datoviz-session"
                ),
            )

        if self._scene_only and request.scope is QueryScope.DATA:
            return _unsupported_query_result(
                request, "datoviz_scene_only: item queries need a Datoviz view"
            )
        if not any(
            isinstance(visual, _DATOVIZ_ITEM_QUERY_VISUAL_TYPES)
            for visual in scene.visuals_for_panel(request.panel_id)
        ):
            return _unsupported_query_result(
                request,
                "Datoviz scene contains no visual family with qualified native item queries",
            )

        scalar_request = (
            request.scope is QueryScope.DATA
            and request.requested_extension_payload_kinds
            in ((SCALAR_COLOR_QUERY_PAYLOAD_KIND,), (SCALAR_COLOR_QUERY_V2_KIND,))
        )
        mixed = {
            v.id: v.coordinate_mapping
            for v in scene.visuals_for_panel(request.panel_id)
            if isinstance(v, (PathVisual, PrimitiveVisual)) and v.coordinate_mapping is not None
        }
        if (
            mixed or getattr(renderer, "calendar_plans", {}).get(getattr(panel_view, "id", None))
        ) and request.scope is QueryScope.DATA:
            from ._mixed_query import mixed_query

            if mixed and "query.mixed_coordinates.v1" not in self.capabilities.extensions:
                return _unsupported_query_result(request, "mixed coordinate query unavailable")
            return source_item_ids(
                scene, mixed_query(renderer, request, mixed, self.scene_revision(scene.id))
            )
        decision_request = request
        if scalar_request:
            decision_request = replace(
                request,
                requested_payload=(QueryPayload.IDENTITY,),
                requested_extension_payload_kinds=(),
            )
        decision = self.capabilities.adapt_query_request(decision_request)
        if decision.outcome is not AdaptationOutcome.ACCEPT:
            return _unsupported_query_result(
                request,
                decision.diagnostic or "Datoviz query request is unsupported",
            )
        result = source_item_ids(scene, renderer.query_panel(request))
        if isinstance(result.extension_payload, ScalarColorQueryV2):
            payload = replace(
                result.extension_payload, scene_revision=self.scene_revision(scene.id)
            )
            return replace(result, hits=(), extension_payload=payload)
        return result

    def pick_mesh(
        self,
        request: View3DMeshTrianglePickRequest,
        *,
        scene_id: str | None = None,
    ) -> QueryResult:
        """Pick a face when the scene contains one visible retained DATA-space mesh."""
        self._require_open()
        if not isinstance(request, View3DMeshTrianglePickRequest):
            raise TypeError("pick_mesh() requires a View3DMeshTrianglePickRequest")
        scene, renderer = self._query_target(scene_id)
        panel_id = request.panel_id
        if panel_id is None:
            panel_id = next(
                (view.panel_id for view in scene.views3d if view.id == request.view_id), None
            )
            if panel_id is None:
                return _mesh_pick_rejection(
                    request,
                    QueryStatus.INVALID,
                    View3DMeshPickDiagnosticCode.INVALID_VIEW_ID,
                    "mesh pick view_id does not identify a scene View3D",
                )
        navigation = getattr(renderer, "live_view3d_navigations", {}).get(panel_id)
        if getattr(renderer, "live_layout_stale", False) or (
            navigation is not None and navigation.layout_stale
        ):
            return _mesh_pick_rejection(
                request,
                QueryStatus.STALE,
                View3DMeshPickDiagnosticCode.STALE_LAYOUT_SNAPSHOT,
                "consumed layout refresh has not been accepted",
            )
        if panel_id not in _scene_panel_ids(scene):
            return _mesh_pick_rejection(
                request,
                QueryStatus.INVALID,
                View3DMeshPickDiagnosticCode.INVALID_PANEL_ID,
                "mesh pick panel_id is not present in the scene",
            )
        view = scene.primary_view_for_panel(panel_id)
        if not isinstance(view, View3D):
            return _mesh_pick_rejection(
                request,
                QueryStatus.UNSUPPORTED,
                View3DMeshPickDiagnosticCode.UNSUPPORTED_BACKEND,
                "mesh picking requires a retained View3D",
            )
        if request.view_id != view.id:
            return _mesh_pick_rejection(
                request,
                QueryStatus.INVALID,
                View3DMeshPickDiagnosticCode.INVALID_VIEW_ID,
                "mesh pick view_id does not match the panel View3D",
            )
        visuals = scene.visuals_for_panel(panel_id)
        if (
            len(scene.visuals) != 1
            or len(visuals) != 1
            or not isinstance(visuals[0], MeshVisual)
            or visuals[0].coordinate_space is not CoordinateSpace.DATA
        ):
            return _mesh_pick_rejection(
                request,
                QueryStatus.UNSUPPORTED,
                View3DMeshPickDiagnosticCode.UNSUPPORTED_SCENE_OCCLUDER,
                "mesh picking requires the scene's sole visual to be a visible DATA-space mesh",
            )
        if not datoviz_single_mesh_pick_ready(self._dvz):
            return _mesh_pick_rejection(
                request,
                QueryStatus.UNSUPPORTED,
                View3DMeshPickDiagnosticCode.UNSUPPORTED_BACKEND,
                "Datoviz public FACE identity or retained View3D bindings are unavailable",
            )
        renderer.activate_panel(panel_id)
        layout = renderer.authoritative_layout_snapshot()
        return renderer.query_view3d_mesh_triangle_pick(
            request,
            layout_snapshot_id=layout.snapshot_id
            if layout is not None
            else "layout:datoviz-session",
        )

    def _query_target(self, scene_id: str | None) -> tuple[Scene, DatovizV04ProtocolRenderer]:
        target = self._latest_scene_id if scene_id is None else scene_id
        if target is None:
            raise RuntimeError("query() requires a rendered scene")
        try:
            scene, renderer = self._scene_renderers[target]
            if getattr(renderer, "_closed", False):
                raise RuntimeError("scene renderer is closed")
            if scene.figure_layers and renderer.figure_layers_held:
                raise FrameHeldError(
                    "figure layer update failed; close or render a new scene before use"
                )
            return scene, renderer
        except KeyError as exc:
            raise RuntimeError(
                f"query() scene {target!r} has not been rendered by this session"
            ) from exc

    def frame_update_stats(self, *, scene_id: str | None = None) -> dict[str, int]:
        """Submitted logical operation counts for the current render epoch."""
        self._require_open()
        scene, _ = self._query_target(scene_id)
        return dict(self._frame_coordinators[scene.id].traffic)

    def _offscreen_target(self, scene_id: str | None) -> tuple[Scene, DatovizV04ProtocolRenderer]:
        self._require_open()
        self._require_desktop("offscreen interaction")
        if get_ident() != self._host_owner:
            raise RuntimeError("offscreen interaction requires the owning GUI thread")
        scene, renderer = self._query_target(scene_id)
        if (
            renderer.live_view is not None
            or renderer.track_proof is not None
            or getattr(renderer, "stock_live", None) is not None
        ):
            raise DatovizV04Unsupported("Direct capture requires a standalone offscreen scene")
        return scene, renderer

    def capture_rgba8(self, *, scene_id: str | None = None) -> tuple[int, int, bytes]:
        """Capture a standalone scene as (width, height, packed top-down RGBA8)."""
        from .capture_execution import capture_rgba8

        scene, renderer = self._offscreen_target(scene_id)
        frame = capture_rgba8(renderer)
        self._record_projected_states(renderer, scene)
        return frame

    def capture(self, *, scene_id: str | None = None) -> bytes:
        """Complete an accepted offscreen frame and encode its PNG screenshot."""
        self._require_open()
        self._require_desktop("capture()")
        if get_ident() != self._host_owner:
            raise RuntimeError("capture requires the owning GUI thread")
        scene, renderer = self._query_target(scene_id)
        if getattr(renderer, "track_proof", None) is not None:
            self._track_active = True
            try:
                return renderer.capture_png_bytes()
            finally:
                self._track_active = False
        png = renderer.capture_png_bytes()
        if getattr(renderer, "stock_live", None) is not None:
            from ._stock_markers import realize_stock_scene

            # The export target replaced the window's layout: settle and verify it again.
            png = realize_stock_scene(renderer, scene, png)
        self._record_projected_states(renderer, scene)
        return png

    def _record_projected_states(self, renderer: DatovizV04ProtocolRenderer, scene: Scene) -> None:
        # ARCH-XFORM-1: per-attachment projection states after a frame (never a frame failure).
        for item in projected_attachment_diagnostics(renderer, scene):
            if item not in self._diagnostics:
                self._diagnostics.append(item)
        # ARCH-POLAR-1 P6: estimated label sizes and undrawn guides (never a frame failure).
        for item in polar_guide_diagnostics(renderer, scene):
            if item not in self._diagnostics:
                self._diagnostics.append(item)

    def show(self, *, scene_id: str | None = None) -> DatovizV04ProtocolRenderer:
        """Expose an already rendered scene, retaining data and subscriptions."""
        self._require_open()
        self._require_desktop("show()")
        if get_ident() != self._host_owner:
            raise RuntimeError("hosted operations require the owning GUI thread")
        scene, renderer = self._query_target(scene_id)
        if scene.figure_layers:
            coordinator = self._frame_coordinators.get(scene.id)
            if coordinator is None or not coordinator.has_preparer:
                raise ValueError("hosted figure layers require a coordinated frame preparer")
            renderer.frame_live_enabled = True
        with live_stock_scene(renderer, scene):
            renderer._ensure_live_view()
            if scene.figure_layers:
                from .frames import install_input

                install_input(renderer)
                if renderer.frame_resize is not None:
                    renderer.frame_resize(None)
                self._frame_coordinators[scene.id].require_ready()
            self._enable_interactive_view2d(renderer, scene)
        self._enable_interactive_view3d(renderer, scene)
        return renderer

    def process_events(self) -> bool:
        """Process one iteration per exposed app; report remaining open windows."""
        self._require_open()
        self._require_desktop("process_events()")
        if get_ident() != self._host_owner:
            raise RuntimeError("hosted operations require the owning GUI thread")
        active = False
        for _, renderer in tuple(self._scene_renderers.values()):
            if renderer._closed or renderer.app is None or renderer.live_view is None:
                continue
            should_exit = renderer.dvz.dvz_app_should_exit
            if should_exit(renderer.app):
                continue
            renderer.dvz.dvz_app_run(renderer.app, 1)
            if renderer.live_layout_flush is not None:
                renderer.live_layout_flush()
            alive = not should_exit(renderer.app)
            stock_live = getattr(renderer, "stock_live", None)
            if alive and stock_live is not None:
                stock_live.after_frame()
            active = alive or active
        if any(c.state == "held" for c in self._frame_coordinators.values()):
            raise FrameHeldError("frame presentation is held")
        return active

    def run(self) -> None:
        self._require_open()
        self._require_desktop("run()")
        if not self._renderers:
            raise RuntimeError("run() requires a rendered scene")
        renderer = self._renderers[-1]
        scene = self._renderer_scenes[id(renderer)]
        if scene.figure_layers:
            coordinator = self._frame_coordinators.get(scene.id)
            if coordinator is None or not coordinator.has_preparer:
                raise ValueError(
                    "figure layers v1 are offscreen-only until coordinated frame updates"
                )
            renderer.frame_live_enabled = True
            renderer._ensure_live_view()
            from .frames import install_input

            install_input(renderer)
            if renderer.frame_resize is not None:
                renderer.frame_resize(None)
        with live_stock_scene(renderer, scene):
            self._enable_interactive_view2d(renderer, scene)
        self._enable_interactive_view3d(renderer, scene)
        renderer.show(frame_count=0)

    def close(self) -> None:
        if getattr(self, "_track_active", False):
            raise RuntimeError("session is busy committing a plot track frame")
        self._check_rectangle_owner()
        if self._closed:
            return
        if any(c.state in ("preparing", "committing") for c in self._frame_coordinators.values()):
            raise RuntimeError("cannot close during a frame transaction")
        for coordinator in self._frame_coordinators.values():
            coordinator.close()
        for renderer in reversed(self._renderers):
            renderer.close()
        self._closed = True

    def __enter__(self) -> "DatovizSession":
        self._require_open()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    def _refuse_unrealized_view2d_scales(self, views: tuple[View2D, ...]) -> None:
        """GSP-SCENE-029: refuse View2D scales this runtime does not advertise.

        A nonlinear scale is never drawn linearly. ``LayoutCapability.view2d_scales``
        lists what the native engine realizes; it stays empty until Datoviz owns
        per-attachment scaled positions (contract C-SCALE).
        """
        needed = view2d_scale_capabilities(views)
        if not needed:  # Linear views need no capability.
            return
        layout = getattr(self.capabilities, "layout_capability", None)
        advertised = set(getattr(layout, "view2d_scales", ()))
        missing = [cap for cap in needed if cap not in advertised]
        if missing:
            raise DatovizV04Unsupported(
                f"{TransformDiagnosticCode.VIEW2D_UNSUPPORTED_SCALE.value}: the Datoviz "
                f"runtime does not realize View2D scales {missing!r}"
            )

    def _check_rectangle_owner(self) -> None:
        if getattr(self, "_rectangle_read", False):
            raise RuntimeError("session is reading a rectangle selection")
        if (
            any(
                getattr(r, "rectangle_state", None) is not None
                for r in getattr(self, "_renderers", ())
            )
            and get_ident() != self._host_owner
        ):
            raise RuntimeError("rectangle query sessions require the owner thread")

    def _require_open(self) -> None:
        if getattr(self, "_track_active", False):
            raise RuntimeError("session is busy committing a plot track frame")
        self._check_rectangle_owner()
        if self._closed:
            raise RuntimeError("session is closed")
        for coordinator in self._frame_coordinators.values():
            coordinator.require_owner()
        if any(c.state in ("preparing", "committing") for c in self._frame_coordinators.values()):
            raise RuntimeError("session is busy preparing or committing a frame")

    def _enable_interactive_view2d(
        self, renderer: DatovizV04ProtocolRenderer, scene: Scene
    ) -> None:
        renderer_id = id(renderer)
        if renderer_id in self._interactive_view2d_renderers:
            return
        if not scene.views2d:
            return
        for index, view in enumerate(scene.views2d):
            if view.projected:
                # ARCH-XFORM-1 v1: no live navigation on projected views (polar gestures
                # belong to the polar guide stage).
                continue
            if view.constrains_plot_box:
                view = renderer.fixed_aspect_views.get(view.id, view)
            if len(scene.views2d) == 1:
                renderer.enable_gsp_view2d_navigation(view)
            else:
                renderer.enable_gsp_view2d_navigation(
                    view, controller_id=f"nav:datoviz-live:{index}"
                )
        self._interactive_view2d_renderers.add(renderer_id)

    def _enable_interactive_view3d(
        self, renderer: DatovizV04ProtocolRenderer, scene: Scene
    ) -> None:
        renderer_id = id(renderer)
        if renderer_id in self._interactive_view3d_renderers:
            return
        if not scene.views3d:
            return
        if not self.capabilities.supports_view3d_capability(
            VIEW3D_NAVIGATION_ORBIT_PAN_ZOOM_CAPABILITY
        ):
            return
        for index, view in enumerate(scene.views3d):
            if len(scene.views3d) == 1:
                renderer.enable_gsp_view3d_navigation(view)
            else:
                renderer.enable_gsp_view3d_navigation(
                    view, controller_id=f"nav:datoviz-live-3d:{index}"
                )
        self._interactive_view3d_renderers.add(renderer_id)

    def _apply_panel_msaa(
        self, renderer: DatovizV04ProtocolRenderer, panel: Panel, view: object, scene: Scene
    ) -> None:
        """GSP-SCENE-060: plan the panel MSAA hint or report the quality adaptation.

        The runtime checks run here; the 4-sample request waits for a view, whose device
        limits ``realize_panel_msaa`` reads first (capture or ``show()``).
        """
        if panel.msaa_samples == 1:
            return  # The default touches nothing, so unhinted scenes lower as before.
        raw_fields = self.capabilities.metadata.get("datoviz_raw_capabilities")
        adaptation = plan_panel_msaa(
            self._dvz,
            renderer.panel,
            panel_id=panel.id,
            samples=panel.msaa_samples,
            has_view3d=isinstance(view, View3D),
            raw_fields=raw_fields if isinstance(raw_fields, dict) else None,
            pass_problem=(
                view3d_msaa_pass_problem(scene, panel.id) if isinstance(view, View3D) else None
            ),
        )
        if adaptation is None:
            renderer.panel_msaa_planned[panel.id] = renderer.panel
        else:
            renderer.panel_msaa_fallback.add(panel.id)
            if adaptation not in self._diagnostics:
                self._diagnostics.append(adaptation)

    def _build_renderer(
        self,
        scene: Scene,
        *,
        layout_snapshot: ResolvedLayoutSnapshot | None = None,
        track_demand: int | None = None,
    ) -> DatovizV04ProtocolRenderer:
        if layout_snapshot is not None and scene.axis_guides:
            require_consumed_axes_api(self._dvz)
        from ._calendar import prepare_calendar, install_calendar, local_visual
        from .capabilities import DATOVIZ_V04_AXIS_PROVIDER

        from gsp.protocol import TickSpecKind

        calendar_plans = {}
        if any(guide.tick_spec.kind is TickSpecKind.CALENDAR_V1 for guide in scene.axis_guides):
            calendar_plans = prepare_calendar(
                scene,
                self._dvz,
                self.capabilities.axis_provider(DATOVIZ_V04_AXIS_PROVIDER),
                layout_snapshot,
                self._scene_revisions.get(scene.id, -1) + 1,
            )
        from ._surface_runs import plan_surfaces, emit_draws, require_live_surface_owner

        runs = plan_surfaces(
            scene, getattr(getattr(self, "capabilities", None), "max_buffer_bytes", None)
        )
        if runs:
            require_live_surface_owner(self._dvz)
        from ._stock_markers import stock_reservations

        marker_reserve = stock_reservations(
            scene, getattr(getattr(self, "capabilities", None), "max_buffer_bytes", None)
        )
        first_panel = scene.panels[0]
        first_view = scene.primary_view_for_panel(first_panel.id)
        first_layout = (
            _layout_snapshot_for_panel(layout_snapshot, first_panel.id)
            if layout_snapshot is not None
            else None
        )
        panel_bounds = None
        r, g, b, a = (int(round(255.0 * v)) for v in scene.background_rgba)
        background_rgba8 = (r, g, b, a)
        renderer = DatovizV04ProtocolRenderer(
            dvz=self._dvz,
            path_rendering=self._path_rendering,
            calendar_plans=calendar_plans,
            figure_layers=scene.figure_layers,
            view2d_links=scene.view2d_links,
            color_scales={item.id: item for item in scene.color_scales},
            contour_bands={item.id: item for item in scene.contour_bands},
            texture_resources={item.id: item for item in scene.textures},
            canvas_size=(
                _canvas_size_for_consumed_layout(layout_snapshot)
                if layout_snapshot is not None
                else scene.canvas_size
            ),
            view=first_view if isinstance(first_view, View2D) else None,
            view3d=first_view if isinstance(first_view, View3D) else None,
            transform_resources={item.id: item for item in scene.transforms},
            panel_bounds=panel_bounds,
            panel_id=first_panel.id,
            panel_layout=scene.panel_layout,
            consumed_layout_snapshot=first_layout,
            consumed_axes=first_layout is not None and _panel_has_axes(scene, first_panel.id),
            panel_clip_visual_ids=frozenset(
                item.visual_id for item in scene.attachments if item.clip_scope is ClipScope.PANEL
            ),
            # GSP-SCENE-033: panels and the figure background panel take the scene colour.
            background_rgba8=background_rgba8,
        )
        renderer.marker_pick_radius_px = self.marker_pick_radius_px
        try:
            if track_demand is not None:
                from ._stock_markers import _capacity

                _capacity(renderer, track_demand - 2)
            if marker_reserve is not None:
                renderer.stock_reservations = marker_reserve
            from gsp.protocol import path_rectangle_required_capabilities

            if path_rectangle_required_capabilities(scene):
                from ._rectangle_slots import admit_rectangles

                admit_rectangles(renderer, scene)
            # A scene-only figure already has its logical size, so only aligned grids wait for a
            # frame. The adapter cannot emit one itself: that consumes the host's pending uploads.
            needs_frame = has_aligned_grids if self._scene_only else legends_need_layout_frame
            for index, panel in enumerate(scene.panels):
                view = scene.primary_view_for_panel(panel.id)
                panel_layout = (
                    _layout_snapshot_for_panel(layout_snapshot, panel.id)
                    if layout_snapshot is not None
                    else None
                )
                if index:
                    renderer.add_retained_panel(
                        panel_id=panel.id,
                        view=(view if isinstance(view, View2D) else None),
                        view3d=view if isinstance(view, View3D) else None,
                        panel_layout=scene.panel_layout,
                        consumed_layout_snapshot=panel_layout,
                        consumed_axes=panel_layout is not None and _panel_has_axes(scene, panel.id),
                    )
                self._apply_panel_msaa(renderer, panel, view, scene)
                for item in configure_axes3d_panel(renderer, scene, panel.id):
                    if item not in self._diagnostics:
                        self._diagnostics.append(item)
                if (
                    translucent_view3d_meshes(scene, panel.id)
                    and VIEW3D_TRANSLUCENT_WBOIT_ADAPTATION not in self._diagnostics
                ):
                    self._diagnostics.append(VIEW3D_TRANSLUCENT_WBOIT_ADAPTATION)
                self._configure_guides(renderer, scene, panel.id)
                if calendar_plans:
                    install_calendar(renderer, view)
                # ARCH-POLAR-1 P6: the native polar axes, after the projection.
                configure_polar_guide_panel(renderer, scene, panel.id)
                # ARCH-AXES-2: sides, twin domains and secondary axes, before attachments.
                for item in configure_axes2_panel(renderer, scene, panel.id):
                    if item not in self._diagnostics:
                        self._diagnostics.append(item)
                # Matrix guides (DESIGN-r2 R5): mirrors after the native sides are final.
                self._configure_matrix_guides(renderer, scene, panel.id)
                titles = [guide for guide in scene.panel_text_guides if guide.panel_id == panel.id]
                if titles and title_api_ready(self._dvz):
                    if len(titles) != 1 and (
                        not title_alignment_ready(self._dvz)
                        or len({t.alignment for t in titles}) != len(titles)
                    ):
                        raise ValueError("Datoviz supports one panel title per alignment")
                    for title in titles:
                        add_panel_title(renderer, title, panel_layout)
                cuts = native_grid_cuts(self._dvz, scene, panel.id)
                z_orders = attachment_z_orders(scene, panel.id) if cuts else {}
                if runs:
                    if cuts or renderer.grid_band:
                        raise DatovizV04Unsupported(
                            "surface_quad_unsupported: incompatible grid layering"
                        )
                    emit_draws(renderer, runs, self._scene_revisions.get(scene.id, -1) + 1)
                for visual in (
                    ()
                    if runs
                    else _canonical_visual_emission_order(scene.visuals_for_panel(panel.id))
                ):
                    renderer.grid_band = grid_band(cuts, z_orders.get(visual.id, 0))
                    visual_id = getattr(visual, "id", "")
                    with (
                        attach_domains_for(renderer, scene, panel.id, visual_id),
                        attach_interpolation_for(scene, panel.id, visual_id),
                    ):
                        _add_visual(
                            renderer,
                            local_visual(
                                visual, calendar_plans.get(view.id) if view is not None else None
                            ),
                        )
                renderer.grid_band = 0
                for guide in scene.colorbar_guides:
                    if guide.panel_id == panel.id:
                        renderer.add_colorbar_guide(guide)
                if isinstance(view, View2D) and view.constrains_plot_box:
                    if aligned_plot_aspect(renderer, view):
                        # The native solver shrinks the aligned box (GSP-VIEW-011).
                        renderer.fixed_aspect_views[view.id] = view
                    else:
                        # Before legends, which are placed against the final plot rectangle.
                        renderer.fixed_aspect_views[view.id] = apply_fixed_aspect(renderer, view)
                    renderer._store_active_panel_state()
                if not needs_frame(renderer):
                    self._add_panel_legends(renderer, scene, panel.id)
            if needs_frame(renderer):
                # Aligned plot rectangles and device-scaled ones exist only after one
                # emitted frame, then legends are placed against them.
                if scene.legend_guides:
                    flush_native_text_batches(renderer)
                    render_layout_frame(renderer)
                for panel in scene.panels:
                    renderer.activate_panel(panel.id)
                    self._add_panel_legends(renderer, scene, panel.id)
            # Upload each pending shared text object once, before the first frame.
            flush_native_text_batches(renderer)
            for figure_title in scene.figure_title_guides:
                add_figure_title(renderer, figure_title)
            if scene.figure_layers:
                add_phase(renderer, FigureLayerPhase.OVERLAY)
            set_layout = getattr(renderer, "set_authoritative_scene_layout_snapshot", None)
            if set_layout is not None:
                set_layout(layout_snapshot)
            activate_panel = getattr(renderer, "activate_panel", None)
            if activate_panel is not None:
                activate_panel(first_panel.id)
            if self._scene_only and layout_snapshot is not None:
                _validate_consumed_axis_frames(renderer)  # desktop views check this on creation
        except Exception:
            renderer.close()
            raise
        return renderer

    @staticmethod
    def _add_panel_legends(
        renderer: DatovizV04ProtocolRenderer, scene: Scene, panel_id: str
    ) -> None:
        occupied: list[tuple[float, float, float, float]] = []
        for guide in scene.legend_guides:
            if guide.panel_id == panel_id:
                renderer.legend_handles[guide.id] = add_legend_guide(
                    renderer, guide, occupied=occupied
                )

    @staticmethod
    def _configure_matrix_guides(
        renderer: DatovizV04ProtocolRenderer, scene: Scene, panel_id: str
    ) -> None:
        from ._axis_scales import MaxnCheck, apply_axis_mirror, committed_spec

        view = scene.primary_view_for_panel(panel_id)
        if not isinstance(view, View2D):
            return
        guides = primary_axis_guides(
            tuple(guide for guide in scene.axis_guides if guide.view_id == view.id)
        )
        checks = renderer.maxn_checks
        for guide in guides:
            maxn = committed_spec(guide.tick_spec)
            mirrored = guide.mirror_tick_marks or guide.mirror_spine_visible
            if not (maxn or mirrored):
                continue
            dim = "DVZ_DIM_X" if guide.dimension is AxisDimension.X else "DVZ_DIM_Y"
            axis = renderer.dvz.dvz_panel_axis(
                renderer.panel, getattr(renderer.dvz, dim, 0 if dim == "DVZ_DIM_X" else 1)
            )
            if mirrored:
                apply_axis_mirror(renderer.dvz, axis, guide)
            if maxn:
                checks.append(
                    MaxnCheck(
                        guide.id,
                        renderer.panel_id,
                        axis,
                        guide.tick_spec,
                        view,
                        "x" if guide.dimension is AxisDimension.X else "y",
                    )
                )

    @staticmethod
    def _configure_guides(
        renderer: DatovizV04ProtocolRenderer, scene: Scene, panel_id: str
    ) -> None:
        view = scene.primary_view_for_panel(panel_id)
        if isinstance(view, View2D) and view.plot_background_rgba is not None:
            set_plot_background(renderer.dvz, renderer.panel, view.plot_background_rgba)
        # Extra (twin/secondary) guides are lowered by ``configure_axes2_panel``.
        guides = (
            primary_axis_guides(
                tuple(guide for guide in scene.axis_guides if guide.view_id == view.id)
            )
            if isinstance(view, View2D)
            else ()
        )
        if not guides:
            return
        if not isinstance(view, View2D):
            raise ValueError("axis guides require a View2D on their panel")
        view2d = view
        x_guide = next(
            (guide for guide in guides if guide.dimension is AxisDimension.X),
            None,
        )
        y_guide = next(
            (guide for guide in guides if guide.dimension is AxisDimension.Y),
            None,
        )
        if x_guide is None or y_guide is None:
            raise ValueError("Datoviz axis rendering requires both X and Y guides")
        explicit = (
            x_guide.tick_spec.kind is TickSpecKind.EXPLICIT
            or y_guide.tick_spec.kind is TickSpecKind.EXPLICIT
        )
        renderer.configure_view2d_axes(
            view2d,
            x_label=x_guide.label_text,
            y_label=y_guide.label_text,
            x_label_markup=x_guide.label_markup,
            y_label_markup=y_guide.label_markup,
            x_label_position=x_guide.label_position,
            y_label_position=y_guide.label_position,
            grid=x_guide.grid_visible or y_guide.grid_visible,
            backend_auto_ticks=not explicit,
            x_tick_values=x_guide.tick_spec.explicit_values,
            x_tick_labels=x_guide.tick_spec.explicit_labels,
            y_tick_values=y_guide.tick_spec.explicit_values,
            y_tick_labels=y_guide.tick_spec.explicit_labels,
            x_grid=x_guide.grid_visible,
            y_grid=y_guide.grid_visible,
            x_visible=x_guide.visible,
            y_visible=y_guide.visible,
            x_spine=x_guide.spine_visible,
            y_spine=y_guide.spine_visible,
            x_ticks_none=x_guide.tick_spec.kind is TickSpecKind.NONE,
            y_ticks_none=y_guide.tick_spec.kind is TickSpecKind.NONE,
            x_tick_marks=x_guide.tick_marks_visible,
            y_tick_marks=y_guide.tick_marks_visible,
            x_tick_labels_visible=x_guide.tick_labels_visible,
            y_tick_labels_visible=y_guide.tick_labels_visible,
            x_tick_label_rotation_rad=x_guide.tick_label_rotation_rad,
            x_tick_label_rotation_centered=x_guide.tick_label_rotation_centered,
            x_tick_labels_on_top=x_guide.side is AxisSide.TOP,
            x_auto_log=auto_log_spec(x_guide.tick_spec),
            y_auto_log=auto_log_spec(y_guide.tick_spec),
            x_style=x_guide.style,
            y_style=y_guide.style,
            x_minor_grid=x_guide.minor_grid_visible,
            y_minor_grid=y_guide.minor_grid_visible,
        )
        # Bands span every placed grid of the panel, extra (twin/secondary) guides included.
        cuts = native_grid_cuts(renderer.dvz, scene, panel_id)
        for guide, dim in ((x_guide, "DVZ_DIM_X"), (y_guide, "DVZ_DIM_Y")):
            # No cuts (no placement, or an equivalent one without the API): nothing to place.
            if cuts and placed_guides((guide,)):
                axis = renderer.dvz.dvz_panel_axis(
                    renderer.panel, getattr(renderer.dvz, dim, 0 if dim == "DVZ_DIM_X" else 1)
                )
                apply_grid_paint(renderer.dvz, axis, guide, cuts)
        if renderer.consumed_layout_snapshot is not None:
            configure_consumed_axes(renderer, guides)
            renderer._store_active_panel_state()


def _without_capture_backed_extensions(snapshot: CapabilitySnapshot) -> CapabilitySnapshot:
    """Drop features this session publishes only after a verified offscreen capture."""
    capture_backed = {
        COLOR_SCENE_UPDATE_CAPABILITY,
        PATH_SINGLE_PAINT_RECTANGLE_CAPABILITY,
        SURFACE_QUAD_CAPABILITY,
    }
    return replace(
        snapshot, extensions=tuple(e for e in snapshot.extensions if e not in capture_backed)
    )


def _add_visual(renderer: DatovizV04ProtocolRenderer, visual: object) -> None:
    if isinstance(visual, PointVisual):
        configure_marker_pick(renderer, visual, renderer.add_point_visual(visual))
    elif isinstance(visual, PixelVisual):
        renderer.add_pixel_visual(visual)
    elif isinstance(visual, SphereVisual):
        renderer.add_sphere_visual(visual)
    elif isinstance(visual, VectorVisual):
        renderer.add_vector_visual(visual)
    elif isinstance(visual, PrimitiveVisual):
        renderer.add_primitive_visual(visual)
    elif isinstance(visual, MarkerVisual):
        configure_marker_pick(renderer, visual, renderer.add_marker_visual(visual))
    elif isinstance(visual, StockMarkerBatchV1):
        from ._stock_markers import add_stock_marker_visual

        configure_marker_pick(renderer, visual, add_stock_marker_visual(renderer, visual))
    elif isinstance(visual, SegmentVisual):
        renderer.add_segment_visual(visual)
    elif isinstance(visual, PathVisual):
        renderer.add_path_visual(visual)
    elif isinstance(visual, ImageVisual):
        renderer.add_image_visual(visual)
    elif isinstance(visual, TextVisual):
        renderer.add_text_visual(visual)
    elif isinstance(visual, SurfaceQuadVisual):
        from ._surface_quads import add_surface_quad_visual

        add_surface_quad_visual(renderer, visual)
    elif isinstance(visual, MeshVisual):
        renderer.add_mesh_visual(visual)
    else:
        raise TypeError(f"unsupported protocol visual: {type(visual).__name__}")


def _canonical_visual_emission_order(
    visuals: tuple[SceneVisual, ...],
) -> tuple[SceneVisual, ...]:
    """Emit geometry first, then stable overlay text ordered by semantic z-order."""
    geometry = tuple(visual for visual in visuals if not isinstance(visual, TextVisual))
    text = tuple(
        visual
        for _index, visual in sorted(
            (
                (index, visual)
                for index, visual in enumerate(visuals)
                if isinstance(visual, TextVisual)
            ),
            key=lambda item: (item[1].z_order, item[0]),
        )
    )
    return (*geometry, *text)


def _scene_panel_ids(scene: Scene) -> frozenset[str]:
    return frozenset(panel.id for panel in scene.panels)


def _panel_has_axes(scene: Scene, panel_id: str) -> bool:
    view = scene.primary_view_for_panel(panel_id)
    return isinstance(view, View2D) and any(guide.view_id == view.id for guide in scene.axis_guides)


def _layout_snapshot_for_panel(
    snapshot: ResolvedLayoutSnapshot, panel_id: str
) -> ResolvedLayoutSnapshot:
    try:
        panel = snapshot.panel(panel_id)
    except ValueError:
        if len(snapshot.panels) != 1:
            raise
        panel = snapshot.only_panel()
    return ResolvedLayoutSnapshot(
        snapshot_id=snapshot.snapshot_id,
        render_target=snapshot.render_target,
        panels=(panel,),
    )


def _unsupported_query_result(request: QueryRequest, diagnostic: str) -> QueryResult:
    return QueryResult(
        request_id=request.id,
        status=QueryStatus.UNSUPPORTED,
        hit=False,
        panel_coordinate=request.coordinate,
        diagnostic=diagnostic,
        layout_snapshot_id=request.layout_snapshot_id,
        view_snapshot_id=request.view_snapshot_id,
    )


def _normalized_plot_bounds(
    snapshot: ResolvedLayoutSnapshot,
) -> tuple[float, float, float, float]:
    target = snapshot.render_target
    plot = snapshot.only_panel().plot_rect_px
    y = (
        plot.y / target.logical_height_px
        if target.pixel_origin.value == "top-left"
        else 1.0 - (plot.y + plot.height) / target.logical_height_px
    )
    return (
        plot.x / target.logical_width_px,
        y,
        plot.width / target.logical_width_px,
        plot.height / target.logical_height_px,
    )


def _validate_consumed_layout_scene(
    scene: Scene, layout_snapshot: ResolvedLayoutSnapshot | None
) -> None:
    if layout_snapshot is None:
        return
    if not isinstance(layout_snapshot, ResolvedLayoutSnapshot):
        raise TypeError("layout_snapshot must be a ResolvedLayoutSnapshot")
    scene_panel_ids = _scene_panel_ids(scene)
    snapshot_panel_ids = frozenset(panel.panel_id for panel in layout_snapshot.panels)
    singleton_compatibility = len(scene.panels) == len(layout_snapshot.panels) == 1
    if snapshot_panel_ids != scene_panel_ids and not singleton_compatibility:
        raise ValueError("layout_snapshot panels do not match the scene panels")
    for panel in scene.panels:
        active_view = scene.primary_view_for_panel(panel.id)
        resolved_panel = (
            layout_snapshot.only_panel()
            if singleton_compatibility
            else layout_snapshot.panel(panel.id)
        )
        if active_view is not None:
            if resolved_panel.view_id != active_view.id:
                raise ValueError("layout_snapshot view_id does not match the active scene view")
        elif resolved_panel.view_id is not None:
            raise ValueError("viewless scene panel cannot consume a view-bound layout_snapshot")
    expected = resolve_panel_layout_intent(scene.panel_layout, layout_snapshot.render_target)
    expected_by_id = {panel.panel_id: panel for panel in expected}
    if any(
        expected_by_id[panel.id].panel_rect_px
        != (
            layout_snapshot.only_panel().panel_rect_px
            if singleton_compatibility
            else layout_snapshot.panel(panel.id).panel_rect_px
        )
        for panel in scene.panels
    ):
        raise ValueError("layout_snapshot panel_rect_px does not match the scene panel allocation")
    _validate_scene_canvas_target(scene.canvas_size, layout_snapshot)
    if any(
        guide.role is not PanelTextRole.TITLE
        or guide.query_policy is not GuideQueryPolicy.NON_QUERYABLE
        for guide in scene.panel_text_guides
    ):
        raise ValueError("consumed Datoviz layout may omit only non-queryable title guides")
    if scene.colorbar_guides:
        raise ValueError("consumed Datoviz layout does not prove colorbar guide geometry")
    if scene.legend_guides:
        raise ValueError("consumed Datoviz layout does not prove legend guide geometry")
    for view in scene.views2d:
        validate_consumed_axes(tuple(g for g in scene.axis_guides if g.view_id == view.id))


def _validate_scene_canvas_target(
    canvas_size: CanvasSize | None, snapshot: ResolvedLayoutSnapshot
) -> None:
    if canvas_size is None:
        return
    target = snapshot.render_target
    resolved = canvas_size.resolve(
        output_dpi=canvas_size.reference_dpi * target.device_scale,
        device_scale=target.device_scale,
    )
    if (
        resolved.canvas_width_px != target.logical_width_px
        or resolved.canvas_height_px != target.logical_height_px
        or resolved.framebuffer_width != target.framebuffer_width_px
        or resolved.framebuffer_height != target.framebuffer_height_px
        or resolved.device_scale_x != target.device_scale
        or resolved.device_scale_y != target.device_scale
    ):
        raise ValueError(
            "scene canvas policy does not resolve to the consumed layout render target"
        )


def _canvas_size_for_consumed_layout(snapshot: ResolvedLayoutSnapshot) -> CanvasSize:
    target = snapshot.render_target
    return CanvasSize.reference_px(
        target.logical_width_px,
        target.logical_height_px,
        reference_dpi=target.dpi or 96.0,
    ).with_requested_device_scale(target.device_scale)


def _mesh_pick_rejection(
    request: View3DMeshTrianglePickRequest,
    status: QueryStatus,
    code: View3DMeshPickDiagnosticCode,
    message: str,
) -> QueryResult:
    payload = View3DMeshTrianglePickPayload(
        status=status,
        hit=False,
        view_id=request.view_id,
        panel_id=request.panel_id,
        panel_xy=request.panel_xy,
        diagnostics=(
            QueryDiagnostic(code=code, severity=QueryDiagnosticSeverity.ERROR, message=message),
        ),
    )
    return QueryResult(
        request_id=f"query:{request.view_id}:mesh-pick",
        status=status,
        hit=False,
        panel_coordinate=request.panel_xy,
        extension_payload_kind=payload.kind,
        extension_payload=payload,
        diagnostic=code.value,
    )
