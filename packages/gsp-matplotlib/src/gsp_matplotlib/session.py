"""GSP session implementation for the Matplotlib reference provider."""

from __future__ import annotations

from threading import get_ident

from collections.abc import Callable

from dataclasses import replace
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ._plot_tracks import _Proof
    from gsp.protocol.query import ScalarColorQueryPayload

from gsp import Scene
from gsp._source_rows import source_item_ids
from gsp.scene import DEFAULT_SCENE_BACKGROUND_RGBA, is_panel_clippable_text
from gsp.backends import BackendCapabilityError, SessionRequest
from gsp.frames import (
    FrameCoordinator,
    FrameHeldError,
    FramePreparer,
    FrameOutcomeHandler,
    FrameReceipt,
    FrameReason,
    FrameSubscription,
)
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
    SCALAR_COLOR_QUERY_PAYLOAD_KIND,
    SCALAR_COLOR_QUERY_V2_KIND,
    ScalarColorQueryV2,
    PANEL_MSAA_ADAPTATION,
    negotiate_polar_guide_capabilities,
    AdaptationOutcome,
    DepthMode,
    GUIDE_QUERY_PAYLOAD_KIND,
    ImageVisual,
    FigureImageLayer,
    CanvasSize,
    MarkerVisual,
    MeshVisual,
    SurfaceQuadVisual,
    StockMarkerBatchV1,
    PointVisual,
    QueryCoordinateSpace,
    PathVisual,
    PrimitiveVisual,
    PrimitiveTopology,
    QueryHitPolicy,
    QueryPayload,
    QueryStatus,
    QueryRequest,
    QueryResult,
    QueryScope,
    ResolvedLayoutSnapshot,
    ClipScope,
    CoordinateSpace,
    TextVisual,
    VIEW3D_QUERY_PAYLOAD_KIND,
    View2D,
    View3D,
    resolve_view3d_projection_snapshot,
)

from ._scalar_path_query import scalar_path_query, scalar_triangle_query
from ._polar_guides import active_plot_rect
from ._polar_query import query_projected_panel
from ._xform import plan_xform, projected_view, refuse_unrealized_xform
from ._axes2 import (
    axes2_plan,
    lower_query_visual,
    plan_axes2,
    query_result_in_domain_units,
    refuse_unrealized_axes2,
)
from ._axes3d import refuse_unrealized_axes3d, render_axes3d_guide
from ._text_markup import refuse_unrealized_text_markup
from ._live_view2d import _MatplotlibLiveView2DBinding
from ._live_view3d import _MatplotlibLiveView3DBinding
from ._point_update import update_point_collection
from . import _figure_layers
from ._figure_title import render_figure_title_guides
from gsp.updates import prepare_figure_layer_update
from ._native_point_query import native_marker_query, native_point_query
from ._panel_state import (
    _combine_panel_results,
    _matplotlib_panel_bounds,
    _scene_panel_ids,
    _snapshot_for_panel,
    _validate_consumed_layout_scene,
    _assert_consumed_axis_fit,
)
from .capabilities import capability_snapshot
from .layout_query import query_resolved_layout_guides
from .protocol_query import (
    QueryVisualEntry,
    query_view3d_ray_context,
    query_visuals,
    unsupported_query_result,
)
from .legends import add_legend_guides
from .protocol_renderer import (
    MatplotlibProtocolRenderResult,
    _pixel_to_point,
    render_protocol_scene_with_layout,
)
from .scoped_query import query_scoped_scene


_QUERYABLE_VISUAL_TYPES = (
    PointVisual,
    MarkerVisual,
    ImageVisual,
    TextVisual,
    MeshVisual,
)


def reference_panel_msaa_adaptation(panel_id: str) -> str:
    """GSP-SCENE-060: the reference keeps its antialiasing whatever the panel hint asks.

    Agg already antialiases paths, markers, text and images analytically. Triangle
    fills (PrimitiveVisual, MeshVisual) stay unantialiased so shared edges do not
    seam, and the reference never supersamples, so ``panel.msaa.v1`` is not advertised.
    """
    return (
        f"{PANEL_MSAA_ADAPTATION}: panel {panel_id!r} requested 4 samples; the Matplotlib "
        "reference keeps Agg's analytic antialiasing and draws triangle fills "
        "without edge antialiasing (GSP-SCENE-060)"
    )


class MatplotlibSession:
    backend_name = "matplotlib"

    def __init__(self, *, request: SessionRequest) -> None:
        if request.path_rendering.mode != "stroked":
            raise BackendCapabilityError(
                "Matplotlib backend supports only stroked path rendering, not "
                f"mode={request.path_rendering.mode!r}"
            )
        self._track_proof: _Proof
        self._host_owner = get_ident()
        self.request = request
        self.capabilities = capability_snapshot()
        self._diagnostics: list[str] = []
        self._results: list[MatplotlibProtocolRenderResult] = []
        self._scene_results: dict[str, tuple[Scene, MatplotlibProtocolRenderResult]] = {}
        self._latest_scene_id: str | None = None
        self._scene_revisions: dict[str, int] = {}
        self._held_layer_scenes: set[str] = set()
        self._frame_coordinators: dict[str, FrameCoordinator] = {}
        self._view2d_bindings: dict[Any, _MatplotlibLiveView2DBinding] = {}
        self._view3d_bindings: dict[Any, _MatplotlibLiveView3DBinding] = {}
        self._closed = False

    @property
    def diagnostics(self) -> tuple[str, ...]:
        stale = any(binding.layout_stale for binding in self._view2d_bindings.values()) or any(
            binding.layout_stale for binding in self._view3d_bindings.values()
        )
        return tuple(self._diagnostics) + (
            (
                "consumed_layout_stale_after_resize: rerender with a new layout before navigation or queries",
            )
            if stale
            else ()
        )

    def _require_open(self) -> None:
        if getattr(self, "_track_active", False):
            raise RuntimeError("session is busy committing a plot track frame")
        if self._closed:
            raise RuntimeError("session is closed")
        for coordinator in self._frame_coordinators.values():
            coordinator.require_owner()
        if any(c.state in ("preparing", "committing") for c in self._frame_coordinators.values()):
            raise RuntimeError("session is busy preparing or committing a frame")

    def render(
        self,
        scene: Scene,
        *,
        target: str | Path | None = None,
        _color_update: ColorSceneUpdate | None = None,
        output_dpi: float | None = None,
        layout_snapshot: ResolvedLayoutSnapshot | None = None,
        depth_order: str = "legacy",
        interactive_frames: bool = False,
        **savefig_kwargs: Any,
    ) -> MatplotlibProtocolRenderResult:
        self._require_open()
        if not isinstance(scene, Scene):
            raise TypeError("render() requires a gsp.Scene")
        from gsp.zoom_scale import has_zoom_scale

        if interactive_frames and has_zoom_scale(scene):
            raise NotImplementedError("zoom-scaled Matplotlib scenes support static export only")
        from ._calendar import preflight_calendar

        from gsp.protocol.plot_tracks import PlotTrackLayoutV1

        if any(
            isinstance(old.panel_layout, PlotTrackLayoutV1) and old.id != scene.id
            for old, _ in getattr(self, "_scene_results", {}).values()
        ):
            raise ValueError("plot tracks require an isolated session")
        from gsp.protocol import negotiate_path_rectangle_capabilities

        extensions = getattr(self.capabilities, "extensions", ())
        missing = negotiate_path_rectangle_capabilities(scene, extensions)
        if missing:
            raise ValueError("; ".join(missing))

        preflight_calendar(scene, layout_snapshot, output_dpi)
        from gsp.protocol import prepare_surface_quad_replacement

        quads = [v for v in scene.visuals if isinstance(v, SurfaceQuadVisual)]
        prior = getattr(self, "_scene_results", {}).get(scene.id)
        if isinstance(scene.panel_layout, PlotTrackLayoutV1) or (
            prior is not None and isinstance(prior[0].panel_layout, PlotTrackLayoutV1)
        ):
            if (
                _color_update is not None
                or output_dpi is not None
                or layout_snapshot is not None
                or depth_order != "legacy"
                or interactive_frames
                or savefig_kwargs
            ):
                raise ValueError("unsupported plot-track request")
            from ._plot_tracks import publish

            return publish(self, scene, prior, target)
        from gsp._stock_session import preflight_stock_scene

        stock = preflight_stock_scene(scene, prior[0] if prior else None, extensions)
        if stock:
            from ._stock_markers import preflight_stock_artists

            if get_ident() != self._host_owner:
                raise RuntimeError("stock markers require the session owner thread")
            preflight_stock_artists(scene.visuals)
            stock_revision = self._scene_revisions.get(scene.id)
            staged_png = None
        from gsp._rectangle_query import check_paint_replacement

        rectangles, prior_rectangles = check_paint_replacement(scene, prior[0] if prior else None)
        prior_quads = (
            {v.id: v for v in prior[0].visuals if isinstance(v, SurfaceQuadVisual)} if prior else {}
        )
        for quad in quads:
            if prior is not None and quad.id in prior_quads:
                prepare_surface_quad_replacement(prior[0], quad)
        if quads and (
            scene.figure_layers or layout_snapshot is not None or depth_order == "approximate"
        ):
            raise ValueError(
                "surface quad reference requires live View3D and per-collection painter order"
            )
        from gsp.protocol.mixed_coordinates import mixed_coordinate_capabilities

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
            )
        if _color_update is not None and _color_update.scene is not scene:
            raise ValueError("color update must publish exactly its validated scene")

        if depth_order not in ("legacy", "approximate"):
            raise ValueError("depth_order must be 'legacy' or 'approximate'")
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
                and is_panel_clippable_text(scene, attachment)
            )
        }
        if unsupported_clip_scopes:
            raise ValueError(
                "Matplotlib adapter does not support attachment clip scopes "
                f"{sorted(scope.value for scope in unsupported_clip_scopes)!r}"
            )
        refuse_unrealized_axes2(scene, consumed_layout=layout_snapshot is not None)
        refuse_unrealized_xform(scene, consumed_layout=layout_snapshot is not None)
        # ARCH-POLAR-1 P6 (F7): a PolarAxisGuide needs guide.polar.v1.
        polar_refusals = negotiate_polar_guide_capabilities(
            scene, self.capabilities.layout_capability.view2d_projected_guides
        )
        if polar_refusals:
            raise ValueError("; ".join(polar_refusals))
        _validate_consumed_layout_scene(scene, layout_snapshot)
        refuse_unrealized_axes3d(scene)
        refuse_unrealized_text_markup(scene)
        for panel in scene.panels:
            if panel.msaa_samples > 1:
                diagnostic = reference_panel_msaa_adaptation(panel.id)
                if diagnostic not in self._diagnostics:
                    self._diagnostics.append(diagnostic)
        if (
            scene.figure_layers
            and output_dpi is None
            and scene.canvas_size is not None
            and layout_snapshot is None
        ):
            output_dpi = scene.canvas_size.reference_dpi * (
                scene.canvas_size.requested_device_scale or 1.0
            )
        panel_results: list[MatplotlibProtocolRenderResult] = []
        import matplotlib.pyplot as plt

        if scene.figure_layers and not interactive_frames:
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_agg import FigureCanvasAgg

            figure = Figure()
            FigureCanvasAgg(figure)
        else:
            figure = plt.figure()
        bindings: dict[Any, _MatplotlibLiveView2DBinding] = {}
        bindings3d: dict[Any, _MatplotlibLiveView3DBinding] = {}
        try:
            for panel in scene.panels:
                active_view = scene.primary_view_for_panel(panel.id)
                panel_result = render_protocol_scene_with_layout(
                    visuals=scene.visuals_for_panel(panel.id),
                    view=active_view if isinstance(active_view, View2D) else None,
                    view3d=active_view if isinstance(active_view, View3D) else None,
                    axis_guides=tuple(
                        guide
                        for guide in scene.axis_guides
                        if active_view is not None and guide.view_id == active_view.id
                    ),
                    panel_text_guides=tuple(
                        guide for guide in scene.panel_text_guides if guide.panel_id == panel.id
                    ),
                    colorbar_guides=tuple(
                        guide for guide in scene.colorbar_guides if guide.panel_id == panel.id
                    ),
                    color_scales={item.id: item for item in scene.color_scales},
                    contour_bands={item.id: item for item in scene.contour_bands},
                    transform_resources={item.id: item for item in scene.transforms},
                    canvas_size=scene.canvas_size,
                    output_dpi=output_dpi,
                    layout_snapshot=(
                        _snapshot_for_panel(layout_snapshot, panel.id)
                        if layout_snapshot is not None
                        else None
                    ),
                    panel_id=panel.id,
                    panel_layout=scene.panel_layout,
                    figure=figure,
                    visual_z_orders={item.visual_id: item.z_order for item in scene.attachments},
                    depth_order=depth_order,
                    decorations_owned_by_layers=bool(scene.figure_layers),
                    panel_clip_visual_ids=frozenset(
                        item.visual_id
                        for item in scene.attachments
                        if item.clip_scope is ClipScope.PANEL
                    ),
                    axes2_plan=plan_axes2(
                        scene, active_view if isinstance(active_view, View2D) else None
                    ),
                    xform_plan=plan_xform(
                        scene, active_view if isinstance(active_view, View2D) else None
                    ),
                )
                figure = panel_result.figure
                panel_axes2 = axes2_plan(panel_result.axes)
                for item in panel_axes2.diagnostics if panel_axes2 is not None else ():
                    if item not in self._diagnostics:
                        self._diagnostics.append(item)
                for guide3d in scene.axes3d_guides:
                    if isinstance(active_view, View3D) and guide3d.view_id == active_view.id:
                        for item in render_axes3d_guide(
                            panel_result.axes,
                            active_view,
                            guide3d,
                            background_rgba=scene.background_rgba,
                        ):
                            if item not in self._diagnostics:
                                self._diagnostics.append(item)
                legend_guides = tuple(
                    guide for guide in scene.legend_guides if guide.panel_id == panel.id
                )
                if legend_guides:
                    if layout_snapshot is not None:
                        raise ValueError(
                            "consumed Matplotlib layout does not prove legend guide geometry"
                        )
                    snapshot = panel_result.layout_snapshot
                    rect = snapshot.panel(panel.id).panel_rect_px
                    width = snapshot.render_target.logical_width_px
                    height = snapshot.render_target.logical_height_px
                    add_legend_guides(
                        panel_result.axes,
                        legend_guides,
                        _pixel_to_point(panel_result.axes),
                        panel_bounds=(
                            rect.x / width,
                            1 - (rect.y + rect.height) / height,
                            (rect.x + rect.width) / width,
                            1 - rect.y / height,
                        ),
                    )
                panel_results.append(panel_result)

            result = _combine_panel_results(panel_results, consumed=layout_snapshot is not None)
            if scene.background_rgba != DEFAULT_SCENE_BACKGROUND_RGBA:
                # GSP-SCENE-033: panels have no face of their own; the scene background
                # shows behind every panel and guide.
                result.figure.set_facecolor(scene.background_rgba)
                for panel_result in panel_results:
                    if panel_result.axes is not None and not getattr(
                        panel_result.axes, "_gsp_plot_face", False
                    ):
                        panel_result.axes.set_facecolor(scene.background_rgba)
            render_figure_title_guides(result.figure, scene.figure_title_guides)
            _figure_layers.install_figure_layers(scene, result)
            if layout_snapshot is not None:
                figure.canvas.draw()
                _assert_consumed_axis_fit(result, scene, layout_snapshot)
            if stock and layout_snapshot is None:
                result.figure.canvas.draw()
            if rectangles:
                from ._rectangle_query import bind_rectangles

                if layout_snapshot is None:
                    result.figure.canvas.draw()
                setattr(
                    result.figure,
                    "_gsp_rectangle_state",
                    bind_rectangles(scene, result, layout_snapshot),
                )
            for view2d in () if scene.figure_layers or has_zoom_scale(scene) else scene.views2d:
                if projected_view(view2d):
                    # ARCH-XFORM-1 v1: no live navigation on projected views.
                    continue
                axes = result.axes_for_panel(view2d.panel_id)
                if view2d.fixed_aspect:
                    # DATALIM views start from the adapter-resolved effective limits.
                    x0, x1 = axes.get_xlim()
                    y0, y1 = axes.get_ylim()
                    view2d = replace(
                        view2d,
                        x_range=(float(x0), float(x1)),
                        y_range=(float(y0), float(y1)),
                    )
                bindings[axes] = _MatplotlibLiveView2DBinding(
                    result=result,
                    scene=scene,
                    view=view2d,
                    axes=axes,
                )
            _link_view2d_axes(result, scene)
            for view3d in scene.views3d:
                axes = result.axes_for_panel(view3d.panel_id)
                bindings3d[axes] = _MatplotlibLiveView3DBinding(
                    result=result,
                    scene=scene,
                    view=view3d,
                    axes=axes,
                    depth_order=depth_order,
                )
            if target is not None:
                if scene.figure_layers and (
                    savefig_kwargs.get("bbox_inches") is not None
                    or savefig_kwargs.get("dpi", result.figure.dpi) != result.figure.dpi
                ):
                    raise ValueError("figure layers require uncropped export at the resolved DPI")
                savefig_kwargs.setdefault("dpi", result.figure.dpi)
                if stock:
                    from io import BytesIO
                    from matplotlib import rc_context

                    if (
                        Path(target).suffix.lower() != ".png"
                        or savefig_kwargs.get("format") not in (None, "png")
                        or savefig_kwargs.get("dpi") != result.figure.dpi
                        or savefig_kwargs.get("bbox_inches") is not None
                    ):
                        raise ValueError(
                            "stock markers require uncropped PNG export at the resolved DPI"
                        )
                    staged_png = BytesIO()
                    savefig_kwargs["format"] = "png"
                    with rc_context({"savefig.bbox": None}):
                        result.figure.savefig(staged_png, **savefig_kwargs)
                elif scene.figure_layers:
                    from matplotlib import rc_context

                    if Path(target).suffix.lower() != ".png" or savefig_kwargs.get(
                        "format"
                    ) not in (
                        None,
                        "png",
                    ):
                        raise ValueError("figure layers v1 support PNG export only")
                    with rc_context({"savefig.bbox": None}):
                        result.figure.savefig(target, **savefig_kwargs)
                else:
                    result.figure.savefig(target, **savefig_kwargs)

            if _color_update is not None:
                self._colorbar_rects(scene, result)
                current, _ = self._query_target(scene.id)
                validate_color_scene_update(
                    _color_update, current, current_revision=self.scene_revision(scene.id)
                )
            if stock:

                def check_generation() -> None:
                    if (
                        self._closed
                        or self._scene_results.get(scene.id) is not prior
                        or self._scene_revisions.get(scene.id) != stock_revision
                    ):
                        raise RuntimeError("stale stock marker candidate")

                check_generation()
                if staged_png is not None:
                    from tempfile import TemporaryDirectory

                    assert target is not None
                    destination = Path(target)
                    with TemporaryDirectory(dir=destination.parent) as tmp:
                        candidate = Path(tmp) / "candidate.png"
                        candidate.write_bytes(staged_png.getvalue())
                        check_generation()
                        candidate.replace(destination)
        except BaseException:
            for binding in bindings.values():
                binding.close()
            for binding3d in bindings3d.values():
                binding3d.close()
            plt.close(figure)
            raise
        previous = self._scene_results.get(scene.id)
        self._results.append(result)
        self._scene_results[scene.id] = (scene, result)
        self._held_layer_scenes.discard(scene.id)
        self._scene_revisions[scene.id] = self._scene_revisions.get(scene.id, -1) + 1
        self._latest_scene_id = scene.id
        self._view2d_bindings.update(bindings)
        self._view3d_bindings.update(bindings3d)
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
        ):
            _, superseded = previous
            for axes, retired2d in tuple(self._view2d_bindings.items()):
                if retired2d.result is superseded:
                    retired2d.close()
                    del self._view2d_bindings[axes]
            for axes, retired3d in tuple(self._view3d_bindings.items()):
                if retired3d.result is superseded:
                    retired3d.close()
                    del self._view3d_bindings[axes]
            superseded.figure.clear()
            object.__setattr__(superseded, "figure_layer_images", ())
            plt.close(superseded.figure)
            self._results[:] = [r for r in self._results if r is not superseded]
        if scene.figure_layers:
            from ._frames import install

            self._frame_coordinators[scene.id] = install(self, scene, result)
        if quads:
            for axes in result.figure.axes:
                for artist in axes.collections:
                    for code in getattr(artist, "_gsp_surface_quad_reference_adaptations", ()):
                        if code not in self._diagnostics:
                            self._diagnostics.append(code)
        if depth_order == "approximate" and scene.views3d:
            diagnostic = (
                "matplotlib_approximate_depth_order: cross-visual painter ordering uses "
                "representative element depths; no per-fragment occlusion"
            )
            if diagnostic not in self._diagnostics:
                self._diagnostics.append(diagnostic)
            if any(
                isinstance(visual, MeshVisual)
                and visual.depth_test is not DepthMode.DISABLED
                and visual.depth_write is DepthMode.DISABLED
                for panel in scene.panels
                for visual in scene.visuals_for_panel(panel.id)
            ):
                diagnostic = (
                    "matplotlib_depth_write_disabled_adapted: painter ordering cannot "
                    "reproduce depth testing without depth writes"
                )
                if diagnostic not in self._diagnostics:
                    self._diagnostics.append(diagnostic)
        return result

    @staticmethod
    def _colorbar_rects(
        scene: Scene, result: MatplotlibProtocolRenderResult
    ) -> dict[str, tuple[float, float, float, float]]:
        figure = result.figure
        figure.canvas.draw()
        layout = result.layout_snapshot
        target = layout.render_target
        sx = figure.bbox.width / target.logical_width_px
        sy = figure.bbox.height / target.logical_height_px
        rects = {}
        for guide in scene.colorbar_guides:
            axes = [a for a in figure.axes if a.get_gid() == guide.id]
            if len(axes) != 1:
                raise ValueError("colorbar axes missing or ambiguous")
            box = axes[0].bbox
            panel = layout.panel(guide.panel_id).panel_rect_px
            rects[guide.id] = (
                box.x0 / sx - panel.x,
                (figure.bbox.height - box.y1) / sy - panel.y,
                box.width / sx,
                box.height / sy,
            )
        return rects

    def update_color_scene(self, scene: Scene, *, expected_revision: int) -> int:
        """Stage a complete offscreen color replacement and publish only after a successful draw."""
        self._require_open()
        current, previous = self._query_target(scene.id)
        if COLOR_SCENE_UPDATE_CAPABILITY not in self.capabilities.extensions:
            raise ValueError("session does not support color replacements")
        if current.figure_layers or previous.layout_was_consumed:
            raise ValueError("color replacements require an adapter-resolved offscreen layout")
        update = prepare_color_scene_update(
            current,
            scene,
            expected_revision=expected_revision,
            current_revision=self.scene_revision(scene.id),
        )
        if update.revision == update.base_revision:
            return update.revision
        self.render(scene, _color_update=update, output_dpi=previous.figure.dpi)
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
        """Return the revision of the latest successful render/update of a scene."""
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
        if not scene.figure_layers:
            raise ValueError("frame updates require figure layers")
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
        if not scene.figure_layers:
            raise ValueError("frame updates require figure layers")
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
        """Replace complete layer values at the unchanged physical target size."""
        self._require_open()
        scene, result = self._query_target(scene_id)
        width, height = result.figure.canvas.get_width_height(physical=True)
        canvas = result.resolved_canvas
        if (width, height) != (canvas.framebuffer_width, canvas.framebuffer_height):
            raise ValueError("figure layer target changed; render a new scene")
        updated = prepare_figure_layer_update(
            scene,
            layers,
            expected_revision=expected_revision,
            current_revision=self._scene_revisions[scene.id],
            width=width,
            height=height,
        )
        try:
            _figure_layers.update_figure_layers(updated, result)
        except BaseException:
            self._held_layer_scenes.add(scene.id)
            raise
        self._scene_results[scene.id] = (updated, result)
        self._scene_revisions[scene.id] += 1
        return self._scene_revisions[scene.id]

    def update_point(self, visual: PointVisual, *, scene_id: str | None = None) -> int:
        """Update point positions, colors and sizes without recreating graphics resources."""
        self._require_open()
        if not isinstance(visual, PointVisual):
            raise TypeError("update_point() requires a PointVisual")
        scene, result = self._query_target(scene_id)
        binding = (
            self._view2d_bindings.get(
                result.axes_for_panel(scene.attachment_for_visual(visual.id).panel_id)
            )
            if any(item.id == visual.id for item in scene.visuals)
            else None
        )
        updated = update_point_collection(
            scene, result, visual, view=binding.view if binding is not None else None
        )
        self._scene_results[scene.id] = (updated, result)
        for binding in self._view2d_bindings.values():
            if binding.result is result:
                binding.scene = updated
        self._scene_revisions[scene.id] += 1
        result.figure.canvas.draw_idle()
        return self._scene_revisions[scene.id]

    def display(
        self,
        scene: Scene,
        *,
        block: bool = False,
        layout_snapshot: ResolvedLayoutSnapshot | None = None,
        layout_provider: Callable[[Scene], ResolvedLayoutSnapshot] | None = None,
        frame_preparer: FramePreparer | None = None,
        frame_outcome: FrameOutcomeHandler | None = None,
        **kwargs: Any,
    ) -> MatplotlibProtocolRenderResult:
        from gsp.zoom_scale import has_zoom_scale

        if has_zoom_scale(scene):
            raise NotImplementedError("zoom-scaled Matplotlib scenes support static export only")
        from gsp.protocol.plot_tracks import PlotTrackLayoutV1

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
        result = self.render(
            scene,
            layout_snapshot=layout_snapshot,
            interactive_frames=bool(scene.figure_layers),
            **kwargs,
        )
        try:
            if frame_preparer is not None:
                subscription = self.on_prepare_frame(
                    frame_preparer, on_outcome=frame_outcome, scene_id=scene.id
                )
                object.__setattr__(result, "frame_subscription", subscription)
                from ._frames import install_input

                install_input(self, scene, result)
            if layout_provider is not None:
                from ._live_layout import install_live_layout_provider

                install_live_layout_provider(self, result, scene, layout_provider)
            if frame_preparer is not None:
                self._frame_coordinators[scene.id].require_ready()
        except BaseException:
            if result.frame_subscription is not None:
                result.frame_subscription.close()
            coordinator = self._frame_coordinators.get(scene.id)
            if coordinator is not None and coordinator.state == "ready":
                coordinator.invalidate()
            raise
        if block:
            self.run()
        return result

    def query(
        self,
        request: QueryRequest,
        *,
        scene_id: str | None = None,
    ) -> QueryResult:
        """Query the latest render of one scene without exposing renderer objects."""
        self._require_open()
        if not isinstance(request, QueryRequest):
            raise TypeError("query() requires a QueryRequest")
        scene, result = self._query_target(scene_id)
        from gsp.zoom_scale import has_zoom_scale

        if has_zoom_scale(scene):
            return unsupported_query_result(request, "zoom-scaled scene queries are unsupported")
        if getattr(self, "_track_proof", None) is not None:
            return unsupported_query_result(
                request, diagnostic="plot tracks have no query capability"
            )
        if request.panel_id not in _scene_panel_ids(scene):
            return unsupported_query_result(
                request,
                f"panel {request.panel_id!r} is not present in scene {scene.id!r}",
            )

        if request.scope is not QueryScope.GUIDES and any(
            isinstance(v, StockMarkerBatchV1) for v in scene.visuals_for_panel(request.panel_id)
        ):
            return unsupported_query_result(
                request, diagnostic="stock_marker_query_unsupported: no qualified picking"
            )
        if request.scope is not QueryScope.GUIDES and any(
            isinstance(v, SurfaceQuadVisual) for v in scene.visuals_for_panel(request.panel_id)
        ):
            return unsupported_query_result(
                request,
                diagnostic="surface_quad_query_unsupported: reference painter has no surface picking",
            )
        from gsp.protocol import PathCoverage

        if request.scope is not QueryScope.GUIDES and any(
            isinstance(v, PathVisual) and v.coverage is PathCoverage.SINGLE_PAINT_RECTANGLE
            for v in scene.visuals_for_panel(request.panel_id)
        ):
            from ._rectangle_query import query_rectangles

            return query_rectangles(
                result,
                scene,
                request,
                self.capabilities.extensions,
                getattr(result.figure, "_gsp_rectangle_state", None),
            )

        if scene.figure_layers:
            return unsupported_query_result(
                request, diagnostic="figure layer picking is unsupported"
            )
        layout_snapshot_id = result.layout_snapshot_id
        effective_request = replace(
            request,
            layout_snapshot_id=(
                request.layout_snapshot_id
                if request.layout_snapshot_id is not None
                else layout_snapshot_id
            ),
            view_snapshot_id=(
                request.view_snapshot_id
                if request.view_snapshot_id is not None
                else result.view_snapshot_id_for_panel(request.panel_id)
            ),
        )
        panel_layout = _snapshot_for_panel(result.layout_snapshot, request.panel_id)
        panel_bounds = _matplotlib_panel_bounds(result, request.panel_id)
        projected = scene.primary_view_for_panel(request.panel_id)
        if isinstance(projected, View2D) and projected_view(projected):
            # ARCH-POLAR-1 P6: exact (theta, r) read-out on drawn geometry.
            target = result.layout_snapshot.render_target
            return source_item_ids(
                scene,
                query_projected_panel(
                    effective_request,
                    scene,
                    result.axes_for_panel(request.panel_id),
                    projected,
                    # The exact read-out inverts the drawn (float) plot box, not the rounded
                    # snapshot rectangle.
                    active_plot_rect(result.axes_for_panel(request.panel_id), target),
                    (float(target.logical_width_px), float(target.logical_height_px)),
                    panel_bounds=panel_bounds,
                    color_scales={item.id: item for item in scene.color_scales},
                ),
            )
        active_view = scene.primary_view_for_panel(request.panel_id)
        binding = self._view2d_bindings.get(result.axes_for_panel(request.panel_id))
        binding3d = self._view3d_bindings.get(result.axes_for_panel(request.panel_id))
        if (binding is not None and binding.layout_stale) or (
            binding3d is not None and binding3d.layout_stale
        ):
            return unsupported_query_result(
                request,
                "consumed_layout_stale_after_resize: rerender with a new layout before navigation or queries",
            )

        if COLORBAR_QUERY_V2_KIND in request.requested_extension_payload_kinds:
            if COLORBAR_QUERY_V2_CAPABILITY not in self.capabilities.extensions:
                return unsupported_query_result(request, "measured colorbar queries unavailable")

            try:
                rects = self._colorbar_rects(scene, result)
            except ValueError as exc:
                return unsupported_query_result(request, str(exc))
            return measured_guide_query(
                scene, request, body_rects=rects, scene_revision=self.scene_revision(scene.id)
            )
        if binding3d is not None:
            active_view = binding3d.view
        if binding is not None:
            active_view = binding.view

        if (
            isinstance(active_view, View3D)
            and VIEW3D_QUERY_PAYLOAD_KIND in effective_request.requested_extension_payload_kinds
        ):
            snapshot = resolve_view3d_projection_snapshot(active_view, layout_snapshot=panel_layout)
            return query_view3d_ray_context(
                effective_request,
                active_view,
                snapshot,
                panel_bounds=panel_bounds,
                layout_snapshot=panel_layout,
            )

        guide_extension_request = effective_request.scope is QueryScope.GUIDES and set(
            effective_request.requested_extension_payload_kinds
        ).issubset({GUIDE_QUERY_PAYLOAD_KIND})
        scalar_request = (
            effective_request.scope is QueryScope.DATA
            and effective_request.hit_policy is QueryHitPolicy.FRONTMOST
            and effective_request.requested_extension_payload_kinds
            in ((SCALAR_COLOR_QUERY_PAYLOAD_KIND,), (SCALAR_COLOR_QUERY_V2_KIND,))
        )
        if effective_request.requested_extension_payload_kinds and not (
            guide_extension_request or scalar_request
        ):
            return unsupported_query_result(
                effective_request,
                "Matplotlib public panel query does not support extension payloads: "
                f"{effective_request.requested_extension_payload_kinds}",
            )

        mixed_panel = effective_request.scope is QueryScope.DATA and any(
            getattr(v, "coordinate_mapping", None) is not None
            for v in scene.visuals_for_panel(request.panel_id)
        )
        if mixed_panel:
            if (
                "query.mixed_coordinates.v1" not in self.capabilities.extensions
                or effective_request.hit_policy is not QueryHitPolicy.FRONTMOST
                or effective_request.requested_extension_payload_kinds
                or set(effective_request.requested_payload)
                - {QueryPayload.IDENTITY, QueryPayload.COORDINATE}
            ):
                return unsupported_query_result(
                    request, "mixed queries support frontmost identity and coordinates"
                )
            original = result.view_snapshot_id_for_panel(request.panel_id)
            revision = self.scene_revision(scene.id)
            view_id = f"view:mixed:{revision}:{original}"
            layout_snapshot_id = f"layout:mixed:{revision}:{layout_snapshot_id}"
            if request.layout_snapshot_id not in (
                None,
                layout_snapshot_id,
            ) or request.view_snapshot_id not in (None, view_id):
                return QueryResult(
                    request.id,
                    QueryStatus.STALE,
                    False,
                    request.coordinate,
                    diagnostic="mixed frame changed",
                    layout_snapshot_id=layout_snapshot_id,
                    view_snapshot_id=view_id,
                )
            effective_request = replace(
                effective_request, view_snapshot_id=view_id, layout_snapshot_id=layout_snapshot_id
            )

        def mixed_eligible(visual: Any) -> bool:
            return (
                mixed_panel
                and isinstance(visual, (PathVisual, PrimitiveVisual))
                and visual.positions.shape[1] == 2
                and visual.coordinate_space is CoordinateSpace.DATA
                and visual.transform is None
                and (
                    isinstance(visual, PathVisual)
                    or visual.topology is PrimitiveTopology.TRIANGLE_LIST
                )
            )

        def queryable(visual: Any) -> bool:
            if isinstance(visual, (PathVisual, PrimitiveVisual)) and mixed_eligible(visual):
                return True
            return isinstance(visual, _QUERYABLE_VISUAL_TYPES) or (
                scalar_request
                and (
                    isinstance(visual, PathVisual)
                    or (
                        isinstance(visual, PrimitiveVisual)
                        and visual.topology is PrimitiveTopology.TRIANGLE_LIST
                        and visual.transform is None
                        and visual.coordinate_space is CoordinateSpace.DATA
                    )
                )
                and visual.color_encoding is not None
                and visual.positions.shape[1] == 2
            )

        if effective_request.scope in (QueryScope.DATA, QueryScope.ALL_RENDERED):
            unsupported = tuple(
                type(visual).__name__
                for visual in scene.visuals_for_panel(request.panel_id)
                if not queryable(visual)
            )
            if unsupported:
                return unsupported_query_result(
                    effective_request,
                    "Matplotlib public query does not support rendered visual "
                    f"families: {unsupported}",
                )

        point_only = all(
            isinstance(visual, (PointVisual, MarkerVisual))
            for visual in scene.visuals_for_panel(request.panel_id)
        )
        # Native point and marker footprints cover both coordinate spaces. Keep the global
        # capability conservative for mixed scenes using standalone evaluators.
        decision_request = (
            replace(effective_request, requested_extension_payload_kinds=())
            if scalar_request
            else effective_request
        )
        if (
            (
                point_only
                or (
                    mixed_panel
                    and all(mixed_eligible(v) for v in scene.visuals_for_panel(request.panel_id))
                )
            )
            and effective_request.scope is QueryScope.DATA
            and not effective_request.requested_extension_payload_kinds
        ):
            decision_request = replace(
                effective_request, scope=QueryScope.DATA, coordinate_space=QueryCoordinateSpace.DATA
            )
        decision = self.capabilities.adapt_query_request(decision_request)
        if decision.outcome is not AdaptationOutcome.ACCEPT:
            return unsupported_query_result(
                effective_request,
                decision.diagnostic or "Matplotlib query request is unsupported",
            )

        from ._mixed_query import mixed_query

        query_axes = result.axes_for_panel(request.panel_id)
        entries = tuple(
            QueryVisualEntry(
                # ARCH-AXES-2: twin-bound positions are evaluated in the primary domain.
                lower_query_visual(query_axes, visual),
                z_order=scene.attachment_for_visual(visual.id).z_order,
                native_query=(
                    native_point_query(
                        scene,
                        result,
                        visual,
                        active_view if isinstance(active_view, View2D) else None,
                    )
                    if isinstance(visual, PointVisual)
                    else native_marker_query(
                        scene,
                        result,
                        lower_query_visual(query_axes, visual),
                        active_view if isinstance(active_view, View2D) else None,
                    )
                    if isinstance(visual, MarkerVisual)
                    else mixed_query(scene, result, visual)
                    if isinstance(visual, (PathVisual, PrimitiveVisual)) and mixed_eligible(visual)
                    else scalar_path_query(scene, result, visual)
                    if isinstance(visual, PathVisual)
                    else scalar_triangle_query(
                        scene, result, lower_query_visual(query_axes, visual)
                    )
                    if isinstance(visual, PrimitiveVisual)
                    else None
                ),
            )
            for visual in scene.visuals_for_panel(request.panel_id)
            if queryable(visual)
        )
        if effective_request.scope is QueryScope.DATA:
            data_result = query_visuals(
                effective_request,
                entries,
                panel_bounds=(
                    panel_bounds
                    if effective_request.coordinate_space is QueryCoordinateSpace.PANEL
                    else None
                ),
                color_scales={item.id: item for item in scene.color_scales},
                view=active_view if isinstance(active_view, View2D) else None,
                transform_resources={item.id: item for item in scene.transforms},
            )
            if (
                scalar_request
                and data_result.status is QueryStatus.HIT
                and (
                    data_result.extension_payload_kind
                    not in effective_request.requested_extension_payload_kinds
                )
            ):
                return unsupported_query_result(
                    request, "requested scalar query revision unavailable for hit"
                )
            if isinstance(data_result.extension_payload, ScalarColorQueryV2):
                payload = replace(
                    data_result.extension_payload, scene_revision=self.scene_revision(scene.id)
                )
                data_result = replace(data_result, hits=(), extension_payload=payload)
            return source_item_ids(scene, query_result_in_domain_units(query_axes, data_result))
        if effective_request.scope is QueryScope.GUIDES:
            return query_resolved_layout_guides(effective_request, panel_layout)
        scoped_result = query_scoped_scene(
            effective_request,
            visual_entries=entries,
            view=active_view if isinstance(active_view, View2D) else None,
            layout_snapshot=panel_layout,
            panel_bounds=(
                panel_bounds
                if effective_request.coordinate_space is QueryCoordinateSpace.PANEL
                else None
            ),
        )
        return source_item_ids(scene, query_result_in_domain_units(query_axes, scoped_result))

    def _query_target(self, scene_id: str | None) -> tuple[Scene, MatplotlibProtocolRenderResult]:
        target = self._latest_scene_id if scene_id is None else scene_id
        if target in self._held_layer_scenes:
            raise FrameHeldError(
                "figure layer update failed; close or render a new scene before use"
            )
        if target is None:
            raise RuntimeError("query() requires a rendered scene")
        try:
            return self._scene_results[target]
        except KeyError as exc:
            raise RuntimeError(
                f"query() scene {target!r} has not been rendered by this session"
            ) from exc

    def frame_update_stats(self, *, scene_id: str | None = None) -> dict[str, int]:
        """Submitted logical operation counts for the current render epoch."""
        self._require_open()
        scene, _ = self._query_target(scene_id)
        return dict(self._frame_coordinators[scene.id].traffic)

    def capture(self, *, scene_id: str | None = None) -> bytes:
        """Read back one accepted frame, including PNG encoding; not presentation."""
        self._require_open()
        if get_ident() != self._host_owner:
            raise RuntimeError("capture requires the owning GUI thread")
        from io import BytesIO

        scene, result = self._query_target(scene_id)
        if getattr(self, "_track_proof", None) is not None:
            from ._plot_tracks import verified_capture

            self._track_active = True
            try:
                return verified_capture(scene, result, self._track_proof)
            finally:
                self._track_active = False
        output = BytesIO()
        from matplotlib import rc_context

        with rc_context({"savefig.bbox": None}):
            result.figure.savefig(
                output,
                format="png",
                dpi=result.figure.dpi,
                transparent=False,
                facecolor=result.figure.get_facecolor(),
            )
        return output.getvalue()

    def show(self, *, scene_id: str | None = None) -> MatplotlibProtocolRenderResult:
        """Show an existing GUI-capable presentation without rebuilding data."""
        self._require_open()
        if get_ident() != self._host_owner:
            raise RuntimeError("hosted operations require the owning GUI thread")
        scene, result = self._query_target(scene_id)
        if scene.figure_layers and not self._frame_coordinators[scene.id].has_preparer:
            raise ValueError("hosted figure layers require a coordinated frame preparer")
        manager = result.figure.canvas.manager
        if manager is None:
            raise ValueError("show requires a GUI-capable presentation; create it with display")
        manager.show()
        return result

    def process_events(self) -> bool:
        """Process pending GUI events without entering pyplot's global event loop."""
        self._require_open()
        if get_ident() != self._host_owner:
            raise RuntimeError("hosted operations require the owning GUI thread")
        from matplotlib._pylab_helpers import Gcf

        active = False
        for result in tuple(self._results):
            manager = result.figure.canvas.manager
            if manager is not None and manager in Gcf.get_all_fig_managers():
                result.figure.canvas.flush_events()
                active = manager in Gcf.get_all_fig_managers() or active
        if any(c.state == "held" for c in self._frame_coordinators.values()):
            raise FrameHeldError("frame presentation is held")
        return active

    def run(self) -> None:
        self._require_open()
        if any(
            scene.figure_layers
            and (
                not self._frame_coordinators[scene.id].has_preparer
                or result.figure.canvas.manager is None
            )
            for scene, result in self._scene_results.values()
        ):
            raise ValueError("figure layers v1 are offscreen-only until coordinated frame updates")
        import matplotlib.pyplot as plt

        plt.show()

    def close(self) -> None:
        if getattr(self, "_track_active", False):
            raise RuntimeError("session is busy committing a plot track frame")
        if self._closed:
            return
        if any(c.state in ("preparing", "committing") for c in self._frame_coordinators.values()):
            raise RuntimeError("cannot close during a frame transaction")
        for coordinator in self._frame_coordinators.values():
            coordinator.close()
        import matplotlib.pyplot as plt

        for binding in self._view2d_bindings.values():
            binding.close()
        for binding3d in self._view3d_bindings.values():
            binding3d.close()
        for result in self._results:
            if getattr(self, "_track_proof", None) is not None:
                from ._plot_tracks import retire

                self._track_active = True
                try:
                    retire(self, result)
                finally:
                    self._track_active = False
            if result.figure_layer_images:
                result.figure.clear()
                object.__setattr__(result, "figure_layer_images", ())
            plt.close(result.figure)
        self._closed = True

    def __enter__(self) -> "MatplotlibSession":
        self._require_open()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()


def _link_view2d_axes(result: Any, scene: Scene) -> None:
    """Keep GSP-SCENE-021 linked ranges equal through Matplotlib limit callbacks.

    Tickers are not shared (unlike ``Axes.sharex``), so each axes keeps its own
    explicit ticks and tick-label visibility; only the linked range propagates.
    """
    views = {view.id: view for view in scene.views2d}
    for link in scene.view2d_links:
        group = [result.axes_for_panel(views[view_id].panel_id) for view_id in link.view_ids]
        name = "xlim_changed" if link.range_field == "x_range" else "ylim_changed"
        busy = [False]

        def propagate(
            changed: Any, group: list[Any] = group, busy: list[bool] = busy, name: str = name
        ) -> None:
            if busy[0]:
                return
            busy[0] = True
            try:
                for axes in group:
                    if axes is changed:
                        continue
                    if name == "xlim_changed":
                        axes.set_xlim(changed.get_xlim())
                    else:
                        axes.set_ylim(changed.get_ylim())
            finally:
                busy[0] = False

        for axes in group:
            axes.callbacks.connect(name, propagate)
