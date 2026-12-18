"""Matplotlib reference rendering for formal protocol visual models."""

from __future__ import annotations

from gsp.zoom_scale import diameter_scale

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
import math
from typing import Any, Literal, TypedDict, cast

import matplotlib.artist
import matplotlib.axes
import matplotlib.colorbar
import matplotlib.collections
import matplotlib.cm
import matplotlib.colors
import matplotlib.image
import matplotlib.markers
import matplotlib.path
import matplotlib.patches
import matplotlib.text
import matplotlib.transforms
import matplotlib.figure
import numpy as np
import numpy.typing as npt

from ._axes2 import install_axes2, render_extra_guides, to_primary_positions
from ._polar_guides import draw_polar_guide, lift_titles_above_polar_guide, reserve_polar_guide
from ._xform import (
    apply_projected_clip,
    configure_projected_axes,
    install_xform,
    render_projected_image,
    xform_plan,
)
from ._sphere_reference import SphereReferenceCollection

from gsp.frames import FrameSubscription

from gsp_matplotlib._text_markup import text_kwargs
from gsp.protocol import (
    AffineTransform2DResource,
    AxisGuide,
    CanvasMetricsSource,
    CanvasSize,
    ColorScale,
    ColorbarGuide,
    ContourBands,
    ColorbarOrientation,
    ColorbarPlacement,
    ColorbarTitleDirection,
    ExplicitPanelLayoutV1,
    LogicalPixelRect,
    NormalizedRenderTargetRect,
    PanelLayoutIntent,
    PanelPlacement,
    PanelTextGuide,
    PixelOrigin,
    ResolvedCanvas,
    ResolvedLayoutSnapshot,
    RenderTarget,
    TransformDiagnosticCode,
    View2D,
    View3D,
    fixed_aspect_plot_rect,
    fixed_aspect_view_limits,
    View3DDiagnosticCode,
    View3DProjectionSnapshot,
    project_view3d_data_point,
    quantize_logical_rect,
    resolve_view3d_projection_snapshot,
    resolve_panel_layout_intent,
    validate_mesh_visual_flat_lambert,
)
from gsp_matplotlib.guides import (
    label_loc,
    matplotlib_dashes,
    render_axis_guides,
    render_panel_text_guides,
    unscaled_dashes,
)
from gsp_matplotlib.layout import resolve_matplotlib_layout_snapshot
from gsp.protocol import SurfaceQuadVisual, StockMarkerBatchV1
from gsp.protocol.visuals import (
    CoordinateSpace,
    DepthMode,
    FontRole,
    ImageInterpolation,
    ImageVisual,
    MeshColorMode,
    MeshShading,
    MeshVisual,
    MarkerShape,
    MarkerVisual,
    PathVisual,
    PixelVisual,
    PointVisual,
    PrimitiveTopology,
    PrimitiveVisual,
    SegmentVisual,
    SphereVisual,
    SphereShading,
    StrokeCap,
    StrokeJoin,
    TextAnchorX,
    TextAnchorY,
    TextVisual,
    VectorCap,
    VectorVisual,
)
from gsp_matplotlib.color_mapping import (
    listed_colormap_for_scale,
    listed_with_extremes,
    unit_rgba,
    map_scalar_values,
    resolve_color_scale,
)
from gsp_matplotlib.transforms import (
    apply_view2d_scales,
    plot_ndc_to_axes_fraction,
    transformed_positions,
)


_MARKER_SHAPES_MPL = {
    MarkerShape.DISC: "o",
    MarkerShape.SQUARE: "s",
    MarkerShape.TRIANGLE: "^",
}

# Datoviz draws CROSS as a filled plus with finite arm width, not a stroke-only
# line cross.  Arm width is a fraction of the marker diameter, matching Datoviz
# marker.frag shape 4: min(sdBox(p, vec2(0.28, 1)), sdBox(p, vec2(1, 0.28))) on a
# [-1, 1] marker square, i.e. full arm width 0.56 / 2 = 0.28 of the diameter.
_CROSS_ARM_FRACTION = 0.28


def _filled_cross_path() -> matplotlib.path.Path:
    h = 0.5
    t = _CROSS_ARM_FRACTION / 2.0
    vertices = [
        (-t, -h),
        (t, -h),
        (t, -t),
        (h, -t),
        (h, t),
        (t, t),
        (t, h),
        (-t, h),
        (-t, t),
        (-h, t),
        (-h, -t),
        (-t, -t),
        (-t, -h),
    ]
    codes = [matplotlib.path.Path.MOVETO] + [matplotlib.path.Path.LINETO] * 11
    codes.append(matplotlib.path.Path.CLOSEPOLY)
    return matplotlib.path.Path(np.asarray(vertices, dtype=np.float32), codes)


# Closed, so a stroke joins at the top tip instead of leaving open butt ends.
_DIAMOND_PATH = matplotlib.path.Path(
    np.array([[0.0, 0.5], [0.5, 0.0], [0.0, -0.5], [-0.5, 0.0], [0.0, 0.5]], dtype=np.float32),
    closed=True,
)

_THIN_DIAMOND_PATH = _DIAMOND_PATH.transformed(matplotlib.transforms.Affine2D().scale(0.6, 1.0))

_STROKE_CAPS_MPL = {
    StrokeCap.BUTT: "butt",
    StrokeCap.ROUND: "round",
    StrokeCap.SQUARE: "projecting",
}

_STROKE_JOINS_MPL = {
    StrokeJoin.MITER: "miter",
    StrokeJoin.ROUND: "round",
    StrokeJoin.BEVEL: "bevel",
}


_FONT_FAMILIES_MPL = {
    FontRole.SANS: "sans-serif",
    FontRole.SERIF: "serif",
    FontRole.MONOSPACE: "monospace",
}

_TEXT_ANCHOR_X_MPL = {
    TextAnchorX.LEFT: "left",
    TextAnchorX.CENTER: "center",
    TextAnchorX.RIGHT: "right",
}

_TEXT_ANCHOR_Y_MPL = {
    TextAnchorY.BASELINE: "baseline",
    TextAnchorY.TOP: "top",
    TextAnchorY.CENTER: "center",
    TextAnchorY.BOTTOM: "bottom",
}


ProtocolVisual = (
    PointVisual
    | PixelVisual
    | SphereVisual
    | VectorVisual
    | PrimitiveVisual
    | MarkerVisual
    | SegmentVisual
    | PathVisual
    | MeshVisual
    | SurfaceQuadVisual
    | StockMarkerBatchV1
    | ImageVisual
    | TextVisual
)


@dataclass(frozen=True, slots=True)
class MatplotlibProtocolRenderResult:
    """Matplotlib protocol render result with resolved layout identity."""

    figure: matplotlib.figure.Figure
    axes: matplotlib.axes.Axes
    layout_snapshot: ResolvedLayoutSnapshot
    resolved_canvas: ResolvedCanvas
    view_snapshot_id: str | None = None
    view3d_projection_snapshot: View3DProjectionSnapshot | None = None
    layout_was_consumed: bool = False
    panel_axes: tuple[tuple[str, matplotlib.axes.Axes], ...] = ()
    panel_view_snapshot_ids: tuple[tuple[str, str | None], ...] = ()
    panel_view3d_projection_snapshots: tuple[tuple[str, View3DProjectionSnapshot | None], ...] = ()

    figure_layer_images: tuple[tuple[str, matplotlib.image.FigureImage], ...] = ()
    frame_resize_callback_id: int | None = None
    frame_subscription: FrameSubscription | None = None

    @property
    def layout_snapshot_id(self) -> str:
        """Return the resolved layout snapshot id used by this render result."""
        return self.layout_snapshot.snapshot_id

    def axes_for_panel(self, panel_id: str) -> matplotlib.axes.Axes:
        """Return the native axes for one exact scene panel identity."""
        matches = tuple(axes for candidate, axes in self.panel_axes if candidate == panel_id)
        if len(matches) != 1:
            raise KeyError(panel_id)
        return matches[0]

    def view_snapshot_id_for_panel(self, panel_id: str) -> str | None:
        """Return the current view snapshot identity for one rendered panel."""
        matches = tuple(
            snapshot_id
            for candidate, snapshot_id in self.panel_view_snapshot_ids
            if candidate == panel_id
        )
        if len(matches) != 1:
            raise KeyError(panel_id)
        return matches[0]

    def view3d_projection_snapshot_for_panel(
        self, panel_id: str
    ) -> View3DProjectionSnapshot | None:
        """Return the resolved View3D projection for one exact panel."""
        matches = tuple(
            snapshot
            for candidate, snapshot in self.panel_view3d_projection_snapshots
            if candidate == panel_id
        )
        if len(matches) != 1:
            raise KeyError(panel_id)
        return matches[0]


def render_protocol_scene_with_layout(
    *,
    visuals: Iterable[ProtocolVisual],
    view: View2D | None = None,
    view3d: View3D | None = None,
    axis_guides: Iterable[AxisGuide] = (),
    panel_text_guides: Iterable[PanelTextGuide] = (),
    colorbar_guides: Iterable[ColorbarGuide] = (),
    contour_bands: Mapping[str, ContourBands] | None = None,
    color_scales: Mapping[str, ColorScale] | None = None,
    transform_resources: Mapping[str, AffineTransform2DResource] | None = None,
    snapshot_id: str = "layout:matplotlib",
    figure: matplotlib.figure.Figure | None = None,
    axes: matplotlib.axes.Axes | None = None,
    canvas_size: CanvasSize | None = None,
    output_dpi: float | None = None,
    device_scale: float = 1.0,
    view_snapshot_id: str | None = None,
    layout_snapshot: ResolvedLayoutSnapshot | None = None,
    panel_id: str = "panel:default",
    panel_layout: PanelLayoutIntent | None = None,
    visual_z_orders: Mapping[str, int] | None = None,
    depth_order: str = "legacy",
    decorations_owned_by_layers: bool = False,
    panel_clip_visual_ids: frozenset[str] = frozenset(),
    axes2_plan: Any = None,
    xform_plan: Any = None,
) -> MatplotlibProtocolRenderResult:
    """Render a scene, closing only internally allocated figures on failure."""
    _validate_depth_order(depth_order)
    owns_figure = figure is None and axes is None
    if owns_figure:
        import matplotlib.pyplot as plt

        figure = plt.figure()
    try:
        return _render_protocol_scene_with_layout(
            visuals=visuals,
            view=view,
            view3d=view3d,
            axis_guides=axis_guides,
            panel_text_guides=panel_text_guides,
            colorbar_guides=colorbar_guides,
            contour_bands=contour_bands,
            color_scales=color_scales,
            transform_resources=transform_resources,
            snapshot_id=snapshot_id,
            figure=figure,
            axes=axes,
            canvas_size=canvas_size,
            output_dpi=output_dpi,
            device_scale=device_scale,
            view_snapshot_id=view_snapshot_id,
            layout_snapshot=layout_snapshot,
            panel_id=panel_id,
            panel_layout=panel_layout,
            visual_z_orders=visual_z_orders,
            depth_order=depth_order,
            decorations_owned_by_layers=decorations_owned_by_layers,
            panel_clip_visual_ids=panel_clip_visual_ids,
            axes2_plan=axes2_plan,
            xform_plan=xform_plan,
        )
    except BaseException:
        if owns_figure:
            plt.close(figure)
        raise


def _render_protocol_scene_with_layout(
    *,
    visuals: Iterable[ProtocolVisual],
    view: View2D | None = None,
    view3d: View3D | None = None,
    axis_guides: Iterable[AxisGuide] = (),
    panel_text_guides: Iterable[PanelTextGuide] = (),
    colorbar_guides: Iterable[ColorbarGuide] = (),
    contour_bands: Mapping[str, ContourBands] | None = None,
    color_scales: Mapping[str, ColorScale] | None = None,
    transform_resources: Mapping[str, AffineTransform2DResource] | None = None,
    snapshot_id: str = "layout:matplotlib",
    figure: matplotlib.figure.Figure | None = None,
    axes: matplotlib.axes.Axes | None = None,
    canvas_size: CanvasSize | None = None,
    output_dpi: float | None = None,
    device_scale: float = 1.0,
    view_snapshot_id: str | None = None,
    layout_snapshot: ResolvedLayoutSnapshot | None = None,
    panel_id: str = "panel:default",
    panel_layout: PanelLayoutIntent | None = None,
    visual_z_orders: Mapping[str, int] | None = None,
    depth_order: str = "legacy",
    decorations_owned_by_layers: bool = False,
    panel_clip_visual_ids: frozenset[str] = frozenset(),
    axes2_plan: Any = None,
    xform_plan: Any = None,
) -> MatplotlibProtocolRenderResult:
    """Render a protocol scene and report the resolved layout snapshot used."""
    _validate_depth_order(depth_order)
    axis_guide_tuple = tuple(axis_guides)
    panel_text_guide_tuple = tuple(panel_text_guides)
    colorbar_guide_tuple = tuple(colorbar_guides)
    if (
        view is not None
        and view.constrains_plot_box
        and (layout_snapshot is not None or decorations_owned_by_layers)
    ):
        raise ValueError(
            f"{TransformDiagnosticCode.VIEW2D_ASPECT_UNSUPPORTED.value}: fixed-aspect View2D "
            "requires adapter-resolved layout (not consumed layout or figure layers)"
        )
    if layout_snapshot is not None:
        _validate_consumed_layout_view(layout_snapshot, view=view, view3d=view3d)
        _validate_consumed_layout_inputs(
            layout_snapshot,
            canvas_size=canvas_size,
            axis_guides=axis_guide_tuple,
            panel_text_guides=panel_text_guide_tuple,
            colorbar_guides=colorbar_guide_tuple,
        )
        canvas_size = _consumed_canvas_size(layout_snapshot)
        device_scale = layout_snapshot.render_target.device_scale
    if axes is None:
        import matplotlib.pyplot as plt

        if figure is None:
            figure = plt.figure()
            resolved_canvas = _configure_matplotlib_canvas(
                figure,
                canvas_size=canvas_size,
                output_dpi=output_dpi,
                device_scale=device_scale,
            )
            axes = figure.add_subplot()
        else:
            resolved_canvas = _configure_matplotlib_canvas(
                figure,
                canvas_size=canvas_size,
                output_dpi=output_dpi,
                device_scale=device_scale,
            )
            axes = figure.add_subplot()
    elif figure is None:
        figure = cast(matplotlib.figure.Figure, axes.figure)
        resolved_canvas = _configure_matplotlib_canvas(
            figure,
            canvas_size=canvas_size,
            output_dpi=output_dpi,
            device_scale=device_scale,
        )
    else:
        resolved_canvas = _configure_matplotlib_canvas(
            figure,
            canvas_size=canvas_size,
            output_dpi=output_dpi,
            device_scale=device_scale,
        )

    if layout_snapshot is not None:
        _place_axes_at_consumed_plot_rect(figure, axes, layout_snapshot)
        resolved_panel_rect = layout_snapshot.only_panel().panel_rect_px
    else:
        target = RenderTarget(
            logical_width_px=resolved_canvas.canvas_width_px,
            logical_height_px=resolved_canvas.canvas_height_px,
            device_scale=resolved_canvas.framebuffer_per_canvas_px,
            dpi=resolved_canvas.output_dpi,
            pixel_origin=PixelOrigin.TOP_LEFT,
            query_coordinate_space="plot",
        )
        if panel_layout is None:
            panel_layout = ExplicitPanelLayoutV1(
                placements=(
                    PanelPlacement(
                        panel_id=panel_id,
                        allocation_rect=NormalizedRenderTargetRect(0.0, 0.0, 1.0, 1.0),
                    ),
                )
            )
        resolved_panels = resolve_panel_layout_intent(panel_layout, target)
        matching_panels = tuple(panel for panel in resolved_panels if panel.panel_id == panel_id)
        if len(matching_panels) != 1:
            raise ValueError("panel_layout must resolve the rendered panel exactly once")
        resolved_panel_rect = matching_panels[0].panel_rect_px
        if decorations_owned_by_layers or view3d is not None:
            # GSP-VIEW-010: a View3D draws DATA in its allocated panel, less any panel
            # guide room, as native adapters do. Matplotlib's default 2D subplot margins
            # are not part of the scene.
            axes.set_position(
                (
                    resolved_panel_rect.x / target.logical_width_px,
                    1
                    - (resolved_panel_rect.y + resolved_panel_rect.height)
                    / target.logical_height_px,
                    resolved_panel_rect.width / target.logical_width_px,
                    resolved_panel_rect.height / target.logical_height_px,
                )
            )
        else:
            _place_native_axes_inside_resolved_panel(axes, resolved_panel_rect, target)
            if isinstance(panel_layout, ExplicitPanelLayoutV1):
                for grid in panel_layout.aligned_grids:
                    margins = grid.min_plot_margins
                    if margins is None or not any(cell.panel_id == panel_id for cell in grid.cells):
                        continue
                    plot_box = axes.get_position(original=True)
                    left = max(plot_box.x0, margins.left)
                    bottom = max(plot_box.y0, margins.bottom)
                    width = min(plot_box.x1, 1 - margins.right) - left
                    height = min(plot_box.y1, 1 - margins.top) - bottom
                    if min(width, height) <= 0:
                        raise ValueError("script-set margins leave no room for the plot")
                    axes.set_position((left, bottom, width, height))

    color_scale_map = color_scales if color_scales is not None else {}
    visuals = tuple(visuals)
    panel_clipped = {v.id for v in visuals if v.id in panel_clip_visual_ids}
    if panel_clipped and (layout_snapshot is not None or decorations_owned_by_layers):
        raise ValueError("PANEL clip scope requires adapter-resolved layout (GSP-SCENE-026)")
    # ARCH-AXES-2: twin-bound DATA positions lower through the installed plan.
    install_axes2(axes, axes2_plan)
    # A View3D projects DATA with the aspect of its final plot rectangle, so its panel
    # guides (title, colorbar) take their room inside the panel before any projection.
    view3d_guides_first = (
        view3d is not None and layout_snapshot is None and not decorations_owned_by_layers
    )
    colorbars: list[tuple[ColorbarGuide, matplotlib.axes.Axes]] = []
    if view3d_guides_first:
        if not axis_guide_tuple:
            axes.set_axis_off()
        render_panel_text_guides(axes, panel_text_guide_tuple)
        colorbars = [
            (
                guide,
                render_colorbar_guide(
                    axes,
                    guide,
                    color_scales=color_scale_map,
                    bands=_guide_bands(contour_bands, guide),
                ).ax,
            )
            for guide in colorbar_guide_tuple
        ]
        # No outer padding: only the sides a guide actually needs leave the allocation.
        _fit_guides_inside_panel(axes, colorbars, resolved_panel_rect, target, pad_px=0.0)
        _snap_axes_to_logical_pixels(axes, colorbars, target)
    # ARCH-XFORM-1: DATA artists of a projected view carry the projection transform.
    install_xform(axes, xform_plan)
    rendered = _render_protocol_panel_visuals(
        axes,
        visuals,
        view=view,
        view3d=view3d,
        color_scales=color_scale_map,
        transform_resources=transform_resources,
        visual_z_orders=visual_z_orders,
        depth_order=depth_order,
        panel_clipped=panel_clipped,
    )
    if panel_clipped:
        # GSP-SCENE-026: clip panel-scoped text to the resolved panel rectangle.
        from matplotlib.transforms import Bbox, TransformedBbox

        width = float(resolved_canvas.canvas_width_px)
        height = float(resolved_canvas.canvas_height_px)
        rect = resolved_panel_rect
        box = TransformedBbox(
            Bbox.from_bounds(
                rect.x / width,
                1.0 - (rect.y + rect.height) / height,
                rect.width / width,
                rect.height / height,
            ),
            axes.figure.transFigure,
        )
        for artist in rendered:
            if getattr(artist, "_gsp_panel_clip", False):
                artist.set_clip_path(None)
                artist.set_clip_box(box)
                artist.set_clip_on(True)

    if view is not None and xform_plan is not None:
        # ARCH-XFORM-1: tight projected box, no Cartesian (or automatic polar) decorations.
        configure_projected_axes(axes, view)
    elif view is not None:
        # GSP-SCENE-029: Matplotlib's own scales, set before the DATA limits.
        apply_view2d_scales(axes, view)
        axes.set_xlim(view.x_range)
        axes.set_ylim(view.y_range)
        axes.set_aspect("auto")
        if view.plot_background_rgba is not None:
            # GSP-VIEW-013: the axes face; the scene background does not replace it.
            axes.set_facecolor(view.plot_background_rgba)
            setattr(axes, "_gsp_plot_face", True)
        render_axis_guides(axes, view, axis_guide_tuple)
        render_extra_guides(axes, view)
    elif view3d is not None and not axis_guide_tuple:
        # View3D has no implicit semantic axes.  Keep panel text guides, but do
        # not leak Matplotlib's default 2D frame into the rendered scene.
        axes.set_axis_off()
    if not view3d_guides_first:
        render_panel_text_guides(axes, panel_text_guide_tuple)
        if layout_snapshot is not None:
            _place_consumed_title_artists(figure, axes, panel_text_guide_tuple, layout_snapshot)
        colorbars = [
            (
                guide,
                render_colorbar_guide(
                    axes,
                    guide,
                    color_scales=color_scale_map,
                    bands=_guide_bands(contour_bands, guide),
                ).ax,
            )
            for guide in colorbar_guide_tuple
        ]

    if decorations_owned_by_layers:
        if axis_guide_tuple or panel_text_guide_tuple or colorbar_guide_tuple or view3d is not None:
            raise ValueError("figure layers require 2D panels without semantic guides")
        axes.set_axis_off()
        axes.patch.set_visible(False)
    if layout_snapshot is None:
        if not decorations_owned_by_layers and not view3d_guides_first:
            _fit_guides_inside_panel(axes, colorbars, resolved_panel_rect, target)
            polar_guide = xform_plan.polar_guide if xform_plan is not None else None
            if view is not None and polar_guide is not None:
                # ARCH-POLAR-1 P6: measured-label reserve before the tight sector fit.
                reserve_polar_guide(axes, view, polar_guide, target)
            if view is not None and view.constrains_plot_box:
                view = _apply_fixed_aspect(axes, view, axis_guide_tuple, colorbars, target)
            if view is not None and polar_guide is not None:
                polar_layout = draw_polar_guide(axes, view, polar_guide, target)
                # The title keeps its pad above the guide labels, not above the plot box.
                lift_titles_above_polar_guide(axes, polar_layout)
        snapshot = resolve_matplotlib_layout_snapshot(
            figure,
            axes,
            snapshot_id=snapshot_id,
            panel_id=panel_id,
            view=view,
            view3d=view3d,
            axis_guides=axis_guide_tuple,
            panel_text_guides=panel_text_guide_tuple,
            device_scale=device_scale,
            panel_rect_px=resolved_panel_rect,
        )
    else:
        # Draw after the final artist placement, but retain the consumed snapshot
        # as the authoritative render/query geometry and identity.
        figure.canvas.draw()
        _assert_consumed_plot_rect_unchanged(axes, layout_snapshot)
        snapshot = layout_snapshot
    projection_snapshot = (
        resolve_view3d_projection_snapshot(view3d, layout_snapshot=snapshot)
        if view3d is not None
        else None
    )
    return MatplotlibProtocolRenderResult(
        figure,
        axes,
        snapshot,
        resolved_canvas,
        view_snapshot_id=(
            projection_snapshot.view_projection_snapshot_id
            if projection_snapshot is not None
            else view_snapshot_id
        ),
        view3d_projection_snapshot=projection_snapshot,
        layout_was_consumed=layout_snapshot is not None,
        panel_axes=((panel_id, axes),),
        panel_view_snapshot_ids=(
            (
                panel_id,
                (
                    projection_snapshot.view_projection_snapshot_id
                    if projection_snapshot is not None
                    else view_snapshot_id
                ),
            ),
        ),
        panel_view3d_projection_snapshots=((panel_id, projection_snapshot),),
    )


def _validate_consumed_layout_view(
    snapshot: ResolvedLayoutSnapshot,
    *,
    view: View2D | None,
    view3d: View3D | None,
) -> None:
    if not isinstance(snapshot, ResolvedLayoutSnapshot):
        raise TypeError("layout_snapshot must be a ResolvedLayoutSnapshot")
    active_view = view if view is not None else view3d
    if active_view is not None and snapshot.only_panel().view_id != active_view.id:
        raise ValueError("layout_snapshot view_id does not match the rendered view")


def _consumed_canvas_size(snapshot: ResolvedLayoutSnapshot) -> CanvasSize:
    target = snapshot.render_target
    width = target.logical_width_px
    height = target.logical_height_px
    if not float(width).is_integer() or not float(height).is_integer():
        raise ValueError(
            "Matplotlib layout consumption requires integer logical render-target dimensions"
        )
    return replace(
        CanvasSize.host_logical_px(int(width), int(height)),
        requested_device_scale=target.device_scale,
        reference_dpi=target.dpi / target.device_scale if target.dpi is not None else 96.0,
    )


def _validate_consumed_layout_inputs(
    snapshot: ResolvedLayoutSnapshot,
    *,
    canvas_size: CanvasSize | None,
    axis_guides: tuple[AxisGuide, ...],
    panel_text_guides: tuple[PanelTextGuide, ...],
    colorbar_guides: tuple[ColorbarGuide, ...],
) -> None:
    target = snapshot.render_target
    if canvas_size is not None:
        resolved = canvas_size.resolve(
            output_dpi=canvas_size.reference_dpi * target.device_scale,
            device_scale=target.device_scale,
        )
        if (
            resolved.canvas_width_px != target.logical_width_px
            or resolved.canvas_height_px != target.logical_height_px
            or resolved.framebuffer_width != target.framebuffer_width_px
            or resolved.framebuffer_height != target.framebuffer_height_px
        ):
            raise ValueError("canvas_size does not resolve to the consumed layout render target")
    if colorbar_guides:
        raise ValueError(
            "consumed Matplotlib layout does not support native ColorbarGuide rendering"
        )
    if any(guide.view_id != snapshot.only_panel().view_id for guide in axis_guides):
        raise ValueError("supplied AxisGuide view_id must match the consumed layout view_id")
    if any(not g.tick_marks_visible or not g.tick_labels_visible for g in axis_guides):
        raise ValueError("consumed Matplotlib layout does not support hidden tick marks or labels")
    if any(g.tick_label_rotation_rad for g in axis_guides):
        raise ValueError("consumed Matplotlib layout does not support rotated tick labels")
    title_guides = tuple(guide for guide in panel_text_guides if guide.role.value == "title")
    if len(title_guides) != len(panel_text_guides) or len(title_guides) > 1:
        raise ValueError("consumed Matplotlib layout supports at most one title PanelTextGuide")
    title_box_ids = {box.guide_id for box in snapshot.only_panel().title_boxes}
    if title_guides and title_guides[0].id not in title_box_ids:
        raise ValueError("supplied title guide requires matching resolved title geometry")


def _place_axes_at_consumed_plot_rect(
    figure: matplotlib.figure.Figure,
    axes: matplotlib.axes.Axes,
    snapshot: ResolvedLayoutSnapshot,
) -> None:
    target = snapshot.render_target
    plot = snapshot.only_panel().plot_rect_px
    left = plot.x / target.logical_width_px
    bottom = (
        1.0 - (plot.y + plot.height) / target.logical_height_px
        if target.pixel_origin is PixelOrigin.TOP_LEFT
        else plot.y / target.logical_height_px
    )
    axes.set_position(
        (
            left,
            bottom,
            plot.width / target.logical_width_px,
            plot.height / target.logical_height_px,
        ),
        which="both",
    )


def _assert_consumed_plot_rect_unchanged(
    axes: matplotlib.axes.Axes,
    snapshot: ResolvedLayoutSnapshot,
) -> None:
    """Fail closed if a native artist reclaims consumed plot geometry."""
    target = snapshot.render_target
    plot = snapshot.only_panel().plot_rect_px
    expected_left = plot.x / target.logical_width_px
    expected_bottom = (
        1.0 - (plot.y + plot.height) / target.logical_height_px
        if target.pixel_origin is PixelOrigin.TOP_LEFT
        else plot.y / target.logical_height_px
    )
    expected = (
        expected_left,
        expected_bottom,
        plot.width / target.logical_width_px,
        plot.height / target.logical_height_px,
    )
    observed = tuple(float(value) for value in axes.get_position().bounds)
    if not all(
        math.isclose(actual, wanted, rel_tol=0.0, abs_tol=1.0e-9)
        for actual, wanted in zip(observed, expected, strict=True)
    ):
        raise ValueError("native Matplotlib artists changed the consumed plot rectangle")


def _place_native_axes_inside_resolved_panel(
    axes: matplotlib.axes.Axes,
    panel_rect: LogicalPixelRect,
    target: RenderTarget,
) -> None:
    panel_x = panel_rect.x / target.logical_width_px
    panel_y = panel_rect.y / target.logical_height_px
    panel_width = panel_rect.width / target.logical_width_px
    panel_height = panel_rect.height / target.logical_height_px
    native = axes.get_position(original=True)
    axes.set_position(
        (
            panel_x + float(native.x0) * panel_width,
            1.0 - (panel_y + panel_height) + float(native.y0) * panel_height,
            float(native.width) * panel_width,
            float(native.height) * panel_height,
        ),
        which="both",
    )


def _snap_axes_to_logical_pixels(
    axes: matplotlib.axes.Axes,
    colorbars: Sequence[tuple[ColorbarGuide, matplotlib.axes.Axes]],
    target: RenderTarget,
) -> None:
    """Put the axes on the whole-pixel plot rectangle the layout snapshot reports.

    Rendering and queries then share one View3D viewport and projection aspect.
    """
    width, height = target.logical_width_px, target.logical_height_px
    box = axes.get_position(original=True)
    plot = quantize_logical_rect(
        LogicalPixelRect(
            float(box.x0) * width,
            (1.0 - float(box.y1)) * height,
            float(box.width) * width,
            float(box.height) * height,
        ),
        target,
    )
    axes.set_position(
        (
            plot.x / width,
            1.0 - (plot.y + plot.height) / height,
            plot.width / width,
            plot.height / height,
        ),
        which="both",
    )
    for guide, cax in colorbars:
        cax.set_position(_colorbar_bounds(axes, guide))


def _place_consumed_title_artists(
    figure: matplotlib.figure.Figure,
    axes: matplotlib.axes.Axes,
    guides: tuple[PanelTextGuide, ...],
    snapshot: ResolvedLayoutSnapshot,
) -> None:
    title_guides = tuple(guide for guide in guides if guide.role.value == "title")
    if not title_guides:
        return
    boxes = {box.guide_id: box for box in snapshot.only_panel().title_boxes}
    target_box = boxes.get(title_guides[0].id)
    if target_box is None:
        return
    figure.canvas.draw()
    renderer = cast(
        matplotlib.backend_bases.RendererBase,
        getattr(figure.canvas, "get_renderer")(),
    )
    current = axes.title.get_window_extent(renderer)
    target = target_box.rect_px
    target_display_x = target.x
    target_display_y = (
        snapshot.render_target.logical_height_px - (target.y + target.height)
        if snapshot.render_target.pixel_origin is PixelOrigin.TOP_LEFT
        else target.y
    )
    axes.title.set_transform(
        axes.title.get_transform()
        + matplotlib.transforms.Affine2D().translate(
            target_display_x - float(current.x0),
            target_display_y - float(current.y0),
        )
    )


def _apply_plot_clip(axes: matplotlib.axes.Axes, rendered: object) -> None:
    """Apply the supported attachment clip scope only to visual-owned artists.

    Use the live axes patch, so navigation, layout and export retain the plot
    boundary. Guides are rendered separately and must keep their outside lanes.
    SphereReferenceCollection already clips its owned raster stamps to this patch.
    """
    artists = rendered if isinstance(rendered, tuple) else (rendered,)
    for artist in artists:
        if isinstance(artist, matplotlib.artist.Artist):
            artist.set_clip_on(True)
            artist.set_clip_path(axes.patch)


def _validate_depth_order(depth_order: str) -> None:
    if depth_order not in ("legacy", "approximate"):
        raise ValueError("depth_order must be 'legacy' or 'approximate'")


def _render_protocol_panel_visuals(
    axes: matplotlib.axes.Axes,
    visuals: Iterable[ProtocolVisual],
    *,
    view: View2D | None = None,
    view3d: View3D | None = None,
    color_scales: Mapping[str, ColorScale] | None = None,
    transform_resources: Mapping[str, AffineTransform2DResource] | None = None,
    visual_z_orders: Mapping[str, int] | None = None,
    depth_order: str = "legacy",
    panel_clipped: frozenset[str] | set[str] = frozenset(),
) -> tuple[matplotlib.artist.Artist, ...]:
    """Render one panel with a shared initial/live painter scheduling policy."""
    _validate_depth_order(depth_order)
    if depth_order == "approximate" and view3d is not None:
        visuals = tuple(visuals)
        if any(isinstance(v, SurfaceQuadVisual) for v in visuals):
            raise ValueError(
                "surface quad rings cannot participate in approximate cross-visual scheduling"
            )
        from ._projected_depth import render_projected_panel

        return render_projected_panel(
            axes,
            visuals,
            view=view,
            view3d=view3d,
            color_scales=color_scales,
            transform_resources=transform_resources,
            visual_z_orders=visual_z_orders,
        )
    result: list[matplotlib.artist.Artist] = []
    for visual in visuals:
        rendered = _render_protocol_visual(
            axes,
            visual,
            view=view,
            view3d=view3d,
            color_scales=color_scales,
            transform_resources=transform_resources,
        )
        artists = rendered if isinstance(rendered, tuple) else (rendered,)
        for artist in artists:
            if isinstance(artist, matplotlib.artist.Artist):
                if visual_z_orders is not None:
                    artist.set_zorder(visual_z_orders[visual.id])
                if visual.id in panel_clipped:
                    artist._gsp_panel_clip = True  # type: ignore[attr-defined]
                result.append(artist)
    return tuple(result)


def _render_protocol_visual(
    axes: matplotlib.axes.Axes,
    visual: ProtocolVisual,
    *,
    view: View2D | None = None,
    color_scales: Mapping[str, ColorScale] | None = None,
    transform_resources: Mapping[str, AffineTransform2DResource] | None = None,
    view3d: View3D | None = None,
) -> object:
    rendered = _create_protocol_visual(
        axes,
        visual,
        view=view,
        color_scales=color_scales,
        transform_resources=transform_resources,
        view3d=view3d,
    )
    _apply_plot_clip(axes, rendered)
    apply_projected_clip(axes, visual, rendered)
    return rendered


def _create_protocol_visual(
    axes: matplotlib.axes.Axes,
    visual: ProtocolVisual,
    *,
    view: View2D | None = None,
    color_scales: Mapping[str, ColorScale] | None = None,
    transform_resources: Mapping[str, AffineTransform2DResource] | None = None,
    view3d: View3D | None = None,
) -> object:
    if isinstance(visual, ImageVisual):
        plan = xform_plan(axes)
        if plan is not None and visual.coordinate_space is CoordinateSpace.DATA:
            mapped = None
            if visual.color_scale_id is not None:
                scale = resolve_color_scale(color_scales, visual.color_scale_id)
                mapped = map_scalar_values(
                    visual.image, scale, valid=visual.valid, invalid_reasons=visual.invalid_reasons
                )
            return render_projected_image(
                axes, visual, plan, color_scales=color_scales, mapped=mapped
            )
        return render_image_visual(axes, visual, color_scales=color_scales)
    if isinstance(visual, StockMarkerBatchV1):
        from ._stock_markers import render_stock_markers

        return render_stock_markers(axes, visual)
    if isinstance(visual, MarkerVisual):
        return render_marker_visual(
            axes,
            visual,
            view=view,
            view3d=view3d,
            color_scales=color_scales,
            transform_resources=transform_resources,
        )
    if isinstance(visual, SegmentVisual):
        return render_segment_visual(
            axes, visual, view=view, view3d=view3d, transform_resources=transform_resources
        )
    if isinstance(visual, PathVisual):
        return render_path_visual(
            axes,
            visual,
            view=view,
            view3d=view3d,
            color_scales=color_scales,
            transform_resources=transform_resources,
        )
    if isinstance(visual, SurfaceQuadVisual):
        from ._surface_quads import render_projected_surface_quad_visual

        if view3d is None:
            raise ValueError("surface quad rendering requires View3D")
        return render_projected_surface_quad_visual(axes, visual, view3d=view3d)
    if isinstance(visual, MeshVisual):
        return render_mesh_visual(
            axes,
            visual,
            view=view,
            view3d=view3d,
            transform_resources=transform_resources,
        )
    if isinstance(visual, PointVisual):
        return render_point_visual(
            axes,
            visual,
            view=view,
            view3d=view3d,
            color_scales=color_scales,
            transform_resources=transform_resources,
        )
    if isinstance(visual, PixelVisual):
        return render_pixel_visual(
            axes,
            visual,
            view=view,
            view3d=view3d,
            transform_resources=transform_resources,
        )
    if isinstance(visual, SphereVisual):
        return render_sphere_visual(axes, visual, view3d=view3d)
    if isinstance(visual, VectorVisual):
        return render_vector_visual(
            axes,
            visual,
            view=view,
            view3d=view3d,
            transform_resources=transform_resources,
        )
    if isinstance(visual, PrimitiveVisual):
        return render_primitive_visual(
            axes,
            visual,
            color_scales=color_scales,
            view=view,
            view3d=view3d,
            transform_resources=transform_resources,
        )
    if isinstance(visual, TextVisual):
        return render_text_visual(
            axes,
            visual,
            view=view,
            view3d=view3d,
            transform_resources=transform_resources,
        )
    raise TypeError(f"unsupported protocol visual: {type(visual)!r}")


def _configure_matplotlib_canvas(
    figure: matplotlib.figure.Figure,
    *,
    canvas_size: CanvasSize | None,
    output_dpi: float | None,
    device_scale: float,
) -> ResolvedCanvas:
    if canvas_size is None:
        dpi = output_dpi if output_dpi is not None else _logical_figure_dpi(figure)
        width_in, height_in = figure.get_size_inches()
        requested = CanvasSize.pixel_exact(width_in * dpi, height_in * dpi)
        resolved = requested.resolve(
            output_dpi=dpi,
            device_scale=device_scale,
            metrics_source=CanvasMetricsSource.BACKEND_REPORTED,
        )
    else:
        effective_device_scale = canvas_size.requested_device_scale or device_scale
        dpi = (
            output_dpi
            if output_dpi is not None
            else canvas_size.reference_dpi * effective_device_scale
        )
        resolved = canvas_size.resolve(
            output_dpi=dpi,
            device_scale=device_scale,
            metrics_source=CanvasMetricsSource.EXPLICIT,
        )
        figure.set_dpi(dpi)
        # GUI backends multiply this base DPI when their device ratio changes.
        # Keep it aligned with the explicit canvas policy, rather than the
        # rcParams value captured when pyplot created the figure.
        setattr(figure, "_original_dpi", dpi / resolved.device_scale_x)
        figure.set_size_inches(
            resolved.framebuffer_width / dpi,
            resolved.framebuffer_height / dpi,
            forward=True,
        )

    setattr(figure, "_gsp_resolved_canvas", resolved)
    return resolved


def _rgba_for_matplotlib(colors: np.ndarray) -> np.ndarray:
    if colors.dtype == np.dtype(np.uint8):
        return colors.astype(np.float32) / 255.0
    return colors


def _marker_areas_from_pixel_diameters(
    axes: matplotlib.axes.Axes,
    sizes: np.ndarray | float,
) -> npt.NDArray[np.float32] | float:
    """Convert protocol pixel diameters to Matplotlib scatter area units."""
    pixel_to_point = _pixel_to_point(axes)
    if isinstance(sizes, np.ndarray):
        diameters = sizes.reshape(-1).astype(np.float32, copy=False)
        areas: npt.NDArray[np.float32] = diameters * np.float32(pixel_to_point)
        return areas * areas
    return float((sizes * pixel_to_point) ** 2)


def render_point_visual(
    axes: matplotlib.axes.Axes,
    visual: PointVisual,
    *,
    color_scales: Mapping[str, ColorScale] | None = None,
    view: View2D | None = None,
    view3d: View3D | None = None,
    transform_resources: Mapping[str, AffineTransform2DResource] | None = None,
) -> matplotlib.collections.PathCollection:
    """Render a protocol point visual; DATA positions3d project through the View3D."""
    factor = diameter_scale(visual, view)
    if factor != 1:
        from dataclasses import replace

        visual = replace(visual, sizes=visual.sizes * factor)
    if visual.blend == "additive":
        raise NotImplementedError(
            "Matplotlib cannot render additive point blending. Use blend='source_over' for print."
        )
    offsets, transform, depths = _render_line_point_positions(
        axes, visual, visual.positions, view, view3d, transform_resources
    )
    areas = _marker_areas_from_pixel_diameters(axes, visual.sizes)
    colors = _point_colors(visual, color_scales=color_scales)
    collection = axes.scatter(
        offsets[:, 0],
        offsets[:, 1],
        s=areas,
        c=colors,
        marker="o",
        linewidths=0,
        edgecolors="none",
        transform=transform,
    )
    collection.set_gid(visual.id)
    if depths is not None:
        setattr(collection, "_gsp_depths", depths)
    return collection


def render_pixel_visual(
    axes: matplotlib.axes.Axes,
    visual: PixelVisual,
    *,
    view: View2D | None = None,
    view3d: View3D | None = None,
    transform_resources: Mapping[str, AffineTransform2DResource] | None = None,
) -> matplotlib.collections.PathCollection:
    """Render square pixels, projecting 3D anchors as a documented adaptation."""
    if visual.positions.shape[1] == 3:
        if visual.transform is not None:
            raise NotImplementedError(
                "Matplotlib projected PixelVisual does not support a 2D transform"
            )
        if visual.coordinate_space is not CoordinateSpace.DATA or view3d is None:
            raise NotImplementedError(
                "Matplotlib PixelVisual positions3d require DATA space and View3D"
            )
        aspect_ratio = _axes_pixel_aspect_ratio(axes)
        projected = np.asarray(
            [
                project_view3d_data_point(view3d, tuple(point), aspect_ratio=aspect_ratio)
                for point in visual.positions
            ],
            dtype=np.float64,
        )
        offsets = plot_ndc_to_axes_fraction(projected[:, :2])
        transform = axes.transAxes
    else:
        offsets, transform = _render_positions(
            axes, visual, visual.positions, view, transform_resources
        )
    areas = _marker_areas_from_pixel_diameters(axes, visual.pixel_size_px)
    colors = _rgba_for_matplotlib(visual.colors)
    collection = axes.scatter(
        offsets[:, 0],
        offsets[:, 1],
        marker="s",
        s=areas,
        color=colors,
        linewidths=0.0,
        transform=transform,
    )
    collection.set_gid(visual.id)
    if visual.positions.shape[1] == 3:
        setattr(collection, "_gsp_depths", projected[:, 2])
    return collection


def render_sphere_visual(
    axes: matplotlib.axes.Axes,
    visual: SphereVisual,
    *,
    view3d: View3D | None = None,
) -> matplotlib.collections.PathCollection:
    """Render independent sphere references with center-depth painter ordering.

    Legacy/unlit circles use camera-right, view-plane radius projection. Opt-in Lambert
    stamps use analytic camera-ray intersections and projected tangent bounds, including
    perspective. No mode supplies shared per-fragment depth across visuals.
    """
    if view3d is None:
        raise NotImplementedError("Matplotlib SphereVisual DATA positions3d require View3D")
    aspect_ratio = _axes_pixel_aspect_ratio(axes)
    basis = view3d.camera.basis()
    projected = np.asarray(
        [
            project_view3d_data_point(view3d, tuple(point), aspect_ratio=aspect_ratio)
            for point in visual.positions
        ],
        dtype=np.float64,
    )
    radii = visual.radius_values()
    projected_edges = np.asarray(
        [
            project_view3d_data_point(
                view3d,
                tuple(
                    np.asarray(point, dtype=np.float64)
                    + np.asarray(basis.right, dtype=np.float64) * float(radius)
                ),
                aspect_ratio=aspect_ratio,
            )
            for point, radius in zip(visual.positions, radii, strict=True)
        ],
        dtype=np.float64,
    )
    axes_box = axes.get_position()
    canvas_width_px, _ = _figure_canvas_size_px(axes.figure)
    axes_width_px = max(float(axes_box.width) * canvas_width_px, 1.0)
    diameters_px = (np.abs(projected_edges[:, 0] - projected[:, 0]) * axes_width_px).astype(
        np.float32
    )
    order = np.argsort(projected[:, 2], kind="stable")[::-1]
    offsets = plot_ndc_to_axes_fraction(projected[order, :2])
    colors = _rgba_for_matplotlib(visual.colors)
    if colors.ndim == 1:
        colors = np.broadcast_to(colors, (visual.positions.shape[0], 4))
    areas = _marker_areas_from_pixel_diameters(axes, diameters_px[order])
    if visual.shading is SphereShading.UNLIT_RGBA or (
        visual.shading is SphereShading.LEGACY
        and view3d.directional_light is None
        and view3d.ambient_light_intensity == 0.0
    ):
        # Legacy v1 renders unlit only when light state is absent.
        collection = axes.scatter(
            offsets[:, 0],
            offsets[:, 1],
            marker="o",
            s=areas,
            color=colors[order],
            linewidths=0.0,
            transform=axes.transAxes,
        )
    else:
        collection = SphereReferenceCollection(
            axes,
            offsets,
            areas,
            colors[order],
            diameters_px[order] / axes_width_px,
            view3d,
            centers=visual.positions[order] if visual.shading is SphereShading.LAMBERT else None,
            radii=radii[order] if visual.shading is SphereShading.LAMBERT else None,
        )
        axes.add_collection(collection)
    collection.set_gid(visual.id)
    setattr(collection, "_gsp_depths", projected[order, 2])
    setattr(collection, "_gsp_item_indices", order)
    return collection


def render_vector_visual(
    axes: matplotlib.axes.Axes,
    visual: VectorVisual,
    *,
    view: View2D | None = None,
    view3d: View3D | None = None,
    transform_resources: Mapping[str, AffineTransform2DResource] | None = None,
) -> tuple[matplotlib.artist.Artist, ...]:
    """Render deterministic line-and-cap artists for straight semantic vectors.

    Matplotlib preserves resolved endpoints, colors, and logical-pixel stroke widths. Endpoint
    cap rasterization is an explicit marker-based adaptation and does not claim Datoviz head-shape
    parity.
    """
    tails, heads = visual.endpoint_values()
    if visual.positions.shape[1] == 3:
        if visual.transform is not None:
            raise NotImplementedError(
                "Matplotlib projected VectorVisual does not support a 2D transform"
            )
        if visual.coordinate_space is not CoordinateSpace.DATA or view3d is None:
            raise NotImplementedError(
                "Matplotlib VectorVisual positions3d require DATA space and View3D"
            )
        aspect_ratio = _axes_pixel_aspect_ratio(axes)
        tails3 = np.asarray(
            [
                project_view3d_data_point(view3d, tuple(point), aspect_ratio=aspect_ratio)
                for point in tails
            ],
            dtype=np.float64,
        )
        heads3 = np.asarray(
            [
                project_view3d_data_point(view3d, tuple(point), aspect_ratio=aspect_ratio)
                for point in heads
            ],
            dtype=np.float64,
        )
        tail_offsets = plot_ndc_to_axes_fraction(tails3[:, :2])
        head_offsets = plot_ndc_to_axes_fraction(heads3[:, :2])
        transform = axes.transAxes
    else:
        if visual.coordinate_space is CoordinateSpace.DATA and view is None:
            raise NotImplementedError("Matplotlib VectorVisual DATA positions2d require View2D")
        tail_offsets, transform = _render_positions(axes, visual, tails, view, transform_resources)
        head_offsets, _ = _render_positions(axes, visual, heads, view, transform_resources)

    colors = _rgba_for_matplotlib(visual.colors)
    if colors.ndim == 1:
        colors = np.broadcast_to(colors, (visual.positions.shape[0], 4))
    width_values = visual.width_values()
    widths = np.asarray(
        _linewidth_values_from_pixel_widths(axes, width_values),
        dtype=np.float32,
    )
    segments = np.stack((tail_offsets, head_offsets), axis=1)
    lines = matplotlib.collections.LineCollection(
        segments.tolist(),
        colors=colors,
        linewidths=widths,
        capstyle="butt",
        transform=transform,
    )
    lines.set_gid(visual.id)
    axes.add_collection(lines)

    artists: list[matplotlib.artist.Artist] = [lines]
    for index in range(visual.positions.shape[0]):
        direction = head_offsets[index] - tail_offsets[index]
        angle = math.atan2(float(direction[1]), float(direction[0]))
        for offset, cap, outward_angle in (
            (tail_offsets[index], visual.start_cap, angle + math.pi),
            (head_offsets[index], visual.end_cap, angle),
        ):
            cap_artist = _render_vector_cap(
                axes,
                offset=offset,
                cap=cap,
                outward_angle=outward_angle,
                color=colors[index],
                width_px=float(width_values[index]),
                transform=transform,
                gid=visual.id,
            )
            if cap_artist is not None:
                artists.append(cap_artist)
    if visual.positions.shape[1] == 3:
        setattr(lines, "_gsp_depths", (tails3[:, 2] + heads3[:, 2]) / 2.0)
    return tuple(artists)


def render_primitive_visual(
    axes: matplotlib.axes.Axes,
    visual: PrimitiveVisual,
    *,
    color_scales: Mapping[str, ColorScale] | None = None,
    view: View2D | None = None,
    view3d: View3D | None = None,
    transform_resources: Mapping[str, AffineTransform2DResource] | None = None,
) -> tuple[matplotlib.artist.Artist, ...]:
    """Adapt bounded primitive topology to deterministic Matplotlib collections."""
    if visual.positions.shape[1] == 3:
        if visual.transform is not None:
            raise NotImplementedError(
                "primitivevisual_transform_unsupported: projected 3D primitives "
                "do not support a 2D transform"
            )
        if visual.coordinate_space is not CoordinateSpace.DATA or view3d is None:
            raise NotImplementedError(
                "primitivevisual_view3d_required: positions3d require DATA space and View3D"
            )
        projected = np.asarray(
            [
                project_view3d_data_point(
                    view3d,
                    tuple(point),
                    aspect_ratio=_axes_pixel_aspect_ratio(axes),
                )
                for point in visual.positions
            ],
            dtype=np.float64,
        )
        offsets = plot_ndc_to_axes_fraction(projected[:, :2])
        depths = projected[:, 2]
        transform = axes.transAxes
    else:
        if visual.coordinate_space is CoordinateSpace.DATA and view is None:
            raise NotImplementedError(
                "primitivevisual_view2d_required: DATA positions2d require View2D"
            )
        offsets, transform = _render_positions(
            axes,
            visual,
            visual.positions,
            view,
            transform_resources,
        )
        if visual.offsets_px is not None:
            from ._marker_mesh import render_marker_mesh

            return (render_marker_mesh(axes, visual, offsets, transform),)
        depths = np.zeros((offsets.shape[0],), dtype=np.float64)

    encoding = visual.color_encoding
    if encoding is not None:
        scale = resolve_color_scale(color_scales, encoding.color_scale_id)
        colors = map_scalar_values(
            encoding.values,
            scale,
            alpha=encoding.alpha,
            valid=encoding.valid,
            invalid_reasons=encoding.invalid_reasons,
        )
    elif visual.colors is None:
        raise ValueError("PrimitiveVisual requires colors or color_encoding")
    else:
        colors = _rgba_for_matplotlib(visual.colors)
    if colors.ndim == 1:
        colors = np.broadcast_to(colors, (visual.positions.shape[0], 4))
    indices = visual.resolved_vertex_indices()
    ordered_offsets = offsets[indices]
    ordered_colors = colors[indices]
    ordered_depths = depths[indices]
    collection: matplotlib.collections.Collection

    if visual.topology is PrimitiveTopology.POINT_LIST:
        element_depths = ordered_depths
        item_indices = np.arange(len(ordered_depths))
        collection = axes.scatter(
            ordered_offsets[:, 0],
            ordered_offsets[:, 1],
            marker=".",
            s=1.0,
            color=ordered_colors,
            linewidths=0.0,
            transform=transform,
        )
    elif visual.topology in (
        PrimitiveTopology.LINE_LIST,
        PrimitiveTopology.LINE_STRIP,
    ):
        segment_indices: npt.NDArray[np.intp]
        if visual.topology is PrimitiveTopology.LINE_LIST:
            segment_indices = np.arange(indices.shape[0]).reshape(-1, 2)
        else:
            segment_indices = np.column_stack(
                (
                    np.arange(indices.shape[0] - 1),
                    np.arange(1, indices.shape[0]),
                )
            )
        element_depths = ordered_depths[segment_indices].mean(axis=1)
        item_indices = np.arange(len(element_depths))
        segments = ordered_offsets[segment_indices]
        segment_colors = ordered_colors[segment_indices].mean(axis=1)
        collection = matplotlib.collections.LineCollection(
            segments.tolist(),
            colors=segment_colors,
            linewidths=0.72,
            transform=transform,
        )
        axes.add_collection(collection)
    else:
        triangle_indices: npt.NDArray[np.intp]
        if visual.topology is PrimitiveTopology.TRIANGLE_LIST:
            triangle_indices = np.arange(indices.shape[0]).reshape(-1, 3)
        else:
            triangle_indices = np.asarray(
                [
                    (index, index + 1, index + 2)
                    if index % 2 == 0
                    else (index + 1, index, index + 2)
                    for index in range(indices.shape[0] - 2)
                ],
                dtype=np.intp,
            )
        vertex_colors = ordered_colors[triangle_indices]
        triangle_depths = ordered_depths[triangle_indices].mean(axis=1)
        if encoding is not None:
            # Scalar triangles are 2D only. Keep the public triangle order and
            # interpolate mapped vertex colours, never the source scalar or a mean.
            if not np.all(vertex_colors == vertex_colors[:, :1]):
                from matplotlib.tri import Triangulation

                if not transform.is_affine:
                    raise NotImplementedError(
                        "primitivevisual.scalar_color.v1 Gouraud triangles require an affine transform"
                    )
                mesh = Triangulation(
                    offsets[:, 0], offsets[:, 1], triangles=indices[triangle_indices]
                )
                collection = matplotlib.collections.TriMesh(
                    mesh, facecolors=colors, edgecolors="none", linewidths=0.0, transform=transform
                )
                collection.set_gid(visual.id)
                axes.add_collection(collection)
                return (collection,)
            triangle_colors = vertex_colors[:, 0]
            order = np.arange(len(triangle_indices))
        else:
            triangle_colors = vertex_colors.mean(axis=1)
            order = np.argsort(triangle_depths, kind="stable")[::-1]
        triangles = ordered_offsets[triangle_indices]
        element_depths = triangle_depths[order]
        item_indices = order
        merged_paths: tuple[list[npt.NDArray[np.float64]], list[npt.NDArray[np.uint8]]] | None = (
            None
        )
        uniform_color: npt.NDArray[Any] | None = None
        if visual.positions.shape[1] == 2 and triangle_indices.shape[0] > 1:
            used_colors = np.asarray(ordered_colors[triangle_indices.reshape(-1)], dtype=np.float64)
            first_color = used_colors[0]
            # Only a single translucent color: same-color "over" compositing commutes,
            # so regrouping triangles cannot change painter results.  Opaque meshes are
            # already seam-free without antialiasing and keep their per-triangle paths.
            if 0.0 < first_color[3] < 1.0 and bool(np.all(used_colors == first_color)):
                uniform_color = first_color
                merged_paths = _seam_free_triangle_paths(
                    np.asarray(ordered_offsets, dtype=np.float64)[triangle_indices]
                )
        if merged_paths is not None and uniform_color is not None:
            verts, codes = merged_paths
            collection = matplotlib.collections.PolyCollection(
                [],
                facecolors=[uniform_color],
                edgecolors="none",
                linewidths=0.0,
                antialiaseds=False,
                transform=transform,
            )
            # Matplotlib accepts one code array per path; its stub says Sequence[int].
            collection.set_verts_and_codes(verts, cast(Any, codes))
        else:
            collection = matplotlib.collections.PolyCollection(
                triangles[order].tolist(),
                facecolors=triangle_colors[order],
                edgecolors="none",
                linewidths=0.0,
                # Adjacent antialiased triangles each blend partial coverage with the
                # background along shared edges, producing visible seams.
                antialiaseds=False,
                transform=transform,
            )
        axes.add_collection(collection)
    collection.set_gid(visual.id)
    if visual.positions.shape[1] == 3:
        setattr(collection, "_gsp_depths", element_depths)
        setattr(collection, "_gsp_item_indices", item_indices)
    return (collection,)


# Bounds for the conservative seam-free regrouping of translucent 2D triangles.
_SEAM_FREE_MAX_TRIANGLES = 100_000
_SEAM_FREE_MAX_COMPONENT_BOUNDARY_EDGES = 4096
_SEAM_FREE_PAIR_CHUNK = 256
_SEAM_FREE_RELATIVE_EPS = 1e-12


def _seam_free_triangle_paths(
    triangles: npt.NDArray[np.float64],
) -> tuple[list[npt.NDArray[np.float64]], list[npt.NDArray[np.uint8]]] | None:
    """Regroup edge-connected, non-overlapping 2D triangles into boundary paths.

    Without antialiasing, Agg rasterizes a shared edge of two translucent triangles
    into both of them, so pixels along internal edges receive the alpha twice (dark
    stripes).  An edge-connected component is replaced by one compound boundary path
    only when its triangles provably cover their union exactly once:

    * triangles are non-degenerate and finite, normalized to counter-clockwise;
    * connectivity uses exact shared vertex coordinates;
    * every internal edge is shared by exactly two triangles lying on opposite sides
      (no non-manifold or same-side folded edges);
    * boundary edges form simple loops with in/out degree one per vertex, and no two
      non-consecutive boundary segments intersect or touch;
    * the boundary winding number is 0 outside and 1 inside every loop.

    Since the triangle indicator sum equals the boundary winding number, the last
    condition rules out any overlap within the component.  Every other triangle keeps
    its own path, so distinct overlapping components still blend once per covering
    triangle.  Returns None when no component qualifies (caller keeps triangles).
    """
    count = triangles.shape[0]
    if count < 2 or count > _SEAM_FREE_MAX_TRIANGLES:
        return None
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    with np.errstate(invalid="ignore", over="ignore"):
        area2 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (
            c[:, 0] - a[:, 0]
        )
    usable = np.all(np.isfinite(triangles.reshape(count, 6)), axis=1) & np.isfinite(area2)
    usable &= area2 != 0.0
    used = np.flatnonzero(usable)
    if used.shape[0] < 2:
        return None
    oriented = triangles[used].copy()
    flip = area2[used] < 0.0
    oriented[flip, 1] = triangles[used[flip], 2]
    oriented[flip, 2] = triangles[used[flip], 1]
    # "+ 0.0" folds -0.0 into 0.0 so byte-wise unique rows match numeric equality.
    points, inverse = np.unique(oriented.reshape(-1, 2) + 0.0, axis=0, return_inverse=True)
    vertex_ids = np.asarray(inverse, dtype=np.int64).reshape(-1, 3)
    tri_count = vertex_ids.shape[0]
    starts = vertex_ids.reshape(-1)
    ends = vertex_ids[:, [1, 2, 0]].reshape(-1)
    edge_tri = np.repeat(np.arange(tri_count), 3)
    edge_key = np.minimum(starts, ends) * points.shape[0] + np.maximum(starts, ends)
    _, edge_group, edge_counts = np.unique(edge_key, return_inverse=True, return_counts=True)
    edge_group = np.asarray(edge_group).reshape(-1)
    by_group = np.argsort(edge_group, kind="stable")
    group_start = np.concatenate(([0], np.cumsum(edge_counts)[:-1]))

    parent = list(range(tri_count))

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    rejected = np.zeros(tri_count, dtype=bool)
    for group in np.flatnonzero(edge_counts >= 2).tolist():
        members = by_group[group_start[group] : group_start[group] + edge_counts[group]]
        member_tris = edge_tri[members].tolist()
        root = find(member_tris[0])
        for tri in member_tris[1:]:
            other = find(tri)
            if other != root:
                parent[other] = root
        # Non-manifold edge, or both triangles on the same side (same direction).
        if edge_counts[group] != 2 or starts[members[0]] == starts[members[1]]:
            rejected[member_tris] = True

    roots = np.asarray([find(tri) for tri in range(tri_count)], dtype=np.int64)
    component_sizes = np.bincount(roots, minlength=tri_count)
    component_rejected = np.zeros(tri_count, dtype=bool)
    component_rejected[roots[rejected]] = True
    boundary_edges: dict[int, list[int]] = {}
    for edge in np.flatnonzero(edge_counts[edge_group] == 1).tolist():
        boundary_edges.setdefault(int(roots[edge_tri[edge]]), []).append(edge)

    merged: dict[int, tuple[npt.NDArray[np.float64], npt.NDArray[np.uint8]]] = {}
    for root, edges in boundary_edges.items():
        if component_sizes[root] < 2 or component_rejected[root]:
            continue
        edge_array = np.asarray(edges, dtype=np.int64)
        loops = _triangle_boundary_loops(starts[edge_array], ends[edge_array])
        if loops is None or not _boundary_loops_cover_once(loops, points):
            continue
        loop_verts = [points[np.append(loop, loop[0])] for loop in loops]
        loop_codes: list[npt.NDArray[np.uint8]] = []
        for loop in loops:
            codes = np.full(loop.shape[0] + 1, matplotlib.path.Path.LINETO, dtype=np.uint8)
            codes[0] = matplotlib.path.Path.MOVETO
            codes[-1] = matplotlib.path.Path.CLOSEPOLY
            loop_codes.append(codes)
        merged[root] = (np.concatenate(loop_verts), np.concatenate(loop_codes))
    if not merged:
        return None

    triangle_codes = np.array(
        [
            matplotlib.path.Path.MOVETO,
            matplotlib.path.Path.LINETO,
            matplotlib.path.Path.LINETO,
            matplotlib.path.Path.CLOSEPOLY,
        ],
        dtype=np.uint8,
    )
    used_position = np.full(count, -1, dtype=np.int64)
    used_position[used] = np.arange(tri_count)
    verts: list[npt.NDArray[np.float64]] = []
    codes_out: list[npt.NDArray[np.uint8]] = []
    emitted: set[int] = set()
    for index in range(count):
        position = int(used_position[index])
        root = int(roots[position]) if position >= 0 else -1
        if root in merged:
            if root not in emitted:
                emitted.add(root)
                verts.append(merged[root][0])
                codes_out.append(merged[root][1])
            continue
        verts.append(np.vstack((triangles[index], triangles[index][:1])))
        codes_out.append(triangle_codes)
    return verts, codes_out


def _triangle_boundary_loops(
    starts: npt.NDArray[np.int64],
    ends: npt.NDArray[np.int64],
) -> list[npt.NDArray[np.int64]] | None:
    """Chain directed boundary edges into loops; None unless every vertex is 1-in/1-out."""
    edge_count = starts.shape[0]
    if edge_count < 3 or edge_count > _SEAM_FREE_MAX_COMPONENT_BOUNDARY_EDGES:
        return None
    successor: dict[int, int] = {}
    for start, end in zip(starts.tolist(), ends.tolist(), strict=True):
        if start in successor:
            return None
        successor[start] = end
    end_set = set(ends.tolist())
    if len(end_set) != edge_count or end_set != set(successor):
        return None
    loops: list[npt.NDArray[np.int64]] = []
    visited: set[int] = set()
    for start in successor:
        if start in visited:
            continue
        loop = [start]
        visited.add(start)
        current = successor[start]
        while current != start:
            if current in visited:
                return None
            visited.add(current)
            loop.append(current)
            current = successor[current]
        if len(loop) < 3:
            return None
        loops.append(np.asarray(loop, dtype=np.int64))
    return loops


def _boundary_loops_cover_once(
    loops: list[npt.NDArray[np.int64]],
    points: npt.NDArray[np.float64],
) -> bool:
    """Return whether loops are simple, pairwise disjoint and wind exactly 0/1."""
    ids_a = np.concatenate(loops)
    ids_b = np.concatenate([np.roll(loop, -1) for loop in loops])
    loop_of = np.concatenate(
        [np.full(loop.shape[0], index, dtype=np.int64) for index, loop in enumerate(loops)]
    )
    seg_a = points[ids_a]
    seg_b = points[ids_b]
    scale = float(np.max(np.abs(points[ids_a]))) or 1.0
    eps = _SEAM_FREE_RELATIVE_EPS * scale * scale

    def orient(
        p: npt.NDArray[np.float64], q: npt.NDArray[np.float64], r: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        value = (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (
            r[..., 0] - p[..., 0]
        )
        # Near-zero determinants count as touching: conservative for disjointness.
        return np.where(np.abs(value) <= eps, 0.0, np.sign(value))

    segment_count = ids_a.shape[0]
    p3, p4 = seg_a[np.newaxis], seg_b[np.newaxis]
    for lo in range(0, segment_count, _SEAM_FREE_PAIR_CHUNK):
        hi = min(segment_count, lo + _SEAM_FREE_PAIR_CHUNK)
        p1, p2 = seg_a[lo:hi, np.newaxis], seg_b[lo:hi, np.newaxis]
        o1, o2 = orient(p1, p2, p3), orient(p1, p2, p4)
        o3, o4 = orient(p3, p4, p1), orient(p3, p4, p2)
        boxes = np.ones(o1.shape, dtype=bool)
        for axis in (0, 1):
            boxes &= np.minimum(p1[..., axis], p2[..., axis]) <= np.maximum(
                p3[..., axis], p4[..., axis]
            )
            boxes &= np.minimum(p3[..., axis], p4[..., axis]) <= np.maximum(
                p1[..., axis], p2[..., axis]
            )
        hit = (o1 * o2 <= 0.0) & (o3 * o4 <= 0.0) & boxes
        a1, b1 = ids_a[lo:hi, np.newaxis], ids_b[lo:hi, np.newaxis]
        a2, b2 = ids_a[np.newaxis], ids_b[np.newaxis]
        shares = (a1 == a2) | (a1 == b2) | (b1 == a2) | (b1 == b2)
        if bool(np.any(hit & ~shares)):
            return False
        # Consecutive boundary segments must not fold back over each other.
        direction_dot = ((p2 - p1) * (p4 - p3)).sum(axis=-1)
        if bool(np.any(shares & (o1 == 0.0) & (o2 == 0.0) & (direction_dot < 0.0))):
            return False

    loop_areas = np.zeros(len(loops), dtype=np.float64)
    np.add.at(
        loop_areas,
        loop_of,
        0.5 * (seg_a[:, 0] * seg_b[:, 1] - seg_b[:, 0] * seg_a[:, 1]),
    )
    if bool(np.any(np.abs(loop_areas) <= eps)):
        return False
    loop_signs = np.where(loop_areas > 0.0, 1, -1)
    for index, loop in enumerate(loops):
        # Triangles lie left of their boundary edges; just right of loop `index` the
        # winding must be zero.  Loops are disjoint, so one vertex represents them all.
        x, y = points[loop[0]]
        straddles = (seg_a[:, 1] > y) != (seg_b[:, 1] > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            crossing_x = seg_a[:, 0] + (y - seg_a[:, 1]) * (seg_b[:, 0] - seg_a[:, 0]) / (
                seg_b[:, 1] - seg_a[:, 1]
            )
        crossings = np.bincount(loop_of[straddles & (x < crossing_x)], minlength=len(loops))
        inside = (crossings % 2) == 1
        inside[index] = False
        winding = int(np.sum(loop_signs[inside])) + (-1 if loop_signs[index] < 0 else 0)
        if winding != 0:
            return False
    return True


def _render_vector_cap(
    axes: matplotlib.axes.Axes,
    *,
    offset: npt.NDArray[np.float64],
    cap: VectorCap,
    outward_angle: float,
    color: npt.NDArray[Any],
    width_px: float,
    transform: matplotlib.transforms.Transform,
    gid: str,
) -> matplotlib.collections.PathCollection | None:
    if cap in (VectorCap.NONE, VectorCap.BUTT):
        return None
    if cap is VectorCap.ROUND:
        shape = MarkerShape.DISC
        angle = 0.0
    elif cap is VectorCap.SQUARE:
        shape = MarkerShape.SQUARE
        angle = outward_angle
    else:
        shape = MarkerShape.TRIANGLE
        angle = outward_angle - math.pi / 2.0
        if cap is VectorCap.TRIANGLE_IN:
            angle += math.pi
    diameter_px = max(4.0 * width_px, 4.0)
    area = float(_marker_areas_from_pixel_diameters(axes, diameter_px))
    collection = matplotlib.collections.PathCollection(
        [_marker_path(shape, angle)],
        sizes=[area],
        offsets=np.asarray([offset], dtype=np.float64),
        offset_transform=transform,
        facecolors=[color],
        edgecolors=[color],
        linewidths=0.0,
    )
    collection.set_transform(matplotlib.transforms.IdentityTransform())
    collection.set_gid(gid)
    axes.add_collection(collection)
    return collection


def render_marker_visual(
    axes: matplotlib.axes.Axes,
    visual: MarkerVisual,
    *,
    color_scales: Mapping[str, ColorScale] | None = None,
    view: View2D | None = None,
    view3d: View3D | None = None,
    transform_resources: Mapping[str, AffineTransform2DResource] | None = None,
) -> tuple[matplotlib.collections.PathCollection, ...]:
    """Render a protocol marker visual; DATA positions3d project through the View3D."""
    factor = diameter_scale(visual, view)
    if factor != 1:
        from dataclasses import replace

        visual = replace(visual, sizes=visual.sizes * factor)
    offsets, transform, _ = _render_line_point_positions(
        axes, visual, visual.positions, view, view3d, transform_resources
    )
    if visual.symbol is not None:
        from ._marker_symbol import draw_symbols

        return draw_symbols(
            axes,
            visual.id,
            visual.symbol,
            offsets,
            transform,
            _marker_area_values(axes, visual.sizes, offsets.shape[0]),
            visual.angle_values(),
            _marker_fill_colors(visual, color_scales=color_scales),
            _rgba_for_matplotlib(visual.stroke_color),
            _linewidth_from_pixel_width(axes, visual.stroke_width),
        )
    shapes = visual.shape_values()
    diameters, saturated = _marker_path_sizes(visual, shapes)
    areas = _marker_area_values(axes, diameters, offsets.shape[0])
    fill_colors = _marker_fill_colors(visual, color_scales=color_scales)
    stroke_color = _rgba_tuple(_rgba_for_matplotlib(visual.stroke_color))
    angles = visual.angle_values()

    collections: list[matplotlib.collections.PathCollection] = []
    for index, (shape, angle) in enumerate(zip(shapes, angles, strict=True)):
        stroke_only = saturated[index]
        collection = matplotlib.collections.PathCollection(
            [_marker_path(shape, float(angle))],
            sizes=[areas[index]],
            # DATA offsets stay float64 into the offset transform (projection included).
            offsets=np.array([[offsets[index, 0], offsets[index, 1]]], dtype=np.float64),
            offset_transform=transform,
            facecolors=[stroke_color if stroke_only else fill_colors[index]],
            edgecolors=[stroke_color],
            linewidths=0.0
            if stroke_only
            else _linewidth_from_pixel_width(axes, visual.stroke_width),
        )
        collection.set_transform(matplotlib.transforms.IdentityTransform())
        if shape in _STROKE_INSET_FACTOR:
            # The inset outline keeps the shape's sharp outer corners.
            collection.set_joinstyle("miter")
        axes.add_collection(collection)
        collection.set_gid(visual.id)
        collections.append(collection)
    return tuple(collections)


def render_segment_visual(
    axes: matplotlib.axes.Axes,
    visual: SegmentVisual,
    *,
    view: View2D | None = None,
    view3d: View3D | None = None,
    transform_resources: Mapping[str, AffineTransform2DResource] | None = None,
) -> matplotlib.collections.LineCollection:
    """Render a protocol segment visual; DATA positions3d project through the View3D."""
    start_positions, transform, _ = _render_line_point_positions(
        axes, visual, visual.start_positions, view, view3d, transform_resources
    )
    if visual.start_offsets_px is not None:
        from ._anchored_strokes import render_anchored_strokes

        return render_anchored_strokes(
            axes, visual, np.asarray(start_positions, dtype=np.float64), transform
        )
    end_positions, _, _ = _render_line_point_positions(
        axes, visual, visual.end_positions, view, view3d, transform_resources
    )
    segments = np.stack([start_positions, end_positions], axis=1)
    # Positions stay float64 into the artist transform (projection included).
    segment_list = [np.ascontiguousarray(segment, dtype=np.float64) for segment in segments]
    collection = matplotlib.collections.LineCollection(
        segment_list,
        colors=_rgba_for_matplotlib(visual.colors),
        linewidths=_linewidth_values_from_pixel_widths(axes, visual.widths),
        capstyle=_STROKE_CAPS_MPL[visual.cap],
    )
    collection.set_transform(transform)
    collection.set_gid(visual.id)
    axes.add_collection(collection)
    return collection


def render_path_visual(
    axes: matplotlib.axes.Axes,
    visual: PathVisual,
    *,
    view: View2D | None = None,
    view3d: View3D | None = None,
    color_scales: Mapping[str, ColorScale] | None = None,
    transform_resources: Mapping[str, AffineTransform2DResource] | None = None,
) -> tuple[matplotlib.patches.PathPatch, ...]:
    """Render open polyline subpaths; DATA positions3d project through the View3D."""
    from gsp.protocol import PathCoverage

    if visual.coverage is PathCoverage.SINGLE_PAINT_RECTANGLE:
        from ._path_rectangle import render_path_rectangles

        return render_path_rectangles(axes, visual)
    if visual.infinite_line is not None:
        return (_render_infinite_line(axes, visual),)
    positions, transform, _ = _render_line_point_positions(
        axes, visual, visual.positions, view, view3d, transform_resources
    )
    subpaths = _path_subpath_arrays(visual, positions)
    if visual.color_encoding is not None:
        scale = resolve_color_scale(color_scales, visual.color_encoding.color_scale_id)
        colors = map_scalar_values(
            visual.color_encoding.values,
            scale,
            alpha=visual.color_encoding.alpha,
            valid=visual.color_encoding.valid,
            invalid_reasons=visual.color_encoding.invalid_reasons,
        )
    elif visual.colors is None:
        raise ValueError("PathVisual requires colors or color_encoding")
    else:
        colors = _rgba_for_matplotlib(visual.colors)
    linewidths = _linewidth_values_from_pixel_widths(axes, visual.widths)
    width_values = (
        linewidths
        if isinstance(linewidths, np.ndarray)
        else np.full((len(subpaths),), float(linewidths), dtype=np.float32)
    )

    dash = None if visual.dash is None else matplotlib_dashes(axes, visual.dash)
    patches: list[matplotlib.patches.PathPatch] = []
    for index, vertices in enumerate(subpaths):
        codes = np.full((vertices.shape[0],), matplotlib.path.Path.LINETO, dtype=np.uint8)
        codes[0] = matplotlib.path.Path.MOVETO
        path = matplotlib.path.Path(vertices, codes)
        # GSP-VIS-022: one patch per subpath restarts the pattern at each subpath;
        # Patch strokes use capstyle/joinstyle for every dash end and join.
        with unscaled_dashes():
            patch = matplotlib.patches.PathPatch(
                path,
                facecolor="none",
                edgecolor=colors[index],
                linewidth=float(width_values[index]),
                linestyle="solid" if dash is None else dash,
                capstyle=_STROKE_CAPS_MPL[visual.cap],
                joinstyle=_STROKE_JOINS_MPL[visual.join],
                fill=False,
            )
        patch.set_transform(transform)
        patch.set_gid(visual.id)
        axes.add_patch(patch)
        patches.append(patch)
    return tuple(patches)


def _render_infinite_line(axes: matplotlib.axes.Axes, visual: PathVisual) -> Any:
    """Matplotlib's own AxLine with the spec's arguments: exact for every view."""
    from gsp.protocol import InfiniteLineSpace

    spec = visual.infinite_line
    assert spec is not None and visual.colors is not None
    rgba = _rgba_for_matplotlib(visual.colors)[0]
    linewidth = _linewidth_values_from_pixel_widths(axes, visual.widths)
    if isinstance(linewidth, np.ndarray):
        linewidth = linewidth[0]
    kwargs: dict[str, Any] = {}
    if spec.space is InfiniteLineSpace.PLOT_FRACTION:
        kwargs["transform"] = axes.transAxes
    dash = None if visual.dash is None else matplotlib_dashes(axes, visual.dash)
    cap = _STROKE_CAPS_MPL[visual.cap]
    join = _STROKE_JOINS_MPL[visual.join]
    with unscaled_dashes():
        line = axes.axline(
            spec.anchor,
            spec.through,
            slope=spec.slope,
            color=rgba,
            linewidth=float(linewidth),
            linestyle="solid" if dash is None else dash,
            solid_capstyle=cap,
            dash_capstyle=cap,
            solid_joinstyle=join,
            dash_joinstyle=join,
            **kwargs,
        )
    line.set_gid(visual.id)
    return line


def render_mesh_visual(
    axes: matplotlib.axes.Axes,
    visual: MeshVisual,
    *,
    view: View2D | None = None,
    view3d: View3D | None = None,
    transform_resources: Mapping[str, AffineTransform2DResource] | None = None,
) -> matplotlib.collections.PolyCollection:
    """Render the bounded MeshVisual reference subset into a Matplotlib axes."""
    if visual.canonical_shading() is MeshShading.TEXTURE2D_UNLIT:
        raise NotImplementedError(
            "meshvisual_material_texture2d_unlit_unsupported: Matplotlib "
            "PolyCollection mesh rendering does not support Texture2D sampling"
        )
    if visual.face_color_encoding is not None:
        raise NotImplementedError("Matplotlib MeshVisual scalar face colors are capability-gated")
    color_mode = visual.resolved_color_mode()
    if color_mode is MeshColorMode.VERTEX:
        raise NotImplementedError("Matplotlib MeshVisual vertex colors are capability-gated")
    if visual.color is None:
        raise ValueError("MeshVisual color is required for Matplotlib rendering")
    mesh_color = visual.color

    prepared_depths: list[float] = []
    vertex_depth: npt.NDArray[np.float64] | None = None
    if visual.positions.shape[1] == 3:
        positions, transform, vertex_depth = _render_mesh3d_positions(axes, visual, view3d=view3d)
    else:
        positions, transform = _render_positions(
            axes, visual, visual.positions, view, transform_resources
        )
    triangles = positions[visual.faces]
    if color_mode is MeshColorMode.UNIFORM:
        facecolors = np.repeat(mesh_color[np.newaxis, :], visual.faces.shape[0], axis=0)
    elif color_mode is MeshColorMode.FACE:
        facecolors = mesh_color
    else:
        raise NotImplementedError(f"unsupported mesh color mode: {color_mode.value}")

    if visual.canonical_shading() is MeshShading.FLAT_LAMBERT:
        facecolors = _resolve_flat_lambert_facecolors(
            visual,
            facecolors,
            view3d=view3d,
        )

    if vertex_depth is not None:
        _validate_mesh3d_opaque_colors(facecolors)
        if visual.depth_test is not DepthMode.DISABLED:
            polygons, facecolors = _mesh3d_depth_polygons(
                projected_positions=positions,
                source_positions=np.asarray(visual.positions, dtype=np.float64),
                faces=visual.faces,
                facecolors=facecolors,
                vertex_depth=vertex_depth,
                prepared_depths=prepared_depths,
            )
        else:
            polygons = [np.ascontiguousarray(triangle, dtype=np.float64) for triangle in triangles]
    else:
        # Positions stay float64 into the artist transform (projection included).
        polygons = [np.ascontiguousarray(triangle, dtype=np.float64) for triangle in triangles]

    collection = matplotlib.collections.PolyCollection(
        polygons,
        facecolors=_rgba_for_matplotlib(facecolors),
        edgecolors="none",
        closed=True,
        antialiaseds=False,
        zorder=visual.order,
    )
    collection.set_transform(transform)
    collection.set_gid(visual.id)
    axes.add_collection(collection)
    if prepared_depths:
        setattr(collection, "_gsp_depths", np.asarray(prepared_depths))
    return collection


def render_text_visual(
    axes: matplotlib.axes.Axes,
    visual: TextVisual,
    *,
    view: View2D | None = None,
    view3d: View3D | None = None,
    transform_resources: Mapping[str, AffineTransform2DResource] | None = None,
) -> tuple[matplotlib.artist.Artist, ...]:
    """Render 2D labels or projected screen-facing 3D billboard labels."""
    if visual.positions.shape[1] == 3:
        if visual.transform is not None:
            raise NotImplementedError(
                "Matplotlib TextVisual billboard3d does not support a 2D transform"
            )
        if visual.coordinate_space is not CoordinateSpace.DATA or view3d is None:
            raise NotImplementedError(
                "Matplotlib TextVisual positions3d require DATA space and View3D"
            )
        aspect_ratio = _axes_pixel_aspect_ratio(axes)
        projected = np.asarray(
            [
                project_view3d_data_point(view3d, tuple(point), aspect_ratio=aspect_ratio)
                for point in visual.positions
            ],
            dtype=np.float64,
        )
        positions = plot_ndc_to_axes_fraction(projected[:, :2])
        transform = axes.transAxes
    else:
        positions, transform = _render_positions(
            axes, visual, visual.positions, view, transform_resources
        )
    colors = _rgba_for_matplotlib(visual.rgba_values())
    font_sizes = visual.font_size_values() * np.float32(_pixel_to_point(axes))
    anchor_x_values = visual.anchor_x_values()
    anchor_y_values = visual.anchor_y_values()
    rotations = np.rad2deg(visual.rotation_values())
    font_family = _FONT_FAMILIES_MPL.get(visual.font_role)
    offsets = visual.offset_values() * np.float32(_pixel_to_point(axes))

    artists: list[matplotlib.artist.Artist] = []
    if visual.box is not None or visual.arrow is not None:
        from ._text_box import render_text_decoration

        artists.append(render_text_decoration(axes, visual, positions, transform))
    for index, text in enumerate(visual.texts):
        item_transform = transform
        if visual.offset_px is not None and np.any(offsets[index]):
            # Display-plane offset in points: unrotated, independent of navigation.
            item_transform = matplotlib.transforms.offset_copy(
                transform,
                # A subfigure shares its root figure's dpi_scale_trans.
                fig=axes.get_figure(root=True),
                x=float(offsets[index, 0]),
                y=float(offsets[index, 1]),
                units="points",
            )
        artist = axes.text(
            float(positions[index, 0]),
            float(positions[index, 1]),
            text,
            color=_rgba_tuple(colors[index]),
            fontsize=float(font_sizes[index]),
            fontfamily=font_family,
            horizontalalignment=_TEXT_ANCHOR_X_MPL[anchor_x_values[index]],
            verticalalignment=_TEXT_ANCHOR_Y_MPL[anchor_y_values[index]],
            rotation=float(rotations[index]),
            rotation_mode="anchor",
            transform=item_transform,
            zorder=visual.z_order,
            **text_kwargs(visual.markup),
        )
        artist.set_gid(visual.id)
        artist.set_url(f"{visual.id}#{index}")
        artists.append(artist)
    _apply_plot_clip(axes, tuple(artists))
    return tuple(artists)


def render_image_visual(
    axes: matplotlib.axes.Axes,
    visual: ImageVisual,
    *,
    color_scales: Mapping[str, ColorScale] | None = None,
) -> matplotlib.image.AxesImage:
    """Render a protocol image visual into a Matplotlib axes."""
    interpolation = {
        ImageInterpolation.NEAREST: "nearest",
        ImageInterpolation.LINEAR: "bilinear",
        ImageInterpolation.HANNING: "hanning",
    }[visual.interpolation]
    image_data = visual.image
    cmap = None
    if visual.color_scale_id is not None:
        scale = resolve_color_scale(color_scales, visual.color_scale_id)
        image_data = map_scalar_values(
            visual.image, scale, valid=visual.valid, invalid_reasons=visual.invalid_reasons
        )
    else:
        cmap = visual.colormap.value if visual.colormap is not None else None
        if cmap is None and visual.image.ndim == 2:
            cmap = "gray"
    image = axes.imshow(
        image_data,
        extent=visual.extent,
        interpolation=interpolation,
        origin=visual.origin.value,
        cmap=cmap,
        # GSP-VIS-021 resamples the colour-mapped RGBA image (None keeps the default).
        interpolation_stage="rgba" if interpolation == "hanning" else None,
    )
    if visual.clim is not None and visual.color_scale_id is None:
        image.set_clim(*visual.clim)
    image.set_gid(visual.id)
    return image


def render_colorbar_guide(
    axes: matplotlib.axes.Axes,
    guide: ColorbarGuide,
    *,
    color_scales: Mapping[str, ColorScale],
    bands: ContourBands | None = None,
) -> matplotlib.colorbar.Colorbar:
    """Render a guide with the same exact body fractions as the native plan."""
    from gsp.protocol.color_mapping import guide_plan

    scale = resolve_color_scale(color_scales, guide.color_scale_id)
    plan = None
    options: _ColorbarOptions = {}
    from gsp.protocol import LinearNormalize, TextMarkup
    from gsp.protocol.color_mapping import guide_requires_color_plan
    from ._text_markup import apply_markup

    if not guide_requires_color_plan(guide) and isinstance(scale.normalize, LinearNormalize):
        norm = matplotlib.colors.Normalize(
            vmin=scale.normalize.vmin, vmax=scale.normalize.vmax, clip=scale.normalize.clip
        )
        cmap = listed_colormap_for_scale(scale)
    else:
        plan = guide_plan(scale, guide, bands=bands)
        # Give each cell a safe lookup centre, independently of its physical width.
        # This avoids BoundaryNorm's signed 16-bit index limit for large palettes.
        cmap = matplotlib.colors.ListedColormap(plan.colors.astype(np.float64) / 255.0)
        cmap = listed_with_extremes(
            cmap, under=unit_rgba(plan.low_color), over=unit_rgba(plan.high_color)
        )
        norm = matplotlib.colors.Normalize(0.0, 1.0)
        edges = plan.edges
        samples = (np.arange(len(plan.colors)) + 0.5) / len(plan.colors)
        fractions = (plan.low_fraction, plan.high_fraction)
        if plan.low_fraction:
            edges = np.r_[-1.0, edges]
            samples = np.r_[-1.0, samples]
        if plan.high_fraction:
            edges = np.r_[edges, 2.0]
            samples = np.r_[samples, 2.0]
        options = _ColorbarOptions(
            boundaries=edges,
            values=samples,
            spacing="proportional",
            extend=guide.ends.side.value,
            extendrect=plan.rectangular,
            extendfrac=fractions[::-1] if guide.inverted else fractions,
        )
    mappable = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    cax = axes.figure.add_axes(_colorbar_bounds(axes, guide))
    colorbar = axes.figure.colorbar(
        mappable,
        cax=cax,
        orientation=guide.orientation.value,
        location=_placement(guide).value,
        **options,
    )
    horizontal = guide.orientation is ColorbarOrientation.HORIZONTAL
    colorbar.set_label(
        guide.label,
        loc=label_loc(guide.label_position, horizontal=horizontal),
        **text_kwargs(guide.label_markup),
    )
    if guide.title_direction is ColorbarTitleDirection.REVERSE:
        label = colorbar.long_axis.label
        label.set_rotation_mode("anchor")
        label.set_rotation(-90)
        mirrored: dict[str, Literal["left", "center", "right"]] = {
            "left": "right",
            "center": "center",
            "right": "left",
        }
        label.set_horizontalalignment(mirrored[label.get_horizontalalignment()])
        label.set_verticalalignment("bottom" if _placement(guide).value == "right" else "top")
    if plan is not None:
        # Colorbar.set_ticks stores the positions through FixedLocator (an array).
        colorbar.set_ticks([float(v) for v in plan.positions], labels=plan.labels)
        colorbar.set_ticks(
            [float(v) for v in plan.minor_positions], labels=plan.minor_labels, minor=True
        )
        for minor, modes in ((False, plan.markup), (True, plan.minor_markup)):
            axis = colorbar.long_axis
            ticks = axis.get_minor_ticks() if minor else axis.get_major_ticks()
            if len(ticks) != len(modes):
                raise ValueError("colorbar tick positions collide after transform")
            for tick, mode in zip(ticks, modes, strict=True):
                for label in (tick.label1, tick.label2):
                    apply_markup(label, TextMarkup.MATHTEXT if mode else TextMarkup.PLAIN)
        units = 72 / axes.figure.dpi
        colorbar.ax.tick_params(
            which="minor",
            length=guide.style.minor_tick_length_px * units,
            width=guide.style.minor_tick_width_px * units,
            labelsize=guide.style.minor_tick_label_size_px * units,
        )
    elif guide.ticks:
        colorbar.set_ticks(guide.ticks, labels=guide.tick_labels)
    if guide.inverted:
        colorbar.long_axis.set_inverted(True)
    colorbar.ax.tick_params(labelsize=8, length=4, width=0.8)
    colorbar.ax.xaxis.label.set_fontsize(8)
    colorbar.ax.yaxis.label.set_fontsize(8)
    colorbar.ax.set_gid(guide.id)
    return colorbar


class _ColorbarOptions(TypedDict, total=False):
    """Keyword options forwarded to ``matplotlib.colorbar.Colorbar``."""

    boundaries: npt.ArrayLike
    values: npt.ArrayLike
    spacing: str
    extend: str
    extendrect: bool
    extendfrac: tuple[float, float]


def _placement(guide: ColorbarGuide) -> ColorbarPlacement:
    """Return the placement ``ColorbarGuide.__post_init__`` always resolves."""
    placement = guide.placement
    if placement is None:
        raise TypeError("placement must be a ColorbarPlacement")
    return placement


def _guide_bands(
    contour_bands: Mapping[str, ContourBands] | None, guide: ColorbarGuide
) -> ContourBands | None:
    """Return the contour bands a colorbar names, if any are supplied."""
    bands_id = guide.body.bands_id
    if bands_id is None or contour_bands is None:
        return None
    return contour_bands.get(bands_id)


def _colorbar_bounds(
    axes: matplotlib.axes.Axes, guide: ColorbarGuide
) -> tuple[float, float, float, float]:
    """Return figure-fraction bounds for a colorbar placed next to ``axes``."""
    axes_box = axes.get_position()
    # Reserve the actual decorated edge, including ticks and the primary axis label.
    tight = axes.get_tightbbox()
    decorated = axes_box if tight is None else tight.transformed(axes.figure.transFigure.inverted())
    canvas_width_px, canvas_height_px = _figure_canvas_size_px(axes.figure)
    if guide.orientation.value == "vertical":
        width = guide.style.ramp_width_px / canvas_width_px
        height = min(
            axes_box.height,
            max(
                guide.style.min_length_px / canvas_height_px,
                axes_box.height * guide.style.length_fraction,
            ),
        )
        gap = guide.style.label_gap_px / canvas_width_px
        y0 = axes_box.y0 + max(0.0, (axes_box.height - height) * guide.anchor_fraction)
        return (
            decorated.x0 - width - gap if _placement(guide).value == "left" else decorated.x1 + gap,
            y0,
            width,
            height,
        )
    else:
        height = guide.style.ramp_width_px / canvas_height_px
        width = min(
            axes_box.width,
            max(
                guide.style.min_length_px / canvas_width_px,
                axes_box.width * guide.style.length_fraction,
            ),
        )
        gap = guide.style.label_gap_px / canvas_height_px
        x0 = axes_box.x0 + max(0.0, (axes_box.width - width) * guide.anchor_fraction)
        return (
            x0,
            decorated.y1 + gap if _placement(guide).value == "top" else decorated.y0 - gap - height,
            width,
            height,
        )


def _fit_guides_inside_panel(
    axes: matplotlib.axes.Axes,
    colorbars: Sequence[tuple[ColorbarGuide, matplotlib.axes.Axes]],
    panel_rect: LogicalPixelRect,
    target: RenderTarget,
    *,
    pad_px: float = 2.0,
) -> None:
    """Shrink native axes just enough that guides/labels/colorbars fit in the panel.

    Only applies to adapter-owned (non-consumed) layout; no-op when nothing overflows.
    """
    figure = cast(matplotlib.figure.Figure, axes.figure)
    for _ in range(4):
        renderer = cast(
            matplotlib.backend_bases.RendererBase,
            getattr(figure.canvas, "get_renderer")(),
        )
        boxes = [axes.get_tightbbox(renderer)]
        boxes.extend(cax.get_tightbbox(renderer) for _, cax in colorbars)
        union = matplotlib.transforms.Bbox.union([box for box in boxes if box is not None])
        fig_w = float(figure.bbox.width)
        fig_h = float(figure.bbox.height)
        sx = fig_w / target.logical_width_px
        sy = fig_h / target.logical_height_px
        pad_x = pad_px * sx
        pad_y = pad_px * sy
        left = panel_rect.x * sx + pad_x
        right = (panel_rect.x + panel_rect.width) * sx - pad_x
        top = fig_h - panel_rect.y * sy - pad_y
        bottom = fig_h - (panel_rect.y + panel_rect.height) * sy + pad_y
        over_l = max(0.0, left - float(union.x0))
        over_r = max(0.0, float(union.x1) - right)
        over_b = max(0.0, bottom - float(union.y0))
        over_t = max(0.0, float(union.y1) - top)
        if max(over_l, over_r, over_b, over_t) < 0.5:
            return
        pos = axes.get_position(original=True)
        new_w = pos.width - (over_l + over_r) / fig_w
        new_h = pos.height - (over_b + over_t) / fig_h
        if new_w <= 0.05 or new_h <= 0.05:
            return
        axes.set_position(
            (pos.x0 + over_l / fig_w, pos.y0 + over_b / fig_h, new_w, new_h),
            which="both",
        )
        for guide, cax in colorbars:
            cax.set_position(_colorbar_bounds(axes, guide))


def _apply_fixed_aspect(
    axes: matplotlib.axes.Axes,
    view: View2D,
    axis_guides: tuple[AxisGuide, ...],
    colorbars: Sequence[tuple[ColorbarGuide, matplotlib.axes.Axes]],
    target: RenderTarget,
) -> View2D:
    """Realize a GSP-SCENE-019 fixed data aspect with Matplotlib's own aspect machinery.

    The guide-fitted axes box is the available plot rectangle. DATALIM limits are
    expanded by the shared GSP resolver so the initial view never shrinks; BOX
    shrinking and anchoring are Matplotlib's ``apply_aspect``, which computes the
    same rectangle as ``fixed_aspect_plot_rect`` and stays live on resize.
    """
    pos = axes.get_position(original=True)
    width, height = target.logical_width_px, target.logical_height_px
    available = LogicalPixelRect(
        pos.x0 * width, (1.0 - pos.y1) * height, pos.width * width, pos.height * height
    )
    effective = fixed_aspect_view_limits(view, fixed_aspect_plot_rect(view, available))
    if effective != view:
        axes.set_xlim(effective.x_range)
        axes.set_ylim(effective.y_range)
        render_axis_guides(axes, effective, axis_guides)
    anchor_x, anchor_y = view.aspect_anchor
    anchor = (anchor_x, 1.0 - anchor_y)
    if view.box_aspect is not None:
        # GSP-SCENE-024: Matplotlib's own box aspect, live on resize.
        axes.set_box_aspect(view.box_aspect)
    if view.fixed_aspect:
        axes.set_aspect(view.data_aspect, adjustable=view.aspect_adjustable.value, anchor=anchor)
    else:
        axes.set_anchor(anchor)
    axes.apply_aspect()
    for guide, cax in colorbars:
        cax.set_position(_colorbar_bounds(axes, guide))
    return effective


def _figure_canvas_size_px(figure: Any) -> tuple[float, float]:
    resolved = getattr(figure, "_gsp_resolved_canvas", None)
    if isinstance(resolved, ResolvedCanvas):
        return resolved.canvas_width_px, resolved.canvas_height_px
    width_in, height_in = figure.get_size_inches()
    dpi = _logical_figure_dpi(figure)
    return float(width_in * dpi), float(height_in * dpi)


def _path_subpath_arrays(
    visual: PathVisual, offsets: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], ...]:
    # Positions stay float64 into the artist transform (projection included).
    subpaths: list[npt.NDArray[np.float64]] = []
    start = 0
    for length in visual.path_lengths:
        stop = start + length
        subpaths.append(np.ascontiguousarray(offsets[start:stop], dtype=np.float64))
        start = stop
    return tuple(subpaths)


def _render_positions(
    axes: matplotlib.axes.Axes,
    visual: PointVisual
    | PixelVisual
    | VectorVisual
    | PrimitiveVisual
    | MarkerVisual
    | SegmentVisual
    | PathVisual
    | MeshVisual
    | TextVisual,
    positions: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    view: View2D | None,
    transform_resources: Mapping[str, AffineTransform2DResource] | None,
) -> tuple[npt.NDArray[np.float64], matplotlib.transforms.Transform]:
    transformed = transformed_positions(positions, visual.transform, transform_resources)
    if visual.coordinate_space == CoordinateSpace.DATA:
        mapping = getattr(visual, "coordinate_mapping", None)
        if mapping is not None:
            if view is None or xform_plan(axes) is not None:
                raise ValueError("mixed coordinates require a Cartesian View2D")
            transform = (
                axes.get_xaxis_transform() if mapping.data_axis == 0 else axes.get_yaxis_transform()
            )
            return np.asarray(transformed, dtype=np.float64), transform
        plan = xform_plan(axes)
        if plan is not None:
            # ARCH-XFORM-1: producer DATA values; the projection runs in the artist transform.
            return np.asarray(transformed, dtype=np.float64), (
                plan.transform(visual.id) + axes.transData
            )
        # ARCH-AXES-2: a twin-bound visual is drawn in primary-domain values (new array).
        return to_primary_positions(axes, visual, transformed), axes.transData
    if visual.coordinate_space == CoordinateSpace.NDC:
        return plot_ndc_to_axes_fraction(transformed), axes.transAxes
    if visual.coordinate_space == CoordinateSpace.AXES and isinstance(visual, TextVisual):
        return np.asarray(transformed, dtype=np.float64), axes.transAxes
    raise ValueError(f"unsupported coordinate_space: {visual.coordinate_space!r}")


def _render_line_point_positions(
    axes: matplotlib.axes.Axes,
    visual: PointVisual | MarkerVisual | SegmentVisual | PathVisual,
    positions: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    view: View2D | None,
    view3d: View3D | None,
    transform_resources: Mapping[str, AffineTransform2DResource] | None,
) -> tuple[
    npt.NDArray[np.float64], matplotlib.transforms.Transform, npt.NDArray[np.float64] | None
]:
    """Resolve line/point positions; DATA positions3d go through the View3D projection.

    DATA ``(N, 3)`` positions are projected on the CPU in float64 with the view's camera,
    projection and ``DataBox3D`` (as for PixelVisual and VectorVisual), never drawn as their
    raw x/y in 2D data units. Returns plot-box fractions, ``transAxes`` and projected depths.
    The producer array is read only.
    """
    if positions.shape[1] != 3 or visual.coordinate_space is not CoordinateSpace.DATA:
        resolved, transform = _render_positions(axes, visual, positions, view, transform_resources)
        return resolved, transform, None
    family = type(visual).__name__
    if visual.transform is not None:
        raise NotImplementedError(f"Matplotlib projected {family} does not support a 2D transform")
    if view3d is None:
        raise NotImplementedError(f"Matplotlib {family} DATA positions3d require View3D")
    aspect_ratio = _axes_pixel_aspect_ratio(axes)
    projected = np.asarray(
        [
            project_view3d_data_point(view3d, tuple(point), aspect_ratio=aspect_ratio)
            for point in np.asarray(positions, dtype=np.float64)
        ],
        dtype=np.float64,
    ).reshape(-1, 3)
    return plot_ndc_to_axes_fraction(projected[:, :2]), axes.transAxes, projected[:, 2]


def _render_mesh3d_positions(
    axes: matplotlib.axes.Axes,
    visual: MeshVisual,
    *,
    view3d: View3D | None,
) -> tuple[npt.NDArray[np.float64], matplotlib.transforms.Transform, npt.NDArray[np.float64]]:
    if visual.transform is not None:
        raise NotImplementedError(
            f"{View3DDiagnosticCode.MESH3D_TRANSFORM_UNSUPPORTED.value}: "
            "Matplotlib MeshVisual 3D path does not apply 2D affine transforms"
        )
    source = np.asarray(visual.positions, dtype=np.float64)
    if visual.coordinate_space == CoordinateSpace.DATA:
        if view3d is None:
            raise NotImplementedError(
                f"{View3DDiagnosticCode.MESH3D_REQUIRES_VIEW3D.value}: "
                "Matplotlib MeshVisual DATA positions3d require View3D"
            )
        aspect_ratio = _axes_pixel_aspect_ratio(axes)
        plot_ndc3 = np.asarray(
            [
                project_view3d_data_point(view3d, tuple(point), aspect_ratio=aspect_ratio)
                for point in source
            ],
            dtype=np.float64,
        )
    elif visual.coordinate_space == CoordinateSpace.NDC:
        plot_ndc3 = source
    else:
        raise NotImplementedError(
            f"{View3DDiagnosticCode.MESH3D_COORDINATE_SPACE_UNSUPPORTED.value}: "
            f"unsupported MeshVisual 3D coordinate_space {visual.coordinate_space!r}"
        )
    return plot_ndc_to_axes_fraction(plot_ndc3[:, :2]), axes.transAxes, plot_ndc3[:, 2]


def _axes_pixel_aspect_ratio(axes: matplotlib.axes.Axes) -> float:
    axes_box = axes.get_position()
    canvas_width_px, canvas_height_px = _figure_canvas_size_px(axes.figure)
    width = max(float(axes_box.width) * canvas_width_px, 1.0)
    height = max(float(axes_box.height) * canvas_height_px, 1.0)
    return width / height


def _validate_mesh3d_opaque_colors(colors: npt.NDArray[Any]) -> None:
    alpha = np.asarray(colors)[:, 3]
    if colors.dtype == np.dtype(np.uint8):
        translucent = bool(np.any(alpha < 255))
    else:
        translucent = bool(np.any(alpha < 1.0))
    if translucent:
        raise NotImplementedError(
            f"{View3DDiagnosticCode.MESH3D_ALPHA_NOT_STRICT.value}: "
            "Matplotlib MeshVisual 3D depth path requires opaque face colors"
        )


def _mesh3d_depth_polygons(
    *,
    projected_positions: npt.NDArray[np.float64],
    source_positions: npt.NDArray[np.float64],
    faces: npt.NDArray[np.integer],
    facecolors: npt.NDArray[Any],
    vertex_depth: npt.NDArray[np.float64],
    prepared_depths: list[float] | None = None,
) -> tuple[list[npt.NDArray[np.float32]], npt.NDArray[Any]]:
    """Return painter-sorted 3D polygons, merging simple triangulated quads.

    Matplotlib has no 3D depth buffer in this protocol reference path, so 3D
    meshes use a painter fallback. Sorting every triangle independently can
    split a logical quad face while orbiting a cube. Adjacent coplanar triangles
    with identical resolved color are therefore drawn as one polygon.
    """
    edge_to_faces: dict[tuple[int, int], list[int]] = {}
    for face_index, face in enumerate(faces):
        indices = [int(index) for index in face]
        for start, stop in ((0, 1), (1, 2), (2, 0)):
            edge = (
                min(indices[start], indices[stop]),
                max(indices[start], indices[stop]),
            )
            edge_to_faces.setdefault(edge, []).append(face_index)

    visited = np.zeros(faces.shape[0], dtype=np.bool_)
    polygons: list[npt.NDArray[np.float32]] = []
    colors: list[npt.NDArray[Any]] = []
    depths: list[float] = []

    for face_index, face in enumerate(faces):
        if visited[face_index]:
            continue
        visited[face_index] = True
        partner = _mesh3d_coplanar_quad_partner(
            face_index=face_index,
            source_positions=source_positions,
            faces=faces,
            facecolors=facecolors,
            edge_to_faces=edge_to_faces,
            visited=visited,
        )
        if partner is None:
            face_indices = np.asarray(face, dtype=np.int64)
            polygon = projected_positions[face_indices]
            depth = float(np.mean(vertex_depth[face_indices]))
        else:
            visited[partner] = True
            face_indices = _mesh3d_projected_quad_indices(
                projected_positions=projected_positions,
                first_face=face,
                second_face=faces[partner],
            )
            polygon = projected_positions[face_indices]
            depth = float(np.mean(vertex_depth[face_indices]))
        polygons.append(np.ascontiguousarray(polygon, dtype=np.float32))
        colors.append(np.asarray(facecolors[face_index]))
        depths.append(depth)

    order = np.argsort(-np.asarray(depths, dtype=np.float64), kind="stable")
    if prepared_depths is not None:
        prepared_depths.extend(depths[int(index)] for index in order)
    sorted_polygons = [polygons[int(index)] for index in order]
    sorted_colors = np.asarray([colors[int(index)] for index in order], dtype=facecolors.dtype)
    return sorted_polygons, sorted_colors


def _mesh3d_coplanar_quad_partner(
    *,
    face_index: int,
    source_positions: npt.NDArray[np.float64],
    faces: npt.NDArray[np.integer],
    facecolors: npt.NDArray[Any],
    edge_to_faces: dict[tuple[int, int], list[int]],
    visited: npt.NDArray[np.bool_],
) -> int | None:
    face = faces[face_index]
    indices = [int(index) for index in face]
    candidates: list[int] = []
    for start, stop in ((0, 1), (1, 2), (2, 0)):
        edge = (
            min(indices[start], indices[stop]),
            max(indices[start], indices[stop]),
        )
        candidates.extend(
            index
            for index in edge_to_faces.get(edge, ())
            if index != face_index and not visited[index]
        )
    for candidate in candidates:
        if not _mesh3d_facecolors_match(facecolors[face_index], facecolors[candidate]):
            continue
        if _mesh3d_faces_form_coplanar_quad(source_positions, face, faces[candidate]):
            return int(candidate)
    return None


def _mesh3d_facecolors_match(first: npt.NDArray[Any], second: npt.NDArray[Any]) -> bool:
    if np.issubdtype(np.asarray(first).dtype, np.floating) or np.issubdtype(
        np.asarray(second).dtype, np.floating
    ):
        return bool(np.allclose(first, second, rtol=1.0e-6, atol=1.0e-8))
    return bool(np.array_equal(first, second))


def _mesh3d_faces_form_coplanar_quad(
    source_positions: npt.NDArray[np.float64],
    first_face: npt.NDArray[np.integer],
    second_face: npt.NDArray[np.integer],
) -> bool:
    first = [int(index) for index in first_face]
    second = [int(index) for index in second_face]
    unique_indices = tuple(dict.fromkeys((*first, *second)))
    if len(set(first).intersection(second)) != 2 or len(unique_indices) != 4:
        return False
    first_normal = _mesh3d_face_normal(source_positions[np.asarray(first)])
    second_normal = _mesh3d_face_normal(source_positions[np.asarray(second)])
    if first_normal is None or second_normal is None:
        return False
    if abs(float(np.dot(first_normal, second_normal))) < 1.0 - 1.0e-6:
        return False
    plane_point = source_positions[first[0]]
    distances = (source_positions[np.asarray(unique_indices)] - plane_point) @ first_normal
    return bool(np.all(np.abs(distances) <= 1.0e-6))


def _mesh3d_face_normal(
    vertices: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64] | None:
    normal = np.cross(vertices[1] - vertices[0], vertices[2] - vertices[0])
    norm = float(np.linalg.norm(normal))
    if norm <= 1.0e-12:
        return None
    return np.asarray(normal / norm, dtype=np.float64)


def _mesh3d_projected_quad_indices(
    *,
    projected_positions: npt.NDArray[np.float64],
    first_face: npt.NDArray[np.integer],
    second_face: npt.NDArray[np.integer],
) -> npt.NDArray[np.int64]:
    unique_indices = np.asarray(
        tuple(
            dict.fromkeys(
                (*[int(index) for index in first_face], *[int(index) for index in second_face])
            )
        ),
        dtype=np.int64,
    )
    points = projected_positions[unique_indices]
    center = np.mean(points, axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    return np.asarray(unique_indices[np.argsort(angles, kind="stable")], dtype=np.int64)


def _resolve_flat_lambert_facecolors(
    visual: MeshVisual,
    facecolors: npt.NDArray[Any],
    *,
    view3d: View3D | None,
) -> npt.NDArray[np.float32]:
    validate_mesh_visual_flat_lambert(visual, view3d=view3d)
    if view3d is None:
        raise ValueError("flat_lambert requires View3D")
    base = np.asarray(_rgba_for_matplotlib(facecolors), dtype=np.float32)
    normals = np.asarray(visual.normalized_face_normals(), dtype=np.float64)
    light_factor = np.full(
        (normals.shape[0],),
        float(view3d.ambient_light_intensity),
        dtype=np.float64,
    )
    if view3d.directional_light is not None:
        light_direction = np.asarray(
            view3d.directional_light.direction_to_light,
            dtype=np.float64,
        )
        light_direction = light_direction / np.linalg.norm(light_direction)
        lambert = np.maximum(0.0, normals @ light_direction)
        light_factor = light_factor + (float(view3d.directional_light.intensity) * lambert)
    light_factor = np.clip(light_factor, 0.0, 1.0)
    resolved = base.copy()
    resolved[:, :3] = np.clip(base[:, :3] * light_factor[:, np.newaxis], 0.0, 1.0)
    resolved[:, 3] = base[:, 3]
    return np.ascontiguousarray(resolved, dtype=np.float32)


def _marker_area_values(
    axes: matplotlib.axes.Axes,
    sizes: np.ndarray | float,
    count: int,
) -> npt.NDArray[np.float32]:
    areas = _marker_areas_from_pixel_diameters(axes, sizes)
    if isinstance(areas, np.ndarray):
        return np.ascontiguousarray(areas.astype(np.float32, copy=False).reshape(-1))
    return np.full((count,), float(areas), dtype=np.float32)


def _point_colors(
    visual: PointVisual, *, color_scales: Mapping[str, ColorScale] | None
) -> npt.NDArray[np.float64] | npt.NDArray[np.float32]:
    if visual.color_encoding is not None:
        scale = resolve_color_scale(color_scales, visual.color_encoding.color_scale_id)
        return map_scalar_values(
            visual.color_encoding.values,
            scale,
            alpha=visual.color_encoding.alpha,
            valid=visual.color_encoding.valid,
            invalid_reasons=visual.color_encoding.invalid_reasons,
        )
    if visual.colors is None:
        raise ValueError("PointVisual requires colors or color_encoding")
    return _rgba_for_matplotlib(visual.colors)


def _marker_fill_colors(
    visual: MarkerVisual, *, color_scales: Mapping[str, ColorScale] | None
) -> npt.NDArray[np.float64] | npt.NDArray[np.float32]:
    if visual.fill_color_encoding is not None:
        scale = resolve_color_scale(color_scales, visual.fill_color_encoding.color_scale_id)
        return map_scalar_values(
            visual.fill_color_encoding.values,
            scale,
            alpha=visual.fill_color_encoding.alpha,
            valid=visual.fill_color_encoding.valid,
            invalid_reasons=visual.fill_color_encoding.invalid_reasons,
        )
    if visual.fill_colors is None:
        raise ValueError("MarkerVisual requires fill_colors or fill_color_encoding")
    return _rgba_for_matplotlib(visual.fill_colors)


def _linewidth_from_pixel_width(axes: matplotlib.axes.Axes, width: float) -> float:
    """Convert protocol pixel stroke width to Matplotlib point linewidth."""
    return float(width * _pixel_to_point(axes))


def _linewidth_values_from_pixel_widths(
    axes: matplotlib.axes.Axes,
    widths: np.ndarray | float,
) -> npt.NDArray[np.float32] | float:
    """Convert protocol pixel stroke widths to Matplotlib point linewidths."""
    pixel_to_point = np.float32(_pixel_to_point(axes))
    if isinstance(widths, np.ndarray):
        return np.ascontiguousarray(
            widths.reshape(-1).astype(np.float32, copy=False) * pixel_to_point
        )
    return float(widths * float(pixel_to_point))


def _pixel_to_point(axes: matplotlib.axes.Axes) -> float:
    resolved = getattr(axes.figure, "_gsp_resolved_canvas", None)
    if isinstance(resolved, ResolvedCanvas):
        return resolved.framebuffer_per_canvas_px * 72.0 / resolved.output_dpi
    return 72.0 / _logical_figure_dpi(axes.figure)


def _logical_figure_dpi(figure: object) -> float:
    """Return the caller-requested DPI when GUI backends apply device scaling."""
    dpi = getattr(figure, "_original_dpi", getattr(figure, "dpi"))
    return float(dpi)


# GSP-VIS-008: disc, square and both diamond strokes lie inside the marker outline.
# Matplotlib centres a stroke on its path, so shrink the path by the stroke's
# reach (half on each side of the outline) along the shape's inradius.
_STROKE_INSET_FACTOR = {
    MarkerShape.DISC: 1.0,
    MarkerShape.SQUARE: 1.0,
    MarkerShape.DIAMOND: float(np.sqrt(2.0)),
    MarkerShape.THIN_DIAMOND: math.hypot(1.0, 0.6) / 0.6,
}


def _marker_path_sizes(
    visual: MarkerVisual, shapes: tuple[MarkerShape, ...]
) -> tuple[np.ndarray | float, npt.NDArray[np.bool_]]:
    """Return each path diameter and whether the stroke covers its entire interior."""
    count = len(shapes)
    saturated = np.zeros(count, dtype=np.bool_)
    if visual.stroke_width <= 0 or int(visual.stroke_color[3]) == 0:
        return visual.sizes, saturated
    diameters = np.broadcast_to(
        np.asarray(visual.sizes, dtype=np.float64).reshape(-1), (count,)
    ).copy()
    for index, shape in enumerate(shapes):
        factor = _STROKE_INSET_FACTOR.get(shape)
        if factor is None:
            continue
        inset = factor * visual.stroke_width
        # The inradius is diameter / (2 * factor). Once the stroke reaches
        # the centre, paint the original path once in the stroke colour.
        if diameters[index] <= 2 * inset:
            saturated[index] = True
        else:
            diameters[index] -= inset
    return diameters.astype(np.float32), saturated


def _marker_path(shape: MarkerShape, angle: float) -> matplotlib.path.Path:
    if shape == MarkerShape.DIAMOND:
        path = _DIAMOND_PATH
    elif shape == MarkerShape.THIN_DIAMOND:
        path = _THIN_DIAMOND_PATH
    elif shape == MarkerShape.CROSS:
        path = _filled_cross_path()
    else:
        marker = matplotlib.markers.MarkerStyle(_MARKER_SHAPES_MPL[shape])
        path = marker.get_path().transformed(marker.get_transform())
    if angle == 0.0:
        return path
    return path.transformed(matplotlib.transforms.Affine2D().rotate(angle))


def _rgba_tuple(
    color: npt.NDArray[np.float32] | npt.NDArray[np.float64],
) -> tuple[float, float, float, float]:
    return (float(color[0]), float(color[1]), float(color[2]), float(color[3]))
