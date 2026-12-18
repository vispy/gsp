"""Immutable backend-neutral scene snapshot."""

from __future__ import annotations
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from .protocol import CapabilitySnapshot, TrackTargetV1, TrackRequestV1

import math
from functools import lru_cache

import numpy as np

from dataclasses import dataclass, fields, is_dataclass

from .protocol import (
    AffineTransform2DResource,
    AspectAdjustable,
    AxisGuide,
    AxisScaleKind,
    CanvasSize,
    ColorScale,
    ContourBands,
    ColorbarBodyKind,
    PrimitiveTopology,
    ColorbarGuide,
    CoordinateSpace,
    ExplicitPanelLayoutV1,
    FigureImageLayer,
    LegendGuide,
    FigureTitleGuide,
    ImageVisual,
    MarkerVisual,
    MeshVisual,
    Panel,
    PanelLayoutIntent,
    PlotTrackLayoutV1,
    PanelTextGuide,
    PathVisual,
    PixelVisual,
    PointVisual,
    PrimitiveVisual,
    SegmentVisual,
    TransformDiagnosticCode,
    SphereVisual,
    SurfaceQuadVisual,
    StockMarkerBatchV1,
    TextVisual,
    Texture2D,
    TickSpecKind,
    MinorTickKind,
    View2D,
    View2DLink,
    View3D,
    VisualAttachment,
    VectorVisual,
)
from .protocol.axes2 import AxisDomain, is_extra_guide, validate_scene_axes2
from .protocol.coord_transforms import validate_scene_xform
from .protocol.polar_guides import PolarAxisGuide, validate_scene_polar_guides
from .protocol.axes3d import Axes3DGuide, validate_scene_axes3d_guides
from .protocol.figure_title import rects_intersect
from .protocol.ids import validate_id
from .protocol.mixed_coordinates import validate_mixed_view
from .protocol.path_paint import validate_path_identity, validate_path_rectangle_view
from .protocol.coord_transforms import Interpolation
from .protocol.panels import ClipScope
from .protocol.stock_markers import validate_stock_marker_scene_inputs

SceneVisual = (
    PointVisual
    | PixelVisual
    | SphereVisual
    | VectorVisual
    | PrimitiveVisual
    | MarkerVisual
    | SegmentVisual
    | PathVisual
    | ImageVisual
    | TextVisual
    | MeshVisual
    | SurfaceQuadVisual
    | StockMarkerBatchV1
)


DEFAULT_SCENE_BACKGROUND_RGBA = (1.0, 1.0, 1.0, 1.0)


@dataclass(frozen=True, slots=True)
class Scene:
    """One logically immutable semantic scene ready for capability planning."""

    id: str
    panels: tuple[Panel, ...]
    panel_layout: PanelLayoutIntent
    visuals: tuple[SceneVisual, ...] = ()
    views2d: tuple[View2D, ...] = ()
    views3d: tuple[View3D, ...] = ()
    attachments: tuple[VisualAttachment, ...] = ()
    axis_guides: tuple[AxisGuide, ...] = ()
    panel_text_guides: tuple[PanelTextGuide, ...] = ()
    color_scales: tuple[ColorScale, ...] = ()
    colorbar_guides: tuple[ColorbarGuide, ...] = ()
    textures: tuple[Texture2D, ...] = ()
    transforms: tuple[AffineTransform2DResource, ...] = ()
    canvas_size: CanvasSize | None = None
    figure_layers: tuple[FigureImageLayer, ...] = ()
    legend_guides: tuple[LegendGuide, ...] = ()
    figure_title_guides: tuple[FigureTitleGuide, ...] = ()
    view2d_links: tuple[View2DLink, ...] = ()
    # GSP-SCENE-033: opaque RGBA in [0, 1] painted behind every panel and guide.
    background_rgba: tuple[float, float, float, float] = DEFAULT_SCENE_BACKGROUND_RGBA
    # ARCH-3D-1 (GSP-SCENE-050): at most one Axes3DGuide per View3D.
    axes3d_guides: tuple[Axes3DGuide, ...] = ()
    # ARCH-AXES-2 (GSP-VIEW-021): twin data domains, at most one per View2D dimension.
    axis_domains: tuple[AxisDomain, ...] = ()
    # ARCH-POLAR-1 P6 (GSP-SCENE-059): at most one PolarAxisGuide per polar projected View2D.
    polar_axis_guides: tuple[PolarAxisGuide, ...] = ()

    contour_bands: tuple[ContourBands, ...] = ()

    def __post_init__(self) -> None:
        """Reject ambiguous panel, view, visual, attachment, and guide relationships."""
        if type(self.panel_layout) is PlotTrackLayoutV1:
            # This profile requires exact tuples before any input conversion.
            _validate_plot_track_scene(self)
        # Validate the same collections the scene will retain, even for list inputs.
        for name in (
            "panels",
            "visuals",
            "views2d",
            "views3d",
            "attachments",
            "axis_guides",
            "panel_text_guides",
            "color_scales",
            "colorbar_guides",
            "textures",
            "transforms",
        ):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        from .zoom_scale import validate_zoom_scale_scene

        validate_zoom_scale_scene(self)
        validate_stock_marker_scene_inputs(self.visuals, self.views2d, self.attachments)
        validate_id(self.id)
        background = tuple(float(v) for v in self.background_rgba)
        if len(background) != 4 or not all(
            math.isfinite(v) and 0.0 <= v <= 1.0 for v in background
        ):
            raise ValueError("Scene.background_rgba must be four finite values in [0, 1]")
        if background[3] != 1.0:
            raise ValueError("Scene.background_rgba must be opaque (alpha 1)")
        object.__setattr__(self, "background_rgba", background)
        object.__setattr__(self, "figure_layers", tuple(self.figure_layers))
        if any(not isinstance(layer, FigureImageLayer) for layer in self.figure_layers):
            raise TypeError("Scene.figure_layers must contain only FigureImageLayer values")
        layer_ids = [layer.id for layer in self.figure_layers]
        if len(set(layer_ids)) != len(layer_ids):
            raise ValueError("figure layers must have unique ids")
        if self.figure_layers:
            if self.canvas_size is None:
                raise ValueError("figure layers require an explicit canvas_size")
            if (
                self.views3d
                or self.axis_guides
                or self.panel_text_guides
                or self.colorbar_guides
                or self.legend_guides
                or self.figure_title_guides
            ):
                raise ValueError("figure layers v1 require 2D panels without semantic guides")
            entities = (
                *self.panels,
                *self.views2d,
                *self.visuals,
                *self.textures,
                *self.color_scales,
                *self.transforms,
            )
            if set(layer_ids) & {self.id, *(item.id for item in entities)}:
                raise ValueError("figure layer ids must not collide with scene entities")
        if not self.panels:
            raise ValueError("Scene requires at least one panel")
        if type(self.panel_layout) is not PlotTrackLayoutV1 and not isinstance(
            self.panel_layout, ExplicitPanelLayoutV1
        ):
            raise TypeError("Scene.panel_layout must be an ExplicitPanelLayoutV1")
        panel_ids = [panel.id for panel in self.panels]
        if len(panel_ids) != len(set(panel_ids)):
            raise ValueError("Scene panels must have unique ids")
        placement_ids = (
            [cell.panel_id for cell in self.panel_layout.cells]
            if isinstance(self.panel_layout, PlotTrackLayoutV1)
            else [placement.panel_id for placement in self.panel_layout.placements]
        )
        if set(placement_ids) != set(panel_ids):
            missing = sorted(set(panel_ids) - set(placement_ids))
            unknown = sorted(set(placement_ids) - set(panel_ids))
            raise ValueError(
                "Scene.panel_layout must place every panel exactly once; "
                f"missing={missing}, unknown={unknown}"
            )
        if any(not isinstance(view, View2D) for view in self.views2d):
            raise TypeError("Scene.views2d must contain only View2D values")
        if any(not isinstance(view, View3D) for view in self.views3d):
            raise TypeError("Scene.views3d must contain only View3D values")
        views: tuple[View2D | View3D, ...] = (*self.views2d, *self.views3d)
        view_ids = [view.id for view in views]
        if len(view_ids) != len(set(view_ids)):
            raise ValueError("Scene views must have unique ids across views2d and views3d")
        view_panel_ids = [view.panel_id for view in views]
        if len(view_panel_ids) != len(set(view_panel_ids)):
            raise ValueError("a panel may have at most one primary data view")
        for view in views:
            if view.panel_id not in panel_ids:
                raise ValueError(f"view references unknown panel_id {view.panel_id!r}")

        visual_ids = [visual.id for visual in self.visuals]
        if len(visual_ids) != len(set(visual_ids)):
            raise ValueError("Scene visuals must have unique ids")
        attachments_by_visual: dict[str, VisualAttachment] = {}
        for attachment in self.attachments:
            if attachment.visual_id not in set(visual_ids):
                raise ValueError(
                    f"attachment references unknown visual_id {attachment.visual_id!r}"
                )
            if attachment.visual_id in attachments_by_visual:
                raise ValueError(
                    f"visual {attachment.visual_id!r} must have exactly one attachment"
                )
            attachments_by_visual[attachment.visual_id] = attachment
            if attachment.panel_id not in panel_ids:
                raise ValueError(f"attachment references unknown panel_id {attachment.panel_id!r}")
            if attachment.view_id is not None and attachment.view_id not in set(view_ids):
                raise ValueError(f"attachment references unknown view_id {attachment.view_id!r}")
        missing_attachments = sorted(set(visual_ids) - set(attachments_by_visual))
        if missing_attachments:
            raise ValueError(
                f"every visual requires exactly one attachment; missing={missing_attachments}"
            )

        for visual in self.visuals:
            if isinstance(visual, PathVisual):
                validate_path_identity(visual)
            attachment = attachments_by_visual[visual.id]
            dimension = _visual_dimension(visual)
            if (
                dimension == 3
                and isinstance(visual, (PixelVisual, VectorVisual, PrimitiveVisual, TextVisual))
                and visual.coordinate_space is not CoordinateSpace.DATA
            ):
                raise ValueError(
                    f"{type(visual).__name__} positions3d require CoordinateSpace.DATA"
                )
            if visual.coordinate_space is CoordinateSpace.AXES:
                if not isinstance(visual, TextVisual) or dimension != 2:
                    raise ValueError(
                        f"CoordinateSpace.AXES is only supported for 2D TextVisual; "
                        f"{visual.id!r} is a {type(visual).__name__}"
                    )
                if visual.transform is not None:
                    raise ValueError(
                        f"AXES TextVisual {visual.id!r} does not support a visual transform"
                    )
                if attachment.view_id is None or not isinstance(
                    self.view(attachment.view_id), View2D
                ):
                    raise ValueError(f"AXES visual {visual.id!r} requires a View2D attachment")
            if visual.coordinate_space is CoordinateSpace.NDC:
                if attachment.view_id is not None:
                    raise ValueError(f"NDC visual {visual.id!r} requires a viewless attachment")
                continue
            if attachment.view_id is None:
                raise ValueError(f"DATA visual {visual.id!r} requires an attachment view_id")
            view = self.view(attachment.view_id)
            if view.panel_id != attachment.panel_id:
                raise ValueError(
                    f"attachment panel_id {attachment.panel_id!r} does not match "
                    f"view panel_id {view.panel_id!r}"
                )
            if isinstance(visual, PathVisual):
                validate_path_rectangle_view(visual, view, attachment)
                if visual.infinite_line is not None:
                    from .protocol.infinite_lines import validate_infinite_line_view

                    validate_infinite_line_view(visual, view, attachment)
            if getattr(visual, "coordinate_mapping", None) is not None:
                assert isinstance(visual, (PathVisual, PrimitiveVisual))
                validate_mixed_view(visual, view)
                if (
                    attachment.x_domain_id is not None
                    or attachment.y_domain_id is not None
                    or attachment.interpolation is not Interpolation.CHORD
                    or attachment.clip_scope is not ClipScope.PLOT
                ):
                    raise ValueError(
                        "mixed coordinates require primary domains, CHORD and plot clipping"
                    )
            if isinstance(visual, SurfaceQuadVisual) and type(view) is not View3D:
                raise ValueError("SurfaceQuadVisual requires an exact primary linear View3D")
            if isinstance(visual, SurfaceQuadVisual) and (
                attachment.clip_scope is not ClipScope.PLOT
                or attachment.interpolation is not Interpolation.CHORD
                or attachment.x_domain_id is not None
                or attachment.y_domain_id is not None
            ):
                raise ValueError(
                    "SurfaceQuadVisual requires plot clipping, CHORD and no domain overrides"
                )
            expected_type = View3D if dimension == 3 else View2D
            if not isinstance(view, expected_type):
                raise ValueError(
                    f"{type(visual).__name__} DATA positions{dimension}d require "
                    f"{expected_type.__name__}"
                )
            if dimension == 3 and isinstance(visual, TextVisual) and visual.transform is not None:
                raise ValueError("TextVisual billboard3d does not support a 2D visual transform")

        for axis_guide in self.axis_guides:
            try:
                view = self.view(axis_guide.view_id)
            except KeyError as exc:
                raise ValueError(
                    f"axis guide references unknown view_id {axis_guide.view_id!r}"
                ) from exc
            if not isinstance(view, View2D):
                raise ValueError("AxisGuide requires a View2D")
            if axis_guide.grid_z_order is not None and any(
                view3d.panel_id == view.panel_id for view3d in self.views3d
            ):
                raise ValueError(
                    "GSP_VIEW2D_GRID_ORDER_UNSUPPORTED: grid_z_order applies to 2D panels "
                    "without a View3D"
                )
            if axis_guide.mirror_tick_marks or axis_guide.mirror_spine_visible:
                opposite = {
                    "bottom": "top",
                    "top": "bottom",
                    "left": "right",
                    "right": "left",
                }[axis_guide.side.value]
                if any(
                    other is not axis_guide
                    and other.view_id == axis_guide.view_id
                    and other.side.value == opposite
                    for other in self.axis_guides
                ):
                    raise ValueError(
                        f"axis guide {axis_guide.id!r} mirrors onto the {opposite} side, "
                        "which another guide of the view occupies"
                    )
            if is_extra_guide(axis_guide):
                continue  # ARCH-AXES-2: twin and secondary guides use their own scale rules
            scale = view.x_scale if axis_guide.dimension.value == "x" else view.y_scale
            if (
                axis_guide.tick_spec.kind is TickSpecKind.AUTO_MAXN_INTEGER_V1
                or axis_guide.tick_spec.kind is TickSpecKind.AUTO_MULTIPLE_V1
                or axis_guide.tick_spec.label_format is not None
            ) and not scale.is_linear:
                raise ValueError(
                    f"{TransformDiagnosticCode.VIEW2D_UNSUPPORTED_SCALE.value}: axis guide "
                    f"{axis_guide.id!r} uses {axis_guide.tick_spec.kind.value} ticks"
                    f" on a {scale.kind.value} axis"
                )
            if (
                not scale.is_linear
                and axis_guide.tick_spec.kind is TickSpecKind.AUTO_LINEAR_NICE_V0
            ):
                # GSP-SCENE-029 v1: automatic ticks for nonlinear scales come with the
                # scale-aware tick contract (C-TICKS); producers send explicit ticks.
                raise ValueError(
                    f"{TransformDiagnosticCode.VIEW2D_UNSUPPORTED_SCALE.value}: axis guide "
                    f"{axis_guide.id!r} uses linear automatic ticks on a {scale.kind.value} axis"
                )
            if (
                axis_guide.tick_spec.kind is TickSpecKind.AUTO_LOG_V1
                and scale.kind is not AxisScaleKind.LOG
            ):
                # GSP-SCENE-030: automatic log ticks place decades of a log axis.
                raise ValueError(
                    f"{TransformDiagnosticCode.VIEW2D_UNSUPPORTED_SCALE.value}: axis guide "
                    f"{axis_guide.id!r} uses auto-log-v1 ticks on a {scale.kind.value} axis"
                )
            if (
                axis_guide.tick_spec.kind is TickSpecKind.AUTO_SYMLOG_V1
                and scale.kind is not AxisScaleKind.SYMLOG
            ):
                # GSP-SCENE-034: automatic symlog ticks belong to a symlog axis.
                raise ValueError(
                    f"{TransformDiagnosticCode.VIEW2D_UNSUPPORTED_SCALE.value}: axis guide "
                    f"{axis_guide.id!r} uses auto-symlog-v1 ticks on a {scale.kind.value} axis"
                )
            minor = axis_guide.tick_spec.minor
            if (
                minor is not None
                and minor.kind is MinorTickKind.AUTO_LINEAR_V1
                and not scale.is_linear
            ):
                # GSP-SCENE-034: AutoMinorLocator subdivides linear major steps only.
                raise ValueError(
                    f"{TransformDiagnosticCode.VIEW2D_UNSUPPORTED_SCALE.value}: axis guide "
                    f"{axis_guide.id!r} uses auto-linear-v1 minor ticks on a "
                    f"{scale.kind.value} axis"
                )
        for text_guide in self.panel_text_guides:
            if text_guide.panel_id not in panel_ids:
                raise ValueError(
                    f"panel text guide references unknown panel_id {text_guide.panel_id!r}"
                )
        _validate_color_bands(self)
        primitive_scales = {
            v.id: v.color_encoding.color_scale_id
            for v in self.visuals
            if isinstance(v, PrimitiveVisual) and v.color_encoding is not None
        }
        if primitive_scales:
            scale_ids = [scale.id for scale in self.color_scales]
            for scale_id in set(primitive_scales.values()):
                if scale_id not in scale_ids:
                    raise ValueError(f"missing color scale: {scale_id}")
                if scale_ids.count(scale_id) > 1:
                    raise ValueError(f"ambiguous primitive color scale: {scale_id}")
        for colorbar_guide in self.colorbar_guides:
            if colorbar_guide.panel_id not in panel_ids:
                raise ValueError(
                    f"colorbar guide references unknown panel_id {colorbar_guide.panel_id!r}"
                )
            for visual_id in colorbar_guide.linked_visual_ids:
                if visual_id not in set(visual_ids):
                    raise ValueError(f"colorbar guide references unknown visual_id {visual_id!r}")
                if visual_id in primitive_scales and (
                    primitive_scales[visual_id] != colorbar_guide.color_scale_id
                    or attachments_by_visual[visual_id].panel_id != colorbar_guide.panel_id
                ):
                    raise ValueError(
                        f"colorbar guide must match primitive {visual_id!r} panel and color scale"
                    )
        object.__setattr__(self, "legend_guides", tuple(self.legend_guides))
        legend_ids = [guide.id for guide in self.legend_guides]
        if len(set(legend_ids)) != len(legend_ids):
            raise ValueError("legend guides must have unique ids")
        attached_panels = {a.visual_id: a.panel_id for a in self.attachments}
        for legend_guide in self.legend_guides:
            if not isinstance(legend_guide, LegendGuide):
                raise TypeError("Scene.legend_guides must contain only LegendGuide values")
            if legend_guide.panel_id not in panel_ids:
                raise ValueError(
                    f"legend guide references unknown panel_id {legend_guide.panel_id!r}"
                )
            for visual_id in legend_guide.linked_visual_ids:
                if attached_panels.get(visual_id) != legend_guide.panel_id:
                    raise ValueError(
                        f"legend guide {legend_guide.id!r} links visual {visual_id!r} "
                        "that is not attached to its panel"
                    )

        self._validate_figure_title_guides(panel_ids)
        self._validate_view2d_links()
        object.__setattr__(
            self,
            "axes3d_guides",
            validate_scene_axes3d_guides(
                self.axes3d_guides,
                views3d=self.views3d,
                other_view_ids=(view.id for view in self.views2d),
                entity_ids=(
                    self.id,
                    *panel_ids,
                    *(visual.id for visual in self.visuals),
                    *(guide.id for guide in self.axis_guides),
                ),
            ),
        )
        object.__setattr__(self, "axis_domains", tuple(self.axis_domains))
        # ARCH-XFORM-1 (GSP-VIEW-022/023) before ARCH-AXES-2: a guide on a projected view
        # reports the projection rule rather than a twin-domain one.
        validate_scene_xform(self)
        validate_scene_axes2(self)
        object.__setattr__(
            self,
            "polar_axis_guides",
            validate_scene_polar_guides(
                self.polar_axis_guides,
                views2d=self.views2d,
                other_view_ids=(view.id for view in self.views3d),
                entity_ids=(
                    self.id,
                    *panel_ids,
                    *(visual.id for visual in self.visuals),
                    *(guide.id for guide in self.axis_guides),
                    *(guide.id for guide in self.axes3d_guides),
                ),
            ),
        )

    def _validate_view2d_links(self) -> None:
        """GSP-SCENE-021: links name distinct View2Ds sharing one or both ranges."""
        object.__setattr__(self, "view2d_links", tuple(self.view2d_links))
        if any(not isinstance(link, View2DLink) for link in self.view2d_links):
            raise TypeError("Scene.view2d_links must contain only View2DLink values")
        link_ids = [link.id for link in self.view2d_links]
        if len(set(link_ids)) != len(link_ids):
            raise ValueError("view links must have unique ids")
        if self.view2d_links and self.figure_layers:
            raise ValueError("figure layers v1 do not support view links")
        views = {view.id: view for view in self.views2d}
        # Uniform navigation preserves a fixed BOX aspect when both limits
        # propagate together. A one-dimensional link could distort its peer.
        groups = {(link.dimension.value, frozenset(link.view_ids)) for link in self.view2d_links}
        seen: set[tuple[str, str]] = set()
        for link in self.view2d_links:
            ids = frozenset(link.view_ids)
            paired = ("x", ids) in groups and ("y", ids) in groups
            fixed = any(views[i].fixed_aspect for i in ids if i in views)

            first = None
            for view_id in link.view_ids:
                view = views.get(view_id)
                if view is None:
                    raise ValueError(f"view link {link.id!r} references unknown View2D {view_id!r}")
                if fixed and not (
                    paired
                    and view.fixed_aspect
                    and view.aspect_adjustable is AspectAdjustable.BOX
                    and view.box_aspect is None
                    and view.projection is None
                ):
                    raise ValueError(
                        f"GSP_VIEW2D_ASPECT_UNSUPPORTED: view link {link.id!r} cannot link "
                        f"fixed-aspect View2D {view_id!r}"
                    )
                key = (view_id, link.dimension.value)
                if key in seen:
                    raise ValueError(
                        f"View2D {view_id!r} is in more than one {link.dimension.value} view link"
                    )
                seen.add(key)
                scale_field = "x_scale" if link.dimension.value == "x" else "y_scale"
                value = (getattr(view, link.range_field), getattr(view, scale_field))
                if first is None:
                    first = value
                elif value[1] != first[1]:
                    raise ValueError(
                        f"{TransformDiagnosticCode.VIEW2D_LINK_SCALE_MISMATCH.value}: view link "
                        f"{link.id!r}: linked views must share one {scale_field}"
                    )
                elif value[0] != first[0]:
                    raise ValueError(
                        f"view link {link.id!r}: linked views must start with equal "
                        f"{link.range_field}"
                    )

    def _validate_figure_title_guides(self, panel_ids: list[str]) -> None:
        object.__setattr__(self, "figure_title_guides", tuple(self.figure_title_guides))
        if any(not isinstance(g, FigureTitleGuide) for g in self.figure_title_guides):
            raise TypeError("Scene.figure_title_guides must contain only FigureTitleGuide values")
        if len(self.figure_title_guides) > 1:
            raise ValueError("a scene has at most one figure title guide")
        entity_ids = {
            self.id,
            *panel_ids,
            *(view.id for view in self.views2d),
            *(v.id for v in self.views3d),
        }
        entity_ids |= {visual.id for visual in self.visuals}
        for guide in self.figure_title_guides:
            if guide.id in entity_ids:
                raise ValueError("figure title guide id must not collide with scene entities")
            if isinstance(self.panel_layout, PlotTrackLayoutV1):
                continue
            for placement in self.panel_layout.placements:
                if rects_intersect(guide.rect, placement.allocation_rect):
                    raise ValueError(
                        f"figure title band intersects panel allocation {placement.panel_id!r}"
                    )

    def view(self, view_id: str) -> View2D | View3D:
        """Return one view by semantic identity."""
        validate_id(view_id)
        views: tuple[View2D | View3D, ...] = (*self.views2d, *self.views3d)
        for view in views:
            if view.id == view_id:
                return view
        raise KeyError(view_id)

    def primary_view_for_panel(self, panel_id: str) -> View2D | View3D | None:
        """Return the panel's sole primary data view, if present."""
        validate_id(panel_id)
        views: tuple[View2D | View3D, ...] = (*self.views2d, *self.views3d)
        for view in views:
            if view.panel_id == panel_id:
                return view
        return None

    def attachment_for_visual(self, visual_id: str) -> VisualAttachment:
        """Return the sole attachment for one visual identity."""
        validate_id(visual_id)
        for attachment in self.attachments:
            if attachment.visual_id == visual_id:
                return attachment
        raise KeyError(visual_id)

    def visuals_for_panel(
        self, panel_id: str, *, include_hidden: bool = False
    ) -> tuple[SceneVisual, ...]:
        """Return panel visuals in stable attachment order."""
        validate_id(panel_id)
        by_id = {visual.id: visual for visual in self.visuals}
        indexed = [
            (index, attachment)
            for index, attachment in enumerate(self.attachments)
            if attachment.panel_id == panel_id and (include_hidden or attachment.visible)
        ]
        indexed.sort(key=lambda item: (item[1].z_order, item[0]))
        return tuple(by_id[attachment.visual_id] for _, attachment in indexed)


def is_panel_clippable_text(scene: Scene, attachment: VisualAttachment) -> bool:
    """GSP-SCENE-026: whether an attachment may use ClipScope.PANEL.

    Version 1 accepts 2D DATA and AXES ``TextVisual`` attachments on a ``View2D``.
    The adapter must advertise the corresponding clipping capability.
    """
    visual = next((v for v in scene.visuals if v.id == attachment.visual_id), None)
    return (
        isinstance(visual, TextVisual)
        and visual.coordinate_space in (CoordinateSpace.DATA, CoordinateSpace.AXES)
        and _visual_dimension(visual) == 2
        and any(view.id == attachment.view_id for view in scene.views2d)
    )


def _visual_dimension(visual: SceneVisual) -> int:
    if isinstance(visual, SurfaceQuadVisual):
        return 3
    if isinstance(visual, ImageVisual):
        return 2
    if isinstance(visual, SegmentVisual):
        return int(visual.start_positions.shape[1])
    return int(visual.positions.shape[1])


def _validate_color_bands(scene: Scene) -> None:
    from .protocol.color_mapping import map_scalar_values
    from .protocol.color_guides import guide_plan

    object.__setattr__(scene, "contour_bands", tuple(scene.contour_bands))
    if any(not isinstance(bands, ContourBands) for bands in scene.contour_bands):
        raise TypeError("Scene.contour_bands requires ContourBands resources")
    resources = {bands.id: bands for bands in scene.contour_bands}
    if len(resources) != len(scene.contour_bands):
        raise ValueError("contour bands must have unique ids")
    scales = {scale.id: scale for scale in scene.color_scales}
    if resources.keys() & scales.keys():
        raise ValueError("contour bands and color scales must have distinct resource ids")
    for visual in scene.visuals:
        for name in ("color_encoding", "fill_color_encoding", "face_color_encoding"):
            encoding = getattr(visual, name, None)
            if encoding is None or encoding.bands_id is None:
                continue
            if (
                not isinstance(visual, PrimitiveVisual)
                or visual.topology is not PrimitiveTopology.TRIANGLE_LIST
            ):
                raise ValueError("contour bands require a flat triangle-list PrimitiveVisual")
            if encoding.bands_id not in resources:
                raise ValueError("unknown contour bands resource")
            if encoding.color_scale_id not in scales:
                raise ValueError("missing contour color scale")
            bands = resources[encoding.bands_id]
            vertices = (
                np.arange(len(visual.positions)) if visual.indices is None else visual.indices
            )
            triangles = vertices.reshape(-1, 3)
            ordinals = encoding.band_ordinals
            if len(ordinals) != len(triangles):
                raise ValueError("one contour band ordinal required per triangle")
            representatives = np.asarray(
                [bands.representative(int(ordinal)) for ordinal in ordinals], dtype=np.float64
            )
            actual = encoding.values[triangles]
            for name in ("valid", "invalid_reasons"):
                payload = getattr(encoding, name)
                if payload is not None and np.any(
                    payload[triangles] != payload[triangles[:, 0]][:, None]
                ):
                    raise ValueError(
                        "contour triangle validity and reasons must agree across vertices"
                    )
            if not np.array_equal(
                actual, np.repeat(representatives.astype(encoding.values.dtype)[:, None], 3, axis=1)
            ):
                raise ValueError(
                    "contour triangle vertices must repeat the original representative"
                )
            # Quantized payloads must still select exactly the source representative's row.
            scale = scales[encoding.color_scale_id]
            if not np.array_equal(
                map_scalar_values(actual[:, 0], scale), map_scalar_values(representatives, scale)
            ):
                raise ValueError("contour representative precision changes its mapped color")
            vertex_bands: dict[int, int] = {}
            for triangle, ordinal in zip(triangles, ordinals):
                for vertex in triangle:
                    old = vertex_bands.setdefault(int(vertex), int(ordinal))
                    if old != ordinal:
                        raise ValueError("indexed contour vertices cannot alias two bands")
    for guide in scene.colorbar_guides:
        if guide.body.kind is not ColorbarBodyKind.BANDS:
            continue
        guide_bands = (
            resources.get(guide.body.bands_id) if guide.body.bands_id is not None else None
        )
        if guide_bands is None or guide.color_scale_id not in scales:
            raise ValueError("unknown guide bands or color scale")
        for visual in scene.visuals:
            if visual.id not in guide.linked_visual_ids:
                continue
            # A continuous mappable can supply an explicitly banded *guide*.
            # Only actual contour geometry has band identity of its own.
            encoding = next(
                (
                    getattr(visual, name)
                    for name in ("color_encoding", "fill_color_encoding", "face_color_encoding")
                    if getattr(visual, name, None) is not None
                ),
                None,
            )
            scale_id = (
                getattr(visual, "color_scale_id", None)
                if encoding is None
                else encoding.color_scale_id
            )
            if scale_id != guide.color_scale_id or (
                encoding is not None
                and encoding.bands_id is not None
                and encoding.bands_id != guide_bands.id
            ):
                raise ValueError("contour guide links must share band and scale identity")
            if not any(
                a.visual_id == visual.id and a.panel_id == guide.panel_id for a in scene.attachments
            ):
                raise ValueError("banded guide and linked visual must share a panel")
        guide_plan(scales[guide.color_scale_id], guide, bands=guide_bands)


def _track_initialized(record: object, cls: type[object], stage: str) -> None:
    if type(record) is not cls:
        raise TypeError(f"plot tracks: {stage} requires exact {cls.__name__}")
    try:
        assert is_dataclass(cls)
        for field in fields(cls):
            object.__getattribute__(record, field.name)
    except AttributeError:
        raise TypeError(f"plot tracks: {stage} has uninitialized fields") from None


def _validate_plot_track_scene(scene: Scene) -> None:
    """Strict opt-in relationships before the existing scene graph validation."""
    from .protocol.plot_tracks import _expect, _id, _region, _tuple, PlotTrackLayoutV1
    from .protocol import AspectPolicy, AspectAdjustable, ViewKind
    from .protocol.scales import AxisScale, LINEAR_SCALE

    _track_initialized(scene, Scene, "scene")
    _expect(scene.panel_layout, PlotTrackLayoutV1, "scene.panel_layout")
    assert isinstance(scene.panel_layout, PlotTrackLayoutV1)
    _id(scene.id, "scene.id")
    panels = _tuple(scene.panels, "scene.panels", 1, 31)
    views = _tuple(scene.views2d, "scene.views2d", 1, 31)
    for name in (
        "views3d",
        "axis_domains",
        "view2d_links",
        "polar_axis_guides",
        "figure_layers",
        "legend_guides",
        "colorbar_guides",
    ):
        if type(getattr(scene, name)) is not tuple:
            raise TypeError(f"plot tracks: {name} requires exact tuple")
        if getattr(scene, name):
            raise ValueError(f"plot tracks: {name} unsupported")
    panel_ids = []
    for panel in panels:
        _track_initialized(panel, Panel, "panel")
        _id(panel.id, "panel.id")
        if type(panel.msaa_samples) is not int or panel.msaa_samples not in (1, 4):
            raise ValueError(f"plot tracks: panel {panel.id} invalid msaa samples")
        panel_ids.append(panel.id)
    if len(set(panel_ids)) != len(panel_ids) or set(panel_ids) != {
        c.panel_id for c in scene.panel_layout.cells
    }:
        raise ValueError("plot tracks: one-to-one panel coverage required")
    view_ids, ownership = [], []
    for view in views:
        _track_initialized(view, View2D, "primary view")
        _id(view.id, "view.id")
        _id(view.panel_id, "view.panel_id")
        view_ids.append(view.id)
        ownership.append(view.panel_id)
        if (
            view.kind is not ViewKind.VIEW2D_LINEAR
            or view.projection is not None
            or view.aspect_policy is not AspectPolicy.AUTO
            or view.aspect_adjustable is not AspectAdjustable.BOX
            or view.box_aspect is not None
        ):
            raise ValueError(
                f"plot tracks: view {view.id} requires default primary linear AUTO profile"
            )
        for name, expected in (("data_aspect", 1.0),):
            value = getattr(view, name)
            if type(value) is not float or value != expected:
                raise ValueError(f"plot tracks: view {view.id}.{name} requires default")
        if (
            type(view.aspect_anchor) is not tuple
            or len(view.aspect_anchor) != 2
            or any(type(v) is not float for v in view.aspect_anchor)
            or view.aspect_anchor != (0.5, 0.5)
        ):
            raise ValueError(f"plot tracks: view {view.id} requires default aspect anchor")
        for scale in (view.x_scale, view.y_scale):
            _track_initialized(scale, AxisScale, "linear scale")
            for f in fields(AxisScale):
                value, expected = getattr(scale, f.name), getattr(LINEAR_SCALE, f.name)
                if type(value) is not type(expected) or (
                    value != expected if type(value) is float else value is not expected
                ):
                    raise ValueError(
                        f"plot tracks: view {view.id} requires canonical linear scales"
                    )
        # Revalidate and preserve ordered endpoints without mutating the view.
        from .protocol.plot_tracks import TrackViewV1

        TrackViewV1(view.panel_id, view.id, 0, view.x_range, view.y_range)
    if (
        len(set(view_ids)) != len(view_ids)
        or len(set(ownership)) != len(ownership)
        or set(ownership) != set(panel_ids)
    ):
        raise ValueError("plot tracks: one-to-one primary view ownership required")
    identities = {scene.id, *panel_ids, *view_ids}
    titles = _tuple(scene.figure_title_guides, "scene.figure_title_guides", 0, 1)
    if titles:
        title = titles[0]
        _track_initialized(title, FigureTitleGuide, "figure title")
        _id(title.id, "title.id")
        _region(title.rect, "title.rect", copy=True)
        if title.id in identities:
            raise ValueError(f"plot tracks: title {title.id} identity collision")
        identities.add(title.id)
    if scene.panel_layout.id in identities:
        raise ValueError(f"plot tracks: layout {scene.panel_layout.id} identity collision")


def track_request_for_scene(
    scene: Scene,
    target: TrackTargetV1,
    *,
    scene_revision: int,
    generation: int,
    view_revisions: tuple[tuple[str, int], ...],
) -> TrackRequestV1:
    """Copy current committed identities/ranges into a standalone arithmetic request."""
    from dataclasses import replace
    from .protocol.plot_tracks import (
        TrackTargetV1,
        TrackRequestV1,
        TrackViewV1,
        TrackTitleV1,
        _expect,
        _id,
        _int,
        _tuple,
    )

    _validate_plot_track_scene(scene)
    assert isinstance(scene.panel_layout, PlotTrackLayoutV1)
    replace(scene)  # Keep all ordinary graph validation on restored ingress.
    _expect(target, TrackTargetV1, "target")
    _tuple(
        view_revisions,
        "view_revisions",
        len(scene.panel_layout.cells),
        len(scene.panel_layout.cells),
    )
    by_panel = {view.panel_id: view for view in scene.views2d}
    copied = []
    for cell, pair in zip(scene.panel_layout.cells, view_revisions):
        _tuple(pair, "view_revisions pair", 2, 2)
        _id(pair[0], "view revision ID")
        _int(pair[1], "view revision")
        view = by_panel[cell.panel_id]
        if pair[0] != view.id:
            raise ValueError(f"view_revisions: expected {view.id} in cell order")
        copied.append(TrackViewV1(cell.panel_id, view.id, pair[1], view.x_range, view.y_range))
    title = (
        None
        if not scene.figure_title_guides
        else TrackTitleV1(scene.figure_title_guides[0].id, scene.figure_title_guides[0].rect)
    )
    return TrackRequestV1(
        scene.id, scene_revision, generation, scene.panel_layout, target, tuple(copied), title
    )


def replace_plot_track_layout(
    scene: Scene, replacement: PlotTrackLayoutV1, *, expected_revision: int
) -> Scene:
    from dataclasses import replace
    from .protocol.plot_tracks import PlotTrackLayoutV1, _expect, _int

    _validate_plot_track_scene(scene)
    assert isinstance(scene.panel_layout, PlotTrackLayoutV1)
    replace(scene)
    _expect(replacement, PlotTrackLayoutV1, "replacement")
    _int(expected_revision, "expected_revision")
    old = scene.panel_layout
    if expected_revision != old.revision or replacement.revision <= old.revision:
        raise ValueError(f"plot tracks {old.id}: stale/equal revision")
    if replacement.id != old.id or {c.panel_id: c.source_id for c in old.cells} != {
        c.panel_id: c.source_id for c in replacement.cells
    }:
        raise ValueError(f"plot tracks {old.id}: layout identity or panel/source topology changed")
    return replace(scene, panel_layout=replacement)


def require_plot_track_support(scene: Scene, capabilities: CapabilitySnapshot) -> None:
    from dataclasses import replace
    from .protocol.plot_tracks import (
        LAYOUT_PLOT_TRACKS_CAPABILITY,
        LAYOUT_PLOT_TRACKS_UNSUPPORTED,
    )
    from .protocol import CapabilitySnapshot

    if type(scene) is not Scene:
        raise TypeError("plot track support: exact Scene required")
    if _scene_layout_kind(scene) != "tracks":
        return
    _validate_plot_track_scene(scene)
    assert isinstance(scene.panel_layout, PlotTrackLayoutV1)
    replace(scene)
    try:
        _validate_inert_annotation(capabilities, CapabilitySnapshot, "capabilities")
    except TypeError as error:
        raise TypeError(f"{LAYOUT_PLOT_TRACKS_UNSUPPORTED}: {error}") from None
    except ValueError as error:
        raise ValueError(f"{LAYOUT_PLOT_TRACKS_UNSUPPORTED}: {error}") from None
    if not capabilities.snapshot_id:
        raise ValueError(f"{LAYOUT_PLOT_TRACKS_UNSUPPORTED}: initialized snapshot ID required")
    if type(capabilities) is not CapabilitySnapshot or type(capabilities.extensions) is not tuple:
        raise TypeError(f"{LAYOUT_PLOT_TRACKS_UNSUPPORTED}: exact capability evidence required")
    if any(type(value) is not str for value in capabilities.extensions):
        raise TypeError(f"{LAYOUT_PLOT_TRACKS_UNSUPPORTED}: plain extension strings required")
    if capabilities.extensions.count(LAYOUT_PLOT_TRACKS_CAPABILITY) != 1:
        raise ValueError(f"{LAYOUT_PLOT_TRACKS_UNSUPPORTED}: capability must occur exactly once")


def _require_explicit_mutation_layout(scene: Scene) -> None:
    if _scene_layout_kind(scene) == "tracks":
        raise ValueError("plot tracks: generic mutation/refresh is not enabled")


@lru_cache(maxsize=128)
def _protocol_fields(cls: type[object]) -> tuple[tuple[str, object], ...]:
    """Resolve the fixed schema once. Never cache a record or its validation result."""
    from typing import get_type_hints

    assert is_dataclass(cls)
    hints = get_type_hints(cls)
    return tuple((f.name, hints[f.name]) for f in fields(cls))


def _validate_inert_annotation(
    value: object, annotation: object, stage: str, active: set[int] | None = None
) -> None:
    """Revalidate existing typed records before invoking their legacy validators.

    Annotations come only from the closed protocol classes selected by the caller.
    Never ask an input object for conversion, equality, iteration or class hooks.
    """
    from dataclasses import is_dataclass, replace
    from enum import Enum
    from types import UnionType
    from typing import Any, Literal, Union, get_args, get_origin
    from .protocol.plot_tracks import _real

    active = set() if active is None else active
    origin, args = get_origin(annotation), get_args(annotation)
    if annotation is object or annotation is Any:
        kind = type(value)
        if kind is type(None) or kind is bool or kind is str or kind is int:
            return
        if kind is float:
            _real(value, stage)
            return
        if kind is tuple or kind is list:
            annotation = tuple[object, ...] if kind is tuple else list[object]
            origin, args = get_origin(annotation), get_args(annotation)
        elif kind is dict:
            annotation = dict[str, object]
            origin, args = dict, (str, object)
        else:
            raise TypeError(f"{stage}: inert plain metadata required")
    if origin is Union or origin is UnionType:
        for option in args:
            try:
                _validate_inert_annotation(value, option, stage, active)
                return
            except TypeError:
                pass
        raise TypeError(f"{stage}: invalid union type")
    if origin is Literal:
        if not any(type(value) is type(v) and value == v for v in args):
            raise TypeError(f"{stage}: invalid literal type/value")
        return
    if annotation is float:
        _real(value, stage)
        return
    if origin is tuple or origin is list or origin is dict:
        if type(value) is not origin:
            raise TypeError(f"{stage}: exact {origin.__name__} required")
        identity = id(value)
        if identity in active:
            raise TypeError(f"{stage}: cyclic metadata")
        active.add(identity)
        try:
            if origin is dict:
                assert isinstance(value, dict)
                for key, item in value.items():
                    _validate_inert_annotation(key, args[0], stage, active)
                    _validate_inert_annotation(item, args[1], stage, active)
            elif len(args) == 2 and args[1] is Ellipsis or origin is list:
                for item in value:
                    _validate_inert_annotation(item, args[0], stage, active)
            else:
                if len(value) != len(args):
                    raise TypeError(f"{stage}: tuple arity mismatch")
                for item, expected in zip(value, args):
                    _validate_inert_annotation(item, expected, stage, active)
        finally:
            active.remove(identity)
        return
    if type(value) is not annotation:
        raise TypeError(f"{stage}: exact annotated type required")
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        if not any(value is member for member in annotation):
            raise TypeError(f"{stage}: exact enum member required")
    elif is_dataclass(annotation):
        _track_initialized(value, annotation, stage)
        for name, expected in _protocol_fields(annotation):
            _validate_inert_annotation(getattr(value, name), expected, f"{stage}.{name}", active)
        assert is_dataclass(value) and not isinstance(value, type)
        replace(value)  # Original content invariants, after all operands are inert.


def _scene_layout_kind(scene: Scene) -> Literal["tracks", "explicit"]:
    """Closed authority dispatch, including restored values at public gates."""
    from .protocol.plot_tracks import PlotTrackLayoutV1, _expect

    _track_initialized(scene, Scene, "scene")
    layout = scene.panel_layout
    if type(layout) is PlotTrackLayoutV1:
        _expect(layout, PlotTrackLayoutV1, "scene.panel_layout")
        return "tracks"
    if type(layout) is ExplicitPanelLayoutV1:
        _validate_inert_annotation(layout, ExplicitPanelLayoutV1, "scene.panel_layout")
        return "explicit"
    raise TypeError("scene.panel_layout: exact validated explicit or plot-track authority required")
