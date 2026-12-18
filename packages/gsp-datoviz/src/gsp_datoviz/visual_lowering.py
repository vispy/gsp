"""Typed visual lowering into retained native resources."""

from __future__ import annotations

import ctypes
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from gsp.protocol import (
    TextAnchorY,
    TextMarkup,
    LAYOUT_ALIGNED_GRID_UNSUPPORTED,
    DepthMode,
    ImageVisual,
    MarkerSymbol,
    MarkerVisual,
    MeshShading,
    MeshVisual,
    PathVisual,
    PixelVisual,
    PointVisual,
    PrimitiveVisual,
    PrimitiveTopology,
    ScalarColorSlot,
    SegmentVisual,
    SphereVisual,
    SphereShading,
    StrokeCap,
    TextureFilter,
    TextVisual,
    VectorVisual,
    View2D,
    View3D,
    VisualFamily,
    VisualTransformBinding,
    project_view3d_data_point,
    validate_mesh_visual_texture2d_unlit,
    is_formula,
)
from gsp.protocol.color_mapping import (
    resolve_color_scale,
)
from gsp.protocol.visuals import CoordinateSpace

from gsp_datoviz.latest_api_contract import (
    datoviz_primitive_api_diagnostics,
)

from ._xform import projected_image_items
from ._paint_order import set_unlit_for_source_paint
from ._font_roles import text_font
from ._text_batches import add_text_visual_items, native_text_batches_enabled
from ._text_box import add_text_decoration
from ._text_markup import native_formula_box_extent, set_style_markup
from ._aligned_grid import aligned_panel_ids
from . import path_lines
from ._lighting import configure_sphere_panel_lights, configure_sphere_material
from ._state import (
    _PRIMITIVE_TOPOLOGY_NAMES,
    DVZ_ALPHA_BLENDED,
    DVZ_ALPHA_WBOIT,
    DVZ_COLOR_ROLE_LINEAR_COLOR,
    DVZ_COLOR_ROLE_SRGB_COLOR,
    DVZ_FIELD_DIM_2D,
    DVZ_FIELD_FILTER_LINEAR,
    DVZ_FIELD_FILTER_NEAREST,
    DVZ_FIELD_FORMAT_RGBA8_UNORM,
    DVZ_FIELD_SEMANTIC_COLOR,
    DVZ_MATERIAL_MODEL_UNLIT,
    DVZ_QUERY_CAPABILITY_FACE,
    DVZ_QUERY_CAPABILITY_ITEM,
    DVZ_QUERY_CAPABILITY_PIXEL,
    DatovizV04Unavailable,
    DatovizV04Unsupported,
    _RetainedFormulaBaseline,
    _RetainedView2DPositionUpload,
    _RetainedView3DMeshAttachment,
    _RetainedView3DTextAttachment,
    _ScalarVisualData,
)
from .colors import (
    _marker_fill_colors,
    _point_colors,
    _primitive_colors,
    _rgba8,
    _rgba8_broadcast,
)
from .geometry import (
    _adapt_visual_positions,
    _datoviz_mesh3d_plot_ndc_positions,
    _datoviz_mesh_payload,
    _diameters_from_pixel_diameters,
    _image_positions,
    _image_texcoords,
    _mesh3d_face_depth_order,
    _positions_3d,
    _record_transform_adaptation,
    _rgba8_image_visual,
    _validate_datoviz_mesh3d_visual,
)
from .layout import (
    _panel_pixel_size,
)
from ._axes3d import (
    active_data_offset,
    datoviz_depth_order_diagnostics,
    mesh_is_translucent,
    shift_data_positions,
)
from .native_api import (
    _add_visual_to_panel,
    _alpha_mode_value,
    apply_text_placement_domains,
    _ctypes_pointer_arg,
    _datoviz_marker_diagnostics,
    _datoviz_path_diagnostics,
    _datoviz_segment_diagnostics,
    _datoviz_texture2d_mesh_diagnostics,
    _datoviz_visual_coord_space,
    _enum_value,
    _expand_path_colors,
    _expand_path_widths,
    _is_null_handle,
    _marker_shapes,
    _preflight_datoviz_vector_api,
    _require_datoviz_success,
    _set_alpha_mode_if_translucent,
    _set_data_view_payload,
    _set_filled_point_style,
    _set_image_sampling,
    _set_marker_style,
    _set_path_dash,
    _set_path_subpaths,
    _set_query_capabilities,
    _set_visual_data,
    _set_visual_field,
    _set_visual_field_sampling,
    _set_visual_index_data,
    _stroke_cap_value,
    _stroke_join_value,
    _visual_attach_desc,
    datoviz_v04_mesh_diagnostics,
    datoviz_v04_sampled_field_diagnostics,
    datoviz_v04_sampled_field_ready,
    datoviz_v04_text_diagnostics,
    datoviz_v04_view3d_retained_data_ready,
)
from .text import (
    _assign_rgba8,
    _ndc_text_screen_position,
    _set_text_placement,
    _text_anchor_value,
    _text_anchor_x_value,
    _text_anchor_y_value,
    _text_placement,
    _text_placement_mode_value,
    _text_renderer_value,
)

if TYPE_CHECKING:
    from .protocol_renderer import DatovizV04ProtocolRenderer


def add_point_visual(self: DatovizV04ProtocolRenderer, visual: PointVisual) -> Any:
    """Create and attach a Datoviz point visual."""
    from ._zoom_scale import prepare_scale, retain_scale

    diameter_scale = prepare_scale(self, visual, "point")
    if visual.blend == "additive" and self.view3d is None:
        raise DatovizV04Unsupported(
            "Additive points require a 3D panel. Ordered 2D panels use source-over blending."
        )
    positions = _positions_3d(
        _adapt_visual_positions(
            visual.id,
            visual.positions,
            visual.transform,
            visual.coordinate_space,
            self.view,
            self.transform_resources,
            cpu_map_data_to_view=self._cpu_map_data_visuals_to_view,
            data_offset=active_data_offset(self),
        )
    )
    _record_transform_adaptation(self.transform_adaptations, visual.id, visual.transform)
    colors = _point_colors(visual, color_scales=self.color_scales)
    diameters = self._scale_canvas_px_array(
        _diameters_from_pixel_diameters(visual.sizes, positions.shape[0])
    )

    dvz_visual = self.dvz.dvz_point(self.scene, 0)
    if _is_null_handle(dvz_visual):
        raise DatovizV04Unsupported(
            "Datoviz point visual allocation failed (scene visual capacity reached?)"
        )
    _set_filled_point_style(self.dvz, dvz_visual)
    if visual.blend == "additive":
        alpha = getattr(self.dvz, "dvz_visual_set_alpha_mode", None)
        blend = getattr(self.dvz, "dvz_visual_set_blend_mode", None)
        mode = getattr(self.dvz, "DVZ_BLEND_ADDITIVE", None)
        if alpha is None or blend is None or mode is None:
            raise DatovizV04Unsupported("Additive points require Datoviz blend mode support")
        _require_datoviz_success(
            alpha(dvz_visual, _alpha_mode_value(self.dvz, "DVZ_ALPHA_BLENDED", DVZ_ALPHA_BLENDED)),
            "Datoviz additive point alpha configuration failed",
        )
        _require_datoviz_success(
            blend(dvz_visual, int(mode)), "Datoviz additive point blend configuration failed"
        )
    else:
        _set_alpha_mode_if_translucent(self.dvz, dvz_visual, colors)
    _set_query_capabilities(self.dvz, dvz_visual, DVZ_QUERY_CAPABILITY_ITEM)
    _set_visual_data(self.dvz, dvz_visual, "position", positions)
    _set_visual_data(self.dvz, dvz_visual, "color", colors)
    _set_visual_data(self.dvz, dvz_visual, "diameter_px", diameters)
    _add_visual_to_panel(
        self.dvz,
        self.panel,
        dvz_visual,
        _visual_attach_desc(
            self.dvz,
            coord_space=self._visual_coord_space(visual.coordinate_space),
            z_layer=self.grid_band,
        ),
    )
    retain_scale(self, visual, dvz_visual, "point", diameter_scale)
    self.visuals[visual.id] = dvz_visual
    self._retain_view2d_position_upload(
        visual.id,
        dvz_visual,
        "position",
        visual.positions,
        visual.transform,
        visual.coordinate_space,
    )
    if visual.color_encoding is not None:
        scale = resolve_color_scale(self.color_scales, visual.color_encoding.color_scale_id)
        self.scalar_visuals[visual.id] = _ScalarVisualData(
            visual_id=visual.id,
            visual_family=VisualFamily.POINT,
            item_kind="point",
            color_slot=ScalarColorSlot.COLOR,
            values=np.asarray(visual.color_encoding.values, dtype=np.float64),
            color_scale=scale,
            alpha=float(visual.color_encoding.alpha),
            valid=visual.color_encoding.valid,
            invalid_reasons=visual.color_encoding.invalid_reasons,
        )
    from ._scaled_point_query import certify_uploaded_draw

    certify_uploaded_draw(self, visual, dvz_visual)
    return dvz_visual


def add_pixel_visual(self: DatovizV04ProtocolRenderer, visual: PixelVisual) -> Any:
    """Create and attach a public Datoviz square-pixel visual."""
    is_3d = visual.positions.shape[1] == 3
    if is_3d:
        if visual.transform is not None:
            raise DatovizV04Unsupported(
                "Datoviz PixelVisual positions3d do not support a 2D transform"
            )
        if visual.coordinate_space is not CoordinateSpace.DATA or self.view3d is None:
            raise DatovizV04Unsupported(
                "Datoviz PixelVisual positions3d require DATA space and View3D"
            )
    elif visual.coordinate_space is CoordinateSpace.DATA and self.view is None:
        raise DatovizV04Unsupported("Datoviz PixelVisual DATA positions2d require View2D")
    positions = _positions_3d(
        _adapt_visual_positions(
            visual.id,
            visual.positions,
            visual.transform,
            visual.coordinate_space,
            self.view,
            self.transform_resources,
            cpu_map_data_to_view=self._cpu_map_data_visuals_to_view,
            data_offset=active_data_offset(self),
        )
    )
    _record_transform_adaptation(self.transform_adaptations, visual.id, visual.transform)
    colors = _rgba8_broadcast(visual.colors, positions.shape[0])
    sizes = self._scale_canvas_px_array(visual.pixel_size_values())
    dvz_visual = self.dvz.dvz_pixel(self.scene, 0)
    _set_alpha_mode_if_translucent(self.dvz, dvz_visual, colors)
    _set_query_capabilities(self.dvz, dvz_visual, DVZ_QUERY_CAPABILITY_ITEM)
    _set_visual_data(self.dvz, dvz_visual, "position", positions)
    _set_visual_data(self.dvz, dvz_visual, "color", colors)
    _set_visual_data(self.dvz, dvz_visual, "pixel_size_px", sizes)
    _add_visual_to_panel(
        self.dvz,
        self.panel,
        dvz_visual,
        _visual_attach_desc(
            self.dvz,
            coord_space=self._visual_coord_space(visual.coordinate_space),
            z_layer=self.grid_band,
        ),
    )
    self.visuals[visual.id] = dvz_visual
    self._retain_view2d_position_upload(
        visual.id,
        dvz_visual,
        "position",
        visual.positions,
        visual.transform,
        visual.coordinate_space,
    )
    return dvz_visual


def add_sphere_visual(self: DatovizV04ProtocolRenderer, visual: SphereVisual) -> Any:
    """Create accurate public Datoviz raycast sphere impostors."""
    if self.view3d is None:
        raise DatovizV04Unsupported("Datoviz SphereVisual DATA positions3d require View3D")
    missing = tuple(
        name
        for name in ("dvz_sphere", "dvz_sphere_set_mode")
        if not callable(getattr(self.dvz, name, None))
    )
    if missing:
        raise DatovizV04Unsupported(
            "Datoviz SphereVisual requires public callable(s): " + ", ".join(missing)
        )
    if not hasattr(self.dvz, "DVZ_SPHERE_MODE_RAYCAST_IMPOSTOR"):
        raise DatovizV04Unsupported(
            "Datoviz SphereVisual requires DVZ_SPHERE_MODE_RAYCAST_IMPOSTOR"
        )
    if visual.shading is not SphereShading.LEGACY and self.color_pipeline != "legacy_srgb_blend":
        raise DatovizV04Unsupported("sphere shading v1 requires color_pipeline='legacy_srgb_blend'")
    configure_sphere_panel_lights(self, explicit=visual.shading is SphereShading.LAMBERT)
    positions = np.ascontiguousarray(visual.positions, dtype=np.float32)
    colors = _rgba8_broadcast(visual.colors, positions.shape[0])
    radii = visual.radius_values()
    dvz_visual = self.dvz.dvz_sphere(self.scene, 0)
    if _is_null_handle(dvz_visual):
        raise DatovizV04Unavailable("Datoviz dvz_sphere() failed")
    _require_datoviz_success(
        self.dvz.dvz_sphere_set_mode(dvz_visual, self.dvz.DVZ_SPHERE_MODE_RAYCAST_IMPOSTOR),
        "Datoviz accurate sphere raycast mode setup failed",
    )
    configure_sphere_material(self, dvz_visual, visual.shading)
    _set_alpha_mode_if_translucent(self.dvz, dvz_visual, colors)
    _set_query_capabilities(self.dvz, dvz_visual, DVZ_QUERY_CAPABILITY_ITEM)
    _set_visual_data(self.dvz, dvz_visual, "position", positions)
    _set_visual_data(self.dvz, dvz_visual, "color", colors)
    _set_visual_data(self.dvz, dvz_visual, "radius", radii)
    _add_visual_to_panel(
        self.dvz,
        self.panel,
        dvz_visual,
        _visual_attach_desc(
            self.dvz,
            coord_space=self._visual_coord_space(CoordinateSpace.DATA),
            z_layer=self.grid_band,
        ),
    )
    self.visuals[visual.id] = dvz_visual
    return dvz_visual


def add_vector_visual(self: DatovizV04ProtocolRenderer, visual: VectorVisual) -> Any:
    """Create a public Datoviz straight vector visual with visual-wide style."""
    is_3d = visual.positions.shape[1] == 3
    if is_3d:
        if visual.transform is not None:
            raise DatovizV04Unsupported(
                "Datoviz VectorVisual positions3d do not support a 2D transform"
            )
        if visual.coordinate_space is not CoordinateSpace.DATA or self.view3d is None:
            raise DatovizV04Unsupported(
                "Datoviz VectorVisual positions3d require DATA space and View3D"
            )
    elif visual.coordinate_space is CoordinateSpace.DATA and self.view is None:
        raise DatovizV04Unsupported("Datoviz VectorVisual DATA positions2d require View2D")
    cap_values = _preflight_datoviz_vector_api(self.dvz)
    source_tails, source_heads = visual.endpoint_values()
    positions = _adapt_visual_positions(
        visual.id,
        source_tails,
        visual.transform,
        visual.coordinate_space,
        self.view,
        self.transform_resources,
        cpu_map_data_to_view=self._cpu_map_data_visuals_to_view,
        data_offset=active_data_offset(self),
    )
    endpoints = _adapt_visual_positions(
        visual.id,
        source_heads,
        visual.transform,
        visual.coordinate_space,
        self.view,
        self.transform_resources,
        cpu_map_data_to_view=self._cpu_map_data_visuals_to_view,
        data_offset=active_data_offset(self),
    )
    vectors = _positions_3d(endpoints - positions)
    positions3 = _positions_3d(positions)
    colors = _rgba8_broadcast(visual.colors, positions3.shape[0])
    widths = self._scale_canvas_px_array(visual.width_values())

    dvz_visual = self.dvz.dvz_vector(self.scene, 0)
    if _is_null_handle(dvz_visual):
        raise DatovizV04Unavailable("Datoviz dvz_vector() failed")
    try:
        style = self.dvz.dvz_vector_style()
    except Exception as exc:
        raise DatovizV04Unavailable(
            f"Datoviz dvz_vector_style() failed: {type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(style, self.dvz.DvzVectorStyle):
        raise DatovizV04Unsupported(
            "Datoviz dvz_vector_style() returned an incompatible DvzVectorStyle"
        )
    style.scale = 1.0
    style.anchor = int(self.dvz.DVZ_VECTOR_ANCHOR_TAIL)
    style.start_cap = cap_values[visual.start_cap]
    style.end_cap = cap_values[visual.end_cap]
    _require_datoviz_success(
        self.dvz.dvz_vector_set_style(dvz_visual, ctypes.byref(style)),
        "Datoviz vector style setup failed",
    )
    _set_alpha_mode_if_translucent(self.dvz, dvz_visual, colors)
    _set_query_capabilities(self.dvz, dvz_visual, DVZ_QUERY_CAPABILITY_ITEM)
    _set_visual_data(self.dvz, dvz_visual, "position", positions3)
    _set_visual_data(self.dvz, dvz_visual, "vector", vectors)
    _set_visual_data(self.dvz, dvz_visual, "color", colors)
    _set_visual_data(self.dvz, dvz_visual, "stroke_width_px", widths)
    _add_visual_to_panel(
        self.dvz,
        self.panel,
        dvz_visual,
        _visual_attach_desc(
            self.dvz,
            coord_space=self._visual_coord_space(visual.coordinate_space),
            z_layer=self.grid_band,
        ),
    )
    self.visuals[visual.id] = dvz_visual
    _record_transform_adaptation(self.transform_adaptations, visual.id, visual.transform)
    return dvz_visual


def add_primitive_visual(self: DatovizV04ProtocolRenderer, visual: PrimitiveVisual) -> Any:
    """Create a public Datoviz bounded primitive with optional public indices."""
    is_3d = visual.positions.shape[1] == 3
    if is_3d:
        if visual.transform is not None:
            raise DatovizV04Unsupported(
                "primitivevisual_transform_unsupported: Datoviz positions3d "
                "do not support a 2D transform"
            )
        if visual.coordinate_space is not CoordinateSpace.DATA or self.view3d is None:
            raise DatovizV04Unsupported(
                "primitivevisual_view3d_required: Datoviz positions3d require DATA space and View3D"
            )
    elif visual.coordinate_space is CoordinateSpace.DATA and self.view is None:
        raise DatovizV04Unsupported(
            "primitivevisual_view2d_required: Datoviz DATA positions2d require View2D"
        )
    if visual.offsets_px is not None:
        from ._marker_mesh import add_marker_mesh

        return add_marker_mesh(self, visual)
    diagnostics = datoviz_primitive_api_diagnostics(self.dvz, indexed=visual.indices is not None)
    if diagnostics:
        raise DatovizV04Unsupported(
            "primitivevisual_capability_unsupported: " + ", ".join(diagnostics)
        )
    topology_name = _PRIMITIVE_TOPOLOGY_NAMES[visual.topology]
    if visual.coordinate_mapping is not None and (
        self._cpu_map_data_visuals_to_view
        or active_data_offset(self) is not None
        or self.consumed_layout_snapshot is not None
    ):
        raise DatovizV04Unsupported("mixed coordinates require a retained 2D data transform")
    positions = _positions_3d(
        _adapt_visual_positions(
            visual.id,
            visual.positions,
            visual.transform,
            visual.coordinate_space,
            self.view,
            self.transform_resources,
            cpu_map_data_to_view=self._cpu_map_data_visuals_to_view,
            data_offset=active_data_offset(self),
        )
    )
    colors = _primitive_colors(visual, self.color_scales)
    dvz_visual = self.dvz.dvz_primitive(self.scene, int(getattr(self.dvz, topology_name)), 0)
    if _is_null_handle(dvz_visual):
        raise DatovizV04Unavailable("Datoviz dvz_primitive() failed")
    if not is_3d and self.view is not None and self.view3d is None:
        set_unlit_for_source_paint(self.dvz, dvz_visual)  # GSP-SCENE-031 SOURCE panel
    _set_alpha_mode_if_translucent(self.dvz, dvz_visual, colors)
    _set_query_capabilities(self.dvz, dvz_visual, DVZ_QUERY_CAPABILITY_ITEM)
    _set_visual_data(self.dvz, dvz_visual, "position", positions)
    _set_visual_data(self.dvz, dvz_visual, "color", colors)
    indices = visual.index_values()
    if indices is not None:
        _set_visual_index_data(self.dvz, dvz_visual, indices)
    _add_visual_to_panel(
        self.dvz,
        self.panel,
        dvz_visual,
        _visual_attach_desc(
            self.dvz,
            coord_space=self._visual_coord_space(visual.coordinate_space),
            z_layer=self.grid_band,
        ),
        coordinate_mapping=visual.coordinate_mapping,
    )
    encoding = visual.color_encoding
    if not is_3d and visual.topology is PrimitiveTopology.TRIANGLE_LIST and encoding is not None:
        self.scalar_visuals[visual.id] = _ScalarVisualData(
            visual_id=visual.id,
            visual_family="primitive",
            item_kind="triangle",
            color_slot=encoding.slot,
            values=encoding.values,
            color_scale=resolve_color_scale(self.color_scales, encoding.color_scale_id),
            alpha=encoding.alpha,
            valid=encoding.valid,
            invalid_reasons=encoding.invalid_reasons,
            triangles=visual,
            bands=(self.contour_bands or {}).get(encoding.bands_id)
            if encoding.bands_id is not None
            else None,
        )
    self.visuals[visual.id] = dvz_visual
    _record_transform_adaptation(self.transform_adaptations, visual.id, visual.transform)
    return dvz_visual


def update_point_visual(self: DatovizV04ProtocolRenderer, visual: PointVisual) -> None:
    """Update one retained point visual from semantic GSP state.

    This is an adapter operation used by bounded lifecycle/conformance probes. It keeps native
    handles private and deliberately rejects updates after close or for unknown visual IDs.
    """
    if self._closed:
        raise RuntimeError("Datoviz renderer is closed")
    native_visual = self.visuals.get(visual.id)
    if native_visual is None:
        raise ValueError(f"unknown retained point visual {visual.id!r}")

    if visual.zoom_scale.zoom_scale or visual.id in self._diameter_scale_draws:
        raise DatovizV04Unsupported("zoom-scaled point replacements require a fresh scene render")

    positions = _positions_3d(
        _adapt_visual_positions(
            visual.id,
            visual.positions,
            visual.transform,
            visual.coordinate_space,
            self.view,
            self.transform_resources,
            cpu_map_data_to_view=self._cpu_map_data_visuals_to_view,
            data_offset=active_data_offset(self),
        )
    )
    colors = _point_colors(visual, color_scales=self.color_scales)
    diameters = self._scale_canvas_px_array(
        _diameters_from_pixel_diameters(visual.sizes, positions.shape[0])
    )
    # Additive points always need the blended pipeline, including at full opacity.
    blended = visual.blend == "additive" or np.any(colors[:, 3] < 255)
    alpha_setter = getattr(self.dvz, "dvz_visual_set_alpha_mode", None)
    if alpha_setter is not None:
        from .native_api import _alpha_mode_value

        _require_datoviz_success(
            alpha_setter(
                native_visual,
                _alpha_mode_value(
                    self.dvz,
                    "DVZ_ALPHA_BLENDED" if blended else "DVZ_ALPHA_OPAQUE",
                    DVZ_ALPHA_BLENDED if blended else 0,
                ),
            ),
            "Datoviz point-update alpha configuration failed",
        )
    elif blended:
        raise DatovizV04Unsupported("Datoviz translucent updates require an alpha-mode setter")
    _set_visual_data(self.dvz, native_visual, "position", positions)
    _set_visual_data(self.dvz, native_visual, "color", colors)
    _set_visual_data(self.dvz, native_visual, "diameter_px", diameters)

    if visual.color_encoding is not None:
        scale = resolve_color_scale(self.color_scales, visual.color_encoding.color_scale_id)
        self.scalar_visuals[visual.id] = _ScalarVisualData(
            visual_id=visual.id,
            visual_family=VisualFamily.POINT,
            item_kind="point",
            color_slot=ScalarColorSlot.COLOR,
            values=np.asarray(visual.color_encoding.values, dtype=np.float64),
            color_scale=scale,
            alpha=float(visual.color_encoding.alpha),
            valid=visual.color_encoding.valid,
            invalid_reasons=visual.color_encoding.invalid_reasons,
        )

    for upload in self.retained_view2d_position_uploads:
        if upload.visual_id == visual.id:
            upload.positions = visual.positions
            upload.transform = visual.transform
            upload.coordinate_space = visual.coordinate_space
            break


def add_marker_visual(self: DatovizV04ProtocolRenderer, visual: MarkerVisual) -> Any:
    """Create and attach a Datoviz marker visual."""
    from ._zoom_scale import prepare_scale, retain_scale

    diameter_scale = prepare_scale(self, visual, "marker")
    if isinstance(visual.shape, MarkerSymbol):
        if visual.shape.kind == "path":
            from ._distance_marker import add_distance_marker

            return add_distance_marker(self, visual)
        from ._analytic_marker import add_analytic_marker

        return add_analytic_marker(self, visual)

    marker_diagnostics = _datoviz_marker_diagnostics(self.dvz)
    if marker_diagnostics:
        raise DatovizV04Unsupported(
            f"Datoviz v0.4 marker facade is unavailable: {', '.join(marker_diagnostics)}"
        )

    positions = _positions_3d(
        _adapt_visual_positions(
            visual.id,
            visual.positions,
            visual.transform,
            visual.coordinate_space,
            self.view,
            self.transform_resources,
            cpu_map_data_to_view=self._cpu_map_data_visuals_to_view,
            data_offset=active_data_offset(self),
        )
    )
    _record_transform_adaptation(self.transform_adaptations, visual.id, visual.transform)
    fill_colors = _marker_fill_colors(visual, color_scales=self.color_scales)
    diameters = self._scale_canvas_px_array(
        _diameters_from_pixel_diameters(visual.sizes, positions.shape[0])
    )

    angles = np.ascontiguousarray(visual.angle_values())
    shapes = _marker_shapes(self.dvz, visual.shape, positions.shape[0])

    dvz_visual = self.dvz.dvz_marker(self.scene, 0)
    if _is_null_handle(dvz_visual):
        raise DatovizV04Unsupported(
            "Datoviz marker visual allocation failed (scene visual capacity reached?)"
        )
    _set_marker_style(
        self.dvz,
        dvz_visual,
        visual.stroke_color,
        self._scale_canvas_px(visual.stroke_width),
    )
    _set_alpha_mode_if_translucent(self.dvz, dvz_visual, fill_colors)
    _set_query_capabilities(self.dvz, dvz_visual, DVZ_QUERY_CAPABILITY_ITEM)
    _set_visual_data(self.dvz, dvz_visual, "position", positions)
    _set_visual_data(self.dvz, dvz_visual, "color", fill_colors)
    _set_visual_data(self.dvz, dvz_visual, "diameter_px", diameters)
    _set_visual_data(self.dvz, dvz_visual, "angle", angles)
    _set_visual_data(self.dvz, dvz_visual, "shape", shapes)
    _add_visual_to_panel(
        self.dvz,
        self.panel,
        dvz_visual,
        _visual_attach_desc(
            self.dvz,
            coord_space=self._visual_coord_space(visual.coordinate_space),
            z_layer=self.grid_band,
        ),
    )
    retain_scale(self, visual, dvz_visual, "marker", diameter_scale)
    self.visuals[visual.id] = dvz_visual
    self._retain_view2d_position_upload(
        visual.id,
        dvz_visual,
        "position",
        visual.positions,
        visual.transform,
        visual.coordinate_space,
    )
    if visual.fill_color_encoding is not None:
        scale = resolve_color_scale(self.color_scales, visual.fill_color_encoding.color_scale_id)
        self.scalar_visuals[visual.id] = _ScalarVisualData(
            visual_id=visual.id,
            visual_family="marker",
            item_kind="marker",
            color_slot=ScalarColorSlot.FILL,
            values=np.asarray(visual.fill_color_encoding.values, dtype=np.float64),
            color_scale=scale,
            alpha=float(visual.fill_color_encoding.alpha),
            valid=visual.fill_color_encoding.valid,
            invalid_reasons=visual.fill_color_encoding.invalid_reasons,
        )
    return dvz_visual


def anchored_stroke_diagnostics(dvz: Any) -> tuple[str, ...]:
    """Why this runtime cannot draw ``segmentvisual.pixel_offset.v1`` (empty when it can).

    The glyph shader gained its analytic pixel rectangle with the native formula engine, so
    the formula entry points tell such a runtime from an older one.
    """
    required = (
        "dvz_glyph",
        "dvz_text_markup_check",
        "dvz_visual_set_alpha_mode",
        "dvz_visual_set_field",
        "dvz_sampled_field_desc",
        "dvz_sampled_field",
        "dvz_sampled_field_set_data",
        "dvz_field_data_view",
    )
    missing = [name for name in required if not callable(getattr(dvz, name, None))]
    if getattr(dvz, "DVZ_TEXT_MARKUP_MATHTEXT", None) is None:
        missing.append("DVZ_TEXT_MARKUP_MATHTEXT")
    return tuple(f"missing {name}" for name in missing)


_STROKE_PAD_PX = 1.0  # Margin for the antialiased edge, as for native formula rules.


def _anchored_stroke_quads(
    offsets: npt.NDArray[np.float64], widths: npt.NDArray[np.float64], cap: StrokeCap
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Return the glyph-frame bounds (+y down, unrotated, padded) and angles of strokes."""
    delta = offsets[:, 1] - offsets[:, 0]
    angles = np.arctan2(delta[:, 1], delta[:, 0])
    half = 0.5 * np.hypot(delta[:, 0], delta[:, 1])
    if cap is StrokeCap.SQUARE:
        half = half + 0.5 * widths
    # The glyph shader rotates local bounds about the anchor: undo it for the centre.
    center = offsets.mean(axis=1)
    c, s = np.cos(angles), np.sin(angles)
    x = c * center[:, 0] + s * center[:, 1]
    y = s * center[:, 0] - c * center[:, 1]
    dx, dy = half + _STROKE_PAD_PX, 0.5 * widths + _STROKE_PAD_PX
    bounds = np.stack([x - dx, y - dy, x + dx, y + dy], axis=1)
    return bounds.astype(np.float32), angles.astype(np.float32)


def _upload_anchored_stroke_bounds(
    self: DatovizV04ProtocolRenderer, visual: SegmentVisual, dvz_visual: Any
) -> None:
    """Write stroke rectangles; unlike stroke widths, glyph bounds are framebuffer pixels."""
    offsets = visual.offset_values()
    assert offsets is not None
    canvas = self.resolved_canvas
    scale = self._canvas_px_scale() * 0.5 * (canvas.device_scale_x + canvas.device_scale_y)
    widths = visual.width_values().astype(np.float64)
    bounds, angles = _anchored_stroke_quads(offsets * scale, widths * scale, visual.cap)
    _set_visual_data(self.dvz, dvz_visual, "bounds", np.repeat(bounds, 6, axis=0))
    _set_visual_data(self.dvz, dvz_visual, "angle", np.repeat(angles, 6))


def refresh_anchored_strokes(self: DatovizV04ProtocolRenderer, visual: SegmentVisual) -> None:
    """Rewrite the rectangles of a realized visual after the canvas display scale changed."""
    if visual.start_offsets_px is not None:
        _upload_anchored_stroke_bounds(self, visual, self.visuals[visual.id])


def _add_anchored_strokes(self: DatovizV04ProtocolRenderer, visual: SegmentVisual) -> Any:
    """Draw data-anchored screen-space strokes as analytic rectangles of one glyph visual."""
    diagnostics = anchored_stroke_diagnostics(self.dvz)
    if diagnostics:
        raise DatovizV04Unsupported(
            "segmentvisual.pixel_offset.v1 is unavailable: " + ", ".join(diagnostics)
        )
    anchors = np.asarray(
        np.repeat(visual.start_positions, 6, axis=0), dtype=np.float64
    )  # Two triangles per stroke.
    positions = _positions_3d(
        _adapt_visual_positions(
            visual.id,
            anchors,
            visual.transform,
            visual.coordinate_space,
            self.view,
            self.transform_resources,
            cpu_map_data_to_view=self._cpu_map_data_visuals_to_view,
            data_offset=active_data_offset(self),
        )
    )
    _record_transform_adaptation(self.transform_adaptations, visual.id, visual.transform)

    dvz_visual = self.dvz.dvz_glyph(self.scene, 0)
    if _is_null_handle(dvz_visual):
        raise DatovizV04Unsupported(
            "Datoviz glyph visual allocation failed (scene visual capacity reached?)"
        )
    _require_datoviz_success(
        self.dvz.dvz_visual_set_alpha_mode(
            dvz_visual, _alpha_mode_value(self.dvz, "DVZ_ALPHA_BLENDED", DVZ_ALPHA_BLENDED)
        ),
        "Datoviz alpha blending configuration failed",
    )
    # A negative first UV bound selects the analytic rectangle; the second is its padding.
    texcoords = np.tile(np.array([-1.0, _STROKE_PAD_PX, 0.0, 0.0], np.float32), (len(anchors), 1))
    _set_visual_data(self.dvz, dvz_visual, "position", positions)
    _upload_anchored_stroke_bounds(self, visual, dvz_visual)
    _set_visual_data(self.dvz, dvz_visual, "texcoords", texcoords)
    _set_visual_data(self.dvz, dvz_visual, "color", np.repeat(_rgba8(visual.colors), 6, axis=0))
    # The glyph pipeline needs a bound atlas, although rectangles never use its texel.
    from ._screen_geometry import bind_coverage

    bind_coverage(self, dvz_visual)
    _add_visual_to_panel(
        self.dvz,
        self.panel,
        dvz_visual,
        _visual_attach_desc(
            self.dvz,
            coord_space=self._visual_coord_space(visual.coordinate_space),
            z_layer=self.grid_band,
        ),
    )
    self.visuals[visual.id] = dvz_visual
    self._retain_view2d_position_upload(
        visual.id, dvz_visual, "position", anchors, visual.transform, visual.coordinate_space
    )
    return dvz_visual


def add_segment_visual(self: DatovizV04ProtocolRenderer, visual: SegmentVisual) -> Any:
    """Create and attach a Datoviz segment visual."""
    if visual.start_offsets_px is not None:
        return _add_anchored_strokes(self, visual)
    segment_diagnostics = _datoviz_segment_diagnostics(self.dvz)
    if segment_diagnostics:
        raise DatovizV04Unsupported(
            f"Datoviz v0.4 segment facade is unavailable: {', '.join(segment_diagnostics)}"
        )

    start_positions = _positions_3d(
        _adapt_visual_positions(
            visual.id,
            visual.start_positions,
            visual.transform,
            visual.coordinate_space,
            self.view,
            self.transform_resources,
            cpu_map_data_to_view=self._cpu_map_data_visuals_to_view,
            data_offset=active_data_offset(self),
        )
    )
    end_positions = _positions_3d(
        _adapt_visual_positions(
            visual.id,
            visual.end_positions,
            visual.transform,
            visual.coordinate_space,
            self.view,
            self.transform_resources,
            cpu_map_data_to_view=self._cpu_map_data_visuals_to_view,
            data_offset=active_data_offset(self),
        )
    )
    _record_transform_adaptation(self.transform_adaptations, visual.id, visual.transform)
    colors = _rgba8(visual.colors)
    widths = self._scale_canvas_px_array(np.ascontiguousarray(visual.width_values()))

    dvz_visual = self.dvz.dvz_segment(self.scene, 0)
    if _is_null_handle(dvz_visual):
        raise DatovizV04Unsupported(
            "Datoviz segment visual allocation failed (scene visual capacity reached?)"
        )
    cap = _stroke_cap_value(self.dvz, visual.cap)
    _require_datoviz_success(
        self.dvz.dvz_segment_set_caps(dvz_visual, cap, cap),
        "Datoviz segment cap configuration failed",
    )
    _set_alpha_mode_if_translucent(self.dvz, dvz_visual, colors)
    _set_query_capabilities(self.dvz, dvz_visual, DVZ_QUERY_CAPABILITY_ITEM)
    _set_visual_data(self.dvz, dvz_visual, "position_start", start_positions)
    _set_visual_data(self.dvz, dvz_visual, "position_end", end_positions)
    _set_visual_data(self.dvz, dvz_visual, "color", colors)
    _set_visual_data(self.dvz, dvz_visual, "stroke_width_px", widths)
    _add_visual_to_panel(
        self.dvz,
        self.panel,
        dvz_visual,
        _visual_attach_desc(
            self.dvz,
            coord_space=self._visual_coord_space(visual.coordinate_space),
            z_layer=self.grid_band,
        ),
    )
    self.visuals[visual.id] = dvz_visual
    self._retain_view2d_position_upload(
        visual.id,
        dvz_visual,
        "position_start",
        visual.start_positions,
        visual.transform,
        visual.coordinate_space,
    )
    self._retain_view2d_position_upload(
        visual.id,
        dvz_visual,
        "position_end",
        visual.end_positions,
        visual.transform,
        visual.coordinate_space,
    )
    return dvz_visual


def add_path_visual(self: DatovizV04ProtocolRenderer, visual: PathVisual) -> Any:
    """Create and attach a Datoviz path visual."""
    from gsp.protocol import PathCoverage

    if visual.coverage is PathCoverage.SINGLE_PAINT_RECTANGLE:
        from ._rectangle_query import add_rectangles

        return add_rectangles(self, visual)
    if visual.infinite_line is not None and (
        self._cpu_map_data_visuals_to_view
        or active_data_offset(self) is not None
        or self.consumed_layout_snapshot is not None
        or self.view is None
    ):
        raise DatovizV04Unsupported(
            "infinite_line_unsupported: requires a retained linear 2D data transform"
        )
    path_diagnostics = _datoviz_path_diagnostics(self.dvz)
    if path_diagnostics:
        raise DatovizV04Unsupported(
            f"Datoviz v0.4 path facade is unavailable: {', '.join(path_diagnostics)}"
        )

    if visual.coordinate_mapping is not None and (
        self._cpu_map_data_visuals_to_view
        or active_data_offset(self) is not None
        or self.consumed_layout_snapshot is not None
    ):
        raise DatovizV04Unsupported("mixed coordinates require a retained 2D data transform")
    positions = _positions_3d(
        _adapt_visual_positions(
            visual.id,
            visual.positions,
            visual.transform,
            visual.coordinate_space,
            self.view,
            self.transform_resources,
            cpu_map_data_to_view=self._cpu_map_data_visuals_to_view,
            data_offset=active_data_offset(self),
        )
    )
    _record_transform_adaptation(self.transform_adaptations, visual.id, visual.transform)
    colors = _expand_path_colors(visual, self.color_scales)
    widths = self._scale_canvas_px_array(_expand_path_widths(visual))
    subpaths = np.ascontiguousarray(np.array(visual.path_lengths, dtype=np.uint32))

    dvz_visual = self.dvz.dvz_path(self.scene, 0)
    if _is_null_handle(dvz_visual):
        raise DatovizV04Unsupported(
            "Datoviz path visual allocation failed (scene visual capacity reached?)"
        )
    cap = _stroke_cap_value(self.dvz, visual.cap)
    _require_datoviz_success(
        self.dvz.dvz_path_set_caps(dvz_visual, cap, cap),
        "Datoviz path cap configuration failed",
    )
    _require_datoviz_success(
        self.dvz.dvz_path_set_join(
            dvz_visual,
            _stroke_join_value(self.dvz, visual.join),
            float(visual.miter_limit),
        ),
        "Datoviz path join configuration failed",
    )
    _require_datoviz_success(
        _set_path_subpaths(self.dvz, dvz_visual, len(visual.path_lengths), subpaths),
        "Datoviz path subpath configuration failed",
    )
    # GSP-VIS-022: lengths scale with the canvas exactly like stroke widths.
    _set_path_dash(self.dvz, dvz_visual, visual.dash, self._canvas_px_scale(), visual.cap)
    _set_alpha_mode_if_translucent(self.dvz, dvz_visual, colors)
    if visual.infinite_line is None:
        _set_query_capabilities(self.dvz, dvz_visual, DVZ_QUERY_CAPABILITY_ITEM)
    _set_visual_data(self.dvz, dvz_visual, "position", positions)
    _set_visual_data(self.dvz, dvz_visual, "color", colors)
    _set_visual_data(self.dvz, dvz_visual, "stroke_width_px", widths)
    # The line mode needs configured data and style, and precedes first emission.
    decision = path_lines.request_mode(
        self.dvz, dvz_visual, path_lines.decide_new(self, visual, positions)
    )
    attach_desc = _visual_attach_desc(
        self.dvz,
        coord_space=self._visual_coord_space(visual.coordinate_space),
        z_layer=self.grid_band,
    )
    if visual.infinite_line is not None:
        _attach_infinite_line(self, dvz_visual, attach_desc, visual)
    else:
        _add_visual_to_panel(
            self.dvz,
            self.panel,
            dvz_visual,
            attach_desc,
            coordinate_mapping=visual.coordinate_mapping,
        )
    self.visuals[visual.id] = dvz_visual
    if visual.color_encoding is not None:
        encoding = visual.color_encoding
        # The native ID counts authored edges, including zero-length omitted edges.
        edge_ends = np.cumsum(np.asarray(visual.path_lengths, dtype=np.int64) - 1)
        self.scalar_visuals[visual.id] = _ScalarVisualData(
            visual_id=visual.id,
            visual_family="path",
            item_kind="path",
            color_slot=ScalarColorSlot.COLOR,
            values=np.asarray(encoding.values, dtype=np.float64),
            color_scale=resolve_color_scale(self.color_scales, encoding.color_scale_id),
            alpha=float(encoding.alpha),
            valid=encoding.valid,
            invalid_reasons=encoding.invalid_reasons,
            edge_ends=tuple(map(int, edge_ends)),
        )
    self.path_decisions[visual.id] = decision
    self._retain_view2d_position_upload(
        visual.id,
        dvz_visual,
        "position",
        visual.positions,
        visual.transform,
        visual.coordinate_space,
    )
    return dvz_visual


def _attach_infinite_line(
    self: DatovizV04ProtocolRenderer, dvz_visual: Any, attach_desc: Any, visual: PathVisual
) -> None:
    """Attach a native per-frame AxLine and check its committed segment against the witness.

    Native computes the segment from the panel's view at every frame; the state call computes
    it as the next frame will. A1: the witness (Matplotlib's segment for the source view) must
    match it (view-limit coordinates bit-equal, others within the A1 bound). The renderer keeps
    the status, case, generation, view and worst error ratio as diagnostics.
    """
    from gsp.protocol import InfiniteLineSpace
    from gsp.protocol.infinite_lines import segment_matches

    dvz = self.dvz
    spec = visual.infinite_line
    assert spec is not None
    desc = dvz.DvzInfiniteLineDesc()
    desc.struct_size = ctypes.sizeof(desc)
    desc.mode = (
        dvz.DVZ_INFINITE_LINE_THROUGH if spec.through is not None else dvz.DVZ_INFINITE_LINE_SLOPE
    )
    desc.anchor_space = (
        dvz.DVZ_INFINITE_LINE_SPACE_PLOT_FRACTION
        if spec.space is InfiniteLineSpace.PLOT_FRACTION
        else dvz.DVZ_INFINITE_LINE_SPACE_DATA
    )
    desc.flags = 0
    desc.anchor[0], desc.anchor[1] = spec.anchor
    if spec.through is not None:
        desc.through[0], desc.through[1] = spec.through
    else:
        desc.slope = float(spec.slope)  # type: ignore[arg-type]
    _require_datoviz_success(
        dvz.dvz_panel_add_visual_infinite_line(self.panel, dvz_visual, attach_desc, desc),
        "Datoviz infinite line attachment failed",
    )
    state = dvz.DvzInfiniteLineState()
    state.struct_size = ctypes.sizeof(state)
    _require_datoviz_success(
        dvz.dvz_panel_infinite_line_state(self.panel, dvz_visual, state),
        "Datoviz infinite line state query failed",
    )
    record: dict[str, Any] = {
        "status": int(state.status),
        "reason": int(state.reason),
        "case": int(state.line_case),
        "generation": int(state.generation),
        "view_x": (state.view_x[0], state.view_x[1]),
        "view_y": (state.view_y[0], state.view_y[1]),
        "start": (state.start[0], state.start[1]),
        "stop": (state.stop[0], state.stop[1]),
    }
    self.infinite_line_states[visual.id] = record
    view = self.view
    assert view is not None
    self.infinite_line_checks.append(
        (
            visual.id,
            self.panel,
            dvz_visual,
            spec,
            (tuple(map(float, view.x_range)), tuple(map(float, view.y_range))),
            (
                (float(visual.positions[0][0]), float(visual.positions[0][1])),
                (float(visual.positions[1][0]), float(visual.positions[1][1])),
            ),
        )
    )
    if state.status != dvz.DVZ_INFINITE_LINE_OK:
        raise DatovizV04Unsupported(
            f"infinite_line_refused: native status {record['status']} reason {record['reason']}"
        )
    positions = np.asarray(visual.positions, dtype=np.float64)
    witness = (
        (float(positions[0, 0]), float(positions[0, 1])),
        (float(positions[1, 0]), float(positions[1, 1])),
    )
    ok, worst = segment_matches(
        spec, record["view_x"], record["view_y"], witness, (record["start"], record["stop"])
    )
    record["worst_ratio"] = worst
    if not ok:
        raise DatovizV04Unsupported(
            f"infinite_line_stale: native segment does not match the witness for view "
            f"{record['view_x']}, {record['view_y']} (worst {worst:.3g} of the bound)"
        )


def verify_committed_infinite_lines(self: DatovizV04ProtocolRenderer) -> None:
    """Gate every readback (DESIGN section 5): each line committed Matplotlib's segment.

    The state must be OK with a nonzero generation (a prepared frame), the panel must still
    show the source view (else STALE: the witness covers the static source view only), and the
    committed segment must match the witness under A1. Diagnostics keep the worst ratio.
    """
    from gsp.protocol.infinite_lines import segment_matches

    dvz = self.dvz
    for visual_id, panel, dvz_visual, spec, (vx, vy), witness in self.infinite_line_checks:
        state = dvz.DvzInfiniteLineState()
        state.struct_size = ctypes.sizeof(state)
        _require_datoviz_success(
            dvz.dvz_panel_infinite_line_state(panel, dvz_visual, state),
            "Datoviz infinite line state query failed",
        )
        if int(state.status) != int(dvz.DVZ_INFINITE_LINE_OK) or int(state.generation) == 0:
            raise DatovizV04Unsupported(
                f"infinite_line_refused: {visual_id!r} committed no segment "
                f"(status {int(state.status)}, reason {int(state.reason)}, "
                f"generation {int(state.generation)})"
            )
        committed = (
            (float(state.view_x[0]), float(state.view_x[1])),
            (float(state.view_y[0]), float(state.view_y[1])),
        )
        if committed != (vx, vy):
            raise DatovizV04Unsupported(
                f"infinite_line_stale: {visual_id!r} view {committed} left the source view "
                f"{(vx, vy)}"
            )
        got = ((state.start[0], state.start[1]), (state.stop[0], state.stop[1]))
        ok, worst = segment_matches(spec, vx, vy, witness, got)
        if not ok:
            raise DatovizV04Unsupported(
                f"infinite_line_mismatch: {visual_id!r} committed {got}, Matplotlib drew "
                f"{witness} (worst {worst:.3g} of the A1 bound)"
            )
        self.infinite_line_states[visual_id].update(
            committed_generation=int(state.generation), committed_worst_ratio=worst
        )


def add_image_visual(self: DatovizV04ProtocolRenderer, visual: ImageVisual) -> Any:
    """Create and attach a Datoviz image visual in DATA or NDC coordinates."""
    pixels = _rgba8_image_visual(visual, color_scales=self.color_scales)
    positions = _image_positions(visual.extent)
    texcoords = _image_texcoords(visual.origin)
    height, width = pixels.shape[:2]

    dvz_visual = self.dvz.dvz_image(self.scene, 0)
    if _is_null_handle(dvz_visual):
        raise DatovizV04Unsupported(
            "Datoviz image visual allocation failed (scene visual capacity reached?)"
        )
    _set_alpha_mode_if_translucent(self.dvz, dvz_visual, pixels.reshape(-1, 4))
    _set_image_sampling(self.dvz, dvz_visual, visual.interpolation)
    _set_query_capabilities(
        self.dvz, dvz_visual, DVZ_QUERY_CAPABILITY_ITEM | DVZ_QUERY_CAPABILITY_PIXEL
    )
    # ARCH-XFORM-1: projected panels sample DATA images through the native GPU inverse,
    # which needs the generated-quad item form instead of an explicit vertex quad.
    projected_items = projected_image_items(getattr(self, "view", None), visual)
    if projected_items is not None:
        for name, values in projected_items.items():
            _set_visual_data(self.dvz, dvz_visual, name, values)
    else:
        _set_visual_data(self.dvz, dvz_visual, "position", positions)
        _set_visual_data(self.dvz, dvz_visual, "texcoords", texcoords)
    if datoviz_v04_sampled_field_ready(self.dvz):
        sampled_field = self._create_rgba8_sampled_field(pixels, width, height)
        if not _set_visual_field(self.dvz, dvz_visual, "field", sampled_field):
            raise DatovizV04Unsupported("Datoviz sampled-field image binding failed")
        self.sampled_fields[visual.id] = sampled_field
    else:
        raise DatovizV04Unavailable(
            "Datoviz scalar/image field binding is unavailable: "
            + "; ".join(datoviz_v04_sampled_field_diagnostics(self.dvz))
        )
    _add_visual_to_panel(
        self.dvz,
        self.panel,
        dvz_visual,
        _visual_attach_desc(
            self.dvz,
            coord_space=self._visual_coord_space(visual.coordinate_space),
            z_layer=self.grid_band,
        ),
    )
    self.visuals[visual.id] = dvz_visual
    if visual.color_scale_id is not None:
        scale = resolve_color_scale(self.color_scales, visual.color_scale_id)
        self.scalar_visuals[visual.id] = _ScalarVisualData(
            visual_id=visual.id,
            visual_family=VisualFamily.IMAGE,
            item_kind="texel",
            image=visual,
            valid=visual.valid,
            invalid_reasons=visual.invalid_reasons,
            color_slot=ScalarColorSlot.IMAGE,
            values=np.asarray(visual.image, dtype=np.float64),
            color_scale=scale,
        )
    return dvz_visual


def add_mesh_visual(self: DatovizV04ProtocolRenderer, visual: MeshVisual) -> Any:
    """Create and attach a bounded Datoviz triangle mesh visual."""
    texture2d_unlit = visual.canonical_shading() is MeshShading.TEXTURE2D_UNLIT
    if texture2d_unlit:
        diagnostics = _datoviz_texture2d_mesh_diagnostics(self.dvz)
        if diagnostics:
            raise DatovizV04Unsupported(
                "meshvisual_material_texture2d_unlit_unsupported: " + "; ".join(diagnostics)
            )
        validate_mesh_visual_texture2d_unlit(visual, texture_resources=self.texture_resources or {})
    is_3d_mesh = visual.positions.shape[1] == 3
    # ARCH-3D-1 section D: a translucent unlit DATA mesh on the retained View3D path uses
    # native weighted blended transparency, tested against opaque depth (session preflight
    # reports the adaptation). Every other translucent 3D mesh keeps the strict refusal.
    translucent_wboit = (
        is_3d_mesh
        and mesh_is_translucent(visual)
        and visual.coordinate_space is CoordinateSpace.DATA
        and visual.canonical_shading() is MeshShading.UNLIT_RGBA
        and visual.depth_test is not DepthMode.DISABLED
        and datoviz_v04_view3d_retained_data_ready(self.dvz)
        and not datoviz_depth_order_diagnostics(self.dvz)
    )
    if is_3d_mesh:
        _validate_datoviz_mesh3d_visual(visual, self.view3d, translucent_wboit=translucent_wboit)
    diagnostics = datoviz_v04_mesh_diagnostics(self.dvz)
    if diagnostics:
        raise DatovizV04Unsupported(
            "Datoviz v0.4 MeshVisual support is unavailable: " + "; ".join(diagnostics)
        )

    face_order: npt.NDArray[np.int64] | None = None
    adapted_positions: npt.NDArray[np.float32] | npt.NDArray[np.float64]
    retained_view3d_data_path = (
        is_3d_mesh
        and visual.coordinate_space is CoordinateSpace.DATA
        and datoviz_v04_view3d_retained_data_ready(self.dvz)
    )
    if retained_view3d_data_path:
        adapted_positions = np.ascontiguousarray(
            np.asarray(
                shift_data_positions(visual.id, visual.positions, active_data_offset(self)),
                dtype=np.float32,
            )
        )
    elif is_3d_mesh:
        panel_width, panel_height = _panel_pixel_size(self.width, self.height, self.panel_bounds)
        adapted_positions = _datoviz_mesh3d_plot_ndc_positions(
            visual,
            view3d=self.view3d,
            aspect_ratio=panel_width / panel_height,
        )
        if visual.depth_test is not DepthMode.DISABLED:
            face_order = _mesh3d_face_depth_order(adapted_positions[:, 2], visual.faces)
    else:
        adapted_positions = _adapt_visual_positions(
            visual.id,
            visual.positions,
            visual.transform,
            visual.coordinate_space,
            self.view,
            self.transform_resources,
            cpu_map_data_to_view=self._cpu_map_data_visuals_to_view,
            data_offset=active_data_offset(self),
        )
    _record_transform_adaptation(self.transform_adaptations, visual.id, visual.transform)
    positions, colors, indices = _datoviz_mesh_payload(
        visual,
        adapted_positions,
        view3d=self.view3d,
        face_order=face_order,
    )
    dvz_visual = self.dvz.dvz_mesh(self.scene, 0)
    if _is_null_handle(dvz_visual):
        raise DatovizV04Unsupported(
            "Datoviz mesh visual allocation failed (scene visual capacity reached?)"
        )
    _set_visual_data(self.dvz, dvz_visual, "position", positions)
    _set_visual_data(self.dvz, dvz_visual, "color", colors)
    _set_visual_index_data(self.dvz, dvz_visual, indices)
    if texture2d_unlit:
        self._configure_texture2d_unlit_mesh(dvz_visual, visual, positions)
    elif not is_3d_mesh and self.view is not None and self.view3d is None:
        set_unlit_for_source_paint(self.dvz, dvz_visual)  # GSP-SCENE-031 SOURCE panel
    if is_3d_mesh:
        self.retained_view3d_update_stats.vertex_uploads += 1
        self.retained_view3d_update_stats.index_uploads += 1
        self.retained_view3d_update_stats.visual_rebuilds += 1
    native_depth_test = (
        True
        if translucent_wboit
        else visual.depth_test is not DepthMode.DISABLED
        and visual.depth_write is not DepthMode.DISABLED
        if retained_view3d_data_path
        else False
        if is_3d_mesh
        else visual.depth_test is DepthMode.ENABLED
    )
    _require_datoviz_success(
        self.dvz.dvz_visual_set_depth_test(dvz_visual, native_depth_test),
        "Datoviz mesh depth-test configuration failed",
    )
    if translucent_wboit:
        _require_datoviz_success(
            self.dvz.dvz_visual_set_alpha_mode(
                dvz_visual, _alpha_mode_value(self.dvz, "DVZ_ALPHA_WBOIT", DVZ_ALPHA_WBOIT)
            ),
            "Datoviz weighted-transparency configuration failed",
        )
    else:
        _set_alpha_mode_if_translucent(self.dvz, dvz_visual, colors)
    query_capabilities = DVZ_QUERY_CAPABILITY_ITEM
    if is_3d_mesh and visual.coordinate_space is CoordinateSpace.DATA:
        query_capabilities |= getattr(
            self.dvz, "DVZ_QUERY_CAPABILITY_FACE", DVZ_QUERY_CAPABILITY_FACE
        )
    _set_query_capabilities(self.dvz, dvz_visual, query_capabilities)
    _add_visual_to_panel(
        self.dvz,
        self.panel,
        dvz_visual,
        _visual_attach_desc(
            self.dvz,
            coord_space=(
                "data"
                if retained_view3d_data_path
                else "view"
                if is_3d_mesh
                else self._visual_coord_space(visual.coordinate_space)
            ),
            z_layer=round(visual.order),
            controller_mode=(
                "apply" if retained_view3d_data_path else "fixed" if is_3d_mesh else "apply"
            ),
        ),
    )
    self.visuals[visual.id] = dvz_visual
    if retained_view3d_data_path:
        self.retained_view3d_meshes.append(
            _RetainedView3DMeshAttachment(
                visual_id=visual.id,
                native_visual=dvz_visual,
            )
        )
    return dvz_visual


def _configure_texture2d_unlit_mesh(
    self: DatovizV04ProtocolRenderer,
    dvz_visual: Any,
    visual: MeshVisual,
    positions: npt.NDArray[np.float32],
) -> None:
    """Bind strict RGBA8 nearest-or-linear unlit Texture2D mesh state."""
    if visual.texture2d_id is None or visual.uvs is None:
        raise DatovizV04Unsupported("texture2d_unlit mesh is missing texture or UV data")
    texture = (self.texture_resources or {}).get(visual.texture2d_id)
    if texture is None:
        raise DatovizV04Unsupported(
            f"texture2d_unknown_id: unknown Texture2D id {visual.texture2d_id!r}"
        )

    texcoords = np.ascontiguousarray(np.asarray(visual.uvs, dtype=np.float32))
    texcoords = texcoords.copy()
    texcoords[:, 1] = 1.0 - texcoords[:, 1]
    normals = np.zeros((positions.shape[0], 3), dtype=np.float32)
    normals[:, 2] = 1.0
    _set_visual_data(self.dvz, dvz_visual, "normal", normals)
    _set_visual_data(self.dvz, dvz_visual, "texcoords", texcoords)

    height, width = texture.image.shape[:2]
    sampled_field = self._create_rgba8_sampled_field(
        texture.image,
        width,
        height,
        color_role=DVZ_COLOR_ROLE_LINEAR_COLOR,
    )
    if not _set_visual_field(self.dvz, dvz_visual, "texture", sampled_field):
        raise DatovizV04Unsupported("Datoviz textured-mesh field binding failed")

    sampling = self.dvz.dvz_field_sampling_desc()
    if visual.texture_filter is TextureFilter.LINEAR:
        filter_member = "DVZ_FIELD_FILTER_LINEAR"
        filter_fallback = DVZ_FIELD_FILTER_LINEAR
    else:
        filter_member = "DVZ_FIELD_FILTER_NEAREST"
        filter_fallback = DVZ_FIELD_FILTER_NEAREST
    sampling.min_filter = _enum_value(self.dvz, "DvzFieldFilter", filter_member, filter_fallback)
    sampling.mag_filter = sampling.min_filter
    _require_datoviz_success(
        _set_visual_field_sampling(self.dvz, dvz_visual, "texture", sampling),
        "Datoviz textured-mesh field-slot sampling configuration failed",
    )

    material = self.dvz.dvz_material_desc()
    material.model = _enum_value(
        self.dvz,
        "DvzMaterialModel",
        "DVZ_MATERIAL_MODEL_UNLIT",
        DVZ_MATERIAL_MODEL_UNLIT,
    )
    _require_datoviz_success(
        self.dvz.dvz_visual_set_material(dvz_visual, _ctypes_pointer_arg(material)),
        "Datoviz textured-mesh unlit material configuration failed",
    )
    self.sampled_fields[visual.id] = sampled_field


def _formula_text_anchor_y(
    self: DatovizV04ProtocolRenderer,
    text: str,
    markup: TextMarkup,
    anchor: TextAnchorY,
    size_px: float,
    style: Any,
) -> tuple[float, bool]:
    # Native math also handles a single-line escaped dollar through its formula path.
    native_formula = is_formula(text, markup) or (
        markup is TextMarkup.MATHTEXT and r"\$" in text and "\n" not in text
    )
    if not native_formula or anchor is not TextAnchorY.BASELINE:
        return _text_anchor_y_value(anchor), False
    # Explicit genfrac rule thickness is in output pixels. Measure at the emitted
    # size so the line-box fraction also matches a scaled display.
    screen_scale = (self.resolved_canvas.device_scale_x + self.resolved_canvas.device_scale_y) / 2.0
    box = native_formula_box_extent(self.dvz, self.scene, text, size_px * screen_scale, style)
    if box is None:
        raise DatovizV04Unsupported(
            "GSP_TEXT_MARKUP_UNSUPPORTED: formula baseline needs native box metrics"
        )
    return _text_anchor_y_value(anchor, formula_box=box), True


def add_text_visual(self: DatovizV04ProtocolRenderer, visual: TextVisual) -> Any:
    """Create retained 2D text or projected screen-facing 3D billboards."""
    diagnostics = datoviz_v04_text_diagnostics(self.dvz)
    if diagnostics:
        raise DatovizV04Unsupported(
            "Datoviz v0.4 TextVisual support is unavailable: " + "; ".join(diagnostics)
        )
    font = text_font(self, visual.font_role.value)
    if font is not None and visual.markup is not TextMarkup.PLAIN:
        raise DatovizV04Unsupported("additional font roles require plain markup")

    is_billboard3d = visual.positions.shape[1] == 3
    if is_billboard3d:
        if visual.transform is not None:
            raise DatovizV04Unsupported(
                "Datoviz TextVisual billboard3d does not support a 2D transform"
            )
        if visual.coordinate_space is not CoordinateSpace.DATA or self.view3d is None:
            raise DatovizV04Unsupported(
                "Datoviz TextVisual positions3d require DATA space and View3D"
            )
        positions = _positions_3d(visual.positions)
    else:
        positions = _positions_3d(
            _adapt_visual_positions(
                visual.id,
                visual.positions,
                visual.transform,
                visual.coordinate_space,
                self.view,
                self.transform_resources,
            )
        )
    _record_transform_adaptation(self.transform_adaptations, visual.id, visual.transform)
    colors = _rgba8(visual.rgba_values())
    sizes = self._scale_canvas_px_array(visual.font_size_values())
    rotations = visual.rotation_values()
    anchor_x = visual.anchor_x_values()
    anchor_y = visual.anchor_y_values()
    offsets = _glyph_frame_offsets(
        self._scale_canvas_px_array(visual.offset_values().reshape(-1)).reshape(-1, 2),
        rotations,
    )
    placement_space = CoordinateSpace.NDC if is_billboard3d else visual.coordinate_space
    mode = _text_placement_mode_value(self.dvz, placement_space)
    if (
        not is_billboard3d
        and placement_space is CoordinateSpace.NDC
        and self.panel_id in aligned_panel_ids(self)
    ):
        # NDC text is placed from the allocation rectangle, which an aligned grid
        # replaces with the solved cell (GSP-VIEW-011).
        raise DatovizV04Unsupported(
            f"{LAYOUT_ALIGNED_GRID_UNSUPPORTED}: NDC text on an aligned grid panel"
        )
    if visual.box is not None or visual.arrow is not None:
        add_text_decoration(self, visual)
    if (
        not is_billboard3d
        and native_text_batches_enabled(self.dvz)
        and visual.markup is TextMarkup.PLAIN
    ):
        # Painter-adjacent compatible 2D labels share native text objects: one
        # DvzText per label exhausts the scene pools near 128 labels. Billboards keep
        # one object per label because camera updates move each placement.
        return add_text_visual_items(
            self,
            visual,
            positions,
            colors,
            sizes,
            rotations,
            anchor_x,
            anchor_y,
            offsets,
            placement_space,
            mode,
        )
    texts: list[Any] = []

    for index, text_value in enumerate(visual.texts):
        text = self.dvz.dvz_text(self.panel, 0)
        if _is_null_handle(text):
            raise DatovizV04Unsupported("Datoviz text object allocation failed")

        style = self.dvz.dvz_text_style()
        if font is not None:
            style.font = font
        style.size_px = float(sizes[index])
        style.renderer = _text_renderer_value(self.dvz)
        _assign_rgba8(style.color, colors[index])
        set_style_markup(self.dvz, style, visual.markup)  # PLAN-MATH-1 M4
        _require_datoviz_success(
            self.dvz.dvz_text_set_style(text, style),
            "Datoviz text style configuration failed",
        )

        placement = _text_placement(self.dvz)
        placement.mode = mode
        placement.anchor = _text_anchor_value(self.dvz, placement_space)
        if is_billboard3d:
            assert self.view3d is not None
            panel_width, panel_height = _panel_pixel_size(
                self.width, self.height, self.panel_bounds
            )
            projected = project_view3d_data_point(
                self.view3d,
                # A data-box view projects the producer's float64 DATA, not the float32 copy.
                tuple(visual.positions[index] if self.view3d.data_box else positions[index]),
                aspect_ratio=panel_width / panel_height,
            )
            position_x, position_y = _ndc_text_screen_position(
                np.asarray(projected),
                self.width,
                self.height,
                self.panel_bounds,
            )
        elif visual.coordinate_space is CoordinateSpace.NDC:
            position_x, position_y = _ndc_text_screen_position(
                positions[index],
                self.width,
                self.height,
                self.panel_bounds,
            )
        else:
            # DATA: data coordinates; AXES: plot-rectangle fractions, y up
            # (DVZ_SCENE_ANCHOR_PLOT, GSP-SCENE-023).
            position_x = float(positions[index, 0])
            position_y = float(positions[index, 1])
        placement.position[0] = position_x
        placement.position[1] = position_y
        placement.position[2] = 0.0
        placement.offset[0] = float(offsets[index, 0])
        placement.offset[1] = float(offsets[index, 1])
        placement.text_anchor[0] = _text_anchor_x_value(anchor_x[index])
        placement.text_anchor[1], formula_baseline = _formula_text_anchor_y(
            self, text_value, visual.markup, anchor_y[index], float(sizes[index]), style
        )
        placement.has_text_anchor = True
        placement.angle = float(rotations[index])
        placement.depth_test = False
        if placement_space is CoordinateSpace.DATA and visual.id in self.panel_clip_visual_ids:
            # GSP-SCENE-026: DATA anchor, glyphs clipped to the panel, not the plot.
            placement.flags |= int(self.dvz.DVZ_TEXT_PLACEMENT_FLAGS_NO_PLOT_CLIP)
        if not is_billboard3d:
            # ARCH-AXES-2 (native AX2-01): DATA text bound to a twin domain.
            apply_text_placement_domains(placement, placement_space.value)
        _set_text_placement(self.dvz, text, placement)
        if formula_baseline and not is_billboard3d:
            self.retained_formula_baselines.append(
                _RetainedFormulaBaseline(text, text_value, float(sizes[index]), style, placement)
            )
        self.dvz.dvz_text_set_string(text, text_value.encode("utf-8"))
        texts.append(text)

    self.visuals[visual.id] = tuple(texts)
    if is_billboard3d:
        self.retained_view3d_texts.append(
            _RetainedView3DTextAttachment(visual=visual, native_texts=tuple(texts))
        )
    return tuple(texts)


def _glyph_frame_offsets(
    offsets: npt.NDArray[np.float32], rotations: npt.NDArray[np.float32]
) -> npt.NDArray[np.float32]:
    """Map display-plane offsets (+y up, unrotated) into Datoviz glyph-frame offsets.

    Datoviz adds ``DvzTextPlacement.offset`` to the glyph layout before rotating it
    about the anchor, in a y-down frame. Rotating by the inverse angle and flipping y
    keeps the GSP offset fixed on screen for any text rotation.
    """
    cos, sin = np.cos(rotations), np.sin(rotations)
    dx, dy = offsets[:, 0], offsets[:, 1]
    local = np.stack((cos * dx + sin * dy, -(-sin * dx + cos * dy)), axis=1)
    return np.ascontiguousarray(local, dtype=np.float32)


def _update_billboard_text_placements(self: DatovizV04ProtocolRenderer, view3d: View3D) -> None:
    """Move retained overlay labels after a View3D camera/projection update."""
    panel_width, panel_height = _panel_pixel_size(self.width, self.height, self.panel_bounds)
    aspect_ratio = panel_width / panel_height
    for attachment in self.retained_view3d_texts:
        visual = attachment.visual
        anchor_x = visual.anchor_x_values()
        anchor_y = visual.anchor_y_values()
        rotations = visual.rotation_values()
        for index, text in enumerate(attachment.native_texts):
            projected = project_view3d_data_point(
                view3d,
                tuple(visual.positions[index]),
                aspect_ratio=aspect_ratio,
            )
            position_x, position_y = _ndc_text_screen_position(
                np.asarray(projected),
                self.width,
                self.height,
                self.panel_bounds,
            )
            placement = _text_placement(self.dvz)
            placement.mode = _text_placement_mode_value(self.dvz, CoordinateSpace.NDC)
            placement.anchor = _text_anchor_value(self.dvz, CoordinateSpace.NDC)
            placement.position[0] = position_x
            placement.position[1] = position_y
            placement.position[2] = 0.0
            placement.text_anchor[0] = _text_anchor_x_value(anchor_x[index])
            style = self.dvz.dvz_text_style()
            style.renderer = _text_renderer_value(self.dvz)
            placement.text_anchor[1], _ = _formula_text_anchor_y(
                self,
                visual.texts[index],
                visual.markup,
                anchor_y[index],
                self._scale_canvas_px(float(visual.font_size_values()[index])),
                style,
            )
            placement.has_text_anchor = True
            placement.angle = float(rotations[index])
            placement.depth_test = False
            _set_text_placement(self.dvz, text, placement)


def _visual_coord_space(self: DatovizV04ProtocolRenderer, coordinate_space: CoordinateSpace) -> str:
    if coordinate_space is CoordinateSpace.DATA and self._cpu_map_data_visuals_to_view:
        return "view"
    return _datoviz_visual_coord_space(coordinate_space)


def _retain_view2d_position_upload(
    self: DatovizV04ProtocolRenderer,
    visual_id: str,
    native_visual: Any,
    attr_name: str,
    positions: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    transform: VisualTransformBinding | None,
    coordinate_space: CoordinateSpace,
) -> None:
    if not self._cpu_map_data_visuals_to_view or coordinate_space is not CoordinateSpace.DATA:
        return
    self.retained_view2d_position_uploads.append(
        _RetainedView2DPositionUpload(
            visual_id=visual_id,
            native_visual=native_visual,
            attr_name=attr_name,
            positions=np.ascontiguousarray(np.asarray(positions).copy()),
            transform=transform,
            coordinate_space=coordinate_space,
        )
    )


def _reupload_retained_view2d_positions(self: DatovizV04ProtocolRenderer, view: View2D) -> None:
    for upload in self.retained_view2d_position_uploads:
        positions = _positions_3d(
            _adapt_visual_positions(
                upload.visual_id,
                upload.positions,
                upload.transform,
                upload.coordinate_space,
                view,
                self.transform_resources,
                cpu_map_data_to_view=True,
            )
        )
        _set_visual_data(self.dvz, upload.native_visual, upload.attr_name, positions)


def _create_rgba8_sampled_field(
    self: DatovizV04ProtocolRenderer,
    pixels: npt.NDArray[np.uint8],
    width: int,
    height: int,
    *,
    color_role: int = DVZ_COLOR_ROLE_SRGB_COLOR,
) -> Any:
    """Create and upload a scene-owned RGBA8 sampled field."""
    desc = self.dvz.dvz_sampled_field_desc()
    desc.dim = DVZ_FIELD_DIM_2D
    desc.format = DVZ_FIELD_FORMAT_RGBA8_UNORM
    desc.semantic = DVZ_FIELD_SEMANTIC_COLOR
    desc.color_role = color_role
    desc.width = width
    desc.height = height
    desc.depth = 1

    sampled_field = self.dvz.dvz_sampled_field(self.scene, desc)
    if _is_null_handle(sampled_field):
        raise DatovizV04Unsupported("Datoviz sampled-field image allocation failed")

    view = self.dvz.dvz_field_data_view()
    _set_data_view_payload(view, pixels)
    view.bytes_per_row = width * 4
    view.rows_per_image = height
    _require_datoviz_success(
        self.dvz.dvz_sampled_field_set_data(sampled_field, view),
        "Datoviz sampled-field image upload failed",
    )
    return sampled_field
