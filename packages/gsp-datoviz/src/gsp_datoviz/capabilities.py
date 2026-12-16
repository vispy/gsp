"""Datoviz v0.4-dev protocol capability declarations."""

from __future__ import annotations

from ._font_roles import role_extensions
from ._label_position import label_position_ready, title_direction_ready
from ._color_plan import color_plan_ready
from ._fixed_aspect import fixed_aspect_api_ready
from .figure_layers import figure_layers_ready, frame_updates_ready
from gsp.retained import RETAINED_2D_CAPABILITY

from ._titles import (
    TITLE_ADAPTATION,
    TITLE_UNSUPPORTED,
    title_alignment_ready,
    title_api_ready,
)

import ctypes
import os
import subprocess
from pathlib import Path
from types import ModuleType
from typing import Any, Literal, cast

from gsp.color_updates import COLOR_SCENE_UPDATE_CAPABILITY
from gsp.protocol import COLOR_PLAN_CAPABILITY, COLORBAR_QUERY_V2_CAPABILITY
from gsp.protocol import (
    LAYOUT_ALIGNED_RESERVES_CAPABILITY,
    GUIDE_LABEL_POSITION_CAPABILITY,
    COLORBAR_TITLE_DIRECTION_CAPABILITY,
    PANEL_MSAA_CAPABILITY,
    SCENE_PAINT_ORDER_2D_CAPABILITY,
    MESH3D_DATA_VIEW3D_CAPABILITY,
    MESH3D_NDC_CAPABILITY,
    MESH3D_OPAQUE_DEPTH_CAPABILITY,
    MESH_MATERIAL_FLAT_LAMBERT_CAPABILITY,
    MESH_MATERIAL_TEXTURE2D_UNLIT_CAPABILITY,
    MESH_NORMAL_GENERATION_FACE_FLAT_CAPABILITY,
    MESH_NORMALS_FACE3D_CAPABILITY,
    MESH_TEXTURE_FILTER_LINEAR_CAPABILITY,
    PIXEL_VISUAL_CAPABILITY,
    PIXEL_VISUAL_EXACT_LOGICAL_SIZE_CAPABILITY,
    PIXEL_VISUAL_POSITIONS3D_DATA_VIEW3D_CAPABILITY,
    PRIMITIVE_VISUAL_CAPABILITY,
    PRIMITIVE_VISUAL_INDEXED_CAPABILITY,
    PRIMITIVE_VISUAL_LINE_LIST_CAPABILITY,
    PRIMITIVE_VISUAL_LINE_STRIP_CAPABILITY,
    PRIMITIVE_VISUAL_POINT_LIST_CAPABILITY,
    PRIMITIVE_VISUAL_SCALAR_COLOR_CAPABILITY,
    PRIMITIVE_VISUAL_TRIANGLE_LIST_CAPABILITY,
    PRIMITIVE_VISUAL_TRIANGLE_STRIP_CAPABILITY,
    QUERY_VIEW3D_MESH_TRIANGLE_PICK_CAPABILITY,
    QUERY_VIEW3D_RAY_READBACK_CAPABILITY,
    SPHERE_VISUAL_ANALYTIC_SURFACE_DEPTH_CAPABILITY,
    SPHERE_VISUAL_CAPABILITY,
    SPHERE_VISUAL_SHADING_UNLIT_RGBA_CAPABILITY,
    SPHERE_VISUAL_SHADING_LAMBERT_CAPABILITY,
    TEXT_VISUAL_BILLBOARD3D_CAPABILITY,
    TEXT_VISUAL_PIXEL_OFFSET_CAPABILITY,
    IMAGE_VISUAL_HANNING_CAPABILITY,
    PATH_VISUAL_DASH_CAPABILITY,
    VECTOR_VISUAL_POSITIONS3D_DATA_VIEW3D_CAPABILITY,
    VECTOR_VISUAL_STRAIGHT_CAPABILITY,
    VECTOR_VISUAL_TRIANGLE_HEAD_CAPABILITY,
    VIEW3D_LIGHT_AMBIENT_CAPABILITY,
    VIEW3D_LIGHT_DIRECTIONAL_CAPABILITY,
    VIEW3D_NAVIGATION_ORBIT_PAN_ZOOM_CAPABILITY,
    VIEW3D_RETAINED_DATA_SPACE_VISUALS_CAPABILITY,
    VIEW3D_DEPTH_ORDER_CAPABILITY,
    VIEW3D_STATIC_ORTHOGRAPHIC_CAPABILITY,
    VIEW3D_STATIC_PERSPECTIVE_CAPABILITY,
    AxisProviderCapability,
    CapabilitySnapshot,
    FontLayoutCapability,
    GuideLayoutCapability,
    LayoutCapability,
    NavigationPlacement,
    QueryCoordinateSpace,
    QueryHitPolicy,
    QueryLayoutCapability,
    QueryOrderingGuarantee,
    QueryPayload,
    QueryScope,
    QueryScopeCapability,
    QueryTargetCapability,
    QueryTargetKind,
    RenderTargetCapability,
    TransformPlacement,
    TransportKind,
)

from gsp_datoviz.latest_api_contract import (
    datoviz_primitive_api_diagnostics,
    datoviz_text_api_diagnostics,
    datoviz_vector_api_diagnostics,
)
from gsp_datoviz.query import datoviz_v04_query_binding_diagnostics
from gsp_datoviz.v04_import import bootstrap_datoviz_v04_source

DATOVIZ_V04_AXIS_PROVIDER = "datoviz.v04.panel_axis.wip"
DATOVIZ_GRID_CLIP_TO_PLOT_RECT_COMMIT = "9ba820489fae8b1da4a3debd5d19decd0a8c2533"
DATOVIZ_EXPERIMENTAL_VIEW3D_NAV_ENV = "GSP_DATOVIZ_ENABLE_EXPERIMENTAL_VIEW3D_NAV"
DATOVIZ_S034_AXIS_STYLE_FIELDS = (
    "tick_size_px",
    "label_size_px",
    "major_tick_length",
    "minor_tick_length",
    "major_tick_width",
    "minor_tick_width",
    "tick_gap_px",
    "label_gap_px",
    "grid_width",
    "plot_margin_top",
    "plot_margin_bottom",
    "plot_margin_left",
    "plot_margin_right",
)
S027_TRANSFORM_CAPABILITIES = (
    "gsp.transform.affine2d@0.1",
    "gsp.transform.inline-affine2d@0.1",
    "gsp.transform.point@0.1",
    "gsp.transform.marker@0.1",
    "gsp.transform.segment@0.1",
    "gsp.transform.path@0.1",
)

_REQUIRED_DVZ_CAPTURE_BASE_FUNCTIONS = (
    "dvz_app",
    "dvz_view_offscreen",
)

_REQUIRED_DVZ_CAPTURE_MEMORY_FUNCTIONS = (
    "dvz_view_canvas",
    "dvz_canvas_capture_rgba_into",
)

_DVZ_CAPTURE_RENDER_FUNCTIONS = (
    "dvz_view_render_once",
    "dvz_app_render_once",
    "dvz_app_run",
)

_REQUIRED_DVZ_VIEW3D_CAMERA_FUNCTIONS = (
    "DvzCameraDesc",
    "DvzCameraView",
    "DvzCameraProjection",
    "dvz_camera_desc",
    "dvz_camera_set_orthographic_bounds",
    "dvz_panel_view3d_desc",
    "dvz_panel_set_view3d_desc",
    "dvz_panel_camera",
)

_REQUIRED_DVZ_VIEW3D_RETAINED_DATA_FUNCTIONS = (
    "DvzPanelView3DDesc",
    "dvz_panel_view3d_desc",
    "dvz_panel_set_view3d_desc",
    "dvz_panel_camera",
    "dvz_camera_set_view",
)

_REQUIRED_DVZ_VIEW3D_STATE_READBACK_FUNCTIONS = (
    "DvzPanelView3DState",
    "dvz_panel_view3d_state",
)

_REQUIRED_DVZ_PANEL_VIEW3D_STATE_FIELDS = (
    "struct_size",
    "flags",
    "view_id",
    "revision",
    "enabled",
    "view",
    "projection",
    "has_explicit_orthographic_bounds",
    "orthographic_bounds",
    "model_matrix",
    "view_matrix",
    "projection_matrix",
)

_REQUIRED_DVZ_LIVE_INPUT_FUNCTIONS = (
    "dvz_view_input",
    "dvz_input_subscribe_event",
    "dvz_input_unsubscribe",
    "DvzPointerEvent",
    "DvzInputEvent",
    "DvzInputEventContent",
)

_REQUIRED_DVZ_TEXTURE2D_MESH_FUNCTIONS = (
    "dvz_mesh",
    "dvz_visual_set_data",
    "dvz_visual_set_index_data",
    "dvz_sampled_field_desc",
    "dvz_field_data_view",
    "dvz_sampled_field",
    "dvz_sampled_field_set_data",
    "dvz_visual_set_field",
    "dvz_field_sampling_desc",
    "dvz_visual_set_field_sampling",
    "dvz_material_desc",
    "dvz_visual_set_material",
)

_REQUIRED_DVZ_PANEL_FRAME_SNAPSHOT_FUNCTIONS = (
    "DvzPanelFrameInfo",
    "DvzGuideLayout",
    "DvzRenderedContribution",
    "dvz_panel_resolve_frame",
    "dvz_panel_frame_info",
    "dvz_panel_frame_guide_count",
    "dvz_panel_frame_guide_layout",
    "dvz_panel_frame_contribution_count",
    "dvz_panel_frame_contribution",
)

_REQUIRED_DVZ_PANEL_FRAME_GUIDE_QUERY_FUNCTIONS = (
    "DvzGuideHit",
    "dvz_panel_frame_guide_hit",
)

_REQUIRED_DVZ_AXIS_FUNCTIONS = (
    "dvz_panel_set_domain",
    "dvz_panel_set_view2d",
    "dvz_panel_axis",
    "dvz_axis_set_label",
    "dvz_axis_set_tick_policy",
)

_REQUIRED_DVZ_AXIS_ALTERNATIVE_FUNCTIONS = {
    "dvz_panel_view2d_factory": ("dvz_panel_view2d_desc", "dvz_panel_view2d"),
}

_OPTIONAL_DVZ_AXIS_FUNCTIONS = (
    "dvz_axis_set_visible",
    "dvz_axis_set_grid",
    "dvz_axis_set_ticks",
    "dvz_axis_set_style",
    "dvz_axis_set_plot_margins",
    "dvz_panel_visible_domain",
    "dvz_panel_transform_point",
    "dvz_panel_position_to_data",
    "dvz_panel_data_to_position",
)

_DVZ_CAPABILITY_FIELDS = (
    "struct_size",
    "flags",
    "max_buffer_size",
    "max_texture_dimension_2d",
    "max_bind_groups",
    "max_vertex_buffers",
    "max_color_attachments",
    "max_color_sample_count",
    "max_depth_sample_count",
    "shader_format_wgsl",
    "shader_format_glsl",
    "render_target_format_rgba16float",
    "render_target_format_r16float",
    "supports_render_target_sampling",
    "supports_color_blending",
    "supports_readback",
    "min_texture_copy_bytes_per_row_alignment",
    "max_readback_size",
    "texture_format_r32uint",
    "texture_format_rg32uint",
    "render_target_format_r32uint",
    "render_target_format_rg32uint",
    "query_profile_u32_r32",
    "query_profile_u64_rg32",
    "query_profile_u64_2xr32",
)


SINGLE_MESH_PICK_CAPABILITY = "query.mesh.single.v1"


def datoviz_single_mesh_pick_ready(dvz: Any) -> bool:
    """Require public FACE identity and retained View3D bindings for bounded picks."""
    if (
        dvz is None
        or datoviz_v04_query_binding_diagnostics(dvz)
        or _datoviz_v04_view3d_binding_diagnostics(dvz)
        or datoviz_v04_view3d_retained_data_diagnostics(dvz)
        or not hasattr(dvz, "DVZ_SCENE_TARGET_FACE")
        or not hasattr(dvz, "DVZ_QUERY_CAPABILITY_FACE")
    ):
        return False
    result_type = getattr(dvz, "DvzQueryResult", None)
    if not callable(result_type):
        return False
    try:
        result = result_type()
        return hasattr(result, "face_id") and hasattr(result, "freshness_serial")
    except Exception:
        return False


def _infinite_line_ready(dvz: Any) -> bool:
    """Per-frame native AxLine segments (private ``visual.infinite-line-v1``)."""
    return (
        all(
            callable(getattr(dvz, name, None))
            for name in (
                "dvz_panel_add_visual_infinite_line",
                "dvz_panel_infinite_line_state",
                "dvz_panel_remove_infinite_line",
                "dvz_path",
            )
        )
        and getattr(dvz, "DvzInfiniteLineDesc", None) is not None
        and getattr(dvz, "DvzInfiniteLineState", None) is not None
        and getattr(dvz, "DVZ_INFINITE_LINE_OK", None) == 1
    )


def _mixed_capabilities(dvz: Any) -> tuple[str, ...]:
    if not callable(getattr(dvz, "dvz_panel_add_visual_mixed", None)) or not all(
        getattr(dvz, f"DVZ_PLOT_FRACTION_AXIS_{name}", None) == value
        for name, value in (("X", 1), ("Y", 2))
    ):
        return ()
    result = []
    for family, constructor in (
        ("pathvisual", "dvz_path"),
        ("primitivevisual.span", "dvz_primitive"),
    ):
        if callable(getattr(dvz, constructor, None)):
            for scale in ("linear", "log", "symlog"):
                if scale == "linear" or callable(getattr(dvz, "dvz_panel_set_scale", None)):
                    result.append(f"{family}.mixed_coordinates.{scale}.v1")
    if result and all(
        callable(getattr(dvz, name, None))
        for name in (
            "dvz_visual_id",
            "dvz_panel_data_to_position",
            "DvzPanelFrameInfo",
            "dvz_panel_query_px",
            "dvz_scene_poll_query",
            "dvz_panel_resolve_frame",
            "dvz_panel_frame_info",
            "dvz_panel_frame_unref",
        )
    ):
        result.append("query.mixed_coordinates.v1")
    return tuple(result)


def _opaque_disc_inset_ready(dvz: ModuleType | Any | None) -> bool:
    """Older libraries expose the style but clamp widths and lose coverage at the inner edge."""
    probe = getattr(dvz, "dvz_marker_opaque_inset_supported", None)
    if (
        not callable(probe)
        or getattr(probe, "argtypes", None) != [ctypes.c_int]
        or getattr(probe, "restype", None) is not ctypes.c_bool
        or not callable(getattr(dvz, "dvz_marker_style", None))
        or not callable(getattr(dvz, "dvz_marker_set_style", None))
    ):
        return False
    try:
        assert dvz is not None
        style = dvz.dvz_marker_style()
        return (
            hasattr(style, "stroke_width_px")
            and hasattr(style, "aspect")
            and hasattr(style, "edge_color")
            and probe(int(dvz.DVZ_MARKER_SHAPE_DISC)) is True
        )
    except (AttributeError, TypeError, ValueError, ctypes.ArgumentError, OSError):
        return False


def _scene_calls_extensions(dvz: ModuleType | Any | None) -> tuple[str, ...]:
    """Advertise output.scene_calls.v1 only for a Datoviz module with reviewed scene calls."""
    from .scene_calls import scene_calls_capability_extensions

    return scene_calls_capability_extensions(dvz)


def datoviz_v04_capability_snapshot(
    dvz: ModuleType | Any | None = None,
) -> CapabilitySnapshot:
    """Return the bounded GSP capability snapshot for the Datoviz v0.4 adapter."""
    raw_snapshot = None
    source = "static-gsp-slice"
    diagnostics: tuple[str, ...] = ()

    if dvz is None:
        bootstrap_datoviz_v04_source()
        try:
            import datoviz as imported_dvz
        except ModuleNotFoundError:
            diagnostics = (
                "Datoviz is not importable; using conservative static GSP slice capabilities",
            )
        else:
            dvz = imported_dvz
    if dvz is not None and hasattr(dvz, "dvz_capability_snapshot"):
        raw_snapshot = dvz.dvz_capability_snapshot()
        source = "dvz_capability_snapshot"
    elif dvz is not None:
        diagnostics = (
            "Datoviz Python binding is missing dvz_capability_snapshot; using conservative static GSP slice capabilities",
        )

    return gsp_capability_snapshot_from_datoviz(
        raw_snapshot, dvz=dvz, source=source, diagnostics=diagnostics
    )


def gsp_capability_snapshot_from_datoviz(
    raw_snapshot: Any | None,
    *,
    dvz: ModuleType | Any | None = None,
    source: str = "dvz_capability_snapshot",
    diagnostics: tuple[str, ...] = (),
) -> CapabilitySnapshot:
    """Translate a Datoviz v0.4 capability snapshot into the GSP capability surface.

    The translation deliberately advertises only features implemented by the current GSP Datoviz
    adapter. Raw Datoviz capability fields are retained in metadata for later parity missions.
    """
    raw_fields = _raw_capability_fields(raw_snapshot) if raw_snapshot is not None else {}
    texture_formats = ["rgba8"]
    if raw_fields.get("texture_format_r32uint") is True:
        texture_formats.append("r32uint")
    if raw_fields.get("texture_format_rg32uint") is True:
        texture_formats.append("rg32uint")

    capture_diagnostics = (
        datoviz_v04_capture_diagnostics(dvz) if dvz is not None else ("Datoviz is not importable",)
    )
    grid_clip_diagnostics = datoviz_v04_grid_clip_to_plot_rect_diagnostics(dvz)
    grid_clip_supported = not grid_clip_diagnostics
    grid_clip_status = "native-verified" if grid_clip_supported else "unsupported"
    grid_clip_audit_diagnostics = (
        ("grid_clip_native_verified",) if grid_clip_supported else grid_clip_diagnostics
    )
    frame_snapshot_diagnostics = datoviz_v04_panel_frame_snapshot_diagnostics(dvz)
    frame_snapshot_supported = not frame_snapshot_diagnostics
    frame_snapshot_status: Literal["none", "partial"] = (
        "partial" if frame_snapshot_supported else "none"
    )
    layout_consume_status: Literal["none", "partial"] = (
        "partial"
        if dvz is not None
        and callable(getattr(dvz, "dvz_panel", None))
        and callable(getattr(dvz, "dvz_panel_desc", None))
        else "none"
    )
    guide_query_diagnostics = datoviz_v04_panel_frame_guide_query_diagnostics(dvz)
    guide_query_supported = frame_snapshot_supported and not guide_query_diagnostics
    guide_query_audit_diagnostics = (
        ("guide_query_native_verified", "all_rendered_guides_native_verified")
        if guide_query_supported
        else ("guide_query_missing", "all_rendered_guides_unsupported")
    )
    guide_query_unsupported_diagnostics = (
        () if guide_query_supported else ("guide_query_missing", "all_rendered_guides_unsupported")
    )
    frame_snapshot_audit_diagnostics = (
        (
            "layout_snapshot_partial",
            "guide_layout_snapshot_first_slice",
            *guide_query_audit_diagnostics,
            *guide_query_diagnostics,
        )
        if frame_snapshot_supported
        else ("resolved_layout_snapshot_unsupported", *frame_snapshot_diagnostics)
    )
    guide_layout_diagnostics = (
        TITLE_ADAPTATION if title_api_ready(dvz) else TITLE_UNSUPPORTED,
        "axis_style_mapping_partial",
        *grid_clip_audit_diagnostics,
        *frame_snapshot_audit_diagnostics,
        *guide_query_unsupported_diagnostics,
    )

    metadata: dict[str, object] = {
        "profile_id": "gsp.datoviz-v0.4@0.2",
        "datoviz_api": "v0.4 dvz_* facade",
        "datoviz_capability_source": source,
        "image_path": (
            "RGBA8 DATA and NDC image paths use retained Datoviz visual attachment "
            "coordinates plus dvz_image_set_sampling() for nearest/linear sampling "
            "when the Datoviz facade exposes the v0.4 image sampling API"
        ),
        "query_support": "deferred until DvzQueryResult is decodable from Python",
        "capture_support": "PNG capture is advertised only when offscreen view capture bindings are available",
        "axis_provider": "datoviz.v04.panel_axis.wip when v0.4-dev Python symbols are exposed",
        "s028_guide_view2d": (
            "Datoviz native panel axes are an adapted provider in this GSP slice: "
            "panel View2D descriptor symbols are capability-gated, backend auto ticks "
            "may render, explicit GSP tick values/labels are applied when the "
            "dvz_axis_set_ticks convenience wrapper is exposed; guide query and "
            "all-rendered guide contributions are native when the panel frame "
            "snapshot and guide-hit APIs are available"
        ),
        "s028_guide_view2d_diagnostics": (
            "datoviz_axis_provider_adapted",
            "explicit_gsp_ticks_binding_dependent",
            *(
                ()
                if guide_query_supported
                else ("axis_guide_query_unsupported", "all_rendered_guides_unsupported")
            ),
            "strict_guide_title_query_unverified",
        ),
        "s034_layout_status": (
            "Datoviz guide/layout behavior is semantic/adapted in this slice. "
            "The adapter can produce a partial ResolvedLayoutSnapshot only when "
            "the M184 panel frame snapshot APIs are available; guide query geometry "
            "is still not a strict GSP query path and must not claim layout_strict."
        ),
        "s034_guide_layout_audit": {
            "semantic_guides": True,
            "resolved_layout_produce": frame_snapshot_status,
            "resolved_layout_consume": layout_consume_status,
            "layout_strict": False,
            "panel_text_title": "adapted" if title_api_ready(dvz) else "unsupported",
            "axis_style_mapping": "partial"
            if dvz is not None and hasattr(dvz, "dvz_axis_set_style")
            else "unsupported",
            "axis_style_fields": DATOVIZ_S034_AXIS_STYLE_FIELDS,
            "grid_clip_to_plot_rect": grid_clip_status,
            "layout_snapshot_partial": frame_snapshot_supported,
            "layout_snapshot_guides": frame_snapshot_supported,
            "layout_snapshot_contributions": frame_snapshot_supported,
            "guide_query": guide_query_supported,
            "all_rendered_guides": guide_query_supported,
            "diagnostics": (
                TITLE_ADAPTATION if title_api_ready(dvz) else TITLE_UNSUPPORTED,
                "axis_style_mapping_partial",
                *grid_clip_audit_diagnostics,
                *frame_snapshot_audit_diagnostics,
                *guide_query_unsupported_diagnostics,
                "font_metrics_parity_false",
            ),
        },
        "s026_scalar_color": (
            "finite eager scalar ImageVisual, PointVisual, MarkerVisual fill and "
            "per-subpath PathVisual color data are CPU pre-mapped to canonical GSP "
            "RGBA8; point/image scalar "
            "source values are retained for semantic query payloads"
        ),
        "s026_scalar_color_capabilities": (
            "gsp.scalar-color@0.1",
            "gsp.colormap.named.gray@0.1",
            "gsp.colormap.named.viridis@0.1",
            "gsp.colormap.named.magma@0.1",
            "gsp.colormap.named.plasma@0.1",
            "gsp.colormap.named.inferno@0.1",
            "gsp.colormap.named.cividis@0.1",
            "gsp.scalar-image.color-scale@0.1",
            "gsp.point.scalar-color@0.1",
            "gsp.marker.scalar-fill@0.1",
            "gsp.path.scalar-color@0.1",
            "gsp.colorbar-guide.render@0.1",
            "gsp.scalar-query.source-value@0.1",
            "gsp.scalar-query.normalized-value@0.1",
            "gsp.scalar-query.displayed-rgba@0.1",
        ),
        "s026_scalar_color_diagnostics": (
            "cpu_premap_scalar_to_rgba",
            "colorbar_explicit_ticks_unverified",
            "colorbar_query_unsupported",
            "mesh_face_scalar_unsupported",
        ),
        "s025_mesh": (
            "bounded 2D MeshVisual rows render through dvz_mesh with direct "
            "position/color/index upload; 2D DATA positions use retained panel "
            "domain/View2D placement, per-face RGBA is adapted by duplicating "
            "vertices, and scalar face colors plus mesh query payloads remain unsupported"
        ),
        "s027_transform": (
            "finite eager Point/Marker/Segment/Path/Text/Mesh positions are CPU "
            "pre-transformed before upload for inline and named AFFINE_2D bindings; "
            "2D DATA positions use retained panel domain/View2D placement with "
            "CPU remap reserved for explicit adapted fallback; transform query "
            "inverse, image affine, 3D camera/projection/controller semantics, and "
            "virtual-source materialization are unsupported"
        ),
        "s027_transform_diagnostics": (
            "cpu_adapter_affine2d_eager_ndc",
            "GSP_TRANSFORM_MISSING_REF",
            "GSP_QUERY_INVERSE_UNSUPPORTED",
            "GSP_TRANSFORM_IMAGE_AFFINE_DEFERRED",
            "GSP_TRANSFORM_VIRTUAL_SOURCE_DEFERRED",
            "GSP_CAMERA3D_DEFERRED",
        ),
        "s035_navigation": (
            "programmatic View2D navigation updates use retained Datoviz panel "
            "domain/View2D state via dvz_panel_set_domain and dvz_panel_set_view2d; "
            "unchanged visual buffers must not be re-uploaded for the retained fast path"
        ),
        "s035_navigation_diagnostics": (
            "retained_view2d_update_only",
            "live_native_input_adapter_deferred",
            "view_snapshot_query_binding_deferred",
        ),
    }
    from ._axes2 import datoviz_axes2_diagnostics
    from ._text_markup import datoviz_text_markup_diagnostics

    text_markup_missing = datoviz_text_markup_diagnostics(dvz)
    if text_markup_missing:
        metadata["datoviz_text_markup_diagnostics"] = text_markup_missing
    axes2_missing = datoviz_axes2_diagnostics(dvz)
    if axes2_missing:
        metadata["datoviz_axes2_diagnostics"] = axes2_missing
    else:
        metadata["view2d_axes2"] = (
            "native twin domains (dvz_panel_add_axis TWIN, per-attachment domain indices), "
            "top/right sides with native reserve bands and registry secondary axes; guides "
            "are drawn natively; twin domains follow their View2D (F6)"
        )
    from ._xform import datoviz_xform_diagnostics

    xform_missing = datoviz_xform_diagnostics(dvz)
    if xform_missing:
        metadata["datoviz_xform_diagnostics"] = xform_missing
    else:
        metadata["view2d_transforms"] = (
            "native registry projections (dvz_panel_set_coord_transform), per-attachment "
            "DATA interpolation and coordinate states; navigation on projected views is "
            "refused in v1"
        )
    from ._polar_guides import datoviz_polar_guide_diagnostics

    polar_missing = datoviz_polar_guide_diagnostics(dvz)
    if polar_missing:
        metadata["datoviz_polar_guide_diagnostics"] = polar_missing
    else:
        metadata["view2d_projected_guides"] = (
            "native polar axes (dvz_panel_polar_axes): native ticks, labels, grids, spine, "
            "shared GPU dashes and reserve bands in original (theta, r) units; static (no "
            "polar gestures); queries hit drawn geometry with the exact native read-out"
        )
    if raw_fields:
        metadata["datoviz_raw_capabilities"] = raw_fields
        metadata["datoviz_shader_formats"] = tuple(
            name
            for name, supported in (
                ("wgsl", raw_fields.get("shader_format_wgsl")),
                ("glsl", raw_fields.get("shader_format_glsl")),
            )
            if supported is True
        )
        metadata["datoviz_query_profiles"] = tuple(
            name
            for name, supported in (
                ("u32_r32", raw_fields.get("query_profile_u32_r32")),
                ("u64_rg32", raw_fields.get("query_profile_u64_rg32")),
                ("u64_2xr32", raw_fields.get("query_profile_u64_2xr32")),
            )
            if supported is True
        )
    if diagnostics:
        metadata["datoviz_capability_diagnostics"] = diagnostics
    output_formats: tuple[str, ...] = ()
    if capture_diagnostics:
        metadata["datoviz_capture_diagnostics"] = capture_diagnostics
    else:
        output_formats = ("png",)
        metadata["capture_support"] = "offscreen PNG screenshot/export; not scientific readback"
    query_diagnostics = (
        datoviz_v04_query_binding_diagnostics(dvz)
        if dvz is not None
        else ("Datoviz is not importable",)
    )
    query_modes: tuple[str, ...] = ()
    query_capabilities: tuple[QueryScopeCapability, ...] = ()
    if query_diagnostics:
        metadata["datoviz_query_binding_diagnostics"] = query_diagnostics
    else:
        query_modes = (
            "panel-query",
            "point-item",
            "pixel-item",
            "marker-item",
            "sphere-item",
            "vector-item",
            "segment-item",
            "path-item",
            "primitive-item",
            "mesh-item",
            "image-item",
        )
        query_capabilities = (_datoviz_data_query_capability(),)
        metadata["query_support"] = (
            "data-scope query queue, poll, and decode binding available for qualified "
            "native item-identity visual families; image texel/color/value remains unadvertised"
        )

    view3d_diagnostics = _datoviz_v04_view3d_binding_diagnostics(dvz)
    retained_view3d_diagnostics = datoviz_v04_view3d_retained_data_diagnostics(dvz)
    view3d_state_readback_diagnostics = datoviz_v04_view3d_state_readback_diagnostics(dvz)
    live_input_diagnostics = datoviz_v04_live_input_diagnostics(dvz)
    texture2d_mesh_diagnostics = tuple(
        f"missing {name}"
        for name in _REQUIRED_DVZ_TEXTURE2D_MESH_FUNCTIONS
        if dvz is None or not hasattr(dvz, name)
    )
    navigation_capabilities = ["interaction.view2d.navigation.v1"]
    pixel_ready = dvz is not None and callable(getattr(dvz, "dvz_pixel", None))
    sphere_missing = tuple(
        name
        for name in (
            "dvz_sphere",
            "dvz_sphere_set_mode",
            "DVZ_SPHERE_MODE_RAYCAST_IMPOSTOR",
        )
        if dvz is None
        or (
            not callable(getattr(dvz, name, None))
            if name.startswith("dvz_")
            else getattr(dvz, name, None) is None
        )
    )
    sphere_ready = not sphere_missing and not view3d_diagnostics
    sphere_material_ready = (
        sphere_ready
        and dvz is not None
        and all(
            callable(getattr(dvz, name, None))
            for name in ("dvz_material_desc", "dvz_visual_set_material")
        )
        and hasattr(dvz, "DVZ_MATERIAL_MODEL_UNLIT")
    )
    sphere_lambert_ready = (
        sphere_material_ready
        and all(
            callable(getattr(dvz, name, None))
            for name in ("dvz_light_desc", "dvz_light", "dvz_light_destroy", "dvz_panel_set_lights")
        )
        and hasattr(dvz, "DVZ_MATERIAL_MODEL_LAMBERT")
    )
    text_diagnostics = datoviz_text_api_diagnostics(dvz)
    text_ready = not text_diagnostics
    font_roles = role_extensions(dvz) if text_ready else ()
    text_billboard_ready = text_ready and not view3d_diagnostics
    vector_diagnostics = datoviz_vector_api_diagnostics(dvz)
    vector_ready = not vector_diagnostics
    primitive_diagnostics = datoviz_primitive_api_diagnostics(dvz, indexed=False)
    primitive_indexed_diagnostics = datoviz_primitive_api_diagnostics(dvz, indexed=True)
    primitive_ready = not primitive_diagnostics
    primitive_indexed_ready = not primitive_indexed_diagnostics
    general_visual_capabilities: list[str] = []
    if pixel_ready:
        general_visual_capabilities.extend(
            (
                PIXEL_VISUAL_CAPABILITY,
                PIXEL_VISUAL_EXACT_LOGICAL_SIZE_CAPABILITY,
            )
        )
    if vector_ready:
        general_visual_capabilities.extend(
            (
                VECTOR_VISUAL_STRAIGHT_CAPABILITY,
                VECTOR_VISUAL_TRIANGLE_HEAD_CAPABILITY,
            )
        )
    if text_ready:
        general_visual_capabilities.append(TEXT_VISUAL_PIXEL_OFFSET_CAPABILITY)
    from .native_api import image_hanning_ready  # Deferred like the guide probes.

    if image_hanning_ready(dvz):
        general_visual_capabilities.append(IMAGE_VISUAL_HANNING_CAPABILITY)
    from .native_api import path_dash_ready

    if path_dash_ready(dvz):  # GSP-VIS-022 GPU path dashing.
        general_visual_capabilities.append(PATH_VISUAL_DASH_CAPABILITY)
    if primitive_ready:
        general_visual_capabilities.extend(
            (
                PRIMITIVE_VISUAL_CAPABILITY,
                PRIMITIVE_VISUAL_POINT_LIST_CAPABILITY,
                PRIMITIVE_VISUAL_SCALAR_COLOR_CAPABILITY,
                PRIMITIVE_VISUAL_LINE_LIST_CAPABILITY,
                PRIMITIVE_VISUAL_LINE_STRIP_CAPABILITY,
                PRIMITIVE_VISUAL_TRIANGLE_LIST_CAPABILITY,
                PRIMITIVE_VISUAL_TRIANGLE_STRIP_CAPABILITY,
            )
        )
        if primitive_indexed_ready:
            general_visual_capabilities.append(PRIMITIVE_VISUAL_INDEXED_CAPABILITY)
    view3d_capabilities: tuple[str, ...] = tuple(general_visual_capabilities)
    if not pixel_ready:
        metadata["datoviz_pixelvisual_diagnostics"] = ("missing callable dvz_pixel",)
    else:
        metadata["s065_pixelvisual"] = (
            "public dvz_pixel with dense position, color, and pixel_size_px attributes; "
            "canvas logical pixels are scaled exactly once to framebuffer pixels"
        )
    if vector_ready:
        metadata["s065_vectorvisual"] = (
            "canonical resolved tail/head endpoints are adapted before public dvz_vector "
            "lowering; dense tail/displacement/color/stroke_width_px attributes use "
            "native unit scale and tail anchor, with semantic caps mapped exactly"
        )
    else:
        metadata["datoviz_vectorvisual_diagnostics"] = vector_diagnostics
    if primitive_ready:
        metadata["primitivevisual.scalar_color.v1"] = (
            "2D triangle vertex values are CPU pre-mapped through the canonical color scale "
            "before indexed or unindexed drawing; no scalar query payload"
        )
        metadata["s065_primitivevisual"] = (
            "public dvz_primitive construction for five exact bounded topologies with "
            "dense position/color attributes"
        )
        if primitive_indexed_ready:
            metadata["s065_primitivevisual_indexed"] = "public dvz_visual_set_index_data binding"
        else:
            metadata["datoviz_primitivevisual_indexed_diagnostics"] = primitive_indexed_diagnostics
    else:
        metadata["datoviz_primitivevisual_diagnostics"] = primitive_diagnostics
    if text_ready:
        metadata["s065_textvisual"] = (
            "retained UTF-8 text preserving logical size, RGBA, anchors, rotation, "
            "and overlay order; default and sans use the Datoviz font, "
            + (
                "additional font roles use explicit faces when advertised"
                if font_roles
                else "serif and monospace are refused"
            )
        )
    else:
        metadata["datoviz_textvisual_diagnostics"] = text_diagnostics
    if view3d_diagnostics:
        metadata["datoviz_view3d_binding_diagnostics"] = view3d_diagnostics
    else:
        view3d_capabilities = (
            *view3d_capabilities,
            VIEW3D_STATIC_ORTHOGRAPHIC_CAPABILITY,
            VIEW3D_STATIC_PERSPECTIVE_CAPABILITY,
            MESH3D_DATA_VIEW3D_CAPABILITY,
            MESH3D_NDC_CAPABILITY,
            QUERY_VIEW3D_RAY_READBACK_CAPABILITY,
            MESH_MATERIAL_FLAT_LAMBERT_CAPABILITY,
            MESH_NORMALS_FACE3D_CAPABILITY,
            MESH_NORMAL_GENERATION_FACE_FLAT_CAPABILITY,
            VIEW3D_LIGHT_AMBIENT_CAPABILITY,
            VIEW3D_LIGHT_DIRECTIONAL_CAPABILITY,
        )
        if pixel_ready:
            view3d_capabilities = (
                *view3d_capabilities,
                PIXEL_VISUAL_POSITIONS3D_DATA_VIEW3D_CAPABILITY,
            )
        if vector_ready:
            view3d_capabilities = (
                *view3d_capabilities,
                VECTOR_VISUAL_POSITIONS3D_DATA_VIEW3D_CAPABILITY,
            )
        if sphere_ready:
            view3d_capabilities = (
                *view3d_capabilities,
                SPHERE_VISUAL_CAPABILITY,
                SPHERE_VISUAL_ANALYTIC_SURFACE_DEPTH_CAPABILITY,
            )
            if sphere_material_ready:
                view3d_capabilities += (SPHERE_VISUAL_SHADING_UNLIT_RGBA_CAPABILITY,)
            if sphere_lambert_ready:
                view3d_capabilities += (SPHERE_VISUAL_SHADING_LAMBERT_CAPABILITY,)
            metadata["sphere_shading_v1"] = (
                "opt-in normalized protocol RGB on legacy_srgb_blend only; "
                "Lambert clamps illumination before color multiplication, alpha unchanged"
            )
            metadata["s065_spherevisual"] = (
                "public dvz_sphere with dense position/color/radius DATA attributes and "
                "mandatory RAYCAST_IMPOSTOR mode preserving analytic surface depth"
            )
        else:
            metadata["datoviz_spherevisual_diagnostics"] = tuple(
                f"missing {name}" for name in sphere_missing
            ) or tuple(view3d_diagnostics)
        if text_billboard_ready:
            view3d_capabilities = (
                *view3d_capabilities,
                TEXT_VISUAL_BILLBOARD3D_CAPABILITY,
            )
            metadata["s065_textvisual_billboard3d"] = (
                "CPU-projected retained screen-facing overlay text preserving DATA anchors, "
                "logical-pixel size, layout-box anchors, rotation, color, and z-order; glyph "
                "raster parity and depth occlusion are not claimed"
            )
        else:
            metadata["datoviz_textvisual_billboard3d_diagnostics"] = tuple(
                text_diagnostics
            ) or tuple(view3d_diagnostics)
        if not texture2d_mesh_diagnostics:
            view3d_capabilities = (
                *view3d_capabilities,
                MESH_MATERIAL_TEXTURE2D_UNLIT_CAPABILITY,
                MESH_TEXTURE_FILTER_LINEAR_CAPABILITY,
            )
            metadata["s050_texture2d_unlit"] = (
                "public RGBA8 sampled-field mesh binding with vertex UVs, nearest-or-linear "
                "clamp/no-mipmap slot sampling, linear color role, and unlit material"
            )
        else:
            metadata["datoviz_texture2d_mesh_diagnostics"] = texture2d_mesh_diagnostics
        if not retained_view3d_diagnostics:
            view3d_capabilities = (
                *view3d_capabilities,
                VIEW3D_RETAINED_DATA_SPACE_VISUALS_CAPABILITY,
                MESH3D_OPAQUE_DEPTH_CAPABILITY,
            )
            metadata["view3d_retained_data_space_visuals"] = (
                "native DATA-space mesh attachments with retained camera/projection updates"
            )
            # ARCH-3D-1 stage 3D-5: probed from exported symbols and ctypes record sizes.
            from ._axes3d import datoviz_axes3d_capabilities, datoviz_axes3d_diagnostics

            axes3d_capabilities = datoviz_axes3d_capabilities(dvz)
            view3d_capabilities = (*view3d_capabilities, *axes3d_capabilities)
            if axes3d_capabilities:
                metadata["view3d_data_box_axes3d"] = (
                    "native DvzPanelDataBox3D and DvzAxes3D (axes3d_far_panes_v1 with the "
                    "perspective eye-slab amendment); large-offset axes pre-normalised in "
                    "float64 with explicit ticks; guides are drawn natively"
                )
            if VIEW3D_DEPTH_ORDER_CAPABILITY in axes3d_capabilities:
                metadata["view3d_depth_order"] = (
                    "ARCH-3D-1 pass order: panes and grids before data, opaque data with "
                    "depth, translucent unlit DATA meshes with native weighted blended "
                    "transparency (approximate where they overlap), then axis lines, ticks "
                    "and labels"
                )
            axes3d_missing = datoviz_axes3d_diagnostics(dvz)
            if axes3d_missing:
                metadata["datoviz_axes3d_diagnostics"] = axes3d_missing
            metadata["s050_opaque_depth"] = (
                "meshvisual.positions3d.opaque_depth.v1 is strict only on the retained "
                "DATA-space View3D path for fully opaque MeshVisuals; S050 face-order "
                "invariance artifacts prove nearer-fragment-wins behavior"
            )
        else:
            metadata["datoviz_view3d_retained_data_diagnostics"] = retained_view3d_diagnostics
        if view3d_state_readback_diagnostics:
            metadata["datoviz_view3d_state_readback_diagnostics"] = (
                view3d_state_readback_diagnostics
            )
        else:
            metadata["datoviz_view3d_state_readback"] = (
                "native retained View3D state output record and readback function ready"
            )
        from .native_api import SceneOnlyFacade

        # A scene-only host delivers its own pointer events: no Datoviz input router.
        view3d_input_diagnostics = (
            () if isinstance(dvz, SceneOnlyFacade) else live_input_diagnostics
        )
        view3d_navigation_experimental_enabled = (
            os.environ.get(DATOVIZ_EXPERIMENTAL_VIEW3D_NAV_ENV) == "1"
        )
        if (
            not retained_view3d_diagnostics
            and not view3d_state_readback_diagnostics
            and not view3d_input_diagnostics
            and view3d_navigation_experimental_enabled
        ):
            view3d_capabilities = (
                *view3d_capabilities,
                VIEW3D_NAVIGATION_ORBIT_PAN_ZOOM_CAPABILITY,
            )
            navigation_capabilities.append(VIEW3D_NAVIGATION_ORBIT_PAN_ZOOM_CAPABILITY)
            metadata["view3d_navigation_support"] = (
                "canonical S037 action replay into retained Datoviz View3D state"
            )
        elif view3d_input_diagnostics:
            metadata["datoviz_live_input_diagnostics"] = view3d_input_diagnostics
        else:
            metadata["datoviz_view3d_navigation_diagnostics"] = (
                "Datoviz View3D live navigation is experimental and failed manual "
                "review; set GSP_DATOVIZ_ENABLE_EXPERIMENTAL_VIEW3D_NAV=1 to opt in"
            )
        query_modes = (*query_modes, "view3d-ray")
        metadata["view3d_support"] = (
            "static orthographic View3D mesh rendering and canonical ray-context payloads"
        )
        metadata["s044_mesh_triangle_pick"] = (
            "Datoviz public FACE queries provide canonical visual_id and primitive_index "
            "for the bounded single-mesh path; strict query.view3d.mesh_triangle_pick.v1 "
            "remains unadvertised until multi-visual frontmost depth is resolved"
        )
        if datoviz_single_mesh_pick_ready(dvz):
            metadata["single_mesh_pick_support"] = (
                "query.mesh.single.v1: a sole visible DATA-space MeshVisual in the whole scene, "
                "attached to the selected View3D panel; "
                "native FACE identity and freshness only, with explicit diagnostics; "
                "general strict multi-visual mesh picking remains unadvertised"
            )
        metadata["s044_mesh_triangle_pick_diagnostics"] = (
            "pick.unsupported.scene_occluder",
            "pick.unsupported.native_state_only",
        )
        if QUERY_VIEW3D_MESH_TRIANGLE_PICK_CAPABILITY in view3d_capabilities:
            raise AssertionError("Datoviz must not advertise S044 mesh picking yet")
        metadata["s040_flat_lambert"] = (
            "flat_lambert_cpu_resolved_strict: Datoviz S039 flat Lambert "
            "is resolved by protocol CPU face colors; native Datoviz lighting is not used"
        )

    from ._surface_quads import surface_quads_ready
    from gsp.protocol import SURFACE_QUAD_CAPABILITY

    from ._stock_markers import stock_marker_capabilities
    from .visual_lowering import anchored_stroke_diagnostics
    from gsp.protocol import (
        PRIMITIVE_VISUAL_PIXEL_OFFSET_CAPABILITY,
        TEXT_VISUAL_BOX_CAPABILITY,
        TEXT_VISUAL_ARROW_CAPABILITY,
        SEGMENT_VISUAL_PIXEL_OFFSET_CAPABILITY,
    )
    from ._plot_tracks import ready as tracks_ready
    from gsp.protocol.plot_tracks import LAYOUT_PLOT_TRACKS_CAPABILITY

    supports_quads = surface_quads_ready(dvz)
    stock = stock_marker_capabilities(dvz) if _paint_order_ready(dvz) else ()
    return CapabilitySnapshot(
        server_name="datoviz-v0.4-protocol-slice",
        protocol_versions=("0.2",),
        transports=(TransportKind.INPROC,),
        buffer_dtypes=("float32", "uint8", "rgba8"),
        texture_formats=tuple(texture_formats),
        visual_families=(
            "point",
            *(("pixel",) if pixel_ready else ()),
            *(("sphere",) if sphere_ready else ()),
            *(("vector",) if vector_ready else ()),
            *(("primitive",) if primitive_ready else ()),
            "marker",
            "segment",
            "path",
            "image",
            *(("text",) if text_ready else ()),
            "mesh",
            *(("surfacequad",) if supports_quads else ()),
        ),
        transform_placements=(
            TransformPlacement.CPU_ADAPTER.value,
            TransformPlacement.UNSUPPORTED.value,
        ),
        transform_capabilities=S027_TRANSFORM_CAPABILITIES,
        navigation_placements=(NavigationPlacement.RETAINED_GPU_STATE.value,),
        navigation_capabilities=tuple(navigation_capabilities),
        query_modes=query_modes,
        query_capabilities=query_capabilities,
        view3d_capabilities=view3d_capabilities,
        output_formats=output_formats,
        extensions=(
            *(
                (COLOR_PLAN_CAPABILITY, COLORBAR_QUERY_V2_CAPABILITY, COLOR_SCENE_UPDATE_CAPABILITY)
                if color_plan_ready(dvz)
                else ()
            ),
            *_mixed_capabilities(dvz),
            *(("visual.infinite-line-v1",) if _infinite_line_ready(dvz) else ()),
            *((SURFACE_QUAD_CAPABILITY,) if supports_quads else ()),
            *stock,
            *font_roles,
            *(
                (
                    PRIMITIVE_VISUAL_PIXEL_OFFSET_CAPABILITY,
                    TEXT_VISUAL_BOX_CAPABILITY,
                    TEXT_VISUAL_ARROW_CAPABILITY,
                    SEGMENT_VISUAL_PIXEL_OFFSET_CAPABILITY,
                )
                if not anchored_stroke_diagnostics(dvz)
                else ()
            ),
            *((LAYOUT_PLOT_TRACKS_CAPABILITY,) if tracks_ready(dvz) else ()),
            *(("markervisual.disc.opaque_inset.v1",) if _opaque_disc_inset_ready(dvz) else ()),
            *((GUIDE_LABEL_POSITION_CAPABILITY,) if label_position_ready(dvz) else ()),
            *((COLORBAR_TITLE_DIRECTION_CAPABILITY,) if title_direction_ready(dvz) else ()),
            "scene.update.points.v1",
            *(
                (RETAINED_2D_CAPABILITY,)
                if all(
                    callable(getattr(dvz, name, None))
                    for name in (
                        "dvz_visual_set_data",
                        "dvz_sampled_field_set_data",
                        "dvz_visual_set_alpha_mode",
                    )
                )
                else ()
            ),
            *(("output.capture.png.v1",) if "png" in output_formats else ()),
            *(
                ("host.events.v1",)
                if all(
                    callable(getattr(dvz, name, None))
                    for name in ("dvz_app_run", "dvz_app_should_exit")
                )
                else ()
            ),
            *(("scene.figure_image_layers.v1",) if figure_layers_ready(dvz) else ()),
            *(
                ("scene.frame_updates.v1", "scene.frame_outcomes.v1")
                if frame_updates_ready(dvz)
                else ()
            ),
            *(
                ("scene.frame_data_updates.v1",)
                if frame_updates_ready(dvz)
                and callable(getattr(dvz, "dvz_visual_set_alpha_mode", None))
                else ()
            ),
            *((SINGLE_MESH_PICK_CAPABILITY,) if datoviz_single_mesh_pick_ready(dvz) else ()),
            *((SCENE_PAINT_ORDER_2D_CAPABILITY,) if _paint_order_ready(dvz) else ()),
            # GSP-SCENE-060: only when MSAA reaches the SOURCE paint pass, not on symbols.
            *((PANEL_MSAA_CAPABILITY,) if _panel_msaa_ready(dvz, raw_fields) else ()),
            *((LAYOUT_ALIGNED_RESERVES_CAPABILITY,) if _aligned_grid_ready(dvz) else ()),
            *_scene_calls_extensions(dvz),
        ),
        supported_data_source_localities=(),
        supported_credential_policies=("none",),
        cache_modes=("none",),
        deterministic=False,
        max_buffer_bytes=_optional_nonnegative_int(raw_fields.get("max_buffer_size")),
        axis_providers=(datoviz_v04_axis_provider_capability(dvz),),
        layout_capability=LayoutCapability(
            semantic_guides=True,
            resolved_layout_produce=frame_snapshot_status,
            resolved_layout_consume=layout_consume_status,
            layout_strict=False,
            diagnostics=(
                TITLE_ADAPTATION if title_api_ready(dvz) else TITLE_UNSUPPORTED,
                "axis_style_mapping_partial",
                (
                    "resolved_layout_plot_viewport_consumption_proven"
                    if layout_consume_status == "partial"
                    else "resolved_layout_plot_viewport_consumption_unavailable"
                ),
                *frame_snapshot_audit_diagnostics,
                "layout_strict_false",
                "consumed_axes_visible_xy_empty_labels_fit_checked_colorbar_excluded",
            ),
            view2d_fixed_aspect="adapted" if fixed_aspect_api_ready(dvz) else "unsupported",
            view2d_links="native",
            view2d_box_aspect="adapted" if fixed_aspect_api_ready(dvz) else "unsupported",
            axes_text=_axes_text_ready(dvz),
            panel_clip_axes_text=_axes_text_ready(dvz),
            view2d_scales=_advertised_view2d_scales(dvz),
            view2d_plot_background="opaque" if _plot_background_ready(dvz) else "unsupported",
            view2d_axes=_advertised_view2d_axes(dvz),
            view2d_transforms=_advertised_view2d_transforms(dvz),
            view2d_projected_guides=_advertised_view2d_projected_guides(dvz),
            panel_clip_text=_panel_clip_text_ready(dvz),
        ),
        guide_layout_capability=GuideLayoutCapability(
            axis_native=True,
            axis_explicit_ticks=hasattr(dvz, "dvz_axis_set_ticks") if dvz is not None else False,
            axis_deterministic_gsp_ticks=False,
            axis_labels=True,
            axis_grid=True,
            axis_grid_clip_to_plot_rect=grid_clip_supported,
            axis_query=guide_query_supported,
            panel_text_title="adapted" if title_api_ready(dvz) else "unsupported",
            panel_text_title_alignment=title_alignment_ready(dvz),
            panel_text_participates_in_layout=False,
            panel_text_query=False,
            colorbar="adapted",
            colorbar_query=False,
            legend="adapted",
            diagnostics=guide_layout_diagnostics,
        ),
        font_layout_capability=FontLayoutCapability(
            logical_font_size_px=True,
            font_family_request=False,
            font_fallback_report=False,
            text_measurement="none",
            font_metrics_profile="backend_defined",
            rasterization_parity=False,
            diagnostics=("font_metrics_parity_false",),
            # PLAN-MATH-1 M4: probed and qualification-gated (default off).
            text_markups=_advertised_text_markups(dvz),
        ),
        render_target_capability=RenderTargetCapability(
            logical_pixels=True,
            device_scale=frame_snapshot_supported,
            dpi_metadata=False,
            physical_framebuffer_scale=False,
            diagnostics=(
                () if frame_snapshot_supported else ("device_scale_reporting_unverified",)
            ),
        ),
        query_layout_capability=QueryLayoutCapability(
            screen_logical_px=True,
            data_readout_uses_view_snapshot=True,
            guide_query=guide_query_supported,
            all_rendered_guides=guide_query_supported,
            reports_layout_snapshot_id=frame_snapshot_supported,
            diagnostics=(
                ("guide_query_native_verified" if guide_query_supported else "guide_query_missing"),
                (
                    "layout_snapshot_partial"
                    if frame_snapshot_supported
                    else "layout_snapshot_not_used"
                ),
            ),
        ),
        metadata=metadata,
    )


def _datoviz_data_query_capability() -> QueryScopeCapability:
    item_families = (
        "point",
        "pixel",
        "marker",
        "sphere",
        "vector",
        "segment",
        "path",
        "primitive",
        "mesh",
        "image",
    )
    return QueryScopeCapability(
        scope=QueryScope.DATA,
        coordinate_spaces=(QueryCoordinateSpace.PANEL,),
        hit_policies=(QueryHitPolicy.FRONTMOST,),
        ordering=QueryOrderingGuarantee.NONE,
        targets=tuple(
            QueryTargetCapability(
                target_kind=QueryTargetKind.VISUAL_FAMILY,
                target=family,
                payloads=(QueryPayload.IDENTITY,),
                diagnostics=(
                    "live Datoviz item queries return visual family and item id; richer family-specific targets remain unadvertised",
                ),
            )
            for family in item_families
        ),
        diagnostics=(
            "Datoviz v0.4 data query supports frontmost panel-coordinate item identity requests for qualified families",
            "mesh-face and image pixel/sample payload parity remain unadvertised",
        ),
    )


def _datoviz_v04_view3d_binding_diagnostics(
    dvz: ModuleType | Any | None,
) -> tuple[str, ...]:
    if dvz is None:
        return ("Datoviz is not importable",)
    return tuple(
        f"missing {name}"
        for name in _REQUIRED_DVZ_VIEW3D_CAMERA_FUNCTIONS
        if (
            not callable(getattr(dvz, name, None))
            if name.startswith("dvz_")
            else not hasattr(dvz, name)
        )
    )


def datoviz_v04_view3d_retained_data_diagnostics(
    dvz: ModuleType | Any | None,
) -> tuple[str, ...]:
    """Return why retained DATA-space View3D visual attachment is unavailable."""
    if dvz is None:
        return ("Datoviz is not importable",)
    return (
        *_datoviz_v04_view3d_binding_diagnostics(dvz),
        *(
            f"missing {name}"
            for name in _REQUIRED_DVZ_VIEW3D_RETAINED_DATA_FUNCTIONS
            if not callable(getattr(dvz, name, None))
        ),
    )


def datoviz_v04_view3d_state_readback_diagnostics(
    dvz: ModuleType | Any | None,
) -> tuple[str, ...]:
    """Return why native retained View3D state readback is unavailable."""
    if dvz is None:
        return ("Datoviz is not importable",)
    missing = tuple(
        f"missing {name}"
        for name in _REQUIRED_DVZ_VIEW3D_STATE_READBACK_FUNCTIONS
        if (
            not callable(getattr(dvz, name, None))
            if name.startswith("dvz_")
            else not hasattr(dvz, name)
        )
    )
    return missing + _ctypes_record_layout_diagnostics(
        dvz,
        "DvzPanelView3DState",
        required_fields=_REQUIRED_DVZ_PANEL_VIEW3D_STATE_FIELDS,
        require_structure=True,
    )


def datoviz_v04_live_input_diagnostics(
    dvz: ModuleType | Any | None,
) -> tuple[str, ...]:
    """Return why live Datoviz input cannot drive retained navigation."""
    if dvz is None:
        return ("Datoviz is not importable",)
    return tuple(
        f"missing {name}" for name in _REQUIRED_DVZ_LIVE_INPUT_FUNCTIONS if not hasattr(dvz, name)
    )


def datoviz_v04_panel_frame_snapshot_diagnostics(
    dvz: ModuleType | Any | None,
) -> tuple[str, ...]:
    """Return why Datoviz panel frame snapshot readback is unavailable."""
    if dvz is None:
        return ("Datoviz is not importable",)
    missing = tuple(
        f"missing {name}"
        for name in _REQUIRED_DVZ_PANEL_FRAME_SNAPSHOT_FUNCTIONS
        if not hasattr(dvz, name)
    )
    return missing + _incomplete_ctypes_records(
        dvz,
        ("DvzPanelFrameInfo", "DvzGuideLayout", "DvzRenderedContribution"),
    )


def datoviz_v04_panel_frame_guide_query_diagnostics(
    dvz: ModuleType | Any | None,
) -> tuple[str, ...]:
    """Return why Datoviz panel frame guide hit/readback is unavailable."""
    if dvz is None:
        return ("Datoviz is not importable",)
    missing = tuple(
        f"missing {name}"
        for name in _REQUIRED_DVZ_PANEL_FRAME_GUIDE_QUERY_FUNCTIONS
        if not callable(getattr(dvz, name, None))
    )
    return missing + _incomplete_ctypes_records(dvz, ("DvzGuideHit",))


def _incomplete_ctypes_records(dvz: ModuleType | Any, names: tuple[str, ...]) -> tuple[str, ...]:
    """Report generated ctypes records that are only empty forward declarations."""
    diagnostics: list[str] = []
    for name in names:
        diagnostics.extend(_ctypes_record_layout_diagnostics(dvz, name))
    return tuple(diagnostics)


def _ctypes_record_layout_diagnostics(
    dvz: ModuleType | Any,
    name: str,
    *,
    required_fields: tuple[str, ...] = (),
    require_structure: bool = False,
) -> tuple[str, ...]:
    """Validate a generated ctypes record before it may back an output pointer."""
    record_type = getattr(dvz, name, None)
    if not isinstance(record_type, type):
        return (f"{name} is not a ctypes.Structure subclass",) if require_structure else ()
    try:
        is_ctypes_record = issubclass(record_type, ctypes.Structure)
    except TypeError:
        is_ctypes_record = False
    if not is_ctypes_record:
        return (f"{name} is not a ctypes.Structure subclass",) if require_structure else ()
    fields = getattr(record_type, "_fields_", ())
    if not fields or ctypes.sizeof(record_type) <= 0:
        return (f"incomplete ctypes layout for {name}",)
    field_names = {field[0] for field in fields}
    missing_fields = tuple(
        field_name for field_name in required_fields if field_name not in field_names
    )
    if missing_fields:
        return (f"ctypes layout for {name} missing required fields: " + ", ".join(missing_fields),)
    return ()


def datoviz_v04_capture_ready(dvz: ModuleType | Any) -> bool:
    """Return whether a facade exposes the bounded offscreen PNG capture path."""
    return not datoviz_v04_capture_diagnostics(dvz)


def datoviz_v04_capture_diagnostics(dvz: ModuleType | Any) -> tuple[str, ...]:
    """Return missing requirements for v0.4 offscreen PNG capture."""
    diagnostics = [
        f"missing {name}" for name in _REQUIRED_DVZ_CAPTURE_BASE_FUNCTIONS if not hasattr(dvz, name)
    ]
    has_memory_capture = all(hasattr(dvz, name) for name in _REQUIRED_DVZ_CAPTURE_MEMORY_FUNCTIONS)
    if not has_memory_capture and not hasattr(dvz, "dvz_view_capture_png"):
        diagnostics.append(
            "missing either dvz_view_capture_png or the "
            "dvz_view_canvas/dvz_canvas_capture_rgba_into memory capture path"
        )
    if not any(hasattr(dvz, name) for name in _DVZ_CAPTURE_RENDER_FUNCTIONS):
        diagnostics.append("missing one of dvz_view_render_once, dvz_app_render_once, dvz_app_run")
    return tuple(diagnostics)


def datoviz_v04_grid_clip_to_plot_rect_ready_for_source(
    source: Path | str | None,
) -> bool:
    """Return whether a Datoviz source checkout contains the native grid clip fix."""
    if source is None:
        return False
    source_path = Path(source)
    return _datoviz_commit_contains(
        source_path, DATOVIZ_GRID_CLIP_TO_PLOT_RECT_COMMIT
    ) or _datoviz_source_has_grid_clip_fix(source_path)


def datoviz_v04_grid_clip_to_plot_rect_diagnostics(
    dvz: ModuleType | Any | None,
) -> tuple[str, ...]:
    """Return diagnostics for Datoviz native axis grid clipping to the plot rect."""
    if dvz is None:
        return ("grid_clip_not_enforced", "grid_clip_native_api_unverified")
    source = _datoviz_module_source_root(dvz)
    if source is not None and datoviz_v04_grid_clip_to_plot_rect_ready_for_source(source):
        return ()
    return ("grid_clip_not_enforced", "grid_clip_native_api_unverified")


def datoviz_v04_axis_provider_capability(
    dvz: ModuleType | Any | None = None,
) -> AxisProviderCapability:
    """Return the Datoviz v0.4-dev native axis provider capability.

    The local v0.4-dev headers contain the native axis API. Runtime support is
    advertised only when the Python facade/raw binding exposes the verified symbols.
    """
    if dvz is None:
        bootstrap_datoviz_v04_source()
        try:
            import datoviz as imported_dvz
        except ModuleNotFoundError:
            return _unsupported("Datoviz is not importable")
        else:
            dvz = imported_dvz

    missing = [name for name in _REQUIRED_DVZ_AXIS_FUNCTIONS if not hasattr(dvz, name)]
    for name, alternatives in _REQUIRED_DVZ_AXIS_ALTERNATIVE_FUNCTIONS.items():
        if not any(hasattr(dvz, alternative) for alternative in alternatives):
            missing.append(f"{name} ({'/'.join(alternatives)})")
    missing_tuple = tuple(missing)
    if missing_tuple:
        return _unsupported(
            f"Datoviz Python binding is missing v0.4-dev axis symbols: {missing_tuple}"
        )

    supports_explicit_ticks = hasattr(dvz, "dvz_axis_set_ticks")
    explicit_tick_diagnostic = (
        "axis-provider-explicit-ticks: explicit GSP tick values and labels are wired through dvz_axis_set_ticks"
        if supports_explicit_ticks
        else "axis-provider-explicit-ticks-unsupported: missing dvz_axis_set_ticks"
    )
    grid_clip_diagnostic = (
        "axis-provider-grid-clip-to-plot-rect: native Datoviz axis grids use the plot viewport and plot clip rect without double-trimming geometry"
        if not datoviz_v04_grid_clip_to_plot_rect_diagnostics(dvz)
        else "axis-provider-grid-clip-to-plot-rect-unverified: native grid endpoint clipping is not verified for this Datoviz build"
    )
    guide_query_supported = not datoviz_v04_panel_frame_snapshot_diagnostics(
        dvz
    ) and not datoviz_v04_panel_frame_guide_query_diagnostics(dvz)
    guide_query_diagnostic = (
        "axis-guide-query-native-verified: Datoviz panel frame guide hit/readback uses the same snapshot id as guide layout records"
        if guide_query_supported
        else "axis-guide-query-unsupported: guide picking is deferred for Datoviz v0.4 RC"
    )
    all_rendered_diagnostic = (
        "all-rendered-guides-native-verified: Datoviz panel frame contribution enumeration reports guide contributions with snapshot ids"
        if guide_query_supported
        else "all-rendered-guides-unsupported: all-rendered guide contributions require guide query support"
    )

    from ._calendar import calendar_capabilities

    return AxisProviderCapability(
        provider_id=DATOVIZ_V04_AXIS_PROVIDER,
        backend_id="datoviz",
        provider_status="adapted",
        supports_explicit_ticks=supports_explicit_ticks,
        **calendar_capabilities(dvz),
        supports_auto_ticks_gsp_policy=False,
        supports_backend_auto_ticks=True,
        supports_tick_labels=True,
        supports_axis_labels=True,
        supports_title=False,
        supports_grid=hasattr(dvz, "dvz_axis_set_grid"),
        supports_style_basic=hasattr(dvz, "dvz_axis_set_style"),
        supports_visible_domain_readback=hasattr(dvz, "dvz_panel_visible_domain"),
        supports_tick_visibility=_tick_label_visibility_ready(dvz),
        supports_tick_label_rotation=_tick_label_rotation_ready(dvz),
        # This provider probe also runs on a recording facade. Side qualification is
        # separate from these style fields and belongs to the layout capability.
        supports_top_tick_label_rotation=_tick_label_rotation_ready(dvz)
        and callable(getattr(dvz, "dvz_axis_set_side", None))
        and all(
            hasattr(dvz, name)
            for name in (
                "DVZ_AXIS_SIDE_TOP",
                "DVZ_AXIS_TICK_LABEL_ANCHOR_LEFT",
                "DVZ_AXIS_TICK_LABEL_ANCHOR_RIGHT",
            )
        ),
        supports_grid_dash=_axis_dash_ready(dvz, "grid_dash"),
        supports_spine_dash=_axis_dash_ready(dvz, "spine_dash"),
        supports_tick_dash=_axis_dash_ready(dvz, "tick_dash"),
        supports_guide_query=guide_query_supported,
        supports_auto_log_ticks=_auto_log_ticks_ready(dvz),
        supports_minor_ticks=_auto_log_ticks_ready(dvz),
        supports_tick_direction=_tick_direction_ready(dvz),
        supports_auto_symlog_ticks=_symlog_ready(dvz),
        minor_tick_kinds=_minor_tick_kinds(dvz),
        supports_minor_tick_style=_minor_tick_style_ready(dvz),
        supports_tick_colors=_minor_tick_style_ready(dvz),
        supports_grid_spine_style=_grid_spine_style_ready(dvz),
        supports_label_colors=_label_colors_ready(dvz),
        supports_minor_grid=_minor_grid_ready(dvz),
        supports_grid_z_order=_grid_order_ready(dvz),
        supports_text_query=False,
        diagnostics=(
            "axis-provider-selected: datoviz.v04.panel_axis.wip",
            (
                "axis-provider-adapted: ordered DATA domains are carried by "
                "dvz_panel_set_domain with DvzPanelView2D fit policy, or by "
                "descriptor data_x/data_y when exposed; backend-native ticks remain "
                "adapted and strict guide promotion still excludes title/query semantics"
            ),
            explicit_tick_diagnostic,
            grid_clip_diagnostic,
            guide_query_diagnostic,
            all_rendered_diagnostic,
            "strict-guide-title-query-unverified: Datoviz guide rows remain adapted until title layout and guide query semantics are strict",
        ),
    )


def datoviz_v04_axis_symbols(dvz: ModuleType | Any) -> dict[str, bool]:
    """Return required/optional Datoviz axis symbol availability for diagnostics/tests."""
    names = _REQUIRED_DVZ_AXIS_FUNCTIONS + _OPTIONAL_DVZ_AXIS_FUNCTIONS
    symbols = {name: hasattr(dvz, name) for name in names}
    for name, alternatives in _REQUIRED_DVZ_AXIS_ALTERNATIVE_FUNCTIONS.items():
        symbols[name] = any(hasattr(dvz, alternative) for alternative in alternatives)
        for alternative in alternatives:
            symbols[alternative] = hasattr(dvz, alternative)
    return symbols


def _raw_capability_fields(raw_snapshot: Any) -> dict[str, object]:
    fields: dict[str, object] = {}
    for name in _DVZ_CAPABILITY_FIELDS:
        if hasattr(raw_snapshot, name):
            fields[name] = getattr(raw_snapshot, name)
    return fields


def _optional_nonnegative_int(value: object | None) -> int | None:
    if value is None:
        return None
    integer = int(cast(Any, value))
    return integer if integer >= 0 else None


def _datoviz_module_source_root(dvz: ModuleType | Any) -> Path | None:
    module_file = getattr(dvz, "__file__", None)
    if not isinstance(module_file, str):
        return None
    path = Path(module_file).resolve()
    if path.name == "__init__.py" and path.parent.name == "datoviz":
        return path.parent.parent
    for parent in path.parents:
        if (parent / "datoviz" / "__init__.py").is_file():
            return parent
    return None


def _datoviz_commit_contains(source: Path, commit: str) -> bool:
    if not (source / ".git").exists():
        return False
    try:
        result = subprocess.run(
            ("git", "merge-base", "--is-ancestor", commit, "HEAD"),
            cwd=source,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except (OSError, ValueError):
        return False
    return result.returncode == 0


def _datoviz_source_has_grid_clip_fix(source: Path) -> bool:
    axis_visual = source / "src" / "scene" / "annotation" / "axis_visual.c"
    axis_tests = source / "src" / "scene" / "tests" / "axis.c"
    if not axis_visual.is_file():
        return False
    try:
        axis_visual_source = axis_visual.read_text(encoding="utf-8")
        axis_test_source = axis_tests.read_text(encoding="utf-8") if axis_tests.is_file() else ""
    except OSError:
        return False
    return (
        "_axis_inverse_panzoom_coord(extent, 0, 1, -1.0f)" in axis_visual_source
        and "_axis_inverse_panzoom_coord(extent, 0, 1, +1.0f)" in axis_visual_source
        and "_axis_inverse_panzoom_coord(extent, 2, 3, -1.0f)" in axis_visual_source
        and "_axis_inverse_panzoom_coord(extent, 2, 3, +1.0f)" in axis_visual_source
        and "test_axis_grid_style_margins_do_not_double_clip" in axis_test_source
    )


def _unsupported(diagnostic: str) -> AxisProviderCapability:
    return AxisProviderCapability(
        provider_id=DATOVIZ_V04_AXIS_PROVIDER,
        backend_id="datoviz",
        provider_status="unsupported",
        diagnostics=(diagnostic,),
    )


def _panel_clip_text_ready(dvz: Any) -> bool:
    from .text import panel_clip_text_ready  # Deferred like the guide probe below.

    return panel_clip_text_ready(dvz)


def _axes_text_ready(dvz: Any) -> bool:
    from .text import axes_text_ready  # Deferred like the guide probe below.

    return axes_text_ready(dvz)


def _tick_label_rotation_ready(dvz: Any) -> bool:
    from .guides import tick_label_rotation_ready  # Deferred: guides imports this module.

    return tick_label_rotation_ready(dvz)


def _tick_label_visibility_ready(dvz: Any) -> bool:
    from .guides import tick_label_visibility_ready  # Deferred: guides imports this module.

    return tick_label_visibility_ready(dvz)


def _tick_direction_ready(dvz: Any) -> bool:
    from .guides import tick_direction_ready  # Deferred: guides imports this module.

    return tick_direction_ready(dvz)


def _aligned_grid_ready(dvz: Any) -> bool:
    from ._aligned_grid import aligned_grid_advertised  # Deferred like the scale probe.

    return aligned_grid_advertised(dvz)


def _paint_order_ready(dvz: Any) -> bool:
    from ._paint_order import paint_order_ready  # Deferred like the scale probe.

    return paint_order_ready(dvz)


def _plot_background_ready(dvz: Any) -> bool:
    from .native_api import plot_background_ready

    return dvz is not None and plot_background_ready(dvz)


def _panel_msaa_ready(dvz: Any, raw_fields: dict[str, Any]) -> bool:
    from ._panel_msaa import panel_msaa_ready  # Deferred like the scale probe.

    return panel_msaa_ready(dvz, raw_fields)


def _advertised_text_markups(dvz: Any) -> tuple[str, ...]:
    # PLAN-MATH-1 M4: F-12 probe plus the native formula qualification gate.
    from ._text_markup import datoviz_text_markups

    return datoviz_text_markups(dvz)


def _advertised_view2d_axes(dvz: Any) -> tuple[str, ...]:
    # ARCH-AXES-2 stage 5: probed from symbols, record sizes and a converter round trip.
    from ._axes2 import datoviz_axes2_capabilities

    return datoviz_axes2_capabilities(dvz)


def _advertised_view2d_transforms(dvz: Any) -> tuple[str, ...]:
    # ARCH-XFORM-1 X4: symbols, record sizes, a GPU-free polar check and the audit gate.
    from ._xform import datoviz_xform_capabilities

    return datoviz_xform_capabilities(dvz)


def _advertised_view2d_projected_guides(dvz: Any) -> tuple[str, ...]:
    # ARCH-POLAR-1 P6: only with a qualified transform.polar.v1 and the polar axes ABI.
    from ._polar_guides import datoviz_polar_guide_capabilities

    return datoviz_polar_guide_capabilities(dvz)


def _advertised_view2d_scales(dvz: Any) -> tuple[str, ...]:
    from ._axis_scales import advertised_view2d_scales  # Deferred like the guide probes.

    return advertised_view2d_scales(dvz)


def _symlog_ready(dvz: Any) -> bool:
    from ._axis_scales import symlog_ready

    return symlog_ready(dvz)


def _minor_tick_kinds(dvz: Any) -> tuple[str, ...]:
    from ._axis_scales import supported_minor_tick_kinds

    return supported_minor_tick_kinds(dvz)


def _minor_tick_style_ready(dvz: Any) -> bool:
    """GSP-SCENE-035: DvzAxisStyle holds minor tick sizes and major/minor colours."""
    style_type = getattr(dvz, "DvzAxisStyle", None) if dvz is not None else None
    fields = {field[0] for field in getattr(style_type, "_fields_", ())}
    return {
        "minor_tick_length",
        "minor_tick_width",
        "major_tick_color",
        "minor_tick_color",
    } <= fields


def _grid_spine_style_ready(dvz: Any) -> bool:
    """GSP-SCENE-035: DvzAxisStyle holds grid and spine colours and the spine width."""
    style_type = getattr(dvz, "DvzAxisStyle", None) if dvz is not None else None
    fields = {field[0] for field in getattr(style_type, "_fields_", ())}
    return {"grid_color", "spine_color", "spine_width"} <= fields


def _label_colors_ready(dvz: Any) -> bool:
    from .guides import label_colors_ready  # Deferred: guides imports this module.

    return label_colors_ready(dvz)


def _grid_order_ready(dvz: Any) -> bool:
    from ._grid_order import grid_order_ready  # Deferred like the paint-order probe.

    return grid_order_ready(dvz)


def _minor_grid_ready(dvz: Any) -> bool:
    from .guides import minor_grid_ready  # Deferred: guides imports this module.

    return minor_grid_ready(dvz)


def _auto_log_ticks_ready(dvz: Any) -> bool:
    from ._axis_scales import auto_log_ticks_ready

    return auto_log_ticks_ready(dvz)


def _axis_dash_ready(dvz: Any, semantic: str) -> bool:
    from .guides import axis_dash_ready  # Deferred like the other guide probes.

    return axis_dash_ready(dvz, semantic)
