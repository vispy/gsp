"""Matplotlib protocol capability declarations."""

from __future__ import annotations

from gsp.color_updates import COLOR_SCENE_UPDATE_CAPABILITY
from gsp.protocol import COLOR_PLAN_CAPABILITY, COLORBAR_QUERY_V2_CAPABILITY
from gsp.protocol import (
    AXES2_CAPABILITIES,
    TEXT_MARKUP_CAPABILITIES,
    PRIMITIVE_VISUAL_PIXEL_OFFSET_CAPABILITY,
    TEXT_VISUAL_BOX_CAPABILITY,
    TEXT_VISUAL_ARROW_CAPABILITY,
    SEGMENT_VISUAL_PIXEL_OFFSET_CAPABILITY,
    AXES3D_GUIDE_CAPABILITY,
    DATA_BOX3D_CAPABILITY,
    SCENE_PAINT_ORDER_2D_CAPABILITY,
    GUIDE_LABEL_POSITION_CAPABILITY,
    COLORBAR_TITLE_DIRECTION_CAPABILITY,
    GUIDE_POLAR_CAPABILITY,
    TRANSFORM_POLAR_CAPABILITY,
    VIEW2D_SCALE_LOG_CAPABILITY,
    VIEW2D_SCALE_SYMLOG_CAPABILITY,
    AxisProviderCapability,
    CapabilitySnapshot,
    FontLayoutCapability,
    GUIDE_QUERY_PAYLOAD_KIND,
    GuideLayoutCapability,
    LayoutCapability,
    MESH3D_DATA_VIEW3D_CAPABILITY,
    MESH3D_NDC_CAPABILITY,
    MinorTickKind,
    NavigationPlacement,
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
    QUERY_VIEW3D_RAY_READBACK_CAPABILITY,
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
    TILED_IMAGE_EXTENSION_CAPABILITY,
    TransportKind,
    VIEW3D_STATIC_ORTHOGRAPHIC_CAPABILITY,
    VIEW3D_STATIC_PERSPECTIVE_CAPABILITY,
)


MATPLOTLIB_NATIVE_AXIS_PROVIDER = "matplotlib.native.axes.v0"


def matplotlib_axis_provider_capability() -> AxisProviderCapability:
    """Return the native Matplotlib axis provider capability for the current slice."""
    return AxisProviderCapability(
        provider_id=MATPLOTLIB_NATIVE_AXIS_PROVIDER,
        backend_id="matplotlib",
        provider_status="strict",
        supports_calendar_descriptor=True,
        supports_calendar_regeneration=True,
        supports_calendar_offset_reading=True,
        supports_calendar_coordinate_rebase=True,
        calendar_zones=("utc",),
        calendar_formatter_kinds=("date-format", "concise-date", "auto-date"),
        calendar_algorithms=("matplotlib-3.11.2",),
        calendar_max_ticks=64,
        calendar_runtime="host",
        calendar_frequencies=(0, 1, 3, 4, 5, 6),
        calendar_interval_multiples=(True,),
        supports_explicit_ticks=True,
        supports_auto_ticks_gsp_policy=True,
        supports_backend_auto_ticks=True,
        supports_tick_labels=True,
        supports_axis_labels=True,
        supports_title=True,
        supports_grid=True,
        supports_style_basic=True,
        supports_guide_query=True,
        supports_text_query=False,
        supports_tick_visibility=True,
        supports_tick_label_rotation=True,
        supports_top_tick_label_rotation=True,
        # GSP-SCENE-028: grid lines and spines take Matplotlib dashes; tick marks
        # are markers and cannot be dashed.
        supports_grid_dash=True,
        supports_spine_dash=True,
        supports_tick_dash=False,
        supports_auto_log_ticks=True,
        supports_minor_ticks=True,
        supports_tick_direction=True,
        supports_auto_symlog_ticks=True,
        minor_tick_kinds=tuple(kind.value for kind in MinorTickKind),
        supports_minor_tick_style=True,
        supports_tick_colors=True,
        supports_grid_spine_style=True,
        supports_label_colors=True,
        supports_minor_grid=True,
        supports_grid_z_order=True,
    )


def capability_snapshot() -> CapabilitySnapshot:
    """Return the Matplotlib reference capability surface."""
    return CapabilitySnapshot(
        server_name="matplotlib-reference",
        protocol_versions=("0.2",),
        transports=(TransportKind.INPROC,),
        buffer_dtypes=("float32", "float64", "uint8", "rgba8"),
        texture_formats=("rgba8",),
        visual_families=(
            "point",
            "pixel",
            "marker",
            "segment",
            "path",
            "image",
            "text",
            "mesh",
            "sphere",
            "vector",
            "primitive",
        ),
        query_modes=("panel-query", "point-item", "image-texel"),
        query_capabilities=(
            QueryScopeCapability(
                scope=QueryScope.DATA,
                coordinate_spaces=(QueryCoordinateSpace.DATA,),
                hit_policies=(QueryHitPolicy.FRONTMOST, QueryHitPolicy.ALL),
                ordering=QueryOrderingGuarantee.SCOPE_RENDER_ORDER,
                targets=tuple(
                    QueryTargetCapability(
                        target_kind=QueryTargetKind.VISUAL_FAMILY,
                        target=family,
                        payloads=(
                            QueryPayload.IDENTITY,
                            QueryPayload.COORDINATE,
                            QueryPayload.COLOR,
                            QueryPayload.VALUE,
                        ),
                    )
                    for family in ("point", "marker", "image", "text", "mesh")
                ),
            ),
            QueryScopeCapability(
                scope=QueryScope.GUIDES,
                coordinate_spaces=(QueryCoordinateSpace.PANEL,),
                hit_policies=(QueryHitPolicy.FRONTMOST, QueryHitPolicy.ALL),
                ordering=QueryOrderingGuarantee.SCOPE_RENDER_ORDER,
                provider_ids=(MATPLOTLIB_NATIVE_AXIS_PROVIDER,),
                targets=(
                    QueryTargetCapability(
                        target_kind=QueryTargetKind.GUIDE_ROLE,
                        target="axis",
                        payloads=(
                            QueryPayload.IDENTITY,
                            QueryPayload.COORDINATE,
                            QueryPayload.COLOR,
                            QueryPayload.VALUE,
                        ),
                        extension_payload_kinds=(GUIDE_QUERY_PAYLOAD_KIND,),
                    ),
                ),
            ),
        ),
        navigation_placements=(NavigationPlacement.CLIENT_SIDE.value,),
        navigation_capabilities=("interaction.view2d.navigation.v1",),
        view3d_capabilities=(
            # ARCH-3D-1 stage 3D-5: CPU reference data box and Axes3DGuide (_axes3d.py).
            DATA_BOX3D_CAPABILITY,
            AXES3D_GUIDE_CAPABILITY,
            VIEW3D_STATIC_ORTHOGRAPHIC_CAPABILITY,
            VIEW3D_STATIC_PERSPECTIVE_CAPABILITY,
            MESH3D_DATA_VIEW3D_CAPABILITY,
            MESH3D_NDC_CAPABILITY,
            QUERY_VIEW3D_RAY_READBACK_CAPABILITY,
            PIXEL_VISUAL_CAPABILITY,
            PIXEL_VISUAL_EXACT_LOGICAL_SIZE_CAPABILITY,
            PIXEL_VISUAL_POSITIONS3D_DATA_VIEW3D_CAPABILITY,
            SPHERE_VISUAL_CAPABILITY,
            SPHERE_VISUAL_SHADING_UNLIT_RGBA_CAPABILITY,
            SPHERE_VISUAL_SHADING_LAMBERT_CAPABILITY,
            TEXT_VISUAL_BILLBOARD3D_CAPABILITY,
            TEXT_VISUAL_PIXEL_OFFSET_CAPABILITY,
            IMAGE_VISUAL_HANNING_CAPABILITY,
            PATH_VISUAL_DASH_CAPABILITY,
            VECTOR_VISUAL_STRAIGHT_CAPABILITY,
            VECTOR_VISUAL_POSITIONS3D_DATA_VIEW3D_CAPABILITY,
            VECTOR_VISUAL_TRIANGLE_HEAD_CAPABILITY,
            PRIMITIVE_VISUAL_CAPABILITY,
            PRIMITIVE_VISUAL_INDEXED_CAPABILITY,
            PRIMITIVE_VISUAL_POINT_LIST_CAPABILITY,
            PRIMITIVE_VISUAL_SCALAR_COLOR_CAPABILITY,
            PRIMITIVE_VISUAL_LINE_LIST_CAPABILITY,
            PRIMITIVE_VISUAL_LINE_STRIP_CAPABILITY,
            PRIMITIVE_VISUAL_TRIANGLE_LIST_CAPABILITY,
            PRIMITIVE_VISUAL_TRIANGLE_STRIP_CAPABILITY,
        ),
        output_formats=("png", "svg", "pdf"),
        extensions=(
            "layout.plot_tracks.v1",
            *(COLOR_PLAN_CAPABILITY, COLORBAR_QUERY_V2_CAPABILITY, COLOR_SCENE_UPDATE_CAPABILITY),
            *(
                f"{family}.mixed_coordinates.{scale}.v1"
                for family in ("pathvisual", "primitivevisual.span")
                for scale in ("linear", "log", "symlog")
            ),
            "query.mixed_coordinates.v1",
            "visual.infinite-line-v1",
            GUIDE_LABEL_POSITION_CAPABILITY,
            COLORBAR_TITLE_DIRECTION_CAPABILITY,
            TILED_IMAGE_EXTENSION_CAPABILITY,
            "scene.update.points.v1",
            "scene.figure_image_layers.v1",
            "scene.frame_updates.v1",
            "scene.frame_outcomes.v1",
            "scene.frame_data_updates.v1",
            "host.events.v1",
            "output.capture.png.v1",
            # GSP-SCENE-031: sessions give every artist its attachment z_order and
            # Matplotlib draws equal zorders in insertion order.
            SCENE_PAINT_ORDER_2D_CAPABILITY,
            PRIMITIVE_VISUAL_PIXEL_OFFSET_CAPABILITY,
            "textvisual.font.monospace.v1",
            "textvisual.font.serif.v1",
            TEXT_VISUAL_BOX_CAPABILITY,
            TEXT_VISUAL_ARROW_CAPABILITY,
            SEGMENT_VISUAL_PIXEL_OFFSET_CAPABILITY,
            "marker.stock.disc.v1",
            "marker.stock.plus.v1",
            "marker.stock.triangle.round.v1",
            "marker.stock.triangle.miter.v1",
        ),
        supports_extension_manifests=True,
        supports_virtual_data_sources=True,
        supports_tiled_image_sources=True,
        supports_synthetic_data_sources=True,
        supports_in_memory_data_sources=True,
        supported_data_source_localities=("synthetic", "in-memory"),
        supported_credential_policies=("none",),
        cache_modes=("none", "session-memory"),
        max_tiles_per_request=256,
        max_mosaic_pixels=4096,
        deterministic=True,
        metadata={
            "profile_id": "gsp.matplotlib@0.2",
            "depth_order": (
                "legacy by default; opt-in approximate panel-wide far-to-near painter ordering "
                "within equal attachment z_order layers: individual mesh faces, spheres, "
                "vectors, pixels, and primitive points/segments/triangles; representative "
                "projected depth is the anchor/center or mean vertex/endpoint depth; "
                "equal-layer overlays and depth-disabled meshes draw after geometry; "
                "no shared depth buffer, per-fragment occlusion, or strict depth guarantee"
            ),
            "pixelvisual_2d": "deterministic square marker with logical-pixel width conversion",
            "pixelvisual_3d": (
                "adapted projected-square overlay; anchor projection and logical-pixel width "
                "are preserved, GPU depth occlusion is not claimed"
            ),
            "spherevisual": (
                "legacy projected circles; opt-in Lambert uses analytic ray/sphere normals and "
                "projected tangent bounds for spheres wholly ahead of the camera, with "
                "deterministic center-depth painter ordering; legacy perspective size "
                "is a camera-right view-plane approximation; "
                "analytic surface depth is not claimed"
            ),
            "vectorvisual": (
                "deterministic 2D/3D line-and-marker-cap adaptation preserving resolved "
                "endpoints, color, and logical-pixel widths; cap rasterization differs "
                "from Datoviz"
            ),
            "primitivevisual": (
                "deterministic point/line/triangle collection adaptation; indexed vertex order "
                "is preserved, while point rasterization, line width/depth, triangle depth, and "
                "per-vertex color interpolation differ from GPU rendering. Scalar 2D "
                "triangles use mapped vertex colors and require affine transforms for Gouraud shading"
            ),
            "textvisual_billboard3d": (
                "projected screen-facing overlay text preserving DATA anchors, logical-pixel "
                "size, generic font role, layout-box anchors, rotation, color, and z-order; "
                "glyph raster parity and depth occlusion are not claimed"
            ),
        },
        axis_providers=(matplotlib_axis_provider_capability(),),
        layout_capability=LayoutCapability(
            semantic_guides=True,
            resolved_layout_produce="full",
            resolved_layout_consume="partial",
            layout_strict=False,
            diagnostics=(
                "resolved_layout_consumption_plot_and_bounded_title_proven",
                "consumed_axes_visible_xy_empty_labels_fit_checked_colorbar_excluded",
                "layout_strict-awaits-readback-snapshot-contract",
            ),
            view2d_fixed_aspect="native",
            view2d_links="native",
            axes_text=True,
            panel_clip_text=True,
            panel_clip_axes_text=True,
            view2d_box_aspect="native",
            view2d_scales=(VIEW2D_SCALE_LOG_CAPABILITY, VIEW2D_SCALE_SYMLOG_CAPABILITY),
            view2d_plot_background="rgba",
            view2d_axes=AXES2_CAPABILITIES,
            # ARCH-XFORM-1 X4: registry entries drawn through Matplotlib transforms.
            view2d_transforms=(TRANSFORM_POLAR_CAPABILITY,),
            # ARCH-POLAR-1 P6: PolarAxisGuide drawn from the core layout reference.
            view2d_projected_guides=(GUIDE_POLAR_CAPABILITY,),
        ),
        guide_layout_capability=GuideLayoutCapability(
            panel_text_title_alignment=True,
            axis_native=True,
            axis_explicit_ticks=True,
            axis_deterministic_gsp_ticks=True,
            axis_labels=True,
            axis_grid=True,
            axis_grid_clip_to_plot_rect=True,
            axis_query=True,
            panel_text_title="native",
            panel_text_participates_in_layout=True,
            panel_text_query=True,
            colorbar="native",
            colorbar_query=False,
            legend="native",
            diagnostics=("layout-strict-promotion-pending",),
        ),
        font_layout_capability=FontLayoutCapability(
            logical_font_size_px=True,
            font_family_request=True,
            font_fallback_report=False,
            text_measurement="backend",
            font_metrics_profile="backend_defined",
            # PLAN-MATH-1 M4: the reference draws MATHTEXT with Matplotlib mathtext.
            text_markups=TEXT_MARKUP_CAPABILITIES,
        ),
        render_target_capability=RenderTargetCapability(
            logical_pixels=True,
            device_scale=True,
            dpi_metadata=True,
            physical_framebuffer_scale=False,
        ),
        query_layout_capability=QueryLayoutCapability(
            screen_logical_px=True,
            data_readout_uses_view_snapshot=True,
            guide_query=True,
            all_rendered_guides=True,
            reports_layout_snapshot_id=True,
            diagnostics=("layout-strict-promotion-pending",),
        ),
    )
