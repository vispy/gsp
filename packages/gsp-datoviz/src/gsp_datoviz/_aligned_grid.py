"""GSP-VIEW-011 aligned panel grids lowered onto native Datoviz aligned grids.

Datoviz contract ``datoviz-layout-aligned-reserves`` revision c3: one ``DvzGrid`` per
``AlignedPanelGridV1`` in ``DVZ_GRID_ALIGN_RESERVES`` mode. The engine measures the
guide text of every grid panel with the drawing font each frame, gives each row and
column boundary the largest band its panels need and sizes weighted tracks so plot
extents follow the weights. The adapter never computes aligned plot rectangles in
Python; it reads them back from native frames.

Lowering:

- tracks: ``dvz_grid_set_row_size``/``col_size`` with ``DVZ_GRID_SIZE_WEIGHT``;
- spans: ``dvz_grid_panel_span`` (grid-owned panels, never free placement);
- grid margins: the region offset plus the native-theme outer padding (8 pt) on every
  edge;
- script-set margins (GSP-VIEW-012 ``min_plot_margins``): each panel on an outer grid
  edge gets ``dvz_panel_set_min_reserve`` for that edge, the bound minus the grid
  margin, so the plot edge stays at least that far from the canvas edge;
- gutters: the producer's ``row_gap_px``/``col_gap_px`` in canvas px;
- fixed box aspect (``View2D.box_aspect`` or a BOX data aspect):
  ``dvz_panel_set_plot_aspect`` with the view's anchor; the shrunk box leaves its
  neighbours' edges (``DVZ_PANEL_LAYOUT_ASPECT_SHRUNK``, reported).

Builders that place content against the plot rectangle (legends) run after
:func:`render_layout_frame`, which emits one native frame so the grid is resolved.
Native spines sit just outside the plot (D26a); nothing compensates for them here.
"""

from __future__ import annotations

from typing import Any

from gsp.protocol import (
    LAYOUT_ALIGNED_GRID_UNSUPPORTED,
    AlignedPanelGridV1,
    AspectAdjustable,
    PanelLayoutIntent,
    View2D,
    plot_box_ratio,
)

from ._state import DatovizV04Unsupported

ALIGNED_GRID_NATIVE_API = (
    "dvz_figure_grid",
    "dvz_grid_panel_span",
    "dvz_grid_set_margins",
    "dvz_grid_set_gutter",
    "dvz_grid_set_row_size",
    "dvz_grid_set_col_size",
    "dvz_grid_set_align",
    "dvz_panel_natural_reserve",
    "dvz_panel_set_min_reserve",
    "dvz_panel_set_plot_aspect",
    "dvz_panel_layout_flags",
    "dvz_figure_emit_frame",
    "dvz_scene_frame_artifact_destroy",
)
ALIGNED_GRID_NATIVE_CONSTANTS = (
    "DVZ_GRID_ALIGN_RESERVES",
    "DVZ_GRID_SIZE_WEIGHT",
    "DvzPanelReserve",
)
# Matplotlib-like outer padding between the canvas edge and the outermost guide text.
NATIVE_THEME_OUTER_PADDING_PT = 8.0

ALIGNED_GRID_ADAPTATION = (
    "layout_aligned_reserves_adapted: panels of an aligned grid share measured native "
    "guide bands per row and column boundary (Datoviz aligned reserves); outer padding "
    "is the native theme's 8 pt, and shown spines and end tick labels on a shared edge "
    "keep zero-gap plots apart by their width"
)
ASPECT_SHRUNK_ADAPTATION = (
    "layout_aligned_aspect_shrunk: a fixed plot aspect shrank a plot box inside its "
    "aligned cell, so its shrunk edges no longer align with its neighbours"
)
BAND_COMPRESSED_ADAPTATION = (
    "layout_aligned_band_compressed: an aligned cell was too small for its measured "
    "guide bands, which were scaled down so guide text may be cut"
)

_LAYOUT_FLAG_ASPECT_SHRUNK = 0x04
_LAYOUT_FLAG_BAND_COMPRESSED = 0x08


def aligned_grid_ready(dvz: Any) -> bool:
    """Whether the runtime exposes ``layout.aligned_reserves.v1`` (contract c3 probe)."""
    if dvz is None:
        return False
    return all(callable(getattr(dvz, name, None)) for name in ALIGNED_GRID_NATIVE_API) and all(
        getattr(dvz, name, None) is not None for name in ALIGNED_GRID_NATIVE_CONSTANTS
    )


# Datoviz 397d30e5f and 29a4a3399 centred the rotated Y label on the measured band edge
# in aligned panels, so half the label covered the tick labels; 31710821 (wheel 18570bde)
# fixed it without an API change. The probe cannot tell those builds apart, so producers
# pin a wheel that includes the fix.


def aligned_grid_advertised(dvz: Any) -> bool:
    """Whether to advertise ``layout.aligned_reserves.v1``."""
    return aligned_grid_ready(dvz)


def require_aligned_grid_api(dvz: Any, layout: PanelLayoutIntent) -> None:
    """Refuse a layout with aligned grids on a runtime without the native solver."""
    if getattr(layout, "aligned_grids", ()) and not aligned_grid_ready(dvz):
        raise DatovizV04Unsupported(
            f"{LAYOUT_ALIGNED_GRID_UNSUPPORTED}: the Datoviz runtime has no aligned grid "
            "reserves (layout.aligned_reserves.v1)"
        )


def _grids(renderer: Any) -> dict[int, Any]:
    grids = getattr(renderer, "_aligned_grid_handles", None)
    if grids is None:
        grids = {}
        renderer._aligned_grid_handles = grids
    return grids


def aligned_panel_ids(renderer: Any) -> frozenset[str]:
    """Ids of this renderer's panels that a native aligned grid owns."""
    return frozenset(getattr(renderer, "_aligned_panel_ids", ()))


def set_navigation_reserve(renderer: Any, panel_id: str, enabled: bool) -> bool:
    """Let native label measurement anticipate ticks moving to either end of a live axis."""
    if panel_id not in aligned_panel_ids(renderer):
        return False
    setter = getattr(renderer.dvz, "dvz_panel_set_navigation_reserve", None)
    if not callable(setter):
        return False
    from .native_api import _require_datoviz_success

    _require_datoviz_success(
        setter(renderer._panel_states[panel_id].panel, enabled),
        "configuring aligned navigation margins failed",
    )
    return True


def hold_navigation_reserve(renderer: Any, panel_id: str) -> Any:
    """Keep the original tick bands when a pan moves an end label out of view.

    Use a floor, not a fixed plot box. Wider labels can still grow the bands.
    Older native bindings without a getter cannot safely restore authored margins.
    """
    if panel_id not in aligned_panel_ids(renderer):
        return None
    dvz = renderer.dvz
    if not callable(getattr(dvz, "dvz_panel_get_min_reserve", None)):
        return None
    from .native_api import _ctypes_pointer_arg as ptr, _datoviz_call_succeeded

    panel = renderer._panel_states[panel_id].panel
    original, band, end = (dvz.DvzPanelReserve() for _ in range(3))
    if not dvz.dvz_panel_get_min_reserve(panel, ptr(original)):
        return None
    if not dvz.dvz_panel_natural_reserve(panel, ptr(band), ptr(end)):
        return None
    floor = dvz.DvzPanelReserve(
        *(
            max(getattr(r, edge) for r in (original, band, end))
            for edge in ("left_px", "right_px", "top_px", "bottom_px")
        )
    )
    if not _datoviz_call_succeeded(dvz.dvz_panel_set_min_reserve(panel, ptr(floor))):
        return None
    return original


def restore_navigation_reserve(renderer: Any, panel_id: str, original: Any) -> None:
    """Restore the producer's minimum before a new layout or home view."""
    from .native_api import _ctypes_pointer_arg, _require_datoviz_success

    panel = renderer._panel_states[panel_id].panel
    _require_datoviz_success(
        renderer.dvz.dvz_panel_set_min_reserve(panel, _ctypes_pointer_arg(original)),
        "restoring aligned panel margins failed",
    )


def has_aligned_grids(renderer: Any) -> bool:
    return bool(getattr(renderer, "_aligned_grid_handles", None))


def create_aligned_panel(renderer: Any, layout: PanelLayoutIntent | None, panel_id: str) -> Any:
    """Create ``panel_id`` as a grid-owned native panel, or return None when not aligned."""
    grids = getattr(layout, "aligned_grids", ())
    for index, grid in enumerate(grids):
        cell = next((c for c in grid.cells if c.panel_id == panel_id), None)
        if cell is None:
            continue
        require_aligned_grid_api(renderer.dvz, layout)  # type: ignore[arg-type]
        handles = _grids(renderer)
        if index not in handles:
            handles[index] = _create_grid(renderer, grid)
        dvz = renderer.dvz
        panel = dvz.dvz_grid_panel_span(
            handles[index], cell.row, cell.col, cell.row_span, cell.col_span
        )
        from .native_api import _is_null_handle

        if _is_null_handle(panel):
            raise DatovizV04Unsupported(
                f"{LAYOUT_ALIGNED_GRID_UNSUPPORTED}: Datoviz rejected the grid cell of {panel_id!r}"
            )
        if grid.min_plot_margins is not None:
            from .native_api import _ctypes_pointer_arg, _require_datoviz_success

            minimum = dvz.DvzPanelReserve(*_min_reserve_px(renderer, grid, cell))
            _require_datoviz_success(
                dvz.dvz_panel_set_min_reserve(panel, _ctypes_pointer_arg(minimum)),
                "script-set plot margins failed",
            )
        ids = set(getattr(renderer, "_aligned_panel_ids", ()))
        ids.add(panel_id)
        renderer._aligned_panel_ids = ids
        return panel
    return None


def _grid_margins_px(renderer: Any, grid: AlignedPanelGridV1) -> tuple[float, ...]:
    """Grid margins (left, right, top, bottom): region offset plus native outer padding."""
    from .guides import native_theme_px

    canvas = renderer.resolved_canvas
    width, height = float(canvas.host_logical_width), float(canvas.host_logical_height)
    region = grid.region
    pad = native_theme_px(NATIVE_THEME_OUTER_PADDING_PT, renderer._native_theme_scale())
    return (
        region.left * width + pad,
        (1.0 - region.left - region.width) * width + pad,
        region.top * height + pad,
        (1.0 - region.top - region.height) * height + pad,
    )


def _min_reserve_px(renderer: Any, grid: AlignedPanelGridV1, cell: Any) -> tuple[float, ...]:
    """Per-edge minimum reserve of ``cell`` for the grid's script-set plot margins.

    Only edges on the grid's outer boundary are bounded; interior edges keep zero.
    """
    bounds = grid.min_plot_margins
    assert bounds is not None
    canvas = renderer.resolved_canvas
    width, height = float(canvas.host_logical_width), float(canvas.host_logical_height)
    grid_margins = _grid_margins_px(renderer, grid)
    outer = (
        cell.col == 0,
        cell.col + cell.col_span == grid.cols,
        cell.row == 0,
        cell.row + cell.row_span == grid.rows,
    )
    wanted = (
        bounds.left * width,
        bounds.right * width,
        bounds.top * height,
        bounds.bottom * height,
    )
    return tuple(
        max(0.0, value - margin) if edge and value > 0.0 else 0.0
        for edge, value, margin in zip(outer, wanted, grid_margins)
    )


def _create_grid(renderer: Any, grid: AlignedPanelGridV1) -> Any:
    from .native_api import _ctypes_pointer_arg, _is_null_handle, _require_datoviz_success

    dvz = renderer.dvz
    handle = dvz.dvz_figure_grid(renderer.figure, grid.rows, grid.cols)
    if _is_null_handle(handle):
        raise DatovizV04Unsupported(f"{LAYOUT_ALIGNED_GRID_UNSUPPORTED}: grid allocation failed")
    margins = dvz.DvzPanelReserve(*_grid_margins_px(renderer, grid))
    _require_datoviz_success(
        dvz.dvz_grid_set_margins(handle, _ctypes_pointer_arg(margins)), "grid margins failed"
    )
    scale = renderer._canvas_px_scale()
    _require_datoviz_success(
        dvz.dvz_grid_set_gutter(handle, grid.col_gap_px * scale, grid.row_gap_px * scale),
        "grid gutters failed",
    )
    weight = int(dvz.DVZ_GRID_SIZE_WEIGHT)
    for row, value in enumerate(grid.row_weights):
        _require_datoviz_success(
            dvz.dvz_grid_set_row_size(handle, row, weight, float(value)), "grid row size failed"
        )
    for col, value in enumerate(grid.col_weights):
        _require_datoviz_success(
            dvz.dvz_grid_set_col_size(handle, col, weight, float(value)), "grid column size failed"
        )
    _require_datoviz_success(
        dvz.dvz_grid_set_align(handle, int(dvz.DVZ_GRID_ALIGN_RESERVES)), "grid alignment failed"
    )
    return handle


def aligned_plot_aspect(renderer: Any, view: View2D) -> bool:
    """Lower a fixed box aspect of an aligned panel natively; False when not applicable.

    DATALIM data aspects need the solved plot rectangle and stay with the producer, which
    does not put such panels in an aligned grid; refuse one if it gets here.
    """
    if renderer.panel_id not in aligned_panel_ids(renderer):
        return False
    from .native_api import _require_datoviz_success

    if view.fixed_aspect and view.aspect_adjustable is AspectAdjustable.DATALIM:
        raise DatovizV04Unsupported(
            f"{LAYOUT_ALIGNED_GRID_UNSUPPORTED}: a datalim fixed aspect in an aligned "
            "grid is not lowered"
        )
    ratio = plot_box_ratio(view)
    if ratio is None or not ratio > 0.0:
        return False
    anchor_x, anchor_y = view.aspect_anchor
    _require_datoviz_success(
        renderer.dvz.dvz_panel_set_plot_aspect(
            renderer.panel, 1.0 / float(ratio), float(anchor_x), float(anchor_y)
        ),
        "aligned plot aspect failed",
    )
    return True


def legends_need_layout_frame(renderer: Any) -> bool:
    """Whether plot rectangles are final only after one emitted frame.

    Aligned grids are solved during frame emission. A device scale other than 1 is
    applied by the first emitted frame too: before it, Datoviz resolves the panel at
    framebuffer size with unit device scale, so a legend placed then would land
    outside the logical plot rectangle.
    """
    canvas = getattr(renderer, "resolved_canvas", None)
    scaled = canvas is not None and (canvas.device_scale_x != 1.0 or canvas.device_scale_y != 1.0)
    return has_aligned_grids(renderer) or scaled


def render_layout_frame(renderer: Any) -> None:
    """Render one offscreen frame so plot rectangles resolve before plot-relative placement.

    Frame emission is incremental per view, so the frame goes through the renderer's
    own offscreen view (the one PNG capture uses; a later live view suspends it as usual).
    """
    from .capabilities import datoviz_v04_capture_ready

    if not datoviz_v04_capture_ready(renderer.dvz):
        raise DatovizV04Unsupported(
            f"{LAYOUT_ALIGNED_GRID_UNSUPPORTED}: placing legends in an aligned grid or at a "
            "device scale other than 1 needs one rendered frame, and offscreen rendering "
            "is unavailable"
        )
    renderer._ensure_offscreen_view()
    renderer._render_offscreen_frame()


def aligned_layout_adaptations(renderer: Any) -> tuple[str, ...]:
    """Declared adaptations for the aligned panels after a resolved frame."""
    if not has_aligned_grids(renderer):
        return ()
    out = [ALIGNED_GRID_ADAPTATION]
    flags = 0
    active = renderer.panel_id
    for panel_id in sorted(aligned_panel_ids(renderer)):
        renderer.activate_panel(panel_id)
        flags |= int(renderer.dvz.dvz_panel_layout_flags(renderer.panel))
    renderer.activate_panel(active)
    if flags & _LAYOUT_FLAG_ASPECT_SHRUNK:
        out.append(ASPECT_SHRUNK_ADAPTATION)
    if flags & _LAYOUT_FLAG_BAND_COMPRESSED:
        out.append(BAND_COMPRESSED_ADAPTATION)
    return tuple(out)
