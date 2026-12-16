"""ARCH-3D-1 stage 3D-5: lower DataBox3D and Axes3DGuide onto native Datoviz 3D axes.

The native contract is the Datoviz 3D-1 to 3D-3 API with the repair amendments (native head
``03af5832c``). It covers ``DvzPanelDataBox3D``, ``DvzAxes3D``, ``DvzAxes3DStyle`` and
``DvzAxes3DSelection``.

- The panel maps DATA attachments into the box. Panes, grids, axis lines, ticks and labels
  track the live camera, viewport and device scale natively. This adapter never projects
  guide geometry or text itself.
- DATA visuals keep float32 positions, so an axis whose range is small relative to its offset
  is pre-normalised on the CPU in float64, as the contract requires (C1). The adapter subtracts
  a per-axis offset from float64 positions and from the box limits, and passes explicit ticks
  with unshifted labels. Producer arrays are never modified. Float32 producer positions on
  such an axis are refused: their precision is already lost.
- The capability probes check exported symbols and ctypes record sizes (F7). An older runtime
  without them advertises nothing and refuses data-box and guide scenes by name.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from gsp.protocol import (
    AXES3D_GUIDE_CAPABILITY,
    DATA_BOX3D_CAPABILITY,
    DATA_BOX3D_FLOAT32_MAX_OFFSET_RATIO,
    VIEW3D_DEPTH_ORDER_CAPABILITY,
    Axes3DDiagnosticCode,
    Axes3DGuide,
    Axis3DSpec,
    CoordinateSpace,
    DataBox3D,
    DataBox3DDiagnosticCode,
    DepthMode,
    MeshShading,
    MeshVisual,
    TextMarkup,
    TextMarkupDiagnosticCode,
    TickSpecKind,
    View3D,
    View3DDiagnosticCode,
    resolve_axes3d_axis_ticks,
    resolve_view3d_axes3d_selection,
)
from gsp.protocol.data_box3d import data_box3d_offset_ratio

from ._native_abi import record_size, wasm32_layout_gaps
from ._state import DatovizV04Unsupported
from .native_api import (
    _ctypes_pointer_arg,
    _is_null_handle,
    _require_datoviz_success,
)

if TYPE_CHECKING:
    from gsp.scene import Scene

    from .protocol_renderer import DatovizV04ProtocolRenderer

# Native contract (``native-axes3d`` contract.json): exported functions and 64-bit record sizes
# (``_native_abi`` has the wasm32 ``DvzAxisTicks``).
DATA_BOX3D_FUNCTIONS = (
    "dvz_panel_data_box3d_desc",
    "dvz_panel_set_data_box3d",
    "dvz_panel_data_box3d",
)
AXES3D_FUNCTIONS = (
    "dvz_panel_axes3d",
    "dvz_axes3d_set_visible",
    "dvz_axes3d_set_parts",
    "dvz_axes3d_set_label",
    "dvz_axes3d_set_tick_policy",
    "dvz_axes3d_set_ticks",
    "dvz_axes3d_style",
    "dvz_axes3d_set_style",
    "dvz_axes3d_selection",
)
DATA_BOX3D_RECORDS = {"DvzPanelDataBox3D": 80}
AXES3D_RECORDS = {
    "DvzAxes3DStyle": 136,
    "DvzAxes3DSelection": 56,
    "DvzAxisTicks": 32,
}
AXES3D_CONSTANTS = (
    "DVZ_AXES3D_PART_AXIS",
    "DVZ_AXES3D_PART_GRID",
    "DVZ_AXES3D_PART_PANE",
    "DVZ_DIM_X",
    "DVZ_DIM_Y",
    "DVZ_DIM_Z",
)
# dvz_axes3d_set_ticks accepts at most this many explicit values per axis.
AXES3D_MAX_EXPLICIT_TICKS = 64

AXES3D_OFFSET_TICKS_ADAPTATION = f"{Axes3DDiagnosticCode.AXES3D_ADAPTED.value}: offset_ticks_frozen"
AXES3D_PANE_PREBLEND_ADAPTATION = (
    f"{Axes3DDiagnosticCode.AXES3D_ADAPTED.value}: pane_color_preblended"
)

# ARCH-3D-1 section D, translucent data: the native alpha mode that realizes it. The native
# 3D-1 to 3D-3 contract draws axis lines, ticks and labels after the weighted-blended resolve
# (native axes3d_gpu ``axg_translucent_overlay``), so the probe is symbol-only, like the axes.
DEPTH_ORDER_FUNCTIONS = ("dvz_visual_set_alpha_mode",)
DEPTH_ORDER_CONSTANTS = ("DVZ_ALPHA_WBOIT",)
VIEW3D_TRANSLUCENT_WBOIT_ADAPTATION = (
    f"{VIEW3D_DEPTH_ORDER_CAPABILITY}: translucent_weighted_blended: translucent View3D "
    "meshes use native weighted blended order-independent transparency. They test depth "
    "against opaque data and do not write it; where translucent surfaces overlap, colours "
    "are a weighted average rather than a back-to-front sort, so overlaps can differ from "
    "Matplotlib's painter order. Axis lines, ticks and labels draw after the transparent pass."
)


def _record_diagnostics(dvz: Any, records: dict[str, int]) -> list[str]:
    out = []
    for name, size in records.items():
        size = record_size(name, size)
        record = getattr(dvz, name, None)
        actual: int | None = None
        if isinstance(record, type) and issubclass(record, ctypes.Structure):
            actual = ctypes.sizeof(record)
        if actual != size:
            out.append(f"{name} struct_size {actual} != {size}")
    return out


def datoviz_data_box3d_diagnostics(dvz: Any) -> tuple[str, ...]:
    """Missing symbols or mismatched records of the native DATA box (empty when ready)."""
    out = [f"missing callable {name}" for name in DATA_BOX3D_FUNCTIONS if not _callable(dvz, name)]
    out += _record_diagnostics(dvz, DATA_BOX3D_RECORDS)
    return tuple(out)


def datoviz_axes3d_diagnostics(dvz: Any) -> tuple[str, ...]:
    """Missing symbols or mismatched records of the native 3D axes (empty when ready)."""
    out = list(datoviz_data_box3d_diagnostics(dvz))
    out += [f"missing callable {name}" for name in AXES3D_FUNCTIONS if not _callable(dvz, name)]
    out += _record_diagnostics(dvz, AXES3D_RECORDS)
    out += wasm32_layout_gaps(dvz, "DvzAxisTicks")
    out += [f"missing constant {name}" for name in AXES3D_CONSTANTS if not hasattr(dvz, name)]
    return tuple(out)


def datoviz_depth_order_diagnostics(dvz: Any) -> tuple[str, ...]:
    """Missing pieces of the ARCH-3D-1 translucent pass order (empty when ready)."""
    out = list(datoviz_axes3d_diagnostics(dvz))
    out += [
        f"missing callable {name}" for name in DEPTH_ORDER_FUNCTIONS if not _callable(dvz, name)
    ]
    out += [
        f"missing constant {name}" for name in DEPTH_ORDER_CONSTANTS if not _has_alpha(dvz, name)
    ]
    return tuple(out)


def datoviz_axes3d_capabilities(dvz: Any) -> tuple[str, ...]:
    """Stage-3D-5 View3D capabilities this runtime realizes, from the probes only."""
    caps = []
    if not datoviz_data_box3d_diagnostics(dvz):
        caps.append(DATA_BOX3D_CAPABILITY)
        if not datoviz_axes3d_diagnostics(dvz):
            caps.append(AXES3D_GUIDE_CAPABILITY)
            if not datoviz_depth_order_diagnostics(dvz):
                caps.append(VIEW3D_DEPTH_ORDER_CAPABILITY)
    return tuple(caps)


def _has_alpha(dvz: Any, name: str) -> bool:
    if hasattr(dvz, name):
        return True
    enum_type = getattr(dvz, "DvzAlphaMode", None)
    return enum_type is not None and hasattr(enum_type, name)


def _callable(dvz: Any, name: str) -> bool:
    return callable(getattr(dvz, name, None))


# ---------------------------------------------------------------------------------------------
# Scene preflight
# ---------------------------------------------------------------------------------------------


def mesh_is_translucent(visual: MeshVisual) -> bool:
    """Whether a mesh carries any face or vertex alpha below one (uint8 255 or float 1.0)."""
    if visual.color is None:
        return False
    colors = np.asarray(visual.color)
    alpha = colors.reshape(-1, 4)[:, 3]
    if colors.dtype == np.dtype(np.uint8):
        return bool(np.any(np.asarray(alpha, dtype=np.uint8) < 255))
    return bool(np.any(np.rint(np.clip(alpha, 0.0, 1.0) * 255.0) < 255))


def translucent_view3d_meshes(scene: Scene, panel_id: str | None = None) -> tuple[str, ...]:
    """Ids of translucent 3D MeshVisuals attached to a View3D (optionally on one panel)."""
    views = {view.id for view in scene.views3d}
    by_id = {visual.id: visual for visual in scene.visuals}
    out: list[str] = []
    for attachment in scene.attachments:
        visual = by_id.get(attachment.visual_id)
        if (
            attachment.view_id in views
            and (panel_id is None or attachment.panel_id == panel_id)
            and isinstance(visual, MeshVisual)
            and visual.positions.ndim == 2
            and visual.positions.shape[1] == 3
            and mesh_is_translucent(visual)
            and visual.id not in out
        ):
            out.append(visual.id)
    return tuple(out)


def refuse_unrealized_translucent_view3d(scene: Scene, advertised: tuple[str, ...]) -> None:
    """Translucent View3D meshes need view3d.depth_order.v1 and the bounded WBOIT material.

    Refused by name before any native resource. Only untextured, unlit RGBA, depth-tested
    DATA meshes take the weighted-blended path; lit, textured, NDC or no-depth translucent
    meshes keep the strict-opacity refusal.
    """
    ids = translucent_view3d_meshes(scene)
    if not ids:
        return
    code = View3DDiagnosticCode.MESH3D_ALPHA_NOT_STRICT.value
    if VIEW3D_DEPTH_ORDER_CAPABILITY not in advertised:
        raise DatovizV04Unsupported(
            f"{code}: translucent View3D meshes {list(ids)!r} need "
            f"{VIEW3D_DEPTH_ORDER_CAPABILITY}, which this Datoviz runtime does not advertise"
        )
    by_id = {visual.id: visual for visual in scene.visuals}
    for visual_id in ids:
        visual = by_id[visual_id]
        assert isinstance(visual, MeshVisual)
        if visual.canonical_shading() is not MeshShading.UNLIT_RGBA:
            raise DatovizV04Unsupported(
                f"{code}: translucent View3D mesh {visual_id!r} uses "
                f"{visual.canonical_shading().value}; weighted transparency is bounded to "
                "unlit RGBA meshes"
            )
        if visual.coordinate_space is not CoordinateSpace.DATA:
            raise DatovizV04Unsupported(
                f"{code}: translucent View3D mesh {visual_id!r} must use DATA positions"
            )
        if visual.depth_test is DepthMode.DISABLED:
            raise DatovizV04Unsupported(
                f"{code}: translucent View3D mesh {visual_id!r} disables depth testing; "
                "weighted transparency needs depth against opaque data"
            )


def refuse_unrealized_axes3d(scene: Scene, advertised: tuple[str, ...]) -> None:
    """Refuse data boxes and guides this runtime does not advertise, or cannot lower."""
    from gsp.protocol import negotiate_axes3d_capabilities

    missing = negotiate_axes3d_capabilities(scene.views3d, scene.axes3d_guides, advertised)
    if missing:
        raise DatovizV04Unsupported("; ".join(missing))
    boxed = {view.id: view for view in scene.views3d if view.data_box is not None}
    for guide in scene.axes3d_guides:
        if guide.view_id not in boxed:
            # dvz_panel_axes3d needs a DATA box; the native box with DATA == world does not
            # exist in general, so a guide without a box is refused rather than approximated.
            raise DatovizV04Unsupported(
                f"{Axes3DDiagnosticCode.AXES3D_NOT_SUPPORTED.value}: Datoviz 3D axes require "
                f"View3D {guide.view_id!r} to carry a DataBox3D"
            )
        for index, axis in enumerate(guide.axes):
            spec = axis.tick_spec
            if (
                spec.kind is TickSpecKind.EXPLICIT
                and len(spec.explicit_values) > AXES3D_MAX_EXPLICIT_TICKS
            ):
                raise DatovizV04Unsupported(
                    f"{Axes3DDiagnosticCode.AXES3D_TICK_SPEC_INVALID.value}: Datoviz draws at most "
                    f"{AXES3D_MAX_EXPLICIT_TICKS} explicit ticks per 3D axis (axis {index})"
                )
    if not boxed:
        return
    from gsp.protocol import SphereVisual

    by_id = {visual.id: visual for visual in scene.visuals}
    for attachment in scene.attachments:
        if attachment.view_id in boxed and isinstance(
            by_id.get(attachment.visual_id), SphereVisual
        ):
            raise DatovizV04Unsupported(
                f"{DataBox3DDiagnosticCode.DATA_BOX_VISUAL_UNSUPPORTED.value}: SphereVisual "
                f"{attachment.visual_id!r} radii are DATA lengths a non-uniform box cannot map"
            )


# ---------------------------------------------------------------------------------------------
# Per-panel lowering
# ---------------------------------------------------------------------------------------------


@dataclass
class Axes3DPanelState:
    """Native data box, CPU offset and axes handle of one retained 3D panel."""

    view_id: str
    data_box: DataBox3D
    offset: tuple[float, float, float]
    native_limits: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    axes: Any = None
    guide_id: str | None = None
    adaptations: list[str] = field(default_factory=list)

    @property
    def shifted(self) -> bool:
        return any(value != 0.0 for value in self.offset)


def panel_takes_ndc_view2d(view3d: View3D | None) -> bool:
    """Whether a new panel gets the NDC equal-aspect View2D setup.

    That setup sets native 2D panel domains, which create the panel's 2D axis slots. Native 3D
    axes refuse a panel with 2D axes (a panel has one or the other), so a data-box View3D panel
    skips it. Its DATA visuals go through the native camera and data box instead.
    """
    return view3d is None or view3d.data_box is None


def data_box_offset(box: DataBox3D) -> tuple[float, float, float]:
    """Per-axis CPU offset: ``lo`` on axes above the float32 offset ratio, else 0."""
    x, y, z = (
        box.limits[axis][0]
        if data_box3d_offset_ratio(box, axis) > DATA_BOX3D_FLOAT32_MAX_OFFSET_RATIO
        else 0.0
        for axis in range(3)
    )
    return (x, y, z)


def configure_axes3d_panel(
    renderer: DatovizV04ProtocolRenderer, scene: Scene, panel_id: str
) -> list[str]:
    """Set the native DATA box and 3D axes of the active panel; return adaptations."""
    scene_view = scene.primary_view_for_panel(panel_id)
    if not isinstance(scene_view, View3D) or scene_view.data_box is None:
        return []  # scenes without a data box never touch the renderer here
    view = renderer.view3d
    if view is None or view.id != scene_view.id:
        raise DatovizV04Unsupported(
            f"{DataBox3DDiagnosticCode.DATA_BOX_INVALID.value}: panel {panel_id!r} is not the "
            "active retained View3D panel"
        )
    assert view.data_box is not None
    guide = next((g for g in scene.axes3d_guides if g.view_id == view.id), None)
    if guide is not None:
        from ._text_markup import preflight_axes3d_text

        # Before any native resource: dvz_axes3d_set_label would draw literal dollars.
        preflight_axes3d_text(renderer.dvz, (guide,))
    dvz = renderer.dvz
    box = view.data_box
    offset = data_box_offset(box)
    limits = tuple(
        (box.limits[axis][0] - offset[axis], box.limits[axis][1] - offset[axis])
        for axis in range(3)
    )
    desc = dvz.dvz_panel_data_box3d_desc()
    for axis in range(3):
        desc.limits[axis][0] = float(limits[axis][0])
        desc.limits[axis][1] = float(limits[axis][1])
        desc.box_aspect[axis] = float(box.box_aspect[axis])
    _require_datoviz_success(
        dvz.dvz_panel_set_data_box3d(renderer.panel, _ctypes_pointer_arg(desc)),
        f"{DataBox3DDiagnosticCode.DATA_BOX_INVALID.value}: Datoviz refused the DATA box of "
        f"View3D {view.id!r} (float32 cannot represent its shifted scale or offset)",
    )
    state = Axes3DPanelState(
        view_id=view.id,
        data_box=box,
        offset=offset,
        native_limits=(limits[0], limits[1], limits[2]),
    )
    renderer.axes3d_panels[panel_id] = state
    if guide is not None:
        _configure_native_axes3d(renderer, state, guide)
    return list(state.adaptations)


def _configure_native_axes3d(
    renderer: DatovizV04ProtocolRenderer, state: Axes3DPanelState, guide: Axes3DGuide
) -> None:
    from ._paint_order import panel_uses_source_paint_order
    from ._text_markup import axes3d_markup_diagnostic

    dvz = renderer.dvz
    if panel_uses_source_paint_order(dvz, renderer.panel):
        raise DatovizV04Unsupported(
            f"{Axes3DDiagnosticCode.AXES3D_NOT_SUPPORTED.value}: Datoviz 3D axes need the "
            "PHASED paint order; SOURCE is refused"
        )
    axes = dvz.dvz_panel_axes3d(renderer.panel)
    if _is_null_handle(axes):
        raise DatovizV04Unsupported(
            f"{Axes3DDiagnosticCode.AXES3D_NOT_SUPPORTED.value}: dvz_panel_axes3d refused panel "
            f"{renderer.panel_id!r}"
        )
    state.axes = axes
    state.guide_id = guide.id
    dims = (dvz.DVZ_DIM_X, dvz.DVZ_DIM_Y, dvz.DVZ_DIM_Z)
    markup_ready = axes3d_markup_diagnostic(dvz) is None
    frozen_target = None
    for index, (dim, axis) in enumerate(zip(dims, guide.axes)):
        _require_datoviz_success(
            dvz.dvz_axes3d_set_parts(axes, dim, _parts(dvz, axis)),
            "Datoviz 3D axis parts setup failed",
        )
        label = (axis.label_text or "").encode("utf-8")
        _require_datoviz_success(
            dvz.dvz_axes3d_set_label(axes, dim, label), "Datoviz 3D axis label setup failed"
        )
        if markup_ready:
            # dvz_panel_axes3d can return the same retained handle. Reset every
            # plain or empty dimension so literal dollars remain literal. PART_AXIS
            # controls visibility independently of the stored markup.
            markup = (
                dvz.DVZ_TEXT_MARKUP_MATHTEXT
                if label and axis.label_markup is TextMarkup.MATHTEXT
                else dvz.DVZ_TEXT_MARKUP_PLAIN
            )
            if dvz.dvz_axes3d_set_label_markup(axes, dim, int(markup)) != 0:
                site = f"{guide.id}.{'xyz'[index]}"
                raise DatovizV04Unsupported(
                    f"{TextMarkupDiagnosticCode.UNSUPPORTED.value}: axis3d_label {site!r}: "
                    "dvz_axes3d_set_label_markup failed"
                )
        explicit = axis.tick_spec.kind is TickSpecKind.EXPLICIT
        if explicit or state.offset[index] != 0.0:
            if not explicit:
                if frozen_target is None:
                    frozen_target = _build_tick_targets(renderer, guide)
                state.adaptations.append(
                    f"{AXES3D_OFFSET_TICKS_ADAPTATION}: axis {'xyz'[index]} offset "
                    f"{state.offset[index]!r}, target {frozen_target['xyz'[index]]}"
                )
            target = 6 if frozen_target is None else frozen_target["xyz"[index]]
            _set_explicit_ticks(
                dvz, axes, dim, axis, guide.limits[index], state.offset[index], target
            )
    style = _native_style(renderer, guide)
    _require_datoviz_success(
        dvz.dvz_axes3d_set_style(axes, _ctypes_pointer_arg(style)),
        f"{Axes3DDiagnosticCode.AXES3D_STYLE_INVALID.value}: Datoviz refused the 3D axes style",
    )
    if any(axis.pane_color is not None and axis.pane_color[3] < 1.0 for axis in guide.axes):
        state.adaptations.append(AXES3D_PANE_PREBLEND_ADAPTATION)
    _require_datoviz_success(
        dvz.dvz_axes3d_set_visible(axes, True), "Datoviz 3D axes visibility setup failed"
    )


def _parts(dvz: Any, axis: Axis3DSpec) -> int:
    parts = 0
    if axis.axis_visible:
        parts |= int(dvz.DVZ_AXES3D_PART_AXIS)
    if axis.grid_visible:
        parts |= int(dvz.DVZ_AXES3D_PART_GRID)
    if axis.pane_visible:
        parts |= int(dvz.DVZ_AXES3D_PART_PANE)
    return parts


def _build_tick_targets(renderer: DatovizV04ProtocolRenderer, guide: Axes3DGuide) -> dict[str, int]:
    """Tick targets of the build-time camera, frozen for offset axes (C1)."""
    view = renderer.view3d
    assert view is not None
    width, height = _plot_size_px(renderer)
    selection = resolve_view3d_axes3d_selection(view, guide.limits, (width, height))
    if selection is None:
        return {"x": 6, "y": 6, "z": 6}
    return {axis: item.tick_target for axis, item in selection.items()}


def _plot_size_px(renderer: DatovizV04ProtocolRenderer) -> tuple[float, float]:
    from .layout import _panel_pixel_size

    width, height = _panel_pixel_size(renderer.width, renderer.height, renderer.panel_bounds)
    return float(width), float(height)


def _set_explicit_ticks(
    dvz: Any,
    axes: Any,
    dim: Any,
    axis: Axis3DSpec,
    limits: tuple[float, float],
    offset: float,
    target: int,
) -> None:
    ticks = resolve_axes3d_axis_ticks(axis, limits, target)
    count = len(ticks.values)
    if count > AXES3D_MAX_EXPLICIT_TICKS:
        raise DatovizV04Unsupported(
            f"{Axes3DDiagnosticCode.AXES3D_TICK_SPEC_INVALID.value}: {count} ticks exceed the "
            f"Datoviz limit of {AXES3D_MAX_EXPLICIT_TICKS}"
        )
    values = (ctypes.c_double * max(count, 1))(*(float(v) - offset for v in ticks.values))
    encoded = [label.encode("utf-8") for label in ticks.labels]
    labels = (ctypes.c_char_p * max(count, 1))(*encoded)
    record = dvz.DvzAxisTicks()
    record.struct_size = ctypes.sizeof(record)
    record.count = count
    record.values = ctypes.cast(values, type(record.values))
    record.labels = ctypes.cast(labels, type(record.labels))
    _require_datoviz_success(
        dvz.dvz_axes3d_set_ticks(axes, dim, ctypes.byref(record)),
        "Datoviz 3D explicit ticks setup failed",
    )


def _native_style(renderer: DatovizV04ProtocolRenderer, guide: Axes3DGuide) -> Any:
    style = renderer.dvz.dvz_axes3d_style()
    hints = guide.style
    scale = renderer._scale_canvas_px
    for gsp_name, native_name in (
        ("tick_length_px", "tick_length_px"),
        ("tick_width_px", "tick_width_px"),
        ("tick_label_font_size_px", "tick_label_size_px"),
        ("tick_label_padding_px", "tick_label_gap_px"),
        ("axis_label_font_size_px", "axis_label_size_px"),
        ("axis_label_padding_px", "axis_label_gap_px"),
        ("grid_width_px", "grid_width_px"),
    ):
        value = getattr(hints, gsp_name)
        if value is not None:
            setattr(style, native_name, scale(float(value)))
    if hints.grid_color is not None:
        _assign_rgba8(style.grid_color, hints.grid_color)
    if hints.axis_line_color is not None:
        _assign_rgba8(style.axis_color, hints.axis_line_color)
    for index, axis in enumerate(guide.axes):
        if axis.pane_color is not None:
            _assign_rgba8(style.pane_color[index], axis.pane_color)
    return style


def _assign_rgba8(target: Any, rgba: tuple[float, float, float, float]) -> None:
    for index, value in enumerate(rgba):
        target[index] = int(round(255.0 * min(max(value, 0.0), 1.0)))


# ---------------------------------------------------------------------------------------------
# DATA positions, updates and queries
# ---------------------------------------------------------------------------------------------


def active_data_offset(renderer: DatovizV04ProtocolRenderer) -> tuple[float, float, float] | None:
    """CPU offset of the active panel's data box, or None when nothing is shifted."""
    state = renderer.axes3d_panels.get(renderer.panel_id)
    if not isinstance(state, Axes3DPanelState) or not state.shifted:
        return None
    return state.offset


def shift_data_positions(
    visual_id: str,
    positions: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    offset: tuple[float, float, float] | None,
) -> npt.NDArray[np.float32] | npt.NDArray[np.float64]:
    """Subtract the panel offset in float64; refuse float32 input on a shifted axis."""
    if offset is None:
        return positions
    array = np.asarray(positions)
    if array.ndim != 2 or array.shape[1] != 3:
        raise DatovizV04Unsupported(
            f"{DataBox3DDiagnosticCode.DATA_BOX_VISUAL_UNSUPPORTED.value}: {visual_id!r} "
            "needs positions3d in a data-box View3D"
        )
    shifted_axes = [axis for axis in range(3) if offset[axis] != 0.0]
    if array.dtype != np.float64:
        raise DatovizV04Unsupported(
            f"{DataBox3DDiagnosticCode.DATA_BOX_PRECISION_INSUFFICIENT.value}: {visual_id!r} "
            f"positions are {array.dtype}, but data-box axes {shifted_axes} sit more than "
            f"{DATA_BOX3D_FLOAT32_MAX_OFFSET_RATIO:g} spans from the origin; send float64 "
            "positions"
        )
    shifted = array - np.asarray(offset, dtype=np.float64)
    return np.ascontiguousarray(shifted)


def require_same_data_box(renderer: DatovizV04ProtocolRenderer, view3d: View3D) -> None:
    """Retained camera updates keep the box; a changed box needs a new render."""
    current = renderer.view3d
    if current is None:
        return
    if current.data_box != view3d.data_box:
        raise DatovizV04Unsupported(
            f"{DataBox3DDiagnosticCode.DATA_BOX_INVALID.value}: retained View3D updates keep "
            "the DataBox3D; render the scene again to change it"
        )


def restore_query_offset(renderer: DatovizV04ProtocolRenderer, result: Any) -> Any:
    """Add the panel offset back to native DATA query coordinates (truthful DATA units)."""
    offset = active_data_offset(renderer)
    if offset is None:
        return result

    def restore(item: Any) -> Any:
        coordinate = getattr(item, "data_coordinate", None)
        if coordinate is None:
            return item
        return replace(item, data_coordinate=(coordinate[0] + offset[0], coordinate[1] + offset[1]))

    result = restore(result)
    hits = getattr(result, "hits", ())
    if hits:
        result = replace(result, hits=tuple(restore(hit) for hit in hits))
    return result


def refuse_data_box_mesh_pick(renderer: DatovizV04ProtocolRenderer) -> str | None:
    """Mesh triangle picks report box-world geometry; refuse them on data-box views."""
    view = renderer.view3d
    if view is None or view.data_box is None:
        return None
    return (
        f"{DataBox3DDiagnosticCode.DATA_BOX_QUERY_UNSUPPORTED.value}: mesh triangle picks are "
        "not qualified in DATA units for a data-box View3D"
    )


def axes3d_native_selection(
    renderer: DatovizV04ProtocolRenderer, panel_id: str | None = None
) -> dict[str, dict[str, Any]] | None:
    """Native selection of the last prepared frame, per axis (diagnostics and tests)."""
    state = renderer.axes3d_panels.get(panel_id or renderer.panel_id)
    if state is None or state.axes is None:
        return None
    dvz = renderer.dvz
    out: dict[str, dict[str, Any]] = {}
    for name, dim in zip("xyz", (dvz.DVZ_DIM_X, dvz.DVZ_DIM_Y, dvz.DVZ_DIM_Z)):
        record = dvz.DvzAxes3DSelection()
        record.struct_size = ctypes.sizeof(record)
        if not dvz.dvz_axes3d_selection(state.axes, dim, ctypes.byref(record)):
            return None
        out[name] = {
            "status": int(record.status),
            "flags": int(record.flags),
            "camera_revision": int(record.camera_revision),
            "far_side": int(record.far_side),
            "tick_edge": (int(record.tick_edge) & 1, (int(record.tick_edge) >> 1) & 1),
            "outward_px": (float(record.outward_px[0]), float(record.outward_px[1])),
            "edge_length_px": float(record.edge_length_px),
            "label_rotation_deg": float(record.label_angle_deg),
            "tick_target": int(record.tick_target),
            "labels_hidden": bool(record.labels_hidden),
            "culled_labels": int(record.culled_labels),
        }
    return out


def native_data_box(renderer: DatovizV04ProtocolRenderer) -> dict[str, Any] | None:
    """Read the active panel's native box back (limits in the shifted coordinates)."""
    dvz = renderer.dvz
    record = dvz.dvz_panel_data_box3d_desc()
    if not dvz.dvz_panel_data_box3d(renderer.panel, ctypes.byref(record)):
        return None
    return {
        "limits": tuple((float(record.limits[i][0]), float(record.limits[i][1])) for i in range(3)),
        "box_aspect": tuple(float(record.box_aspect[i]) for i in range(3)),
    }
