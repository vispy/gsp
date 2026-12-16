"""Retained UTC date guides, local float32 geometry and source-epoch query conversion."""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any
import numpy as np
from gsp.protocol import (
    TickSpecKind,
    CalendarResolverInputV1,
    CalendarTickSpecV1,
    calendar_required_frequency,
    calendar_missing_capabilities,
    resolve_calendar_ticks,
    PathVisual,
    PointVisual,
    MarkerVisual,
    PrimitiveVisual,
    TextVisual,
    CoordinateSpace,
    View2D,
    CoordinateRebaseV1,
)
from ._state import DatovizV04Unsupported

if TYPE_CHECKING:
    from gsp import Scene
    from gsp.protocol import View3D

    from .protocol_renderer import DatovizV04ProtocolRenderer

_FREQUENCIES = (0, 1, 3, 4, 5, 6, 7)
# ctypes does not export its foreign-function pointer base; it is the runtime ABI boundary.
_CFUNC_PTR: type[Any] = getattr(ctypes, "_CFuncPtr")

CalendarPlans = dict[str, dict[int, "CalendarAxis"]]


def calendar_capabilities(dvz: Any) -> dict[str, Any]:
    if getattr(dvz, "gsp_probe_runtime", None) is not None or not all(
        callable(getattr(dvz, k, None))
        for k in (
            "dvz_axis_set_calendar",
            "dvz_axis_calendar_readings",
            "dvz_calendar_resolve",
            "dvz_panel_data_to_position",
            "DvzCalendarTickSpec",
            "DvzCalendarResolverInput",
            "DvzCalendarReadings",
        )
    ):
        return {}
    resolver_runtime = dvz
    # Do not advertise a recorder shim or a stale binding as an axis provider.
    try:
        axis = ctypes.POINTER(dvz.DvzAxis)
        spec = ctypes.POINTER(dvz.DvzCalendarTickSpec)
        request = ctypes.POINTER(dvz.DvzCalendarResolverInput)
        output = ctypes.POINTER(dvz.DvzCalendarReadings)
        for name, args in (
            ("dvz_calendar_resolve", [spec, request, output]),
            ("dvz_axis_set_calendar", [axis, spec, request]),
            ("dvz_axis_calendar_readings", [axis, output]),
        ):
            func = getattr(dvz, name)
            if not isinstance(func, _CFUNC_PTR):
                # Call observers must forward the exact loaded symbol and its ABI.
                # All invocations still go through the supplied facade.
                native = getattr(sys.modules.get("datoviz"), name, None)
                if (
                    not isinstance(native, _CFUNC_PTR)
                    or func.argtypes != native.argtypes
                    or func.restype is not native.restype
                    or getattr(func, "__wrapped__", None) is not native
                ):
                    return {}
                if name == "dvz_calendar_resolve":
                    resolver_runtime = sys.modules["datoviz"]
                func = native
            if (
                not isinstance(func, _CFUNC_PTR)
                or func.argtypes != args
                or func.restype is not ctypes.c_int32
            ):
                return {}
    except (AttributeError, TypeError, RuntimeError):
        return {}
    kinds: tuple[str, ...] = ("date-format", "concise-date")
    if _probe_auto_date(resolver_runtime):
        kinds += ("auto-date",)
    return dict(
        supports_calendar_descriptor=True,
        supports_calendar_regeneration=True,
        supports_calendar_offset_reading=True,
        supports_calendar_coordinate_rebase=True,
        calendar_zones=("utc",),
        calendar_formatter_kinds=kinds,
        calendar_algorithms=("matplotlib-3.11.2",),
        calendar_max_ticks=64,
        calendar_runtime="native",
        calendar_frequencies=_FREQUENCIES[:-1],
        calendar_interval_multiples=(True,),
    )


def _literal(s: str) -> bytes:
    raw = s.encode("utf-8")
    if len(raw) >= 128:
        raise DatovizV04Unsupported("calendar format exceeds 127 UTF-8 bytes")
    return raw


def _probe_auto_date(dvz: Any) -> bool:
    """Check that the loaded resolver really understands the new tag and both regimes."""
    try:
        if int(dvz.DvzCalendarFormatter.DVZ_CALENDAR_AUTO_DATE) != 2:
            return False
        for high, expected, label in ((10.0, 3, b"D"), (0.5, 4, b"H")):
            req = CalendarResolverInputV1((0.0, high), (0.0, high), 640.0, 96.0, 0)
            spec, inp = encode(dvz, CalendarTickSpecV1(), req, 0.0)
            spec.formatter = 2
            spec.show_offset = 0
            spec.format = b""
            for i, tag in enumerate((b"Y", b"M", b"D", b"H", b"T", b"S")):
                spec.formats[i].value = tag
                spec.zero_formats[i].value = b""
                spec.offset_formats[i].value = b""
            out = dvz.DvzCalendarReadings()
            if (
                dvz.dvz_calendar_resolve(ctypes.byref(spec), ctypes.byref(inp), ctypes.byref(out))
                != 0
                or out.selected_frequency != expected
                or not 1 <= out.count <= 64
                or out.offset
                or any(out.labels[i].value != label for i in range(out.count))
            ):
                return False
        return True
    except (
        AttributeError,
        TypeError,
        ValueError,
        RuntimeError,
        OverflowError,
        ctypes.ArgumentError,
    ):
        return False


def encode(
    dvz: Any,
    descriptor: CalendarTickSpecV1,
    request: CalendarResolverInputV1,
    origin: float,
) -> tuple[Any, Any]:
    spec = dvz.DvzCalendarTickSpec()
    spec.epoch = descriptor.coordinates.epoch.encode("ascii")
    loc = descriptor.locator
    spec.minticks = loc.minticks
    spec.max_ticks = descriptor.max_ticks
    spec.interval_multiples = int(loc.interval_multiples)
    for i, freq in enumerate(_FREQUENCIES):
        spec.maxticks[i] = dict(loc.maxticks)[freq]
        values = dict(loc.intervals)[freq]
        if len(values) > 64 or any(v >= 2**32 for v in values):
            raise DatovizV04Unsupported("calendar intervals exceed the native capacity")
        spec.interval_counts[i] = len(values)
        spec.intervals[i][: len(values)] = values
    fmt = descriptor.formatter
    if fmt.kind == "auto-date":
        from gsp.protocol.calendar_resolver import calendar_auto_date_literal

        if "auto-date" not in calendar_capabilities(dvz).get("calendar_formatter_kinds", ()):
            raise DatovizV04Unsupported("native UTC calendar lacks automatic date formatting")
        _literal(fmt.default_format)
        for _, literal in fmt.scaled:
            _literal(literal)
        spec.formatter = 2
        for i, frequency in enumerate(_FREQUENCIES[:-1]):
            spec.formats[i].value = _literal(calendar_auto_date_literal(fmt, frequency))
    elif fmt.kind in ("date-format", "concise-date"):
        spec.formatter = 1 if fmt.kind == "concise-date" else 0
        spec.show_offset = int(fmt.show_offset)
        spec.format = _literal(fmt.format)
        for key in ("formats", "zero_formats", "offset_formats"):
            for i, s in enumerate(getattr(fmt, key)):
                getattr(spec, key)[i].value = _literal(s)
    else:
        raise DatovizV04Unsupported("unknown UTC calendar formatter")
    inp = dvz.DvzCalendarResolverInput()
    inp.view_limits[:] = request.view_limits
    inp.data_limits[:] = request.data_limits
    inp.pixel_extent = request.pixel_length
    inp.dpi = request.dpi
    inp.revision = request.revision
    inp.coordinate_origin = origin
    return spec, inp


def verify_reading(
    dvz: Any,
    descriptor: CalendarTickSpecV1,
    request: CalendarResolverInputV1,
    origin: float,
) -> tuple[Any, Any]:
    spec, inp = encode(dvz, descriptor, request, origin)
    expected = resolve_calendar_ticks(descriptor, request)
    out = dvz.DvzCalendarReadings()
    if dvz.dvz_calendar_resolve(ctypes.byref(spec), ctypes.byref(inp), ctypes.byref(out)) != 0:
        raise DatovizV04Unsupported("native UTC calendar refused the source view")
    if (
        out.selected_frequency != calendar_required_frequency(descriptor, request)
        or out.count != len(expected.values)
        or tuple(out.positions[: out.count]) != expected.values
        or tuple(out.labels[i].value.decode() for i in range(out.count)) != expected.labels
        or out.offset.decode() != expected.offset_text
        or out.revision != expected.revision
        or out.coordinate_origin != origin
        or out.epoch.decode() != descriptor.coordinates.epoch
    ):
        raise DatovizV04Unsupported(
            "native calendar source readings disagree with the portable resolver"
        )
    return spec, inp


@dataclass(frozen=True)
class CalendarAxis:
    descriptor: CalendarTickSpecV1
    origin: float
    request: CalendarResolverInputV1


def prepare_calendar(
    scene: Scene,
    dvz: Any,
    provider: Any,
    layout_snapshot: object | None,
    revision: int,
) -> CalendarPlans:
    plans: CalendarPlans = {}
    for guide in scene.axis_guides:
        if guide.tick_spec.kind is not TickSpecKind.CALENDAR_V1:
            continue
        view = next(v for v in scene.views2d if v.id == guide.view_id)
        if (
            layout_snapshot is not None
            or not isinstance(view, View2D)
            or guide.converter is not None
            or guide.domain_id is not None
            or view.constrains_plot_box
            or scene.axis_domains
            or view.projected
        ):
            raise DatovizV04Unsupported(
                "calendar requires live primary Cartesian linear coordinates"
            )
        i = 0 if guide.dimension.value == "x" else 1
        source_range = (view.x_range, view.y_range)[i]
        limits = (float(source_range[0]), float(source_range[1]))
        descriptor = guide.tick_spec.calendar
        if descriptor is None:
            raise DatovizV04Unsupported("calendar tick spec requires a calendar descriptor")
        dpi = float(scene.canvas_size.reference_dpi) if scene.canvas_size else 96.0
        pixels = (
            (scene.canvas_size.width, scene.canvas_size.height)[i]
            if scene.canvas_size
            else (640.0, 480.0)[i]
        )
        low, high = np.inf, -np.inf
        for visual in scene.visuals_for_panel(view.panel_id):
            mapping = getattr(visual, "coordinate_mapping", None)
            if (
                getattr(visual, "coordinate_space", None) is CoordinateSpace.DATA
                and (mapping is None or mapping.fraction_axis != i)
                and hasattr(visual, "positions")
                and len(visual.positions)
            ):
                values = visual.positions[:, i]
                low = min(low, float(np.min(values)))
                high = max(high, float(np.max(values)))
        request = CalendarResolverInputV1(
            limits, (low, high) if low < high else limits, float(pixels), dpi, revision
        )
        missing = calendar_missing_capabilities(descriptor, provider, request)
        if missing:
            raise DatovizV04Unsupported(f"unsupported calendar capabilities: {missing}")
        origin = limits[0] + (limits[1] - limits[0]) * 0.5
        if (view.x_scale, view.y_scale)[i].kind.value != "linear":
            raise DatovizV04Unsupported("calendar requires linear coordinates")
        verify_reading(dvz, descriptor, request, origin)
        plans.setdefault(view.id, {})[i] = CalendarAxis(descriptor, origin, request)
        for visual in scene.visuals_for_panel(view.panel_id):
            if getattr(visual, "coordinate_space", None) is not CoordinateSpace.DATA:
                continue
            if (
                not isinstance(
                    visual, (PointVisual, MarkerVisual, PathVisual, PrimitiveVisual, TextVisual)
                )
                or getattr(visual, "transform", None) is not None
                or visual.positions.shape[1] != 2
            ):
                raise DatovizV04Unsupported(
                    "calendar requires planar positions without custom transforms"
                )
    return plans


def local_view(view: View2D | View3D, plans: CalendarPlans, *, dvz: Any = None) -> View2D | View3D:
    changes: dict[str, tuple[float, float]] = {}
    for i, plan in plans.get(view.id, {}).items():
        if not isinstance(view, View2D):
            raise DatovizV04Unsupported("calendar navigation requires a 2D view")
        key = ("x_range", "y_range")[i]
        source_range = (view.x_range, view.y_range)[i]
        values = (float(source_range[0]), float(source_range[1]))
        req = replace(plan.request, view_limits=values)
        if (view.x_scale, view.y_scale)[i].kind.value != "linear":
            raise DatovizV04Unsupported("calendar navigation requires linear coordinates")
        if dvz is not None:
            verify_reading(dvz, plan.descriptor, req, plan.origin)
        else:
            resolve_calendar_ticks(plan.descriptor, req)
        rebase = CoordinateRebaseV1(plan.origin)
        limits = (rebase.forward(values[0]), rebase.forward(values[1]))
        narrowed = np.asarray(limits, dtype=np.float32)
        if len(set(narrowed)) != 2 or not np.isfinite(narrowed).all():
            raise DatovizV04Unsupported("calendar view loses precision under the retained origin")
        changes[key] = limits
    if not changes or not isinstance(view, View2D):
        return view
    return replace(
        view,
        x_range=changes.get("x_range", view.x_range),
        y_range=changes.get("y_range", view.y_range),
    )


def local_visual(visual: Any, plan: dict[int, CalendarAxis] | None) -> Any:
    if not plan or getattr(visual, "coordinate_space", None) is not CoordinateSpace.DATA:
        return visual
    values = visual.positions.astype(np.float64, copy=True)
    mapping = getattr(visual, "coordinate_mapping", None)
    for i, axis in plan.items():
        if mapping is not None and mapping.fraction_axis == i:
            continue
        values[:, i] -= axis.origin
        if not np.isfinite(values[:, i]).all() or len(
            np.unique(values[:, i].astype(np.float32))
        ) != len(np.unique(values[:, i])):
            raise DatovizV04Unsupported("calendar source positions collide after float32 rebasing")
    return replace(visual, positions=values)


def install_calendar(renderer: DatovizV04ProtocolRenderer, view: object) -> None:
    if not isinstance(view, View2D):
        return
    for i, plan in renderer.calendar_plans.get(view.id, {}).items():
        state = renderer.view2d_axis_state
        if state is None:
            raise DatovizV04Unsupported("native calendar axis install requires 2D axis state")
        axis = (state.x_axis, state.y_axis)[i]
        spec, inp = encode(renderer.dvz, plan.descriptor, plan.request, plan.origin)
        if renderer.dvz.dvz_axis_set_calendar(axis, ctypes.byref(spec), ctypes.byref(inp)) != 0:
            raise DatovizV04Unsupported("native calendar axis install failed")
