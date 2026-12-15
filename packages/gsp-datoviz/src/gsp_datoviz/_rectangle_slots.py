"""Admission for one unpublished native 2D candidate with independent closed strokes."""

from __future__ import annotations
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .protocol_renderer import DatovizV04ProtocolRenderer as Renderer
    from gsp.scene import Scene


import ctypes
import sys
from types import ModuleType
from gsp.protocol import PathVisual, PathCoverage
from ._state import DatovizV04Unsupported
from ._path_rectangle import path_rectangle_ready, prepare_path_rectangles

_CFUNC_PTR: type[Any] = getattr(ctypes, "_CFuncPtr")


def rectangle_slots_ready(dvz: Any) -> bool:
    if (
        type(dvz) is not ModuleType
        or dvz is not sys.modules.get("datoviz")
        or not path_rectangle_ready(dvz)
    ):
        return False
    raw = sys.modules.get("datoviz._ctypes")
    if raw is None:
        return False
    for owner in ("Scene", "Panel"):
        name = f"dvz_{owner.lower()}_visual_slots_remaining"
        f: Any = getattr(raw, name, None)
        if (
            f is None
            or not isinstance(f, _CFUNC_PTR)
            or f.restype != ctypes.c_uint32
            or tuple(f.argtypes or ()) != (ctypes.POINTER(getattr(raw, "Dvz" + owner)),)
            or f is not getattr(dvz, name, None)
        ):
            return False
    return True


def _remaining(renderer: Renderer) -> tuple[int, ...]:
    dvz = renderer.dvz
    if not rectangle_slots_ready(dvz):
        raise DatovizV04Unsupported("rectangle slot accounting requires a real native runtime")
    values = []
    for owner, pointer in (("Scene", renderer.scene), ("Panel", renderer.panel)):
        f = getattr(dvz, f"dvz_{owner.lower()}_visual_slots_remaining")
        if type(pointer) is not f.argtypes[0] or not bool(pointer):
            raise DatovizV04Unsupported("rectangle slot accounting requires live typed owners")
        n = f(pointer)
        if type(n) is not int or not 0 <= n <= 2**32 - 1:
            raise DatovizV04Unsupported("invalid native rectangle slot count")
        values.append(n)
    return tuple(values)


def admit_rectangles(renderer: Renderer, scene: Scene) -> None:
    # This first slice has zero late guide, text, layer or controller demand.
    if (
        len(scene.panels) != 1
        or len(scene.views2d) != 1
        or any(
            (
                scene.axis_guides,
                scene.panel_text_guides,
                scene.figure_title_guides,
                scene.colorbar_guides,
                scene.legend_guides,
                scene.figure_layers,
                scene.axis_domains,
                scene.polar_axis_guides,
                scene.axes3d_guides,
            )
        )
    ):
        raise DatovizV04Unsupported("rectangle budget requires an isolated guide-free panel")
    if (
        renderer.consumed_layout_snapshot is None
        or scene.views2d[0].constrains_plot_box
        or scene.view2d_links
    ):
        raise DatovizV04Unsupported("rectangle qualification requires explicit isolated layout")
    ops = []
    for v in scene.visuals_for_panel(renderer.panel_id):
        if type(v) is not PathVisual or v.coverage is not PathCoverage.SINGLE_PAINT_RECTANGLE:
            raise DatovizV04Unsupported("rectangle budget requires only closed rectangle paints")
        prepare_path_rectangles(renderer, v)
        ops.append(v)
    needed = sum(len(v.paint_operations) for v in ops)
    free = _remaining(renderer)
    if needed > min(free):
        raise DatovizV04Unsupported("insufficient scene or panel slots for rectangle operations")
    if 256 - free[1] + needed > 128:
        raise DatovizV04Unsupported("insufficient independent rectangle render node slots")
    renderer.rectangle_queue = list(reversed(ops))
    renderer.rectangle_expected = tuple(n - needed for n in free)


def finish_rectangles(renderer: Renderer) -> None:
    if renderer.rectangle_queue or _remaining(renderer) != renderer.rectangle_expected:
        raise DatovizV04Unsupported("rectangle allocation disagrees with planned attachments")
