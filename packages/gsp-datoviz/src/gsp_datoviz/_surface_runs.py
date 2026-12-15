"""Private planning for opaque, compatible surface draws on isolated View3D panels."""

from __future__ import annotations

import ctypes
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
import sys
from typing import TYPE_CHECKING, Any

import numpy as np
from gsp.protocol import SurfaceQuadVisual, View3D

from ._state import DatovizV04Unsupported

if TYPE_CHECKING:
    from gsp import Scene

    from .protocol_renderer import DatovizV04ProtocolRenderer

# ctypes does not export its foreign-function pointer base; it is the runtime ABI boundary.
_CFUNC_PTR: type[Any] = getattr(ctypes, "_CFuncPtr")


@dataclass(frozen=True, slots=True)
class SurfaceMember:
    visual: SurfaceQuadVisual
    attachment_index: int
    rank: int


@dataclass(frozen=True, slots=True)
class SurfaceSlice:
    generation: int
    panel_id: str
    view_id: str
    visual_id: str
    revision: int
    attachment_index: int
    rank: int
    batch: int
    first: int
    polygon_ids: tuple[int, ...]

    @property
    def count(self) -> int:
        return len(self.polygon_ids)


@dataclass(frozen=True, slots=True)
class PreparedSurface:
    members: tuple[SurfaceSlice, ...]
    positions: np.ndarray
    fills: np.ndarray
    edges: np.ndarray
    widths: np.ndarray
    style: SurfaceQuadVisual


def _key(v: SurfaceQuadVisual) -> tuple[object, object, object]:
    return v.order, v.join, v.miter_limit


def surface_runs(scene: Scene, panel_id: str, capacity: int) -> Iterator[tuple[SurfaceMember, ...]]:
    """Stable original attachment order. A hidden or unrelated item ends the current run."""
    items = sorted(
        ((i, a) for i, a in enumerate(scene.attachments) if a.panel_id == panel_id),
        key=lambda pair: (pair[1].z_order, pair[0]),
    )
    visuals = {v.id: v for v in scene.visuals}
    run: list[SurfaceMember] = []
    size = 0
    for i, a in items:
        v = visuals[a.visual_id]
        if not a.visible or type(v) is not SurfaceQuadVisual:
            if run:
                yield tuple(run)
                run = []
                size = 0
            continue
        count = len(v.polygon_ids)
        if count > capacity:
            raise DatovizV04Unsupported(
                "surface_quad_unsupported: source exceeds native buffer capacity"
            )
        if run and (size + count > capacity or _key(v) != _key(run[0].visual)):
            yield tuple(run)
            run = []
            size = 0
        run.append(SurfaceMember(v, i, a.z_order))
        size += count
    if run:
        yield tuple(run)


def plan_surfaces(scene: Scene, max_bytes: int | None) -> tuple[tuple[SurfaceMember, ...], ...]:
    # A single primary View3D has no cuts, twins, interpolation or nonlinear axes.
    # Other profiles retain the existing per-visual lowering path.
    if (
        len(scene.panels) != 1
        or len(scene.views3d) != 1
        or type(scene.views3d[0]) is not View3D
        or any(type(v) is not SurfaceQuadVisual for v in scene.visuals)
        or any(
            (
                scene.legend_guides,
                scene.panel_text_guides,
                scene.figure_title_guides,
                scene.figure_layers,
                scene.colorbar_guides,
                scene.axis_guides,
            )
        )
    ):
        return ()
    # DvzSurfaceQuadVertex has four vec4 corners and one RGBA8 edge.
    capacity = min(65536, max_bytes // (6 * 68)) if max_bytes else 65536
    return tuple(surface_runs(scene, scene.panels[0].id, capacity))


def require_live_surface_owner(dvz: Any) -> None:
    """Only direct same-library owners or transparent constructor observers may count slots."""
    live = sys.modules.get("datoviz")
    if dvz is live and live is not None:
        return
    if (
        live is not None
        and getattr(dvz, "_real", None) is live
        and getattr(dvz, "gsp_probe_runtime", None) is None
    ):
        names = (
            "dvz_scene",
            "dvz_figure",
            "dvz_panel_full",
            "dvz_panel",
            "dvz_surface_quads",
            "dvz_panel_add_visual",
            "dvz_panel_visual_slots_remaining",
            "dvz_scene_visual_slots_remaining",
        )
        if all(
            callable(getattr(live, n, None))
            and getattr(getattr(dvz, n, None), "__wrapped__", None) is getattr(live, n)
            for n in names
        ):
            return
    raise DatovizV04Unsupported("surface_quad_unsupported: requires same-runtime native ownership")


def _remaining(renderer: DatovizV04ProtocolRenderer) -> tuple[int, int]:
    require_live_surface_owner(renderer.dvz)
    raw = sys.modules.get("datoviz._ctypes")
    result: list[int] = []
    for owner, pointer in (("Scene", renderer.scene), ("Panel", renderer.panel)):
        name = f"dvz_{owner.lower()}_visual_slots_remaining"
        f = getattr(raw, name, None)
        op = getattr(renderer.dvz, name, None)
        if (
            not isinstance(f, _CFUNC_PTR)
            or not callable(op)
            or (op is not f and getattr(op, "__wrapped__", None) is not f)
            or f.restype is not ctypes.c_uint32
            or tuple(f.argtypes or ()) != (ctypes.POINTER(getattr(raw, "Dvz" + owner)),)
            or type(pointer) is not f.argtypes[0]
            or not bool(pointer)
        ):
            raise DatovizV04Unsupported(
                "surface_quad_unsupported: requires real native slot counters"
            )
        result.append(op(pointer))
    return result[0], result[1]


def check_capacity(free: Sequence[int], needed: int) -> None:
    if any(type(n) is not int or not 0 <= n <= 256 for n in free) or min(free) < needed:
        raise DatovizV04Unsupported(
            "surface_quad_unsupported: insufficient lifetime or attachment slots"
        )
    # Each attached visual may contribute once to the same render node.
    if (256 - free[1]) + needed > 128:
        raise DatovizV04Unsupported("surface_quad_unsupported: render-node capacity exceeded")


def prepare_draws(
    renderer: DatovizV04ProtocolRenderer,
    runs: Sequence[tuple[SurfaceMember, ...]],
    generation: int,
) -> tuple[PreparedSurface, ...]:
    from ._surface_quads import _surface_arrays

    seen: set[str] = set()
    draws: list[PreparedSurface] = []
    for b, run in enumerate(runs):
        first = 0
        spans: list[SurfaceSlice] = []
        buffers: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for member in run:
            v = member.visual
            if v.id in seen or _key(v) != _key(run[0].visual) or first + len(v.polygon_ids) > 65536:
                raise DatovizV04Unsupported("surface_quad_unsupported: incompatible draw members")
            seen.add(v.id)
            buffers.append(_surface_arrays(renderer, v))
            if renderer.view3d is None:
                raise DatovizV04Unsupported("surface_quad_unsupported: requires a View3D panel")
            spans.append(
                SurfaceSlice(
                    generation,
                    renderer.panel_id,
                    renderer.view3d.id,
                    v.id,
                    v.revision,
                    member.attachment_index,
                    member.rank,
                    b,
                    first,
                    v.polygon_ids,
                )
            )
            first += len(v.polygon_ids)
        positions, fills, edges, widths = (
            np.concatenate(column, axis=0) for column in zip(*buffers, strict=True)
        )
        draws.append(PreparedSurface(tuple(spans), positions, fills, edges, widths, run[0].visual))
    return tuple(draws)


def emit_draws(
    renderer: DatovizV04ProtocolRenderer,
    runs: Sequence[tuple[SurfaceMember, ...]],
    generation: int,
) -> None:
    from ._surface_quads import emit_surface_draw

    draws = prepare_draws(renderer, runs, generation)
    # Force deferred axis text and glyph allocations before checking the live budget.
    renderer.capture_png_bytes()
    free = _remaining(renderer)
    check_capacity(free, len(draws))
    for draw in draws:
        handle = emit_surface_draw(renderer, draw)
        renderer.surface_handles.append(handle)
        renderer.surface_slices.update({s.visual_id: s for s in draw.members})
    if _remaining(renderer) != tuple(n - len(draws) for n in free):
        raise DatovizV04Unsupported("surface_quad_unsupported: unexpected allocation count")
    renderer.surface_budget = _remaining(renderer)


def verify_surface_budget(renderer: DatovizV04ProtocolRenderer) -> None:
    if _remaining(renderer) != renderer.surface_budget:
        raise DatovizV04Unsupported(
            "surface_quad_unsupported: late allocations exceeded surface plan"
        )
