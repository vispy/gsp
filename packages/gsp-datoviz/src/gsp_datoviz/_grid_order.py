"""Lower GSP-SCENE-037 grid placement to the native Datoviz ordered grid paint.

``dvz_axis_set_grid_paint(axis, {mode=ORDERED, z_layer=L})`` draws the axis grid lines in
the panel's SOURCE paint pass after every data attachment with z-layer <= L and before
every higher one. gsp-datoviz attaches 2D visuals with equal z-layers in GSP-SCENE-031
order, so a placed grid needs bands: with the sorted distinct ``grid_z_order`` values
``c_0 < c_1 < ...`` of a panel, an attachment of ``z_order`` z gets z-layer
``#{c_i < z}`` and the grid placed at ``c_i`` gets z-layer ``i``. Attachments with
``z_order <= c_i`` then draw before that grid, later ones after it, and insertion order
still holds inside a band. Panels without a placed grid keep z-layer 0 everywhere.

Overlay text and meshes do not take the band, so a panel whose placed grid must cover
one of them is refused, like a runtime without the API (``GSP_VIEW2D_GRID_ORDER_UNSUPPORTED``).
"""

from __future__ import annotations

import ctypes
from bisect import bisect_left
from typing import Any

from gsp import Scene
from gsp.protocol import AxisGuide, MeshVisual, TextVisual, View2D

from ._paint_order import paint_order_ready
from ._state import DatovizV04Unsupported

GRID_ORDER_UNSUPPORTED = "GSP_VIEW2D_GRID_ORDER_UNSUPPORTED"
_GRID_PAINT_SYMBOLS = ("dvz_axis_set_grid_paint", "dvz_grid_paint_desc")
_ORDERED_FALLBACK = 1  # DVZ_GRID_PAINT_ORDERED


def grid_order_ready(dvz: Any) -> bool:
    """Whether the runtime can place grid lines in the SOURCE paint order."""
    return (
        dvz is not None
        and paint_order_ready(dvz)
        and all(callable(getattr(dvz, name, None)) for name in _GRID_PAINT_SYMBOLS)
    )


def draws_grid(guide: AxisGuide) -> bool:
    """Whether a guide draws grid lines: major, or minor only (GSP-SCENE-036 shares the cut)."""
    return guide.grid_visible or guide.minor_grid_visible


def placed_guides(guides: tuple[AxisGuide, ...]) -> tuple[AxisGuide, ...]:
    """Grid-drawing guides that set ``grid_z_order``; the others keep the default."""
    return tuple(guide for guide in guides if draws_grid(guide) and guide.grid_z_order is not None)


def panel_grid_cuts(scene: Scene, panel_id: str) -> tuple[int, ...]:
    """Sorted distinct ``grid_z_order`` values of the placed grids of one panel."""
    view = scene.primary_view_for_panel(panel_id)
    if not isinstance(view, View2D):
        return ()
    guides = tuple(guide for guide in scene.axis_guides if guide.view_id == view.id)
    return tuple(
        sorted(
            {
                guide.grid_z_order
                for guide in placed_guides(guides)
                if guide.grid_z_order is not None
            }
        )
    )


def grid_band(cuts: tuple[int, ...], z_order: int) -> int:
    """Native z-layer of an attachment: the number of placed grids it must draw above."""
    return bisect_left(cuts, z_order)


def native_grid_cuts(dvz: Any, scene: Scene, panel_id: str) -> tuple[int, ...]:
    """Use native bands only when the runtime can realize ordered grid slots.

    ``require_grid_orders`` checks old runtimes before lowering. Its equivalent-below
    case must keep both data and grids in their original bands (SPEC 4.5).
    """
    return panel_grid_cuts(scene, panel_id) if grid_order_ready(dvz) else ()


def attachment_z_orders(scene: Scene, panel_id: str) -> dict[str, int]:
    """``z_order`` of each visible attachment of one panel, by visual id."""
    return {
        item.visual_id: item.z_order
        for item in scene.attachments
        if item.panel_id == panel_id and item.visible
    }


def require_grid_orders(dvz: Any, scene: Scene) -> tuple[str, ...]:
    """Validate requested placements and report their realization (SPEC 4.3/4.5)."""
    kinds = {visual.id: visual for visual in scene.visuals}
    diagnostics = []
    for panel in scene.panels:
        cuts = panel_grid_cuts(scene, panel.id)
        if not cuts:
            continue
        if not grid_order_ready(dvz):
            if any(
                item.panel_id == panel.id and item.z_order <= cuts[-1] for item in scene.attachments
            ):
                raise DatovizV04Unsupported(
                    f"{GRID_ORDER_UNSUPPORTED}: the Datoviz runtime cannot place grid lines among "
                    f"the visuals of panel {panel.id} (GSP-SCENE-037 needs dvz_axis_set_grid_paint "
                    "and the SOURCE panel paint order)"
                )
            status = "grid_order_equivalent_below"
        else:
            status = "grid_order_applied"
        view = scene.primary_view_for_panel(panel.id)
        assert view is not None
        for guide in placed_guides(tuple(g for g in scene.axis_guides if g.view_id == view.id)):
            diagnostics.append(
                f"{status}: guide {guide.id!r} grid_z_order={guide.grid_z_order}; "
                f"supports_grid_z_order={grid_order_ready(dvz)}"
            )
        for visual_id, z_order in attachment_z_orders(scene, panel.id).items():
            visual = kinds.get(visual_id)
            if isinstance(visual, (TextVisual, MeshVisual)) and z_order <= cuts[-1]:
                raise DatovizV04Unsupported(
                    f"{GRID_ORDER_UNSUPPORTED}: Datoviz cannot draw the grid of panel "
                    f"{panel.id} above {type(visual).__name__} {visual_id} "
                    f"(z_order {z_order} <= grid_z_order {cuts[-1]}, GSP-SCENE-037)"
                )
    return tuple(diagnostics)


def apply_grid_paint(dvz: Any, axis: Any, guide: AxisGuide, cuts: tuple[int, ...]) -> None:
    """Place one axis grid (major and minor) at its band; no placement keeps the default."""
    if not cuts or not (draws_grid(guide) and guide.grid_z_order is not None):
        return
    desc = dvz.dvz_grid_paint_desc()
    desc.mode = int(getattr(dvz, "DVZ_GRID_PAINT_ORDERED", _ORDERED_FALLBACK))
    desc.z_layer = cuts.index(guide.grid_z_order)
    if int(dvz.dvz_axis_set_grid_paint(axis, ctypes.byref(desc))) != 0:
        raise DatovizV04Unsupported(
            f"{GRID_ORDER_UNSUPPORTED}: Datoviz rejected the grid placement of {guide.id} "
            f"(grid_z_order {guide.grid_z_order}, GSP-SCENE-037)"
        )
    state_type = getattr(dvz, "DvzGridPaintState", None)
    query = getattr(dvz, "dvz_axis_grid_paint_state", None)
    if state_type is None or not callable(query):
        return
    state = state_type()
    if not query(axis, ctypes.byref(state)) or not state.effective:
        raise DatovizV04Unsupported(
            f"{GRID_ORDER_UNSUPPORTED}: Datoviz stored but does not honour the grid placement "
            f"of {guide.id} (its panel is not in SOURCE paint order, GSP-SCENE-037)"
        )
