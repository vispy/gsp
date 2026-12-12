"""Lower GSP-SCENE-031 2D painter order to the native Datoviz panel SOURCE paint order.

Follows ``datoviz.panel-paint-order.contract/v1`` (revision 3, capability
``scene.paint_order_2d.v1``): ``dvz_panel_set_paint_order(panel, SOURCE)`` draws every
data attachment of the panel, opaque and blended, in one source-over pass ordered by
z-layer then insertion, with no depth test. gsp-datoviz attaches 2D visuals in
``Scene.visuals_for_panel`` order with equal z-layers, so insertion order is the GSP
attachment order. Background and grid stay below, generated axis guides above.

This module sets no MSAA. The paint pass is single-sample unless the GSP panel asks for
4 samples (GSP-SCENE-058), the runtime reports ``DVZ_MSAA_SCOPE_SOURCE_PAINT`` and the
rendering view's device allows 4 colour samples; ``_panel_msaa.py`` lowers that hint. Runtimes without the paint-order API keep the phased
order (opaque first) and do not advertise the extension; producers that depend on the
order refuse with ``GSP_VIEW2D_PAINT_ORDER_UNSUPPORTED``.
"""

from __future__ import annotations

from typing import Any

from .native_api import _require_datoviz_success

_PAINT_ORDER_SYMBOLS = ("dvz_panel_set_paint_order", "dvz_panel_paint_order")
_SOURCE_FALLBACK = 1  # DVZ_PANEL_PAINT_ORDER_SOURCE in contract revision 3
_MATERIAL_MODEL_UNLIT_FALLBACK = 0


def paint_order_ready(dvz: Any) -> bool:
    """Whether the runtime exposes the panel paint-order API (contract probe)."""
    return dvz is not None and all(
        callable(getattr(dvz, name, None)) for name in _PAINT_ORDER_SYMBOLS
    )


def _source_value(dvz: Any) -> int:
    return int(getattr(dvz, "DVZ_PANEL_PAINT_ORDER_SOURCE", _SOURCE_FALLBACK))


def set_source_paint_order(dvz: Any, panel: Any) -> bool:
    """Put one 2D panel in SOURCE paint order; return False on runtimes without it."""
    if not paint_order_ready(dvz):
        return False
    if int(dvz.dvz_panel_paint_order(panel)) == _source_value(dvz):
        return True  # View updates during navigation must not request a new frame plan.
    _require_datoviz_success(
        dvz.dvz_panel_set_paint_order(panel, _source_value(dvz)),
        "Datoviz SOURCE paint order setup failed",
    )
    return True


def set_unlit_for_source_paint(dvz: Any, visual: Any) -> None:
    """Give a 2D triangle visual the UNLIT material SOURCE participants require.

    Primitives and meshes are material-capable families; the paint pass rejects any
    other model ("ordered paint requires an unlit material to preserve authored
    colors"). UNLIT draws the authored vertex colours, as 2D triangles already do.
    """
    if not paint_order_ready(dvz):
        return
    from .native_api import _ctypes_pointer_arg, _enum_value

    material = dvz.dvz_material_desc()
    material.model = _enum_value(
        dvz, "DvzMaterialModel", "DVZ_MATERIAL_MODEL_UNLIT", _MATERIAL_MODEL_UNLIT_FALLBACK
    )
    _require_datoviz_success(
        dvz.dvz_visual_set_material(visual, _ctypes_pointer_arg(material)),
        "Datoviz unlit material for SOURCE paint order failed",
    )


def panel_uses_source_paint_order(dvz: Any, panel: Any) -> bool:
    """Read the native policy back (diagnostics and tests)."""
    return paint_order_ready(dvz) and int(dvz.dvz_panel_paint_order(panel)) == _source_value(dvz)
