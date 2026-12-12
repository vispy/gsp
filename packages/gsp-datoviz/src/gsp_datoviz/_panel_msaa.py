"""Lower the GSP-SCENE-060 panel MSAA hint onto Datoviz panel MSAA (contract C-ALPHA).

A 2D panel draws its visuals in the ordered SOURCE paint pass (GSP-SCENE-031,
``_paint_order.py``). ``dvz_panel_set_msaa`` reaches that pass only on runtimes whose
``dvz_msaa_supported_scopes()`` reports ``DVZ_MSAA_SCOPE_SOURCE_PAINT``; older runtimes
expose the same setter but multisample only the opaque phased pass, so the setter
symbol alone proves nothing. ``panel.msaa.v1`` is advertised when the runtime reports
the SOURCE scope, the generated ``DvzMsaaDesc`` factory has the expected ABI and the
static capability defaults allow four colour samples. That is runtime support only: the
static snapshot is not the device.

The sample count a figure actually gets depends on the device behind the view that draws
it, and views are created lazily (capture or ``show()``). So the lowering runs in two
steps. While the scene is built, ``plan_panel_msaa`` applies the runtime checks and makes
no native call. When a view is created, ``realize_panel_msaa`` reads that view's
``dvz_view_capabilities`` before it asks for 4 samples. A view that reports fewer than 4
colour samples, or whose capabilities cannot be read, gets no 4-sample request (or, for a
later view of an already multisampled figure, a recorded single-sample fallback) and a
diagnostic. ``renderer.panel_msaa_effective`` records the per-view count.

A hint the runtime or device cannot honour is a declared quality adaptation, never a
refusal (C-ALPHA): the panel renders single-sample and the session reports
``panel_msaa_single_sample: ...``. Alpha-to-coverage stays off (the factory default
turns it on; 2D painter content must not use it).
"""

from __future__ import annotations

import ctypes
from typing import Any

from gsp.protocol import PANEL_MSAA_ADAPTATION

from ._paint_order import panel_uses_source_paint_order, paint_order_ready
from .native_api import _ctypes_pointer_arg, _require_datoviz_success

_MSAA_SYMBOLS = ("dvz_msaa_supported_scopes", "dvz_msaa_desc", "dvz_panel_set_msaa")
_SCOPE_SOURCE_PAINT_FALLBACK = 0x2  # DVZ_MSAA_SCOPE_SOURCE_PAINT in the f2 headers
_DESC_FIELDS = ("struct_size", "enabled", "sample_count", "alpha_to_coverage")
PANEL_MSAA_SAMPLES = 4


def panel_msaa_unavailable_reason(dvz: Any, raw_fields: dict[str, Any] | None = None) -> str | None:
    """Return why this runtime cannot multisample SOURCE 2D panels, or None when it can."""
    if dvz is None:
        return "datoviz_not_importable"
    if not paint_order_ready(dvz):
        return "panel_paint_order_missing"
    missing = [name for name in _MSAA_SYMBOLS if not callable(getattr(dvz, name, None))]
    if missing:
        return f"{missing[0]}_missing"
    try:
        scopes = int(dvz.dvz_msaa_supported_scopes())
    except Exception:  # A broken binding is reported, never guessed.
        return "dvz_msaa_supported_scopes_failed"
    bit = int(getattr(dvz, "DVZ_MSAA_SCOPE_SOURCE_PAINT", _SCOPE_SOURCE_PAINT_FALLBACK))
    if not scopes & bit:
        return f"source_paint_scope_missing(scopes={scopes})"
    abi = _desc_abi_problem(dvz)
    if abi is not None:
        return abi
    max_samples = (raw_fields or {}).get("max_color_sample_count")
    if isinstance(max_samples, int) and not isinstance(max_samples, bool):
        if max_samples < PANEL_MSAA_SAMPLES:
            return f"max_color_sample_count={max_samples}"
    return None


def panel_msaa_ready(dvz: Any, raw_fields: dict[str, Any] | None = None) -> bool:
    """Whether gsp-datoviz may advertise ``panel.msaa.v1`` for this runtime."""
    return panel_msaa_unavailable_reason(dvz, raw_fields) is None


def _desc_abi_problem(dvz: Any) -> str | None:
    """Check the generated ``DvzMsaaDesc`` factory against its declared prologue."""
    try:
        desc = dvz.dvz_msaa_desc()
    except Exception:
        return "dvz_msaa_desc_failed"
    if not all(hasattr(desc, name) for name in _DESC_FIELDS):
        return "dvz_msaa_desc_fields_missing"
    if isinstance(desc, ctypes.Structure) and int(desc.struct_size) != ctypes.sizeof(desc):
        return f"dvz_msaa_desc_struct_size={int(desc.struct_size)}!={ctypes.sizeof(desc)}"
    return None


def _adaptation(panel_id: str, reason: str) -> str:
    return (
        f"{PANEL_MSAA_ADAPTATION}: panel {panel_id!r} requested 4 samples and renders "
        f"single-sample ({reason}); fill edges stay aliased (GSP-SCENE-060)"
    )


def plan_panel_msaa(
    dvz: Any,
    native_panel: Any,
    *,
    panel_id: str,
    samples: int,
    has_view3d: bool,
    raw_fields: dict[str, Any] | None = None,
) -> str | None:
    """Check one panel's hint against the runtime; return an adaptation when it cannot run.

    Makes no native MSAA call: ``None`` only means the panel may ask for 4 samples once a
    view exists and ``realize_panel_msaa`` has read that view's device limits.
    ``samples == 1`` (the default) returns before any lookup. 3D panels are left alone:
    the hint covers the 2D painter-order pass and 3D defaults do not change.
    """
    if samples <= 1:
        return None
    if has_view3d:
        return _adaptation(panel_id, "View3D panels are outside the 2D hint")
    reason = panel_msaa_unavailable_reason(dvz, raw_fields)
    if reason is None and not panel_uses_source_paint_order(dvz, native_panel):
        reason = "panel is not in SOURCE paint order"
    return None if reason is None else _adaptation(panel_id, reason)


def view_color_sample_problem(dvz: Any, view: Any) -> str | None:
    """Return why a realized view cannot take 4 colour samples, or None when it can.

    A failed or missing query is reported, never read as support: ``dvz_view_capabilities``
    returning false means Datoviz filled in defaults, not device facts.
    """
    query = getattr(dvz, "dvz_view_capabilities", None)
    factory = getattr(dvz, "dvz_capability_snapshot", None)
    if not callable(query) or not callable(factory):
        name = "dvz_view_capabilities" if not callable(query) else "dvz_capability_snapshot"
        return f"{name}_missing"
    try:
        caps = factory()
        live = query(view, _ctypes_pointer_arg(caps))
    except Exception:
        return "dvz_view_capabilities_failed"
    if not live:
        return "view_capabilities_unavailable"
    count = getattr(caps, "max_color_sample_count", None)
    if isinstance(count, bool) or not isinstance(count, int):
        return "view_max_color_sample_count_unknown"
    if count < PANEL_MSAA_SAMPLES:
        return f"view_max_color_sample_count={count}"
    return None


def realize_panel_msaa(renderer: Any, view: Any, view_label: str) -> None:
    """Resolve planned panel MSAA for a newly created view of ``renderer``'s figure.

    Without planned panels this returns before any native call. The first view decides:
    if its device allows 4 colour samples, each planned panel gets ``dvz_panel_set_msaa``
    (4 samples, alpha-to-coverage off); otherwise no panel is asked and each gets the
    adaptation. A later view of a multisampled figure is checked too: where it reports
    fewer samples, Datoviz lowers MSAA for that view on its own, so the view is recorded
    single-sample with the adaptation.
    """
    planned: dict[str, Any] | None = getattr(renderer, "panel_msaa_planned", None)
    if not planned:
        return
    dvz = renderer.dvz
    effective = renderer.panel_msaa_effective.setdefault(view_label, {})
    requested_before = bool(renderer.panel_msaa_samples)
    if renderer.panel_msaa_declined:
        effective.update(dict.fromkeys(planned, 1))  # No panel was ever asked.
        return
    problem = view_color_sample_problem(dvz, view)
    if problem is not None:
        if not requested_before:
            renderer.panel_msaa_declined = True
        for panel_id in planned:
            effective[panel_id] = 1
            item = _adaptation(panel_id, f"{view_label} view {problem}")
            if item not in renderer.panel_msaa_diagnostics:
                renderer.panel_msaa_diagnostics.append(item)
        return
    for panel_id, native_panel in planned.items():
        if panel_id not in renderer.panel_msaa_samples:
            _set_panel_msaa(dvz, native_panel, panel_id)
            renderer.panel_msaa_samples[panel_id] = PANEL_MSAA_SAMPLES
        effective[panel_id] = PANEL_MSAA_SAMPLES


def _set_panel_msaa(dvz: Any, native_panel: Any, panel_id: str) -> None:
    desc = dvz.dvz_msaa_desc()
    desc.enabled = True
    desc.sample_count = PANEL_MSAA_SAMPLES
    desc.alpha_to_coverage = False
    _require_datoviz_success(
        dvz.dvz_panel_set_msaa(native_panel, _ctypes_pointer_arg(desc)),
        f"Datoviz panel MSAA setup failed for panel {panel_id!r}",
    )
