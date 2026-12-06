"""Bind canonical world-space lights to native sphere panels."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gsp.protocol import SphereShading

from ._state import DatovizV04Unsupported
from .native_api import _ctypes_pointer_arg, _enum_value, _is_null_handle, _require_datoviz_success

if TYPE_CHECKING:
    from .protocol_renderer import DatovizV04ProtocolRenderer


def configure_sphere_panel_lights(
    renderer: DatovizV04ProtocolRenderer, *, explicit: bool = False
) -> None:
    """Install one scene-owned light set per panel; camera gestures keep it world-fixed."""
    if renderer.panel_id in renderer.canonical_panel_lights:
        return
    view = renderer.view3d
    if view is None:
        raise DatovizV04Unsupported("sphere lighting requires View3D")
    if not explicit and view.directional_light is None and view.ambient_light_intensity == 0.0:
        # Without declared S039 lighting, keep the native sphere material's defaults.
        return
    dvz = renderer.dvz
    missing = [
        name
        for name in ("dvz_light_desc", "dvz_light", "dvz_light_destroy", "dvz_panel_set_lights")
        if not callable(getattr(dvz, name, None))
    ]
    if missing:
        raise DatovizV04Unsupported(
            "canonical sphere lighting requires public callable(s): " + ", ".join(missing)
        )
    handles = []
    try:
        ambient = dvz.dvz_light_desc(_enum_value(dvz, "DvzLightType", "DVZ_LIGHT_AMBIENT", 0))
        ambient.intensity = view.ambient_light_intensity
        light = dvz.dvz_light(renderer.scene, _ctypes_pointer_arg(ambient))
        if _is_null_handle(light):
            raise DatovizV04Unsupported("Datoviz ambient light allocation failed")
        handles.append(light)
        if view.directional_light is not None:
            directional = dvz.dvz_light_desc(
                _enum_value(dvz, "DvzLightType", "DVZ_LIGHT_DIRECTIONAL", 1)
            )
            directional.intensity = view.directional_light.intensity
            for i, value in enumerate(view.directional_light.direction_to_light):
                directional.direction[i] = value
            light = dvz.dvz_light(renderer.scene, _ctypes_pointer_arg(directional))
            if _is_null_handle(light):
                raise DatovizV04Unsupported("Datoviz directional light allocation failed")
            handles.append(light)
        _require_datoviz_success(
            dvz.dvz_panel_set_lights(renderer.panel, handles),
            "Datoviz canonical panel light binding failed",
        )
    except BaseException:
        for handle in handles:
            dvz.dvz_light_destroy(handle)
        raise
    renderer.canonical_panel_lights[renderer.panel_id] = tuple(handles)


def configure_sphere_material(
    renderer: DatovizV04ProtocolRenderer, visual: object, shading: SphereShading
) -> None:
    """Apply opt-in sphere materials only on the qualified protocol-RGB pipeline."""
    if shading is SphereShading.LEGACY:
        return
    if renderer.color_pipeline != "legacy_srgb_blend":
        raise DatovizV04Unsupported("sphere shading v1 requires color_pipeline='legacy_srgb_blend'")
    dvz = renderer.dvz
    model_name = (
        "DVZ_MATERIAL_MODEL_LAMBERT"
        if shading is SphereShading.LAMBERT
        else "DVZ_MATERIAL_MODEL_UNLIT"
    )
    missing = [
        name
        for name in ("dvz_material_desc", "dvz_visual_set_material")
        if not callable(getattr(dvz, name, None))
    ]
    if missing or not hasattr(dvz, model_name):
        raise DatovizV04Unsupported(
            "sphere shading v1 requires public material API and " + model_name
        )
    material = dvz.dvz_material_desc()
    material.model = getattr(dvz, model_name)
    _require_datoviz_success(
        dvz.dvz_visual_set_material(visual, _ctypes_pointer_arg(material)),
        "Datoviz sphere shading material setup failed",
    )
