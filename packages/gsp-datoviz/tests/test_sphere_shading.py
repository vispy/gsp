"""Opt-in material lowering and explicit unsupported-pipeline checks."""

from dataclasses import replace

import numpy as np
import pytest

from gsp.protocol import SphereShading, SphereVisual
from gsp_datoviz.capabilities import datoviz_v04_capability_snapshot
from gsp_datoviz.protocol_renderer import DatovizV04ProtocolRenderer, DatovizV04Unsupported
from test_datoviz_v04_protocol_renderer import (
    FakeDatovizV04WithRetainedView3D,
    _canonical_view3d_for_datoviz_query,
    _calls,
)


class SphereMaterialAPI(FakeDatovizV04WithRetainedView3D):
    DVZ_MATERIAL_MODEL_UNLIT = 0
    DVZ_MATERIAL_MODEL_LAMBERT = 4


def sphere(shading: SphereShading) -> SphereVisual:
    return SphereVisual(
        id="sphere:shading",
        positions=np.zeros((1, 3), dtype=np.float32),
        radii=0.25,
        colors=np.array([153, 102, 51, 128], dtype=np.uint8),
        shading=shading,
    )


@pytest.mark.parametrize(
    "shading,model", [(SphereShading.UNLIT_RGBA, 0), (SphereShading.LAMBERT, 4)]
)
def test_explicit_sphere_material_and_zero_lights(shading, model):
    fake = SphereMaterialAPI()
    view = _canonical_view3d_for_datoviz_query()
    renderer = DatovizV04ProtocolRenderer(dvz=fake, view3d=view)
    renderer.add_sphere_visual(sphere(shading))
    assert _calls(fake, "set_material")[-1][2].model == model
    if shading is SphereShading.LAMBERT:
        lights = _calls(fake, "light")
        assert len(lights) == 1
        assert lights[0][2:4] == (0, 0.0)
        renderer.apply_retained_view3d_navigation(replace(view, revision=1))
        assert len(_calls(fake, "light")) == 1
    assert _calls(fake, "set_alpha_mode")
    renderer.close()


def test_sphere_new_modes_reject_linear_color_pipeline():
    fake = SphereMaterialAPI()
    renderer = DatovizV04ProtocolRenderer(
        dvz=fake, view3d=_canonical_view3d_for_datoviz_query(), color_pipeline="linear_srgb"
    )
    with pytest.raises(DatovizV04Unsupported, match="legacy_srgb_blend"):
        renderer.add_sphere_visual(sphere(SphereShading.LAMBERT))
    assert not _calls(fake, "sphere")
    renderer.close()


def test_lambert_capability_requires_native_model_and_lighting_api():
    from gsp.protocol import SPHERE_VISUAL_SHADING_LAMBERT_CAPABILITY

    supported = datoviz_v04_capability_snapshot(SphereMaterialAPI())
    assert SPHERE_VISUAL_SHADING_LAMBERT_CAPABILITY in supported.view3d_capabilities
    old = datoviz_v04_capability_snapshot(FakeDatovizV04WithRetainedView3D())
    assert SPHERE_VISUAL_SHADING_LAMBERT_CAPABILITY not in old.view3d_capabilities
