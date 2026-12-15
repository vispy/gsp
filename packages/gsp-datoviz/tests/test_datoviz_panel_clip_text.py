"""GSP-SCENE-026: Datoviz realizes PANEL-scoped DATA text with the no-plot-clip flag."""

from __future__ import annotations

import io
import os

import numpy as np
import pytest
from conformance.panel_clip_text_support import edge_text_scene
from gsp.protocol import ClipScope, CoordinateSpace
from gsp_datoviz.capabilities import gsp_capability_snapshot_from_datoviz
from gsp_datoviz.text import panel_clip_text_ready

native = pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native runtime and shared GPU lease",
)


def test_capability_follows_the_placement_flag() -> None:

    datoviz = pytest.importorskip("datoviz")
    caps = gsp_capability_snapshot_from_datoviz(None, dvz=datoviz)
    assert caps.layout_capability.panel_clip_text == panel_clip_text_ready(datoviz)


def _red_pixels_right_of_plot(
    scope: ClipScope, space: CoordinateSpace = CoordinateSpace.DATA
) -> int:
    from PIL import Image
    from gsp.backends import SessionRequest
    from gsp_datoviz._fixed_aspect import native_plot_rect
    from gsp_datoviz.session import DatovizSession

    with DatovizSession(request=SessionRequest()) as session:
        renderer = session.render(edge_text_scene(scope, space=space))
        png = renderer.capture_png_bytes()
        renderer.activate_panel("panel:main")
        plot = native_plot_rect(renderer.dvz, renderer.panel)
    rgba = np.asarray(Image.open(io.BytesIO(png)).convert("RGBA")).astype(int)
    scale = rgba.shape[1] / 480.0
    right = rgba[:, int((plot.x + plot.width) * scale) + 2 :]
    red = (right[..., 0] > 150) & (right[..., 1] < 80) & (right[..., 2] < 80)
    return int(red.sum())


@native
def test_panel_scope_draws_past_the_plot_edge() -> None:
    import datoviz

    if not panel_clip_text_ready(datoviz):
        pytest.skip("Datoviz wheel lacks DVZ_TEXT_PLACEMENT_FLAGS_NO_PLOT_CLIP")
    assert _red_pixels_right_of_plot(ClipScope.PLOT) == 0
    assert _red_pixels_right_of_plot(ClipScope.PANEL) > 50


@native
def test_plot_fraction_label_ink_extends_into_panel_margin() -> None:
    assert _red_pixels_right_of_plot(ClipScope.PANEL, CoordinateSpace.AXES) > 50


def test_other_visuals_refuse_panel_scope() -> None:
    from dataclasses import replace

    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession

    pytest.importorskip("datoviz")
    scene = edge_text_scene()
    scene = replace(
        scene,
        attachments=tuple(replace(a, clip_scope=ClipScope.PANEL) for a in scene.attachments),
    )
    with DatovizSession(request=SessionRequest()) as session:
        with pytest.raises(ValueError, match="clip scopes"):
            session.render(scene)


def test_axes_panel_clip_capability_independent_of_data_flag() -> None:
    from types import SimpleNamespace

    plot = SimpleNamespace(DVZ_SCENE_ANCHOR_PLOT=42)
    caps = gsp_capability_snapshot_from_datoviz(None, dvz=plot).layout_capability
    assert caps.panel_clip_axes_text and not caps.panel_clip_text
    data = SimpleNamespace(DVZ_TEXT_PLACEMENT_FLAGS_NO_PLOT_CLIP=1)
    caps = gsp_capability_snapshot_from_datoviz(None, dvz=data).layout_capability
    assert caps.panel_clip_text and not caps.panel_clip_axes_text


@pytest.mark.parametrize("missing", ["capability", "anchor", "layout"])
def test_axes_panel_clip_refused_before_rendering(missing) -> None:
    from types import SimpleNamespace

    from gsp.protocol import CoordinateSpace
    from gsp_datoviz.session import DatovizSession

    session = DatovizSession.__new__(DatovizSession)
    session._closed = False
    session._frame_coordinators = {}
    session._dvz = SimpleNamespace(DVZ_TEXT_PLACEMENT_FLAGS_NO_PLOT_CLIP=1)
    layout = SimpleNamespace(axes_text=True, panel_clip_text=True)
    if missing != "capability":
        layout.panel_clip_axes_text = True
    if missing != "anchor":
        session._dvz.DVZ_SCENE_ANCHOR_PLOT = 42
    session.capabilities = SimpleNamespace(layout_capability=layout)
    with pytest.raises(ValueError, match="panel_clip_axes_text"):
        session.render(
            edge_text_scene(space=CoordinateSpace.AXES),
            layout_snapshot=object() if missing == "layout" else None,
        )


def test_axes_panel_clip_does_not_authorize_data_placement() -> None:
    from types import SimpleNamespace

    from gsp.protocol import LayoutCapability
    from gsp_datoviz.session import DatovizSession

    session = DatovizSession.__new__(DatovizSession)
    session._closed = False
    session._frame_coordinators = {}
    session._dvz = SimpleNamespace(DVZ_SCENE_ANCHOR_PLOT=42)
    session.capabilities = SimpleNamespace(
        layout_capability=LayoutCapability(axes_text=True, panel_clip_axes_text=True)
    )
    with pytest.raises(ValueError, match="clip scopes"):
        session.render(edge_text_scene())
