"""GSP-SCENE-023 AXES text lowered to Datoviz plot-anchored screen text."""

from __future__ import annotations

from dataclasses import replace
import os
from types import SimpleNamespace

import pytest
from conformance.axes_text_support import axes_text_scene
from gsp.protocol import CoordinateSpace
from gsp_datoviz._state import DatovizV04Unsupported
from gsp_datoviz.capabilities import gsp_capability_snapshot_from_datoviz
from gsp_datoviz.text import _text_anchor_value, _text_placement_mode_value, axes_text_ready

native = pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native runtime and shared GPU lease",
)


def test_axes_text_uses_screen_placement_with_the_plot_anchor() -> None:
    dvz = SimpleNamespace(DVZ_SCENE_ANCHOR_PLOT=13, DVZ_TEXT_PLACEMENT_SCREEN=7)
    assert axes_text_ready(dvz)
    assert _text_anchor_value(dvz, CoordinateSpace.AXES) == 13
    assert _text_placement_mode_value(dvz, CoordinateSpace.AXES) == 7


def test_axes_text_is_refused_without_the_plot_anchor() -> None:
    dvz = SimpleNamespace()
    assert not axes_text_ready(dvz)
    assert not axes_text_ready(None)
    with pytest.raises(DatovizV04Unsupported, match="DVZ_SCENE_ANCHOR_PLOT"):
        _text_anchor_value(dvz, CoordinateSpace.AXES)


def test_capability_follows_the_plot_anchor() -> None:

    datoviz = pytest.importorskip("datoviz")
    caps = gsp_capability_snapshot_from_datoviz(None, dvz=datoviz)
    assert caps.layout_capability.axes_text == axes_text_ready(datoviz)


def _text_only(x_range: tuple[float, float], *, with_text: bool = True):  # type: ignore[no-untyped-def]
    scene = axes_text_scene()
    keep = {"text:axes"} if with_text else set()
    return replace(
        scene,
        visuals=tuple(v for v in scene.visuals if v.id in keep),
        attachments=tuple(a for a in scene.attachments if a.visual_id in keep),
        axis_guides=(),
        views2d=tuple(
            replace(view, x_range=x_range) if view.id == "view:top" else view
            for view in scene.views2d
        ),
    )


def _png(scene) -> bytes:  # type: ignore[no-untyped-def]
    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession

    with DatovizSession(request=SessionRequest()) as session:
        return session.render(scene).capture_png_bytes()


@native
def test_axes_text_is_painted_and_independent_of_the_view_range() -> None:
    import datoviz

    if not axes_text_ready(datoviz):
        pytest.skip("Datoviz wheel lacks DVZ_SCENE_ANCHOR_PLOT")
    first = _png(_text_only((0.0, 10.0)))
    assert first != _png(_text_only((0.0, 10.0), with_text=False))
    assert first == _png(_text_only((-50.0, 3.0)))
