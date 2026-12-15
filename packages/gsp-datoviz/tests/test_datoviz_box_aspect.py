"""GSP-SCENE-024 box aspect resolved onto native Datoviz panel padding."""

from __future__ import annotations

from dataclasses import replace
import os

import pytest
from conformance.view_links_support import shared_x_scene
from gsp_datoviz._fixed_aspect import fixed_aspect_api_ready
from gsp_datoviz.capabilities import gsp_capability_snapshot_from_datoviz

native = pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native runtime and shared GPU lease",
)


def test_capability_follows_the_padding_api() -> None:

    datoviz = pytest.importorskip("datoviz")
    caps = gsp_capability_snapshot_from_datoviz(None, dvz=datoviz)
    expected = "adapted" if fixed_aspect_api_ready(datoviz) else "unsupported"
    assert caps.layout_capability.view2d_box_aspect == expected


@native
def test_box_aspect_pads_the_native_plot_rectangle_to_the_ratio() -> None:
    import datoviz
    from gsp.backends import SessionRequest
    from gsp_datoviz._fixed_aspect import native_plot_rect
    from gsp_datoviz.session import DatovizSession

    if not fixed_aspect_api_ready(datoviz):
        pytest.skip("Datoviz wheel lacks the panel padding APIs")
    base = shared_x_scene()
    scene = replace(
        base,
        views2d=tuple(
            replace(v, box_aspect=0.5) if v.id == "view:top" else v for v in base.views2d
        ),
    )
    with DatovizSession(request=SessionRequest()) as session:
        renderer = session.render(scene)
        renderer.activate_panel("panel:top")
        plot = native_plot_rect(renderer.dvz, renderer.panel)
    assert plot.height == pytest.approx(0.5 * plot.width, abs=1.5)
