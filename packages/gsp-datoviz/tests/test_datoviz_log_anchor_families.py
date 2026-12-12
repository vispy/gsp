"""DATA text and vectors on log/symlog View2Ds (native coordinate stage S1).

Native S1 (``transform.anchor_families.v1``) draws TEXT anchors (as glyph anchors, clipped
or NO_PLOT_CLIP) and straight VECTOR endpoints through the nonlinear chain. Spheres and
images stay refused by the native contract. The adapter lifts its old blanket TextVisual and
VectorVisual refusal only when the GPU-free behaviour call
``dvz_panel_visual_coord_supported`` reports support for glyph and vector anchors and no
support for a sphere. A runtime without that call keeps the refusal.

Native tests (``GSP_NATIVE_AXIS_QUALIFICATION=1``) render through the product session (no
capability grant) and measure source pixel anchors against the analytic scale oracle.
"""

from __future__ import annotations

import io
import math
import os

import numpy as np
import pytest
from gsp.protocol import (
    AxisDimension,
    AxisGuide,
    AxisScale,
    AxisSide,
    CanvasSize,
    ClipScope,
    CoordinateSpace,
    ImageVisual,
    TextAnchorX,
    TextAnchorY,
    TextVisual,
    TickSpec,
    VectorCap,
    VectorVisual,
    View2D,
    VisualAttachment,
)
from gsp.scene import Scene
from gsp_datoviz import _axis_scales
from gsp_datoviz._state import DatovizV04Unsupported

from conformance.p038_support import single_panel_scene

NATIVE = os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") == "1"
native = pytest.mark.skipif(
    not NATIVE, reason="native Datoviz capture runs in the GPU qualification lane"
)
SIZE = (640, 480)
BLUE = (20, 40, 235, 255)
RED = (235, 30, 20, 255)
X_RANGE = (0.0, 10.0)
LOG = AxisScale.log()
SYMLOG = AxisScale.symlog(linthresh=1.0)
CASES = {
    # scale, y range, label value, value just below the plot, vector tail and head values
    "log": (LOG, (1.0, 1.0e4), 100.0, 0.8, (10.0, 1000.0)),
    "symlog": (SYMLOG, (-100.0, 100.0), 10.0, -125.0, (-10.0, 50.0)),
}


class _Proxy:
    """The real runtime with some calls replaced (GPU-free probe negatives)."""

    def __init__(self, dvz, **overrides):
        self._dvz, self._overrides = dvz, overrides

    def __getattr__(self, name):
        if name in self._overrides:
            value = self._overrides[name]
            if value is None:
                raise AttributeError(name)
            return value
        return getattr(self._dvz, name)


def test_anchor_family_probe_follows_the_native_behaviour_call():
    datoviz = pytest.importorskip("datoviz")
    if not hasattr(datoviz, "dvz_panel_visual_coord_supported"):
        assert not _axis_scales.anchor_families_ready(datoviz)
        return
    assert _axis_scales.anchor_families_ready(datoviz)
    assert (
        _axis_scales.unscaled_visual_types(datoviz) == _axis_scales._CONTRACT_UNSCALED_VISUAL_TYPES
    )
    # No call, a call that claims spheres too, and a call that supports nothing: refused.
    for overrides in (
        {"dvz_panel_visual_coord_supported": None},
        {"dvz_panel_visual_coord_supported": lambda panel, visual: True},
        {"dvz_panel_visual_coord_supported": lambda panel, visual: False},
    ):
        proxy = _Proxy(datoviz, **overrides)
        assert not _axis_scales.anchor_families_ready(proxy)
        assert _axis_scales.unscaled_visual_types(proxy) == _axis_scales._UNSCALED_VISUAL_TYPES
    assert not _axis_scales.anchor_families_ready(None)


def _view(scale=LOG, y_range=(1.0, 1.0e4)) -> View2D:
    return View2D("view:log", "panel:main", x_range=X_RANGE, y_range=y_range, y_scale=scale)


def _image_visual() -> ImageVisual:
    return ImageVisual(
        id="visual:image",
        image=np.zeros((2, 2, 4), dtype=np.uint8),
        extent=(1.0, 2.0, 1.0, 10.0),
        coordinate_space=CoordinateSpace.DATA,
    )


def _text(positions, *, visual_id="visual:label", space=CoordinateSpace.DATA) -> TextVisual:
    return TextVisual(
        id=visual_id,
        positions=np.asarray(positions, dtype=np.float64),
        texts=tuple("O" for _ in positions),
        coordinate_space=space,
        rgba=np.array(BLUE, dtype=np.uint8),
        font_size_px=28.0,
        anchor_x=TextAnchorX.CENTER,
        anchor_y=TextAnchorY.CENTER,
    )


def _vector(tail_head) -> VectorVisual:
    tail, head = tail_head
    return VectorVisual(
        id="visual:vector",
        positions=np.array([[8.0, tail]]),
        vectors=np.array([[0.0, head - tail]]),
        colors=np.array(RED, dtype=np.uint8),
        widths_px=4.0,
        start_cap=VectorCap.BUTT,
        end_cap=VectorCap.BUTT,
    )


def test_text_and_vectors_pass_preflight_only_on_an_anchor_family_runtime():
    datoviz = pytest.importorskip("datoviz")
    for scale, y_range, value, _, tail_head in CASES.values():
        view = _view(scale, y_range)
        scene = single_panel_scene(
            id="scene:log-anchors",
            view2d=view,
            visuals=(_text([[3.0, value]]), _vector(tail_head)),
        )
        # Old runtimes (no behaviour call): the blanket refusal stays.
        with pytest.raises(DatovizV04Unsupported, match="TextVisual 'visual:label'"):
            _axis_scales.refuse_unscaled_visuals(scene)
        if _axis_scales.anchor_families_ready(datoviz):
            _axis_scales.refuse_unscaled_visuals(scene, datoviz)
        # Images stay refused on every runtime (native stay_refused_on_nonlinear_chains).
        with_image = single_panel_scene(
            id="scene:log-image", view2d=view, visuals=(_image_visual(),)
        )
        with pytest.raises(DatovizV04Unsupported, match="ImageVisual 'visual:image'"):
            _axis_scales.refuse_unscaled_visuals(with_image, datoviz)


# ---------------------------------------------------------------------------------------------
# Native (product session, no capability grant)
# ---------------------------------------------------------------------------------------------


def _scene(case: str, *, clip_panel: bool) -> Scene:
    scale, y_range, value, below, tail_head = CASES[case]
    view = _view(scale, y_range)
    scope = ClipScope.PANEL if clip_panel else ClipScope.PLOT
    label = _text([[3.0, value], [5.0, below]])
    # Control: the same glyph in AXES units at the label's plot fraction (metrics cancel).
    control = _text(
        [[0.6, _fraction(scale, y_range, value)]],
        visual_id="visual:control",
        space=CoordinateSpace.AXES,
    )
    visuals = (label, control, _vector(tail_head))
    return single_panel_scene(
        id=f"scene:{case}-anchors",
        view2d=view,
        visuals=visuals,
        # PANEL (NO_PLOT_CLIP) is a DATA-text scope (GSP-SCENE-026); the vector and the AXES
        # control keep plot clipping.
        attachments=tuple(
            VisualAttachment(
                v.id,
                view.panel_id,
                view.id,
                clip_scope=scope if v is label else ClipScope.PLOT,
            )
            for v in visuals
        ),
        # The bottom x guide leaves a margin below the plot for the NO_PLOT_CLIP check.
        axis_guides=(
            AxisGuide("guide:x", view.id, AxisDimension.X, AxisSide.BOTTOM),
            AxisGuide(
                "guide:y",
                view.id,
                AxisDimension.Y,
                AxisSide.LEFT,
                tick_spec=TickSpec.auto_log() if case == "log" else TickSpec.auto_symlog(),
            ),
        ),
        canvas_size=CanvasSize.pixel_exact(*SIZE),
    )


def _fraction(scale: AxisScale, y_range, value) -> float:
    lo, hi, v = (float(scale.forward(np.array([x]))[0]) for x in (*y_range, value))
    return (v - lo) / (hi - lo)


def _render(scene: Scene):
    from gsp.backends import SessionRequest
    from gsp_datoviz._fixed_aspect import native_plot_rect
    from gsp_datoviz.session import DatovizSession
    from PIL import Image

    session = DatovizSession(request=SessionRequest())
    try:
        if not _axis_scales.anchor_families_ready(session._dvz):
            pytest.skip("runtime has no S1 anchor families (behaviour call absent or false)")
        renderer = session.render(scene)
        png = bytes(renderer.capture_png_bytes())
        plot = native_plot_rect(renderer.dvz, renderer.panel)
    finally:
        session.close()
    return png, np.asarray(Image.open(io.BytesIO(png)).convert("RGBA")), plot


def _mask(window, channel):
    win = window[..., :3].astype(float)
    return (win[..., channel] - np.max(np.delete(win, channel, axis=-1), axis=-1)) > 100


def _centroid(image, centre, channel, radius=24):
    x0, y0 = max(int(centre[0]) - radius, 0), max(int(centre[1]) - radius, 0)
    mask = _mask(image[y0 : y0 + 2 * radius + 1, x0 : x0 + 2 * radius + 1], channel)
    if not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    return (x0 + float(xs.mean()) + 0.5, y0 + float(ys.mean()) + 0.5)


def _shot(name: str, png: bytes) -> None:
    root = os.environ.get("GSP_AXES2_SHOTS_DIR")
    if root:
        os.makedirs(root, exist_ok=True)
        with open(os.path.join(root, f"{name}.png"), "wb") as handle:
            handle.write(png)


@native
@pytest.mark.parametrize("clip_panel", [False, True], ids=["plot_clip", "no_plot_clip"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_native_text_and_vectors_follow_the_nonlinear_chain(case, clip_panel):
    """Lifted refusal: DATA text and vector endpoints land on the log/symlog oracle."""
    scale, y_range, value, below, (tail, head) = CASES[case]
    png, image, plot = _render(_scene(case, clip_panel=clip_panel))
    _shot(f"log_anchor_{case}_{'panel' if clip_panel else 'plot'}", png)

    def anchor(x, fy):
        return (
            plot.x + plot.width * (x - X_RANGE[0]) / (X_RANGE[1] - X_RANGE[0]),
            plot.y + plot.height * (1.0 - fy),
        )

    fy = _fraction(scale, y_range, value)
    target, control_at = anchor(3.0, fy), anchor(6.0, fy)
    label = _centroid(image, target, 2)
    control = _centroid(image, control_at, 2)
    assert label is not None and control is not None, (target, control_at)
    error = math.hypot(
        (label[0] - target[0]) - (control[0] - control_at[0]),
        (label[1] - target[1]) - (control[1] - control_at[1]),
    )
    assert error < 0.75
    # The label just below the plot is drawn only without plot clipping (NO_PLOT_CLIP).
    outside = anchor(5.0, _fraction(scale, y_range, below))
    assert outside[1] > plot.y + plot.height
    band = image[round(plot.y + plot.height) + 1 :, round(outside[0] - 20) : round(outside[0] + 20)]
    blue_below = int(_mask(band, 2).sum())
    assert (blue_below > 20) if clip_panel else (blue_below == 0)
    # Vector: both endpoints go through the chain (butt caps end at the endpoints).
    x_px = round(anchor(8.0, 0.0)[0])
    column = _mask(image[:, x_px - 1 : x_px + 2], 0).any(axis=1)
    rows = np.nonzero(column)[0]
    assert rows.size, "no vector ink"
    top, bottom = (
        anchor(8.0, _fraction(scale, y_range, head))[1],
        anchor(8.0, _fraction(scale, y_range, tail))[1],
    )
    assert abs(float(rows.min()) - top) < 1.0 and abs(float(rows.max()) + 1.0 - bottom) < 1.0
