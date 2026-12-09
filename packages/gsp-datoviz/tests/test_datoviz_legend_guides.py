"""guide.legend.v1 layout and native composition in the Datoviz adapter."""

from io import BytesIO
import os

import numpy as np
import pytest
from conformance.legend_support import legend_scene
from gsp.protocol import LegendLocation, LegendMarker, MarkerShape
from gsp_datoviz._state import DatovizV04Unsupported
from gsp_datoviz.legends import _TextMetrics, resolve_legend_box, validate_legend_guide

PLOT = (60.0, 40.0, 500.0, 380.0)


@pytest.mark.parametrize("location", list(LegendLocation))
def test_box_stays_inside_plot_with_axes_padding(location) -> None:
    guide = legend_scene(location, title="Legend").legend_guides[0]
    box = resolve_legend_box(guide, PLOT, _TextMetrics((30.0, 50.0, 40.0), 60.0), 1.0)
    pad = guide.layout.border_axes_pad_px
    assert box.x >= PLOT[0] + pad - 1e-9 and box.y >= PLOT[1] + pad - 1e-9
    assert box.x + box.width <= PLOT[0] + PLOT[2] - pad + 1e-9
    assert box.y + box.height <= PLOT[1] + PLOT[3] - pad + 1e-9
    fx, fy = location.fractions
    if fx == 1.0:
        assert box.x + box.width == pytest.approx(PLOT[0] + PLOT[2] - pad)
    if fy == 0.0:
        assert box.y == pytest.approx(PLOT[1] + pad)


def test_rows_follow_entry_order_and_measured_widths() -> None:
    guide = legend_scene(title="T").legend_guides[0]
    layout = guide.layout
    box = resolve_legend_box(guide, PLOT, _TextMetrics((30.0, 80.0, 40.0), 10.0), 2.0)
    tops = [y for _, y, _, _ in box.handle_boxes]
    assert tops == sorted(tops) and len(set(tops)) == 3
    content = 2 * (layout.handle_length_px + layout.handle_text_pad_px) + 80.0
    assert box.width == pytest.approx(content + 4 * layout.border_pad_px)
    assert box.title_center is not None and box.title_center[1] < tops[0]
    for (hx, hy, hw, hh), (lx, ly) in zip(box.handle_boxes, box.label_anchors, strict=True):
        assert hw == pytest.approx(2 * layout.handle_length_px)
        assert lx == pytest.approx(hx + hw + 2 * layout.handle_text_pad_px)
        assert ly == pytest.approx(hy + hh / 2)


def test_unsupported_marker_shape_is_refused() -> None:
    guide = legend_scene().legend_guides[0]
    entry = guide.entries[1]
    handle = entry.handle.__class__(
        entry.handle.kind,
        entry.handle.rgba,
        2.0,
        marker=LegendMarker(MarkerShape.CROSS, 8.0, (0, 0, 0, 1)),
    )
    bad = guide.__class__(guide.id, guide.panel_id, (entry.__class__("x", handle),))
    with pytest.raises(DatovizV04Unsupported, match="cross"):
        validate_legend_guide(bad)


@pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native runtime and shared GPU lease",
)
def test_native_legend_draws_handles_inside_the_plot() -> None:
    from PIL import Image
    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession

    scene = legend_scene(LegendLocation.UPPER_RIGHT, title="Signals")
    with DatovizSession(request=SessionRequest()) as session:
        renderer = session.render(scene)
        native = renderer.legend_handles["guide:legend"]
        png = renderer.capture_png_bytes()
        assert any(d.startswith("legend_adapted") for d in session.diagnostics)
    rgba = np.asarray(Image.open(BytesIO(png)).convert("RGBA")).astype(int)
    box = native["box"]
    assert {"frame_face", "frame_edge", "line:0", "line:1", "marker:1", "patch:2"} <= set(native)
    assert len(native["labels"]) == 3 and "title" in native
    # Patch handle centre is the green fill colour; the frame interior is near white.
    hx, hy, hw, hh = box.handle_boxes[2]
    r, g, b, _ = rgba[round(hy + hh / 2), round(hx + hw / 2)]
    assert g > 140 and r < 90 and b < 90
    fx, fy = round(box.x + box.width - 3), round(box.y + box.height / 2)
    assert rgba[fy, fx][:3].min() > 200
