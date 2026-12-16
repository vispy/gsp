"""guide.legend.v1 layout and native composition in the Datoviz adapter."""

from io import BytesIO
import os

import numpy as np
import pytest
from conformance.legend_support import legend_scene
from gsp.protocol import LegendLayout, LegendLocation, LegendMarker, MarkerShape
from gsp_datoviz._state import DatovizV04Unsupported
from gsp_datoviz.legends import (
    _TextMetrics,
    legend_columns,
    resolve_legend_box,
    validate_legend_guide,
)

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


@pytest.mark.parametrize(
    ("count", "columns", "expected"),
    [
        (3, 1, [[0, 1, 2]]),
        (5, 3, [[0, 1], [2, 3], [4]]),
        (3, 3, [[0], [1], [2]]),
        (2, 4, [[0], [1]]),
        (7, 2, [[0, 1, 2, 3], [4, 5, 6]]),
    ],
)
def test_columns_split_entries_like_matplotlib(count, columns, expected) -> None:
    assert legend_columns(count, columns) == expected
    assert legend_columns(count, columns) == [
        list(part) for part in np.array_split(np.arange(count), columns) if len(part)
    ]


def test_columns_are_top_aligned_and_sized_per_column() -> None:
    layout = LegendLayout(columns=2, column_spacing_px=20.0)
    guide = legend_scene(title="T", layout=layout).legend_guides[0]
    widths = (30.0, 80.0, 40.0)
    box = resolve_legend_box(guide, PLOT, _TextMetrics(widths, 10.0), 1.0)
    (x0, y0, w, h), (x1, y1, _, _), (x2, y2, _, _) = box.handle_boxes
    # Entries 0 and 1 fill the first column, entry 2 starts the second at the top.
    assert x1 == pytest.approx(x0) and y1 > y0
    assert y2 == pytest.approx(y0)
    first_w = layout.handle_length_px + layout.handle_text_pad_px + 80.0
    assert x2 == pytest.approx(x0 + first_w + 20.0)
    second_w = layout.handle_length_px + layout.handle_text_pad_px + 40.0
    assert box.width == pytest.approx(first_w + 20.0 + second_w + 2 * layout.border_pad_px)
    single = resolve_legend_box(
        legend_scene(title="T").legend_guides[0], PLOT, _TextMetrics(widths, 10.0), 1.0
    )
    assert box.height < single.height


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


@pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native runtime and shared GPU lease",
)
def test_native_shadow_paints_below_frame():
    from dataclasses import replace
    from PIL import Image
    from gsp.backends import SessionRequest
    from gsp.protocol import LegendFrame
    from gsp_datoviz.session import DatovizSession

    scene = legend_scene()
    guide = replace(scene.legend_guides[0], frame=LegendFrame(shadow_offset_px=6))
    with DatovizSession(request=SessionRequest()) as session:
        renderer = session.render(replace(scene, legend_guides=(guide,)))
        native = renderer.legend_handles["guide:legend"]
        png = renderer.capture_png_bytes()
    box = native["box"]
    assert {"shadow_face", "shadow_edge"} <= set(native)
    rgba = np.asarray(Image.open(BytesIO(png)).convert("RGBA"))
    x, y = round(box.x + box.width / 2), round(box.y + box.height + 3)
    assert np.all((rgba[y, x, :3] > 135) & (rgba[y, x, :3] < 210))


def test_sample_strokes_flip_vertical_offsets_and_scale(monkeypatch):
    from gsp.protocol import LegendStroke, LegendHandle, LegendHandleKind
    from gsp_datoviz import legends

    rgba = (1.0, 0.0, 0.0, 1.0)
    stroke = LegendStroke((0, -3), (0, 5), 1, rgba)
    handle = LegendHandle(LegendHandleKind.LINE, strokes=(stroke,))
    monkeypatch.setattr(
        legends,
        "_add_path",
        lambda renderer, paths, color, width, *args, **kwargs: (paths[0], color, width),
    )
    result = legends._add_handle(None, 2, handle, (10, 20, 20, 10), 2)
    ends, color, width = result["stroke:2:0"]
    assert ends.tolist() == [[20, 31], [20, 15]]
    assert color == rgba and width == 2


def test_multiline_rows_and_native_line_positions(monkeypatch):
    from dataclasses import replace
    from types import SimpleNamespace
    import gsp_datoviz.legends as legends

    guide = legend_scene(layout=LegendLayout(columns=2, font_size_px=10)).legend_guides[0]
    entries = tuple(
        replace(e, label=label)
        for e, label in zip(guide.entries, ["a\nlongest", "b", "c\nd\ne\nf"], strict=True)
    )
    guide = replace(guide, entries=entries, title=None, frame=replace(guide.frame, visible=False))
    monkeypatch.setattr(legends, "_default_font", lambda *_: None)
    monkeypatch.setattr(legends, "_string_width", lambda d, f, s, size: len(s) * size)
    monkeypatch.setattr(legends, "_panel_local_rects", lambda *_: (PLOT, (800, 600)))
    monkeypatch.setattr(legends, "_add_handle", lambda *_: {})
    monkeypatch.setattr(legends, "_add_text", lambda r, s, pos, *_: (s, pos))
    renderer = SimpleNamespace(dvz=None, panel=None, scene=None, _canvas_px_scale=lambda: 2)
    native = legends.add_legend_guide(renderer, guide)
    box = native["box"]
    layout = guide.layout
    assert box.height == pytest.approx(2 * (46 + 2 * layout.border_pad_px))
    (x, y), (_, next_y), (right_x, right_y) = box.label_anchors
    assert right_x - x == pytest.approx(
        2 * (layout.handle_length_px + layout.handle_text_pad_px + 70 + layout.column_spacing_px)
    )
    assert next_y - y == pytest.approx(2 * (11 + layout.label_spacing_px + 5))
    assert native["labels"][:2] == [("a", (x, y - 12)), ("longest", (x, y + 12))]
    assert [s for s, _ in native["labels"]] == ["a", "longest", "b", "c", "d", "e", "f"]
    assert native["labels"][-1][1] == pytest.approx((right_x, right_y + 36))


def test_multiple_legend_frames_cannot_overlap_earlier_handles():
    from gsp_datoviz.legends import check_legend_overlap

    previous = [(0.0, 0.0, 12.0, 16.0)]
    check_legend_overlap((12.0, 0.0, 18.0, 16.0), previous)
    with pytest.raises(DatovizV04Unsupported, match="overlapping legends"):
        check_legend_overlap((11.0, 0.0, 18.0, 16.0), previous)
