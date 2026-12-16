"""Datoviz lowering of data-anchored screen-space strokes; no GPU is used."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from gsp.protocol import CoordinateSpace, SegmentVisual, StrokeCap
from gsp_datoviz import visual_lowering
from gsp_datoviz._state import DatovizV04Unsupported
from gsp_datoviz.protocol_renderer import DatovizV04ProtocolRenderer
from gsp_datoviz.visual_lowering import (
    _add_anchored_strokes,
    _anchored_stroke_quads,
    anchored_stroke_diagnostics,
    refresh_anchored_strokes,
)

OFFSETS = np.array(
    [
        [[-4.0, 0.0], [4.0, 0.0]],
        [[0.0, -4.0], [0.0, 4.0]],
        [[-3.0, -3.0], [3.0, 3.0]],
        [[0.0, 0.0], [0.0, 6.0]],  # One-sided.
        [[5.0, 1.0], [9.0, -2.0]],  # Away from its anchor.
    ]
)
WIDTHS = np.array([1.0, 2.0, 3.0, 1.0, 2.0])


def _visual() -> SegmentVisual:
    anchors = np.arange(10.0).reshape(5, 2)
    return SegmentVisual(
        "caps",
        anchors,
        anchors,
        np.tile(np.array([10, 20, 30, 255], np.uint8), (5, 1)),
        WIDTHS,
        coordinate_space=CoordinateSpace.DATA,
        start_offsets_px=OFFSETS[:, 0],
        end_offsets_px=OFFSETS[:, 1],
    )


def _shader_corners(bounds: Any, angle: Any) -> Any:
    """Mirror ``local_pixel_delta`` of glyph.vert on the unpadded rectangle, with +y up."""
    x0, y0, x1, y1 = bounds + np.array([1, 1, -1, -1])
    local = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    c, s = np.cos(angle), np.sin(angle)
    down = np.stack([c * local[:, 0] + s * local[:, 1], -s * local[:, 0] + c * local[:, 1]], 1)
    return down * (1, -1)


@pytest.mark.parametrize("cap", [StrokeCap.BUTT, StrokeCap.SQUARE])
def test_shader_rectangles_have_the_stroke_ends_width_and_orientation(cap: StrokeCap) -> None:
    bounds, angles = _anchored_stroke_quads(OFFSETS, WIDTHS, cap)
    for quad, angle, (start, end), width in zip(bounds, angles, OFFSETS, WIDTHS, strict=True):
        along = (end - start) / np.hypot(*(end - start))
        normal = np.array([-along[1], along[0]]) * width / 2
        reach = along * (width / 2 if cap is StrokeCap.SQUARE else 0)
        expected = [
            start - reach + normal,
            end + reach + normal,
            end + reach - normal,
            start - reach - normal,
        ]
        np.testing.assert_allclose(_shader_corners(quad, angle), expected, atol=1e-5)


class _Dvz:
    """Record native calls."""

    DVZ_TEXT_MARKUP_MATHTEXT = 1

    def __init__(self) -> None:
        self.data: dict[str, Any] = {}
        self.calls: list[str] = []

    def dvz_visual_set_data(self, visual: Any, name: str, data: Any) -> int:
        self.data[name] = np.array(data)
        return 0

    def __getattr__(self, name: str) -> Any:
        if not name.startswith("dvz_"):
            raise AttributeError(name)

        def call(*args: Any) -> Any:
            self.calls.append(name)
            return "glyph-visual" if name == "dvz_glyph" else 0

        return call


def _renderer(dvz: _Dvz, device_scale: float) -> DatovizV04ProtocolRenderer:
    fake = SimpleNamespace(
        dvz=dvz,
        scene="scene",
        panel="panel",
        view=None,
        transform_resources={},
        transform_adaptations=[],
        visuals={},
        grid_band=0,
        _cpu_map_data_visuals_to_view=False,
        resolved_canvas=SimpleNamespace(device_scale_x=device_scale, device_scale_y=device_scale),
        _canvas_px_scale=lambda: 1.0,
        _visual_coord_space=lambda space: "data",
        _create_rgba8_sampled_field=lambda pixels, width, height: "field",
        _retain_view2d_position_upload=lambda *args: None,
    )
    return cast(DatovizV04ProtocolRenderer, fake)


def test_upload_anchors_in_data_and_bounds_in_framebuffer_pixels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(visual_lowering, "active_data_offset", lambda renderer: None)
    monkeypatch.setattr(visual_lowering, "_visual_attach_desc", lambda *args, **kwargs: "desc")
    dvz = _Dvz()
    renderer = _renderer(dvz, 2.0)
    visual = _visual()
    assert _add_anchored_strokes(renderer, visual) == "glyph-visual"
    expected, angles = _anchored_stroke_quads(OFFSETS * 2, WIDTHS * 2, StrokeCap.BUTT)
    np.testing.assert_allclose(dvz.data["bounds"], np.repeat(expected, 6, axis=0))
    np.testing.assert_allclose(dvz.data["angle"], np.repeat(angles, 6))
    np.testing.assert_array_equal(
        dvz.data["position"][:, :2], np.repeat(visual.start_positions, 6, axis=0)
    )
    np.testing.assert_array_equal(dvz.data["texcoords"][0], [-1, 1, 0, 0])
    assert {len(values) for values in dvz.data.values()} == {30}
    assert "dvz_visual_set_alpha_mode" in dvz.calls and "dvz_panel_add_visual" in dvz.calls

    renderer.resolved_canvas = cast(Any, SimpleNamespace(device_scale_x=1.0, device_scale_y=1.0))
    refresh_anchored_strokes(renderer, visual)
    expected, _ = _anchored_stroke_quads(OFFSETS, WIDTHS, StrokeCap.BUTT)
    np.testing.assert_allclose(dvz.data["bounds"], np.repeat(expected, 6, axis=0))


def test_runtime_without_analytic_rectangles_is_refused() -> None:
    old = SimpleNamespace(dvz_glyph=lambda *args: None)
    assert "missing dvz_text_markup_check" in anchored_stroke_diagnostics(old)
    renderer = cast(DatovizV04ProtocolRenderer, SimpleNamespace(dvz=old))
    with pytest.raises(DatovizV04Unsupported, match="segmentvisual.pixel_offset.v1"):
        _add_anchored_strokes(renderer, _visual())


def test_native_binding_accepts_the_glyph_payload() -> None:
    """Scene-only native calls: attribute layouts and the 1x1 field, without a device."""
    dvz = pytest.importorskip("datoviz")
    if anchored_stroke_diagnostics(dvz):
        pytest.skip("Datoviz has no analytic glyph rectangles")
    scene = dvz.dvz_scene()
    try:
        glyph = dvz.dvz_glyph(scene, 0)
        for name, data in {
            "position": np.zeros((6, 3), np.float32),
            "bounds": np.zeros((6, 4), np.float32),
            "texcoords": np.zeros((6, 4), np.float32),
            "color": np.zeros((6, 4), np.uint8),
            "angle": np.zeros(6, np.float32),
        }.items():
            visual_lowering._set_visual_data(dvz, glyph, name, data)
        renderer = cast(DatovizV04ProtocolRenderer, SimpleNamespace(dvz=dvz, scene=scene))
        field = visual_lowering._create_rgba8_sampled_field(
            renderer, np.full((1, 1, 4), 255, np.uint8), 1, 1
        )
        assert visual_lowering._set_visual_field(dvz, glyph, "field", field)
    finally:
        dvz.dvz_scene_destroy(scene)
