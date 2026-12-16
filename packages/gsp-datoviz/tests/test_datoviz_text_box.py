"""Datoviz lowering of text boxes, with a recording facade (no GPU)."""

from __future__ import annotations

import ctypes
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from gsp.protocol import CoordinateSpace, TextVisual
from gsp.protocol.text_box import TextBox
from gsp_datoviz import _text_box, visual_lowering
from gsp_datoviz._state import DatovizV04Unsupported


class _Extent(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("width_px", ctypes.c_float)]


class _Style(ctypes.Structure):
    _fields_ = [("size_px", ctypes.c_float), ("renderer", ctypes.c_int), ("markup", ctypes.c_int)]


class _Dvz:
    DvzTextExtent = _Extent
    DVZ_TEXT_RENDERER_MSDF_ATLAS = 3

    def dvz_text_style(self) -> _Style:
        return _Style()

    def dvz_text_measure(self, scene: Any, style: Any, text: bytes, out: Any) -> int:
        out._obj.width_px = len(text) * 0.5 * style._obj.size_px
        return 0

    def dvz_glyph(self, scene: Any, flags: int) -> object:
        return object()

    def dvz_visual_set_alpha_mode(self, visual: Any, mode: int) -> int:
        return 0


def _lower(
    monkeypatch: pytest.MonkeyPatch, space: CoordinateSpace, clip: frozenset[str] = frozenset()
) -> tuple[SimpleNamespace, dict[str, np.ndarray], dict[str, Any]]:
    data: dict[str, np.ndarray] = {}
    attach: dict[str, Any] = {}
    retained: list[Any] = []
    renderer = SimpleNamespace(
        dvz=_Dvz(),
        scene=object(),
        panel=object(),
        view=None,
        transform_resources={},
        visuals={},
        grid_band=0,
        panel_clip_visual_ids=clip,
        retained=retained,
        _cpu_map_data_visuals_to_view=False,
        _canvas_px_scale=lambda: 2.0,
        _visual_coord_space=lambda space: space.value,
        _create_rgba8_sampled_field=lambda *args: object(),
        _retain_view2d_position_upload=lambda *args: retained.append(args),
    )
    monkeypatch.setattr(visual_lowering, "anchored_stroke_diagnostics", lambda dvz: ())
    monkeypatch.setattr(_text_box, "active_data_offset", lambda renderer: None)
    monkeypatch.setattr(
        _text_box, "_set_visual_data", lambda dvz, visual, name, value: data.update({name: value})
    )
    monkeypatch.setattr("gsp_datoviz._screen_geometry._set_visual_field", lambda *args: True)
    monkeypatch.setattr(_text_box, "_add_visual_to_panel", lambda *args: None)
    monkeypatch.setattr(
        _text_box, "_visual_attach_desc", lambda dvz, **kwargs: attach.update(kwargs)
    )
    visual = TextVisual(
        "t",
        ("peak",),
        np.array([[0.25, 0.75]]),
        space,
        font_size_px=10.0,
        box=TextBox((1, 2, 3, 255), pad_px=3.0),
    )
    _text_box.add_text_decoration(renderer, visual)  # type: ignore[arg-type]
    return renderer, data, attach


def test_data_box_uses_native_text_width_and_the_data_anchor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    renderer, data, attach = _lower(monkeypatch, CoordinateSpace.DATA)
    np.testing.assert_allclose(data["position"], [[0.25, 0.75, 0.0]] * 6)
    # Canvas box x -3..23, y -5.4..10.6; doubled, y down, one pixel of padding.
    np.testing.assert_allclose(data["bounds"][0], [-7.0, -22.2, 47.0, 11.8], atol=1e-4)
    assert data["color"][0].tolist() == [1, 2, 3, 255]
    assert (attach["coord_space"], attach["controller_mode"]) == ("data", "apply")
    assert list(renderer.visuals) == ["t:decoration"] and len(renderer.retained) == 1


def test_axes_box_is_fixed_in_the_plot_viewport(monkeypatch: pytest.MonkeyPatch) -> None:
    _, data, attach = _lower(monkeypatch, CoordinateSpace.AXES)
    np.testing.assert_allclose(data["position"], [[-0.5, 0.5, 0.0]] * 6)
    assert (attach["coord_space"], attach["controller_mode"]) == ("view", "fixed")


def test_panel_clipped_box_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(DatovizV04Unsupported, match="ClipScope.PANEL"):
        _lower(monkeypatch, CoordinateSpace.DATA, frozenset({"t"}))
