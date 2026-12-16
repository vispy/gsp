"""Datoviz lowering of data-anchored screen-space triangles; no GPU is used."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from gsp.protocol import PrimitiveTopology, PrimitiveVisual
from gsp_datoviz import _marker_mesh
from gsp_datoviz._marker_mesh import refresh_marker_mesh
from gsp_datoviz._state import DatovizV04Unsupported
from gsp_datoviz.protocol_renderer import DatovizV04ProtocolRenderer
from gsp_datoviz.visual_lowering import add_primitive_visual

# An odd triangle count: the glyph draw does not need whole quads.
OFFSETS = np.arange(18.0).reshape(9, 2) - 7
ANCHORS = np.repeat([[1.0, 2.0], [3.0, 4.0], [1.0, 2.0]], 3, axis=0)
COLORS = np.repeat(np.array([[9, 0, 0, 255], [0, 8, 0, 128], [0, 0, 7, 0]], np.uint8), 3, axis=0)


def _visual() -> PrimitiveVisual:
    return PrimitiveVisual(
        "markers", PrimitiveTopology.TRIANGLE_LIST, ANCHORS, COLORS, offsets_px=OFFSETS
    )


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


def _renderer(dvz: Any, device_scale: float, retained: list[Any]) -> DatovizV04ProtocolRenderer:
    fake = SimpleNamespace(
        dvz=dvz,
        scene="scene",
        panel="panel",
        view="view",
        view3d=None,
        transform_resources={},
        color_scales={},
        visuals={},
        grid_band=0,
        _cpu_map_data_visuals_to_view=False,
        resolved_canvas=SimpleNamespace(device_scale_x=device_scale, device_scale_y=device_scale),
        _canvas_px_scale=lambda: 1.5,
        _visual_coord_space=lambda space: "data",
        _create_rgba8_sampled_field=lambda pixels, width, height: "field",
        _retain_view2d_position_upload=lambda *args: retained.append(args),
    )
    return cast(DatovizV04ProtocolRenderer, fake)


def _screen_offsets(bounds: Any) -> Any:
    """Mirror glyph.vert at angle zero for every vertex, with +y up."""
    corners = np.array([[0, 0], [0, 1], [1, 0], [1, 0], [0, 1], [1, 1]])
    k = corners[np.arange(len(bounds)) % 6]
    return (bounds[:, :2] * (1 - k) + bounds[:, 2:] * k) * (1, -1)


def test_vertices_keep_their_anchor_offset_color_and_order(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_marker_mesh, "active_data_offset", lambda renderer: None)
    monkeypatch.setattr(_marker_mesh, "_visual_attach_desc", lambda *args, **kwargs: "desc")
    dvz, visual = _Dvz(), _visual()
    retained: list[Any] = []
    renderer = _renderer(dvz, 2.0, retained)
    assert add_primitive_visual(renderer, visual) == "glyph-visual"
    assert renderer.visuals == {"markers": "glyph-visual"}
    np.testing.assert_allclose(_screen_offsets(dvz.data["bounds"]), OFFSETS * 3)
    np.testing.assert_array_equal(dvz.data["position"][:, :2], ANCHORS)
    np.testing.assert_array_equal(dvz.data["color"], COLORS)
    np.testing.assert_array_equal(dvz.data["texcoords"], 0.5)
    np.testing.assert_array_equal(dvz.data["angle"], 0)
    assert {len(values) for values in dvz.data.values()} == {9}
    assert "dvz_visual_set_alpha_mode" in dvz.calls and "dvz_panel_add_visual" in dvz.calls
    assert "dvz_primitive" not in dvz.calls
    assert retained[0][:3] == ("markers", "glyph-visual", "position")
    assert retained[0][3] is visual.positions

    dvz.data.clear()
    renderer.resolved_canvas = cast(Any, SimpleNamespace(device_scale_x=1.0, device_scale_y=1.0))
    refresh_marker_mesh(renderer, visual)
    assert list(dvz.data) == ["bounds"]
    np.testing.assert_allclose(_screen_offsets(dvz.data["bounds"]), OFFSETS * 1.5)


def test_refresh_ignores_ordinary_primitives() -> None:
    ordinary = PrimitiveVisual("p", PrimitiveTopology.TRIANGLE_LIST, ANCHORS, COLORS)
    refresh_marker_mesh(cast(DatovizV04ProtocolRenderer, SimpleNamespace()), ordinary)


def test_runtime_without_glyph_entry_points_is_refused() -> None:
    renderer = _renderer(SimpleNamespace(), 1.0, [])
    with pytest.raises(DatovizV04Unsupported, match="primitivevisual.pixel_offset.v1"):
        add_primitive_visual(renderer, _visual())
