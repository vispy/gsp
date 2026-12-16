"""Analytic marker symbols lowered to native stock symbol batches; no GPU is used."""

from __future__ import annotations

import ctypes
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from gsp.protocol import CoordinateSpace, MarkerShape, MarkerSymbol, MarkerVisual, View2D
from gsp_datoviz import _analytic_marker
from gsp_datoviz._analytic_marker import add_analytic_marker
from gsp_datoviz._state import DatovizV04Unsupported
from gsp_datoviz.protocol_renderer import DatovizV04ProtocolRenderer

TRIANGLE = ((0.0, 0.5), (-0.5, -0.5), (0.25, -0.5))
TRIPOD = ((0.0, 0.0), (0.0, -0.5), (0.0, 0.0), (0.4, 0.25), (0.0, 0.0), (-0.4, 0.25))
FACE = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], np.uint8)
EDGE = np.array([9, 10, 11, 12], np.uint8)
CLEAR = np.zeros((2, 4), np.uint8)


class _F64Span(ctypes.Structure):
    _fields_ = [("data", ctypes.POINTER(ctypes.c_double)), ("byte_size", ctypes.c_uint64)]


class _Rgba8Span(ctypes.Structure):
    _fields_ = [("data", ctypes.POINTER(ctypes.c_uint8)), ("byte_size", ctypes.c_uint64)]


class _Style(ctypes.Structure):
    _fields_ = [
        *(
            (name, ctypes.c_uint32)
            for name in (
                "struct_size",
                "abi_version",
                "topology",
                "join",
                "cap",
                "split",
                "vertex_count",
            )
        ),
        ("alternate_rgba8", ctypes.c_uint8 * 4),
        ("stroke_width_px", ctypes.c_double),
        ("vertices", ctypes.c_double * 32),
    ]


class _Desc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("item_count", ctypes.c_uint32),
        ("style", _Style),
        ("positions", _F64Span),
        ("nominal_sizes_px", _F64Span),
        ("angles_rad", _F64Span),
        ("face_rgba8", _Rgba8Span),
        ("edge_rgba8", _Rgba8Span),
    ]


class _Visual(ctypes.Structure):
    _fields_ = [("id", ctypes.c_uint32)]


def _copy(span: Any) -> Any:
    """Copy a borrowed span during the call, as the native constructor does."""
    if not span.data:
        assert span.byte_size == 0
        return None
    count = span.byte_size // ctypes.sizeof(span.data._type_)
    return np.ctypeslib.as_array(span.data, (count,)).copy()


class _Dvz:
    """Native API double that reads the real C layout."""

    DvzVisual = _Visual

    def __init__(self, construct: int = 0, attach: int = 0) -> None:
        self.results = {"construct": construct, "attach": attach}
        self.batches: list[SimpleNamespace] = []
        self.attached: list[Any] = []
        self.destroyed: list[Any] = []
        self._native = _Visual(7)

    def dvz_stock_symbol_desc_v1(self) -> _Desc:
        return _Desc(struct_size=ctypes.sizeof(_Desc), abi_version=1)

    def dvz_stock_symbol_v1(self, scene: Any, desc: Any, out: Any) -> int:
        d = desc._obj
        names = ("positions", "nominal_sizes_px", "angles_rad", "face_rgba8", "edge_rgba8")
        batch = {name: _copy(getattr(d, name)) for name in names}
        style = _Style.from_buffer_copy(d.style)
        self.batches.append(SimpleNamespace(count=d.item_count, style=style, **batch))
        if self.results["construct"] == 0:
            out._obj.contents = self._native
        return self.results["construct"]

    def dvz_panel_add_visual(self, panel: Any, visual: Any, desc: Any) -> int:
        self.attached.append(desc)
        return self.results["attach"]

    def dvz_visual_destroy(self, visual: Any) -> None:
        self.destroyed.append(visual)


def _renderer(dvz: Any, scale: float = 1.0, **overrides: Any) -> DatovizV04ProtocolRenderer:
    renderer = SimpleNamespace(
        dvz=dvz,
        scene="scene",
        panel="panel",
        view=View2D("v", "p", (0.0, 10.0), (0.0, 10.0)),
        view3d=None,
        visuals={},
        grid_band=3,
        _cpu_map_data_visuals_to_view=False,
        resolved_canvas=SimpleNamespace(
            canvas_to_host_scale_x=scale,
            canvas_to_host_scale_y=scale,
            device_scale_x=1.0,
            device_scale_y=1.0,
        ),
        _canvas_px_scale=lambda: scale,
    )
    for name, value in overrides.items():
        setattr(renderer, name, value)
    return cast(DatovizV04ProtocolRenderer, renderer)


def _visual(symbol: MarkerSymbol | None, **kwargs: Any) -> MarkerVisual:
    options: dict[str, Any] = {
        "fill_colors": FACE,
        "sizes": np.array([20.0, 40.0]),
        "stroke_width": 2.0,
        "stroke_color": EDGE,
        "coordinate_space": CoordinateSpace.DATA,
        **kwargs,
    }
    positions = np.array([[1e12, 2.0], [1e12 + 1, 4.0]])
    return MarkerVisual("m", positions, symbol or MarkerShape.DISC, **options)


@pytest.fixture(autouse=True)
def _attachment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        _analytic_marker, "_visual_attach_desc", lambda dvz, **kwargs: SimpleNamespace(**kwargs)
    )


def test_batch_keeps_double_positions_scale_rotation_and_paint() -> None:
    dvz = _Dvz()
    renderer = _renderer(dvz, scale=1.5)
    visual = _visual(MarkerSymbol("star", TRIANGLE, join="miter"), angle=np.array([0.25, -1.0]))
    handle = add_analytic_marker(renderer, visual)
    assert renderer.visuals == {"m": handle} and handle.contents.id == 7
    (batch,) = dvz.batches
    assert batch.count == 2
    np.testing.assert_array_equal(batch.positions.reshape(-1, 2), visual.positions)
    np.testing.assert_array_equal(batch.nominal_sizes_px, [30.0, 60.0])
    np.testing.assert_array_equal(batch.angles_rad, [0.25, -1.0])
    np.testing.assert_array_equal(batch.face_rgba8.reshape(-1, 4), FACE)
    np.testing.assert_array_equal(batch.edge_rgba8.reshape(-1, 4), [EDGE, EDGE])
    style = batch.style
    assert (style.topology, style.join, style.cap, style.split) == (1, 1, 0, 0)
    assert style.stroke_width_px == 3.0 and style.vertex_count == 3
    np.testing.assert_array_equal(np.reshape(style.vertices[:6], (3, 2)), TRIANGLE)
    assert not any(style.vertices[6:])
    (attach,) = dvz.attached
    assert vars(attach) == {
        "coord_space": "data",
        "z_layer": 3,
        "clip_rect": 2,
        "viewport_rect": 2,
    }


@pytest.mark.parametrize(
    ("kind", "vertices", "topology"),
    [
        ("disc", (), 0),
        ("polygon", TRIANGLE, 1),
        ("star", TRIANGLE, 1),
        ("polyline", TRIANGLE, 2),
        ("spokes", TRIPOD, 3),
    ],
)
@pytest.mark.parametrize(("cap", "code"), [("butt", 0), ("projecting", 1), ("round", 2)])
def test_kinds_and_caps(kind: str, vertices: Any, topology: int, cap: str, code: int) -> None:
    dvz = _Dvz()
    symbol = MarkerSymbol(kind, vertices, cap=cap)
    add_analytic_marker(_renderer(dvz), _visual(symbol, fill_colors=CLEAR))
    style = dvz.batches[0].style
    assert (style.topology, style.cap, style.vertex_count) == (topology, code, len(vertices))


@pytest.mark.parametrize(("join", "code"), [("round", 0), ("miter", 1), ("bevel", 2)])
def test_joins(join: str, code: int) -> None:
    dvz = _Dvz()
    add_analytic_marker(_renderer(dvz), _visual(MarkerSymbol("polygon", TRIANGLE, join=join)))
    assert dvz.batches[0].style.join == code


@pytest.mark.parametrize(("split", "code"), [("left", 1), ("right", 2), ("top", 3), ("bottom", 4)])
def test_split_disc(split: str, code: int) -> None:
    dvz = _Dvz()
    symbol = MarkerSymbol("disc", split=split, alternate_rgba=(21, 22, 23, 24))
    add_analytic_marker(_renderer(dvz), _visual(symbol, angle=0.5))
    (batch,) = dvz.batches
    assert batch.style.split == code and list(batch.style.alternate_rgba8) == [21, 22, 23, 24]
    np.testing.assert_array_equal(batch.angles_rad, [0.5, 0.5])


def test_edge_can_follow_each_face() -> None:
    dvz = _Dvz()
    symbol = MarkerSymbol("spokes", TRIPOD, edge_matches_face=True)
    add_analytic_marker(_renderer(dvz), _visual(symbol))
    np.testing.assert_array_equal(dvz.batches[0].edge_rgba8.reshape(-1, 4), FACE)


def test_no_stroke_sends_no_edge() -> None:
    dvz = _Dvz()
    add_analytic_marker(_renderer(dvz), _visual(MarkerSymbol("disc"), stroke_width=0.0))
    assert dvz.batches[0].edge_rgba8 is None


@pytest.mark.parametrize(
    ("symbol", "overrides", "message"),
    [
        (None, {}, "symbol is required"),
        (MarkerSymbol("path", (*TRIANGLE, (0.0, 0.0)), (1, 2, 2, 79)), {}, "symbol is required"),
        (MarkerSymbol("polyline", TRIANGLE), {}, "transparent fill"),
        (MarkerSymbol("spokes", TRIPOD), {}, "transparent fill"),
        (MarkerSymbol("disc"), {"view": None}, "2D data view"),
        (MarkerSymbol("disc"), {"view3d": object()}, "2D data view"),
        (MarkerSymbol("disc"), {"_cpu_map_data_visuals_to_view": True}, "primary native"),
        (
            MarkerSymbol("disc"),
            {
                "resolved_canvas": SimpleNamespace(
                    canvas_to_host_scale_x=1.0,
                    canvas_to_host_scale_y=2.0,
                    device_scale_x=1.0,
                    device_scale_y=1.0,
                )
            },
            "isotropic",
        ),
    ],
)
def test_unrepresented_semantics_are_refused_before_allocation(
    symbol: MarkerSymbol | None, overrides: dict[str, Any], message: str
) -> None:
    dvz = _Dvz()
    renderer = _renderer(dvz, **overrides)
    with pytest.raises(DatovizV04Unsupported, match=message):
        add_analytic_marker(renderer, _visual(symbol))
    assert not dvz.batches and not renderer.visuals


def _batch(count: int) -> MarkerVisual:
    return MarkerVisual(
        "m",
        np.zeros((count, 2)),
        MarkerSymbol("disc"),
        fill_colors=np.zeros((count, 4), np.uint8),
        sizes=np.full(count, 2.0),
        coordinate_space=CoordinateSpace.DATA,
    )


@pytest.mark.parametrize("count", [65537, 1048576])
def test_large_batch_is_one_native_visual(count: int) -> None:
    dvz = _Dvz()
    add_analytic_marker(_renderer(dvz), _batch(count))
    (batch,) = dvz.batches
    assert batch.count == count and len(dvz.attached) == 1
    assert batch.positions.shape == (2 * count,) and batch.face_rgba8.shape == (4 * count,)


def test_oversized_batch_is_refused_before_allocation() -> None:
    dvz = _Dvz()
    with pytest.raises(DatovizV04Unsupported, match="1 to 1048576 items"):
        add_analytic_marker(_renderer(dvz), _batch(1048577))
    assert not dvz.batches


def test_secondary_domain_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_analytic_marker, "current_attach_domains", lambda: (1, 0))
    with pytest.raises(DatovizV04Unsupported, match="primary native"):
        add_analytic_marker(_renderer(_Dvz()), _visual(MarkerSymbol("disc")))


def test_missing_runtime_is_refused() -> None:
    with pytest.raises(DatovizV04Unsupported, match="missing dvz_stock_symbol_v1"):
        add_analytic_marker(_renderer(SimpleNamespace()), _visual(MarkerSymbol("disc")))


def test_failed_construction_is_not_attached() -> None:
    dvz = _Dvz(construct=-1)
    renderer = _renderer(dvz)
    with pytest.raises(DatovizV04Unsupported, match="refused"):
        add_analytic_marker(renderer, _visual(MarkerSymbol("disc")))
    assert not dvz.attached and not dvz.destroyed and not renderer.visuals


def test_failed_attachment_destroys_the_batch() -> None:
    dvz = _Dvz(attach=-1)
    renderer = _renderer(dvz)
    with pytest.raises(DatovizV04Unsupported, match="could not be attached"):
        add_analytic_marker(renderer, _visual(MarkerSymbol("disc")))
    assert len(dvz.destroyed) == 1 and not renderer.visuals


def test_native_layout_and_construction() -> None:
    """Check the generated bindings and the CPU constructor once they are available."""
    dvz = pytest.importorskip("datoviz")
    if not callable(getattr(dvz, "dvz_stock_symbol_v1", None)):
        pytest.skip("Datoviz bindings have no stock symbol constructor")
    assert ctypes.sizeof(dvz.DvzStockSymbolStyleV1) == ctypes.sizeof(_Style) == 296
    assert ctypes.sizeof(dvz.DvzStockSymbolDescV1) == ctypes.sizeof(_Desc) == 392
    scene = dvz.dvz_scene()
    try:
        renderer = _renderer(dvz, scene=scene)
        for symbol in (
            MarkerSymbol("disc", split="left", alternate_rgba=(1, 2, 3, 4)),
            MarkerSymbol("star", TRIANGLE, join="miter"),
            MarkerSymbol("spokes", TRIPOD, cap="round", edge_matches_face=True),
        ):
            assert _analytic_marker._create(renderer, _visual(symbol), symbol)
    finally:
        dvz.dvz_scene_destroy(scene)
