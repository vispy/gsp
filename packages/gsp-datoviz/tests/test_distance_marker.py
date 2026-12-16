"""Path marker symbols lowered to native distance fields; no GPU is used."""

from __future__ import annotations

import ctypes
import re
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from gsp.protocol import CoordinateSpace, MarkerShape, MarkerSymbol, MarkerVisual, View2D
from gsp_datoviz import _distance_marker
from gsp_datoviz._distance_marker import MAX_SYMBOLS, add_distance_marker
from gsp_datoviz._state import DatovizV04Unsupported
from gsp_datoviz.protocol_renderer import DatovizV04ProtocolRenderer

RED = (200, 10, 20, 128)
SQUARE = ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5), (0.0, 0.0))
SQUARE_CODES = (1, 2, 2, 2, 79)


def _mpl_symbol(marker: Any, **kwargs: Any) -> MarkerSymbol:
    """Normalize a Matplotlib marker as its own renderers do."""
    style = pytest.importorskip("matplotlib.markers").MarkerStyle(marker)
    path = style.get_path().transformed(style.get_transform())
    codes = path.codes
    if codes is None:
        codes = [1] + [2] * (len(path.vertices) - 1)
    vertices = tuple((float(x), float(y)) for x, y in path.vertices)
    return MarkerSymbol("path", vertices, tuple(int(code) for code in codes), **kwargs)


def _star_cutout() -> Any:
    path = pytest.importorskip("matplotlib.path").Path
    star, circle = path.unit_regular_star(6), path.unit_circle()
    return path(
        np.concatenate([circle.vertices, star.vertices[::-1]]),
        np.concatenate([circle.codes, star.codes]),
    )


def _symbol(**kwargs: Any) -> MarkerSymbol:
    return MarkerSymbol("path", SQUARE, SQUARE_CODES, **kwargs)


def _visual(symbol: MarkerSymbol | None, name: str = "m", **kwargs: Any) -> MarkerVisual:
    options: dict[str, Any] = {
        "fill_colors": np.array([RED, RED], np.uint8),
        "sizes": np.array([20.0, 40.0]),
        "coordinate_space": CoordinateSpace.DATA,
        **kwargs,
    }
    return MarkerVisual(
        name, np.array([[1.0, 2.0], [3.0, 4.0]]), symbol or MarkerShape.DISC, **options
    )


class _Dvz:
    """Record native calls and uploaded arrays."""

    DVZ_MARKER_STYLE_FLAGS_EDGE_FROM_FACE = 1

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.data: dict[str, Any] = {}
        self.style = SimpleNamespace(stroke_width_px=0.0, aspect=0, edge_color=None)
        self.results: dict[str, Any] = {}

    def dvz_visual_set_data(self, visual: Any, name: str, data: Any) -> int:
        self.data[name] = np.array(data)
        return 0

    def dvz_marker_style(self) -> Any:
        return self.style

    def dvz_symbol_image_desc(self) -> Any:
        return SimpleNamespace(distance_range_px=0.0)

    def __getattr__(self, name: str) -> Any:
        if not name.startswith("dvz_"):
            raise AttributeError(name)

        def call(*args: Any) -> Any:
            self.calls.append((name, args))
            if name in self.results:
                return self.results[name]
            if name == "dvz_symbol_set":
                return f"set-{self.count(name)}"
            if name == "dvz_symbol_svg_path_frame":
                return 22
            return "marker" if name == "dvz_marker" else 0

        return call

    def count(self, name: str) -> int:
        return sum(called == name for called, _ in self.calls)

    def args(self, name: str) -> tuple[Any, ...]:
        return next(args for called, args in reversed(self.calls) if called == name)


def _renderer(dvz: Any, scale: float = 1.0) -> DatovizV04ProtocolRenderer:
    renderer = SimpleNamespace(
        dvz=dvz,
        scene="scene",
        panel="panel",
        view=View2D("v", "p", (0.0, 10.0), (0.0, 10.0)),
        view3d=None,
        transform_resources={},
        color_scales={},
        visuals={},
        retained=[],
        grid_band=3,
        _cpu_map_data_visuals_to_view=False,
        resolved_canvas=SimpleNamespace(
            canvas_to_host_scale_x=scale,
            canvas_to_host_scale_y=scale,
            device_scale_x=1.0,
            device_scale_y=1.0,
        ),
        _canvas_px_scale=lambda: scale,
        _scale_canvas_px=lambda value: value * scale,
        _scale_canvas_px_array=lambda values: (values * scale).astype(np.float32),
        _visual_coord_space=lambda space: "data",
    )
    renderer._retain_view2d_position_upload = lambda *args: renderer.retained.append(args)
    return cast(DatovizV04ProtocolRenderer, renderer)


@pytest.fixture(autouse=True)
def _attachment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_distance_marker, "active_data_offset", lambda renderer: None)
    monkeypatch.setattr(
        _distance_marker, "_visual_attach_desc", lambda dvz, **kwargs: tuple(kwargs.items())
    )


def _numbers(svg: str) -> Any:
    return np.array([float(v) for v in re.findall(r"[-+.\de]+", svg)]).reshape(-1, 2)


def test_marker_keeps_anchor_scale_rotation_and_colors() -> None:
    dvz = _Dvz()
    renderer = _renderer(dvz, scale=1.5)
    visual = _visual(_symbol(), angle=np.array([0.25, -1.0]))
    assert add_distance_marker(renderer, visual) == "marker"
    assert renderer.visuals == {"m": "marker"}
    _, _, svg, frame, width, height, desc = dvz.args("dvz_symbol_svg_path_frame")
    assert width == height == 128
    # The frame is centered at the anchor and scales back to exactly one nominal diameter.
    left, top, right, bottom = frame
    assert (left, top) == (-right, -bottom) and right == bottom == 0.875
    np.testing.assert_allclose(dvz.data["diameter_px"], np.array([20, 40]) * 1.5 * 1.75)
    # SVG points down, and the shader turns clockwise.
    assert svg == b"M-0.5,0.5L0.5,0.5L0.5,-0.5L-0.5,-0.5Z"
    np.testing.assert_allclose(dvz.data["angle"], [-0.25, 1.0])
    np.testing.assert_array_equal(dvz.data["color"], visual.fill_colors)
    np.testing.assert_array_equal(dvz.data["position"][:, :2], visual.positions)
    np.testing.assert_array_equal(dvz.data["shape"], [22, 22])
    assert desc.distance_range_px in (8, 16, 32, 48)
    assert dvz.style.stroke_width_px == 0
    assert dvz.args("dvz_marker_set_symbols") == ("marker", "set-1")
    assert dict(dvz.args("dvz_panel_add_visual")[2]) == {"coord_space": "data", "z_layer": 3}
    assert cast(Any, renderer).retained[0][3] is visual.positions


def test_asymmetric_path_is_not_recentered() -> None:
    dvz = _Dvz()
    vertices = ((0.0, 0.0), (0.5, 0.0), (0.0, 0.25), (0.0, 0.0))
    add_distance_marker(_renderer(dvz), _visual(MarkerSymbol("path", vertices, (1, 2, 2, 79))))
    svg, frame = dvz.args("dvz_symbol_svg_path_frame")[2:4]
    assert list(frame) == [-0.875, -0.875, 0.875, 0.875]
    np.testing.assert_allclose(_numbers(svg.decode()), [[0, 0], [0.5, 0], [0, -0.25]])


@pytest.mark.parametrize("marker", [r"$\clubsuit$", r"$f$", r"$\Theta$", "star"])
def test_matplotlib_outlines_are_passed_exactly(marker: str) -> None:
    symbol = _mpl_symbol(_star_cutout() if marker == "star" else marker)
    dvz = _Dvz()
    add_distance_marker(_renderer(dvz), _visual(symbol))
    svg = dvz.args("dvz_symbol_svg_path_frame")[2].decode()
    points = _numbers(svg) * (1, -1)
    source = {v for v, code in zip(symbol.vertices, symbol.codes, strict=True) if code != 79}
    assert {tuple(p) for p in points.tolist()} == source
    assert svg.count("M") == symbol.codes.count(1)
    assert svg.count("Z") == symbol.codes.count(79)
    for letter, code, count in (("Q", 3, 2), ("C", 4, 3)):
        assert svg.count(letter) == symbol.codes.count(code) // count


def test_club_with_face_colored_edge_is_stroked_at_every_size() -> None:
    dvz = _Dvz()
    symbol = _mpl_symbol(r"$\clubsuit$", edge_matches_face=True)
    colors = np.array([RED, (1, 2, 3, 255)], np.uint8)
    add_distance_marker(_renderer(dvz, 2.0), _visual(symbol, fill_colors=colors, stroke_width=1.5))
    assert dvz.style.stroke_width_px == 3.0
    half = dvz.args("dvz_symbol_svg_path_frame")[3][3]
    np.testing.assert_allclose(
        dvz.data["diameter_px"], 2 * (np.array([20, 40]) * 2 * half), rtol=1e-6
    )
    np.testing.assert_array_equal(dvz.data["color"], colors)


def test_stroke_of_the_same_explicit_color_is_accepted() -> None:
    dvz = _Dvz()
    edge = np.array(RED, np.uint8)
    add_distance_marker(_renderer(dvz), _visual(_symbol(), stroke_width=2.0, stroke_color=edge))
    assert dvz.style.stroke_width_px == 2.0


@pytest.mark.parametrize(
    ("symbol", "options", "message"),
    [
        (_symbol(edge_matches_face=True, join="miter"), {"stroke_width": 1.0}, "round joins"),
        (_symbol(edge_matches_face=True), {"stroke_width": 30.0}, "too wide"),
        (
            _symbol(edge_matches_face=True),
            {"stroke_width": 1.0, "sizes": np.array([0.0, 9.0])},
            "too wide",
        ),
        (
            MarkerSymbol("path", SQUARE[:4], SQUARE_CODES[:4], edge_matches_face=True),
            {"stroke_width": 1.0},
            "closed contours",
        ),
        (MarkerSymbol("path", ((0.0, 0.0), (0.5, 0.0)), (1, 2)), {}, "no area"),
    ],
)
def test_unsupported_paint_is_refused_before_allocation(
    symbol: MarkerSymbol, options: dict[str, Any], message: str
) -> None:
    dvz = _Dvz()
    renderer = _renderer(dvz)
    with pytest.raises(DatovizV04Unsupported, match=message):
        add_distance_marker(renderer, _visual(symbol, **options))
    assert dvz.calls == [] and renderer.visuals == {}


def test_open_contour_fills_and_invisible_edge_is_ignored() -> None:
    symbol = MarkerSymbol("path", SQUARE[:4], SQUARE_CODES[:4])
    dvz = _Dvz()
    edge = np.array([0, 0, 0, 0], np.uint8)
    add_distance_marker(_renderer(dvz), _visual(symbol, stroke_width=5.0, stroke_color=edge))
    assert dvz.style.stroke_width_px == 0


def test_other_inputs_and_contexts_are_refused() -> None:
    with pytest.raises(ValueError, match="path symbol"):
        add_distance_marker(_renderer(_Dvz()), _visual(MarkerSymbol("disc")))
    with pytest.raises(DatovizV04Unsupported, match="missing dvz_symbol_svg_path_frame"):
        add_distance_marker(_renderer(SimpleNamespace()), _visual(_symbol()))
    renderer = _renderer(_Dvz())
    renderer.resolved_canvas = cast(
        Any,
        SimpleNamespace(
            canvas_to_host_scale_x=1.0,
            canvas_to_host_scale_y=2.0,
            device_scale_x=1.0,
            device_scale_y=1.0,
        ),
    )
    with pytest.raises(DatovizV04Unsupported, match="isotropic"):
        add_distance_marker(renderer, _visual(_symbol()))
    renderer = _renderer(_Dvz())
    renderer.view = None
    with pytest.raises(DatovizV04Unsupported, match="View2D"):
        add_distance_marker(renderer, _visual(_symbol()))


def test_symbols_are_shared_by_geometry_and_not_by_paint() -> None:
    dvz = _Dvz()
    renderer = _renderer(dvz)
    add_distance_marker(renderer, _visual(_symbol(), "a"))
    other = np.full((2, 4), 255, np.uint8)
    add_distance_marker(renderer, _visual(_symbol(), "b", fill_colors=other, angle=1.0))
    assert dvz.count("dvz_symbol_svg_path_frame") == 1 and dvz.count("dvz_marker") == 2
    # A new renderer owns a new native scene.
    add_distance_marker(_renderer(dvz), _visual(_symbol(), "c"))
    assert dvz.count("dvz_symbol_svg_path_frame") == 2


def test_symbol_cache_is_bounded() -> None:
    dvz = _Dvz()
    renderer = _renderer(dvz)
    for i in range(MAX_SYMBOLS + 1):
        vertices = (*SQUARE[:3], (-0.5, 0.1 + 0.001 * i), SQUARE[4])
        visual = _visual(MarkerSymbol("path", vertices, SQUARE_CODES), f"m{i}")
        if i < MAX_SYMBOLS:
            add_distance_marker(renderer, visual)
            continue
        with pytest.raises(DatovizV04Unsupported, match="at most 64"):
            add_distance_marker(renderer, visual)
    assert dvz.count("dvz_symbol_set") == MAX_SYMBOLS == len(renderer.visuals)


def test_failed_field_is_remembered_without_a_visual() -> None:
    dvz = _Dvz()
    dvz.results["dvz_symbol_svg_path_frame"] = 0xFFFFFFFF
    renderer = _renderer(dvz)
    for _ in range(2):
        with pytest.raises(DatovizV04Unsupported, match="distance field"):
            add_distance_marker(renderer, _visual(_symbol()))
    assert dvz.count("dvz_symbol_set") == 1 and dvz.count("dvz_marker") == 0


@pytest.mark.parametrize("step", ["dvz_marker_set_symbols", "dvz_panel_add_visual"])
def test_failed_marker_is_destroyed_and_can_be_retried(step: str) -> None:
    dvz = _Dvz()
    dvz.results[step] = -1
    renderer = _renderer(dvz)
    with pytest.raises(DatovizV04Unsupported):
        add_distance_marker(renderer, _visual(_symbol()))
    assert dvz.args("dvz_visual_destroy") == ("marker",) and renderer.visuals == {}
    del dvz.results[step]
    add_distance_marker(renderer, _visual(_symbol()))
    assert renderer.visuals == {"m": "marker"} and dvz.count("dvz_symbol_set") == 1


def test_native_library_builds_the_outlines() -> None:
    """Build real fields on the CPU once the bindings expose the framed importer."""
    dvz = pytest.importorskip("datoviz")
    if not callable(getattr(dvz, "dvz_symbol_svg_path_frame", None)):
        pytest.skip("Datoviz bindings have no framed SVG symbol")
    scene = dvz.dvz_scene()
    try:
        # Holes, curves, and contours in either direction.
        ring = ((-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2), (0.0, 0.0))
        symbols = [_mpl_symbol(m) for m in (r"$\clubsuit$", r"$f$", r"$\Theta$", _star_cutout())]
        symbols += [
            MarkerSymbol("path", (*SQUARE, *inner), SQUARE_CODES * 2)
            for inner in (ring, (*ring[3::-1], ring[4]))
        ]
        renderer = _renderer(dvz)
        renderer.scene = scene
        for symbol in symbols:
            svg, half, _ = _distance_marker._svg_path(symbol)
            key = (svg, _distance_marker._FRAME_MARGIN * half, 16)
            assert _distance_marker._native_symbol(renderer, key)[1] != 0xFFFFFFFF
        # Crossing squares of opposite directions have no consistent outline.
        crossing = "M-.5,-.5L.2,-.5L.2,.2L-.5,.2ZM-.2,-.2L-.2,.5L.5,.5L.5,-.2Z"
        assert _distance_marker._native_symbol(renderer, (crossing, 0.875, 16))[1] == 0xFFFFFFFF
        frame = (ctypes.c_double * 4)(1, 0, 0, 1)
        empty = dvz.dvz_symbol_set(scene, 0)
        invalid = dvz.dvz_symbol_svg_path_frame(empty, b"", b"M0,0L1,0L1,1Z", frame, 8, 8, None)
        assert int(invalid) == 0xFFFFFFFF
    finally:
        dvz.dvz_scene_destroy(scene)
