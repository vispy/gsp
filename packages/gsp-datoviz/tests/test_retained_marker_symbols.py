"""Same-count vector symbol edits keep their native visual; no GPU is used."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from gsp import Scene
from gsp.protocol import (
    CoordinateSpace,
    MarkerSymbol,
    MarkerVisual,
    Panel,
    View2D,
    VisualAttachment,
    full_target_panel_layout,
)
from gsp.retained import RetainedStructureError, prepare_retained_2d_update
from gsp_datoviz import _analytic_marker, _distance_marker, frame_data
from gsp_datoviz._state import DatovizV04Unsupported
from test_analytic_marker import TRIANGLE, _copy
from test_analytic_marker import _Dvz as _AnalyticDvz
from test_analytic_marker import _renderer as _analytic_renderer
from test_distance_marker import SQUARE, SQUARE_CODES
from test_distance_marker import _Dvz as _DistanceDvz
from test_distance_marker import _renderer as _distance_renderer

STAR = MarkerSymbol("star", TRIANGLE, join="miter")
PATH = MarkerSymbol("path", SQUARE, SQUARE_CODES)
COLORS = np.array([[1, 2, 3, 255], [5, 6, 7, 255]], np.uint8)
EDITS: dict[str, Any] = {
    "positions": np.array([[5.0, 6.0], [7.0, 8.0]]),
    "fill_colors": COLORS[::-1].copy(),
    "sizes": 30.0,
    "angle": np.array([0.5, -1.0]),
}


class _UpdateDvz(_AnalyticDvz):
    """Add the retained entry points to the native stock symbol double."""

    def __init__(self) -> None:
        super().__init__()
        self.results.update(validate=0, update=0)
        self.updates: list[tuple[Any, SimpleNamespace]] = []

    def dvz_visual_set_alpha_mode(self, visual: Any, mode: int) -> int:
        raise AssertionError("a stock symbol owns its blending")

    def dvz_stock_symbol_validate_v1(self, desc: Any) -> int:
        return self.results["validate"]

    def dvz_stock_symbol_update_v1(self, visual: Any, desc: Any) -> int:
        d = desc._obj
        names = ("positions", "nominal_sizes_px", "angles_rad", "face_rgba8", "edge_rgba8")
        values = {name: _copy(getattr(d, name)) for name in names}
        style = type(d.style).from_buffer_copy(d.style)
        self.updates.append((visual, SimpleNamespace(count=d.item_count, style=style, **values)))
        return self.results["update"]


def _scene(symbol: MarkerSymbol, **kwargs: Any) -> Scene:
    options: dict[str, Any] = {
        "fill_colors": COLORS,
        "sizes": np.array([20.0, 40.0]),
        "coordinate_space": CoordinateSpace.DATA,
        **kwargs,
    }
    visual = MarkerVisual("m", np.array([[1.0, 2.0], [3.0, 4.0]]), symbol, **options)
    return Scene(
        "scene",
        (Panel("p"),),
        full_target_panel_layout("p"),
        visuals=(visual,),
        views2d=(View2D("v", "p", (0.0, 10.0), (0.0, 10.0)),),
        attachments=(VisualAttachment("m", "p", "v"),),
    )


def _marker(scene: Scene) -> MarkerVisual:
    return cast(MarkerVisual, scene.visuals[0])


def _edit(scene: Scene, **changes: Any) -> Scene:
    return replace(scene, visuals=(replace(_marker(scene), **changes),))


def _live(renderer: Any) -> Any:
    renderer.panel_id = "p"
    renderer.activate_panel = lambda panel: None
    renderer.color_scales = {}
    renderer.transform_resources = {}
    renderer.retained_view2d_position_uploads = []
    return renderer


def _prepare(renderer: Any, old: Scene, new: Scene) -> tuple[Scene, list[Any]]:
    updated = prepare_retained_2d_update(old, new)
    return updated, frame_data.prepare(updated, old, renderer, renderer.resolved_canvas)


def _update(renderer: Any, old: Scene, new: Scene) -> Scene:
    updated, plan = _prepare(renderer, old, new)
    counters: dict[str, int] = defaultdict(int)
    frame_data.apply(plan, renderer, counters)
    assert counters == {"marker_visual_updates": 1, "marker_items_uploaded": 2}
    return updated


@pytest.fixture(autouse=True)
def _attachment(monkeypatch: pytest.MonkeyPatch) -> None:
    for module in (_analytic_marker, _distance_marker):
        monkeypatch.setattr(
            module, "_visual_attach_desc", lambda dvz, **kwargs: SimpleNamespace(**kwargs)
        )
    monkeypatch.setattr(_distance_marker, "active_data_offset", lambda renderer: None)


@pytest.fixture
def analytic() -> tuple[_UpdateDvz, Any, Scene]:
    dvz = _UpdateDvz()
    renderer = _live(_analytic_renderer(dvz, scale=2.0))
    scene = _scene(STAR)
    _analytic_marker.add_analytic_marker(renderer, _marker(scene))
    return dvz, renderer, scene


@pytest.fixture
def distance() -> tuple[_DistanceDvz, Any, Scene]:
    dvz = _DistanceDvz()
    # The double must use the single-attribute path, not its generic call recorder.
    cast(Any, dvz).dvz_visual_set_data_many = None
    renderer = _live(_distance_renderer(dvz))
    scene = _scene(PATH)
    _distance_marker.add_distance_marker(renderer, _marker(scene))
    dvz.calls.clear()
    dvz.data.clear()
    return dvz, renderer, scene


def test_analytic_edit_replaces_the_whole_batch_in_place(analytic: Any) -> None:
    dvz, renderer, scene = analytic
    handle = renderer.visuals["m"]
    symbol = replace(STAR, join="bevel", cap="round")
    edge = np.array([9, 8, 7, 128], np.uint8)
    updated = _update(
        renderer,
        scene,
        _edit(scene, shape=symbol, stroke_width=1.5, stroke_color=edge, **EDITS),
    )
    ((visual, batch),) = dvz.updates
    assert visual is handle is renderer.visuals["m"]
    assert len(dvz.batches) == len(dvz.attached) == 1 and not dvz.destroyed
    assert batch.count == 2
    np.testing.assert_array_equal(batch.positions.reshape(-1, 2), EDITS["positions"])
    np.testing.assert_array_equal(batch.nominal_sizes_px, [60.0, 60.0])
    np.testing.assert_array_equal(batch.angles_rad, EDITS["angle"])
    np.testing.assert_array_equal(batch.face_rgba8.reshape(-1, 4), EDITS["fill_colors"])
    np.testing.assert_array_equal(batch.edge_rgba8.reshape(-1, 4), [edge, edge])
    assert (batch.style.join, batch.style.cap, batch.style.stroke_width_px) == (2, 2, 3.0)
    assert _marker(updated).symbol == symbol


@pytest.mark.parametrize("name", ["dvz_stock_symbol_update_v1", "dvz_stock_symbol_validate_v1"])
def test_analytic_runtime_without_updates_requests_a_rebuild(analytic: Any, name: str) -> None:
    dvz, renderer, scene = analytic
    setattr(dvz, name, None)
    with pytest.raises(RetainedStructureError, match=name):
        _prepare(renderer, scene, _edit(scene, sizes=9.0))
    assert not dvz.updates


def test_analytic_refusals_happen_before_mutation(analytic: Any) -> None:
    dvz, renderer, scene = analytic
    dvz.results["validate"] = -1
    with pytest.raises(DatovizV04Unsupported, match="out of range"):
        _prepare(renderer, scene, _edit(scene, sizes=9.0))
    renderer._cpu_map_data_visuals_to_view = True
    with pytest.raises(DatovizV04Unsupported, match="primary native"):
        _prepare(renderer, scene, _edit(scene, sizes=9.0))
    assert not dvz.updates


def test_analytic_native_failure_is_raised(analytic: Any) -> None:
    dvz, renderer, scene = analytic
    dvz.results["update"] = -1
    with pytest.raises(DatovizV04Unsupported, match="retained update failed"):
        _update(renderer, scene, _edit(scene, sizes=9.0))


def test_native_library_updates_in_place() -> None:
    """Run the real CPU update once the bindings expose it."""
    dvz = pytest.importorskip("datoviz")
    if not callable(getattr(dvz, "dvz_stock_symbol_update_v1", None)):
        pytest.skip("Datoviz bindings have no stock symbol update")
    native_scene = dvz.dvz_scene()
    try:
        renderer = _analytic_renderer(dvz, scene=native_scene)
        scene = _scene(STAR)
        handle = _analytic_marker._create(renderer, _marker(scene), STAR)
        edited = _marker(_edit(scene, stroke_width=2.0, **EDITS))
        _analytic_marker.prepare_analytic_update(renderer, edited, handle)()
        fewer = _marker(_fewer(scene))
        with pytest.raises(DatovizV04Unsupported, match="retained update failed"):
            _analytic_marker.prepare_analytic_update(renderer, fewer, handle)()
    finally:
        dvz.dvz_scene_destroy(native_scene)


@pytest.mark.parametrize(
    ("field", "attribute", "expected"),
    [
        ("positions", "position", [[5.0, 6.0, 0.0], [7.0, 8.0, 0.0]]),
        ("fill_colors", "color", COLORS[::-1]),
        ("sizes", "diameter_px", [52.5, 52.5]),
        ("angle", "angle", [-0.5, 1.0]),
    ],
)
def test_path_edit_uploads_only_its_attribute(
    distance: Any, field: str, attribute: str, expected: Any
) -> None:
    dvz, renderer, scene = distance
    _update(renderer, scene, _edit(scene, **{field: EDITS[field]}))
    assert list(dvz.data) == [attribute]
    np.testing.assert_allclose(dvz.data[attribute], expected)
    for name in ("dvz_marker", "dvz_symbol_set", "dvz_marker_set_symbols", "dvz_panel_add_visual"):
        assert dvz.count(name) == 0
    assert renderer.visuals == {"m": "marker"}


def test_path_style_and_translucency_update_in_place(distance: Any) -> None:
    dvz, renderer, scene = distance
    edge = np.array([1, 2, 3, 100], np.uint8)
    scene = _update(renderer, scene, _edit(scene, stroke_width=1.0, stroke_color=edge))
    assert dvz.style.stroke_width_px == 1.0 and not dvz.data
    blended = dvz.args("dvz_visual_set_alpha_mode")[1]
    assert dvz.count("dvz_marker_set_style") == 1
    scene = _update(renderer, scene, _edit(scene, stroke_width=0.0))
    assert dvz.style.stroke_width_px == 0.0
    assert dvz.args("dvz_visual_set_alpha_mode")[1] != blended
    follow = replace(PATH, edge_matches_face=True)
    _update(renderer, scene, _edit(scene, shape=follow, stroke_width=1.0))
    assert dvz.style.flags == 1


@pytest.mark.parametrize("sizes", [1.0, 8.0])
def test_path_edit_beyond_its_distance_range_requests_a_rebuild(
    distance: Any, sizes: float
) -> None:
    dvz, renderer, scene = distance
    with pytest.raises(RetainedStructureError, match="distance field"):
        _prepare(renderer, scene, _edit(scene, sizes=sizes))
    assert not dvz.calls and not dvz.data


def test_path_unsupported_stroke_is_refused_before_mutation(distance: Any) -> None:
    dvz, renderer, scene = distance
    with pytest.raises(DatovizV04Unsupported, match="round joins"):
        _prepare(renderer, scene, _edit(scene, shape=replace(PATH, join="miter"), stroke_width=1.0))
    assert not dvz.calls and not dvz.data


def _fewer(scene: Scene) -> Scene:
    old = _marker(scene)
    return _edit(scene, positions=old.positions[:1], fill_colors=COLORS[:1], sizes=np.array([20.0]))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_fewer, "marker count"),
        (lambda scene: _edit(scene, shape=MarkerSymbol("disc")), "outline"),
        (lambda scene: _edit(scene, source_indices=np.array([3, 4], np.int64)), "source_indices"),
    ],
)
@pytest.mark.parametrize("symbol", [STAR, PATH])
def test_structure_changes_request_a_rebuild(
    symbol: MarkerSymbol, change: Callable[[Scene], Scene], message: str
) -> None:
    scene = _scene(symbol)
    with pytest.raises(RetainedStructureError, match=message):
        prepare_retained_2d_update(scene, change(scene))


def test_equal_source_indices_are_retained() -> None:
    indices = np.array([3, 4], np.int64)
    scene = _scene(STAR, source_indices=indices)
    updated = prepare_retained_2d_update(
        scene, _edit(scene, sizes=5.0, source_indices=indices.copy())
    )
    assert _marker(updated).source_indices is _marker(scene).source_indices
