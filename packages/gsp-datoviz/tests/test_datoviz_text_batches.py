"""Private painter-adjacent native text batching (gsp_datoviz._text_batches)."""

from __future__ import annotations

import ctypes
import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from gsp.protocol import CoordinateSpace, TextAnchorX, TextAnchorY, TextVisual
from gsp_datoviz._state import DatovizV04Unsupported
from gsp_datoviz._text_batches import (
    NATIVE_TEXT_BATCHES_ENV,
    NativeTextBatcher,
    NativeTextObjectState,
    TextBatchRebuildRequired,
    TextItem,
    add_text_visual_items,
    flush_native_text_batches,
    native_text_batches_enabled,
    native_text_batches_ready,
    text_batches_for,
)


class DvzColor(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint8) for name in "rgba"]


class DvzTextItem(ctypes.Structure):
    # Same layout as the generated datoviz binding.
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("string", ctypes.c_char_p),
        ("position", ctypes.c_double * 3),
        ("offset", ctypes.c_float * 2),
        ("anchor", ctypes.c_float * 2),
        ("size_px", ctypes.c_float),
        ("color", DvzColor),
        ("angle", ctypes.c_float),
        ("_ctypes_padding_0", ctypes.c_uint8 * 4),
    ]


class _Handle:
    def __init__(self, serial: int) -> None:
        self.serial = serial
        self.style: Any = None
        self.placement: Any = None
        self.items: list[dict[str, Any]] = []

    def __bool__(self) -> bool:
        return True


class FakeDvz:
    DvzTextItem = DvzTextItem
    DvzColor = DvzColor
    DVZ_TEXT_PLACEMENT_DATA = 1
    DVZ_TEXT_PLACEMENT_SCREEN = 0
    DVZ_SCENE_ANCHOR_DATA = 11
    DVZ_SCENE_ANCHOR_PANEL_CENTER = 12
    DVZ_SCENE_ANCHOR_PLOT = 13
    DVZ_TEXT_RENDERER_MSDF_ATLAS = 3
    DVZ_TEXT_PLACEMENT_FLAGS_NO_PLOT_CLIP = 4

    def __init__(self, text_limit: int = 128) -> None:
        self.text_limit = text_limit
        self.texts: list[_Handle] = []
        self.set_items_calls: list[tuple[_Handle, int]] = []
        self.destroyed: list[_Handle] = []
        self.calls = 0

    def dvz_text(self, panel: Any, flags: int) -> _Handle | None:
        self.calls += 1
        if len(self.texts) >= self.text_limit:
            return None
        handle = _Handle(len(self.texts))
        handle.panel = panel
        self.texts.append(handle)
        return handle

    def dvz_text_style(self) -> Any:
        return SimpleNamespace(size_px=0.0, renderer=0, color=[0, 0, 0, 255])

    def dvz_text_set_style(self, text: _Handle, style: Any) -> int:
        self.calls += 1
        text.style = SimpleNamespace(
            size_px=style.size_px, renderer=style.renderer, color=list(style.color)
        )
        return 0

    def dvz_text_placement(self) -> Any:
        return SimpleNamespace(
            flags=0,
            mode=0,
            anchor=0,
            position=[0.0, 0.0, 0.0],
            offset=[0.0, 0.0],
            text_anchor=[0.0, 0.0],
            has_text_anchor=False,
            angle=0.0,
            depth_test=True,
        )

    def dvz_text_set_placement(self, text: _Handle, placement: Any) -> int:
        self.calls += 1
        text.placement = SimpleNamespace(**vars(placement))
        return 0

    def dvz_text_set_items(self, text: _Handle, items: Any, count: int) -> int:
        self.calls += 1
        assert text not in self.destroyed
        self.set_items_calls.append((text, count))
        text.items = [
            dict(
                struct_size=items[i].struct_size,
                flags=items[i].flags,
                string=items[i].string.decode("utf-8"),
                position=tuple(items[i].position),
                offset=tuple(items[i].offset),
                anchor=tuple(items[i].anchor),
                size_px=items[i].size_px,
                color=(items[i].color.r, items[i].color.g, items[i].color.b, items[i].color.a),
                angle=items[i].angle,
            )
            for i in range(count)
        ]
        return 0

    def dvz_text_destroy(self, text: _Handle) -> None:
        self.calls += 1
        assert text not in self.destroyed, "double destruction"
        self.destroyed.append(text)


PANEL = object()


def _state(**overrides: Any) -> NativeTextObjectState:
    values: dict[str, Any] = dict(
        panel_id="p", panel_key=1, mode=1, scene_anchor=11, renderer=3, font_role="default"
    )
    values.update(overrides)
    return NativeTextObjectState(**values)


def _item(label: str, x: float = 0.0, size: float = 13.0, **kw: Any) -> TextItem:
    return TextItem(string=label, position=(x, 0.0, 0.0), size_px=size, **kw)


def _strings(handle: _Handle) -> list[str]:
    return [item["string"] for item in handle.items]


# -- feature gate -----------------------------------------------------------------------


def test_gate_requires_items_api_and_complete_item_layout(monkeypatch: Any) -> None:
    monkeypatch.delenv(NATIVE_TEXT_BATCHES_ENV, raising=False)
    assert native_text_batches_ready(FakeDvz())
    assert native_text_batches_enabled(FakeDvz())
    assert not native_text_batches_ready(None)

    class NoItems(FakeDvz):
        dvz_text_set_items = None  # type: ignore[assignment]

    assert not native_text_batches_ready(NoItems())

    class Partial(ctypes.Structure):
        _fields_ = [("struct_size", ctypes.c_uint32), ("string", ctypes.c_char_p)]

    class OldLayout(FakeDvz):
        DvzTextItem = Partial  # type: ignore[assignment]

    assert not native_text_batches_ready(OldLayout())
    monkeypatch.setenv(NATIVE_TEXT_BATCHES_ENV, "0")
    assert not native_text_batches_enabled(FakeDvz())


# -- grouping ---------------------------------------------------------------------------


def test_compatible_adjacent_visuals_share_one_object_finalized_once() -> None:
    dvz = FakeDvz()
    batcher = NativeTextBatcher(dvz)
    previous = None
    for index in range(3):
        batcher.append(f"t{index}", PANEL, _state(), [_item(f"L{index}")], predecessor_id=previous)
        previous = f"t{index}"
    assert len(dvz.texts) == 1
    assert dvz.set_items_calls == []  # appends never upload
    assert batcher.flush() == 1
    assert dvz.set_items_calls == [(dvz.texts[0], 3)]
    assert _strings(dvz.texts[0]) == ["L0", "L1", "L2"]
    assert batcher.flush() == 0  # idempotent when clean
    assert len(dvz.set_items_calls) == 1


@pytest.mark.parametrize(
    "changed",
    [
        dict(panel_id="q", panel_key=2),
        dict(mode=0),
        dict(scene_anchor=13),
        dict(flags=4),
        dict(depth_test=True),
        dict(renderer=1),
        dict(font_role="sans"),
    ],
)
def test_each_object_level_state_splits_batches(changed: dict[str, Any]) -> None:
    dvz = FakeDvz()
    batcher = NativeTextBatcher(dvz)
    batcher.append("a", PANEL, _state(), [_item("A")], predecessor_id=None)
    batcher.append("b", PANEL, _state(**changed), [_item("B")], predecessor_id="a")
    batcher.append("c", PANEL, _state(**changed), [_item("C")], predecessor_id="b")
    batcher.flush()
    assert [_strings(h) for h in dvz.texts] == [["A"], ["B", "C"]]
    assert len(dvz.set_items_calls) == 2


def test_size_change_continues_in_next_object_keeping_order() -> None:
    dvz = FakeDvz()
    batcher = NativeTextBatcher(dvz)
    items = [_item("a", size=12), _item("b", size=12), _item("c", size=20), _item("d", size=12)]
    member = batcher.append("v", PANEL, _state(), items, predecessor_id=None)
    batcher.flush()
    assert [_strings(h) for h in dvz.texts] == [["a", "b"], ["c"], ["d"]]
    assert [h.style.size_px for h in dvz.texts] == [12.0, 20.0, 12.0]
    assert [(s.start, s.count) for s in member.segments] == [(0, 2), (0, 1), (0, 1)]
    assert member.handles == tuple(dvz.texts)
    assert [batcher.item_owner(h, 0) for h in dvz.texts] == [("v", 0), ("v", 2), ("v", 3)]


def test_intervening_visual_or_barrier_prevents_batching() -> None:
    dvz = FakeDvz()
    batcher = NativeTextBatcher(dvz)
    batcher.append("a", PANEL, _state(), [_item("A")], predecessor_id=None)
    # A marker visual was registered after "a": "b" must not join "a"'s object.
    batcher.append("b", PANEL, _state(), [_item("B")], predecessor_id="markers")
    batcher.seal()
    batcher.append("c", PANEL, _state(), [_item("C")], predecessor_id="b")
    assert [_strings(h) for h in dvz.texts] == [["A"], ["B"], []]
    # Sealing uploaded "a" and "b" exactly once each; "c" waits for the flush.
    assert [h.serial for h, _ in dvz.set_items_calls] == [0, 1]
    batcher.flush()
    assert [_strings(h) for h in dvz.texts] == [["A"], ["B"], ["C"]]
    assert len(dvz.set_items_calls) == 3


def test_empty_visual_keeps_adjacency_and_owns_nothing() -> None:
    dvz = FakeDvz()
    batcher = NativeTextBatcher(dvz)
    batcher.append("a", PANEL, _state(), [_item("A")], predecessor_id=None)
    empty = batcher.append("e", PANEL, _state(), [], predecessor_id="a")
    batcher.append("b", PANEL, _state(), [_item("B")], predecessor_id="e")
    batcher.flush()
    assert empty.handles == () and empty.item_count == 0
    assert [_strings(h) for h in dvz.texts] == [["A", "B"]]


def test_many_labels_finalize_linearly_in_one_object() -> None:
    dvz = FakeDvz()
    batcher = NativeTextBatcher(dvz)
    previous = None
    for index in range(300):
        batcher.append(f"t{index}", PANEL, _state(), [_item(str(index))], predecessor_id=previous)
        previous = f"t{index}"
    batcher.flush()
    assert len(dvz.texts) == 1
    assert batcher.stats.finalized == 1
    assert batcher.stats.items_uploaded == 300  # not a full re-upload per label
    assert _strings(dvz.texts[0]) == [str(i) for i in range(300)]
    for index in (0, 127, 128, 299):
        assert batcher.item_owner(dvz.texts[0], index) == (f"t{index}", 0)


# -- per-item values and native defaults -----------------------------------------------


def test_per_item_values_and_zero_defaults_are_preserved() -> None:
    dvz = FakeDvz()
    batcher = NativeTextBatcher(dvz)
    items = [
        TextItem("été °C −α", (1.5, -2.0, 0.0), (3.0, -4.0), (0.0, 0.0), 18.0, (0, 0, 0, 0), 0.0),
        TextItem("", (0.0, 1.0, 0.0), (0.0, 0.0), (0.5, 1.0), 18.0, (255, 0, 0, 160), math.pi / 2),
        TextItem("x", (2.0, 3.0, 0.0), (1.0, 2.0), (1.0, 0.5), 18.0, (1, 2, 3, 255), -0.25),
    ]
    batcher.append("v", PANEL, _state(flags=4), items, predecessor_id=None)
    batcher.flush()
    (handle,) = dvz.texts
    assert handle.panel is PANEL
    # Zero item colour falls back to the style colour natively: keep the style transparent.
    assert handle.style.color == [0, 0, 0, 0]
    assert handle.style.size_px == 18.0 and handle.style.renderer == 3
    # No object text anchor, so a (0, 0) item anchor stays top-left.
    assert handle.placement.has_text_anchor is False
    assert handle.placement.depth_test is False
    assert (handle.placement.mode, handle.placement.anchor) == (1, 11)
    assert handle.placement.flags & 4
    native = handle.items
    assert [n["string"] for n in native] == ["été °C −α", "", "x"]
    assert all(n["struct_size"] == ctypes.sizeof(DvzTextItem) and n["flags"] == 0 for n in native)
    assert [n["position"] for n in native] == [(1.5, -2.0, 0.0), (0.0, 1.0, 0.0), (2.0, 3.0, 0.0)]
    assert [n["offset"] for n in native] == [(3.0, -4.0), (0.0, 0.0), (1.0, 2.0)]
    assert [n["anchor"] for n in native] == [(0.0, 0.0), (0.5, 1.0), (1.0, 0.5)]
    assert [n["color"] for n in native] == [(0, 0, 0, 0), (255, 0, 0, 160), (1, 2, 3, 255)]
    assert [n["size_px"] for n in native] == [18.0, 18.0, 18.0]
    np.testing.assert_allclose([n["angle"] for n in native], [0.0, math.pi / 2, -0.25], rtol=1e-6)


def test_allocation_failure_is_explicit_and_leaves_no_partial_visual() -> None:
    dvz = FakeDvz(text_limit=1)
    batcher = NativeTextBatcher(dvz)
    items = [_item("a", size=12), _item("b", size=20)]
    with pytest.raises(DatovizV04Unsupported, match="allocation failed"):
        batcher.append("v", PANEL, _state(), items, predecessor_id=None)
    assert batcher.visual_ids == ()
    assert batcher.batch_count == 0
    assert dvz.destroyed == dvz.texts  # the object it alone opened, destroyed once


def test_duplicate_visual_id_is_refused() -> None:
    batcher = NativeTextBatcher(FakeDvz())
    batcher.append("v", PANEL, _state(), [_item("A")], predecessor_id=None)
    with pytest.raises(ValueError, match="already batched"):
        batcher.append("v", PANEL, _state(), [_item("B")], predecessor_id="v")


# -- lifecycle -------------------------------------------------------------------------


def _three(dvz: FakeDvz) -> NativeTextBatcher:
    batcher = NativeTextBatcher(dvz)
    batcher.append("a", PANEL, _state(), [_item("A0"), _item("A1")], predecessor_id=None)
    batcher.append("b", PANEL, _state(), [_item("B0")], predecessor_id="a")
    batcher.append("c", PANEL, _state(), [_item("C0"), _item("C1")], predecessor_id="b")
    batcher.flush()
    return batcher


def test_remove_one_label_keeps_the_others() -> None:
    dvz = FakeDvz()
    batcher = _three(dvz)
    batcher.remove("b")
    assert dvz.destroyed == []
    assert batcher.flush() == 1
    assert _strings(dvz.texts[0]) == ["A0", "A1", "C0", "C1"]
    assert batcher.member("c").segments[0].start == 2
    assert batcher.item_owner(dvz.texts[0], 3) == ("c", 1)
    with pytest.raises(KeyError):
        batcher.remove("b")
    with pytest.raises(KeyError):
        batcher.member("b")


def test_removing_every_member_destroys_the_object_once() -> None:
    dvz = FakeDvz()
    batcher = _three(dvz)
    for visual_id in ("a", "c", "b"):
        batcher.remove(visual_id)
    assert dvz.destroyed == [dvz.texts[0]]
    assert batcher.batch_count == 0
    assert batcher.flush() == 0
    # New labels never reuse the destroyed object.
    batcher.append("d", PANEL, _state(), [_item("D")], predecessor_id="c")
    batcher.flush()
    assert len(dvz.texts) == 2 and _strings(dvz.texts[1]) == ["D"]


def test_removing_the_tail_ends_adjacency() -> None:
    dvz = FakeDvz()
    batcher = _three(dvz)
    batcher.remove("c")
    batcher.append("d", PANEL, _state(), [_item("D")], predecessor_id="b")
    batcher.flush()
    assert [_strings(h) for h in dvz.texts] == [["A0", "A1", "B0"], ["D"]]


def test_destroy_falls_back_to_clearing_without_a_destroy_symbol() -> None:
    class NoDestroy(FakeDvz):
        dvz_text_destroy = None  # type: ignore[assignment]

    dvz = NoDestroy()
    batcher = NativeTextBatcher(dvz)
    batcher.append("a", PANEL, _state(), [_item("A")], predecessor_id=None)
    batcher.remove("a")
    assert dvz.set_items_calls == [(dvz.texts[0], 0)]
    assert batcher.stats.cleared == 1


def test_replace_items_updates_only_its_object() -> None:
    dvz = FakeDvz()
    batcher = NativeTextBatcher(dvz)
    batcher.append("a", PANEL, _state(), [_item("A")], predecessor_id=None)
    batcher.append("m", PANEL, _state(flags=4), [_item("M")], predecessor_id="a")
    batcher.flush()
    calls = len(dvz.set_items_calls)
    member = batcher.replace_items("a", _state(), [_item("A*"), _item("A2", rgba=(9, 9, 9, 9))])
    assert member.item_count == 2
    assert batcher.flush() == 1
    assert dvz.set_items_calls[calls:] == [(dvz.texts[0], 2)]
    assert _strings(dvz.texts[0]) == ["A*", "A2"] and _strings(dvz.texts[1]) == ["M"]


def test_replace_items_with_new_object_state_requires_rebuild_without_mutation() -> None:
    dvz = FakeDvz()
    batcher = _three(dvz)
    for state, items in (
        (_state(flags=4), [_item("B0")]),
        (_state(), [_item("B0", size=30)]),
    ):
        with pytest.raises(TextBatchRebuildRequired):
            batcher.replace_items("b", state, items)
    assert batcher.flush() == 0
    assert _strings(dvz.texts[0]) == ["A0", "A1", "B0", "C0", "C1"]


def test_closed_renderer_makes_no_native_calls() -> None:
    dvz = FakeDvz()
    closed = {"value": False}
    batcher = NativeTextBatcher(dvz, closed=lambda: closed["value"])
    batcher.append("a", PANEL, _state(), [_item("A")], predecessor_id=None)
    closed["value"] = True
    calls = dvz.calls
    assert batcher.flush() == 0
    for operation in (
        lambda: batcher.append("b", PANEL, _state(), [_item("B")], predecessor_id="a"),
        lambda: batcher.remove("a"),
        lambda: batcher.replace_items("a", _state(), [_item("A")]),
        batcher.seal,
    ):
        with pytest.raises(RuntimeError, match="closed"):
            operation()
    assert dvz.calls == calls and dvz.destroyed == []


def test_invalidate_forgets_handles_without_native_calls() -> None:
    dvz = FakeDvz()
    batcher = _three(dvz)
    calls = dvz.calls
    batcher.invalidate()
    assert batcher.flush() == 0 and batcher.batch_count == 0
    assert dvz.calls == calls and dvz.destroyed == []


# -- renderer-level entry used by the central hook -------------------------------------


def _renderer(dvz: FakeDvz, **overrides: Any) -> SimpleNamespace:
    values: dict[str, Any] = dict(
        dvz=dvz,
        visuals={},
        panel=PANEL,
        panel_id="p",
        panel_clip_visual_ids=frozenset(),
        width=400,
        height=200,
        panel_bounds=None,
        _closed=False,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _lower(renderer: SimpleNamespace, visual: TextVisual) -> tuple[Any, ...]:
    from gsp_datoviz.text import _text_placement_mode_value

    count = len(visual.texts)
    positions = np.zeros((count, 3))
    positions[:, :2] = np.asarray(visual.positions, dtype=np.float64)
    offsets = visual.offset_values().astype(np.float32).reshape(-1, 2)
    return add_text_visual_items(
        renderer,
        visual,
        positions,
        np.asarray(visual.rgba_values(), dtype=np.uint8).reshape(-1, 4),
        visual.font_size_values(),
        visual.rotation_values(),
        visual.anchor_x_values(),
        visual.anchor_y_values(),
        offsets,
        visual.coordinate_space,
        _text_placement_mode_value(renderer.dvz, visual.coordinate_space),
    )


def test_renderer_entry_registers_member_handles_and_maps_spaces() -> None:
    dvz = FakeDvz()
    renderer = _renderer(dvz, panel_clip_visual_ids=frozenset({"clipped"}))
    data = TextVisual(
        "data",
        ("a", "b"),
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        CoordinateSpace.DATA,
        anchor_x=(TextAnchorX.LEFT, TextAnchorX.RIGHT),
        anchor_y=(TextAnchorY.TOP, TextAnchorY.CENTER),
    )
    ndc = TextVisual("ndc", ("n",), np.array([[0.5, -0.5]]), CoordinateSpace.NDC)
    clipped = TextVisual("clipped", ("c",), np.array([[0.0, 0.0]]), CoordinateSpace.DATA)
    handles = [_lower(renderer, visual) for visual in (data, ndc, clipped)]
    assert list(renderer.visuals) == ["data", "ndc", "clipped"]
    assert [renderer.visuals[k] for k in renderer.visuals] == handles
    # Each key change sealed (uploaded) the previous object; the flush uploads the last.
    assert flush_native_text_batches(renderer) == 1
    data_text, ndc_text, clipped_text = dvz.texts
    assert [handle for handle, _ in dvz.set_items_calls] == dvz.texts
    assert [n["anchor"] for n in data_text.items] == [(0.0, 0.0), (1.0, 0.5)]
    assert [n["position"] for n in data_text.items] == [(1.0, 2.0, 0.0), (3.0, 4.0, 0.0)]
    # NDC labels map to panel-centre pixels exactly as the per-label path.
    assert ndc_text.items[0]["position"] == (100.0, 50.0, 0.0)
    assert ndc_text.placement.anchor == FakeDvz.DVZ_SCENE_ANCHOR_PANEL_CENTER
    assert clipped_text.placement.flags & FakeDvz.DVZ_TEXT_PLACEMENT_FLAGS_NO_PLOT_CLIP
    assert text_batches_for(renderer) is text_batches_for(renderer)


def test_renderer_entry_splits_on_any_intervening_registered_visual() -> None:
    dvz = FakeDvz()
    renderer = _renderer(dvz)
    first = TextVisual("t0", ("a",), np.array([[0.0, 0.0]]), CoordinateSpace.DATA)
    second = TextVisual("t1", ("b",), np.array([[1.0, 0.0]]), CoordinateSpace.DATA)
    third = TextVisual("t2", ("c",), np.array([[2.0, 0.0]]), CoordinateSpace.DATA)
    _lower(renderer, first)
    _lower(renderer, second)
    renderer.visuals["markers"] = object()  # any other family lowered in between
    _lower(renderer, third)
    flush_native_text_batches(renderer)
    assert [_strings(h) for h in dvz.texts] == [["a", "b"], ["c"]]
    renderer._closed = True
    assert flush_native_text_batches(renderer) == 0
    assert flush_native_text_batches(SimpleNamespace()) == 0


@pytest.mark.parametrize("batched", [False, True])
def test_axes_panel_clip_keeps_plot_anchor_without_data_flag(monkeypatch, batched) -> None:
    from gsp.protocol import View2D
    from gsp_datoviz import visual_lowering

    dvz = FakeDvz()
    monkeypatch.setattr(visual_lowering, "datoviz_v04_text_diagnostics", lambda dvz: ())
    monkeypatch.setattr(visual_lowering, "native_text_batches_enabled", lambda dvz: batched)
    monkeypatch.setattr(dvz, "dvz_text_set_string", lambda *args: None, raising=False)
    renderer = _renderer(
        dvz,
        panel_clip_visual_ids=frozenset({"panel"}),
        transform_adaptations=[],
        transform_resources={},
        _scale_canvas_px_array=lambda values: values,
    )
    for name, limits in (("panel", (0.0, 1.0)), ("plot", (20.0, 30.0))):
        renderer.view = View2D("view", "p", limits, limits)
        visual = TextVisual(name, ("label",), np.array([[0.75, 0.25]]), CoordinateSpace.AXES)
        visual_lowering.add_text_visual(renderer, visual)
    flush_native_text_batches(renderer)
    assert len(dvz.texts) == 2
    for text in dvz.texts:
        assert text.placement.mode == dvz.DVZ_TEXT_PLACEMENT_SCREEN
        assert text.placement.anchor == dvz.DVZ_SCENE_ANCHOR_PLOT
        assert text.placement.flags == 0
        pos = text.items[0]["position"] if batched else text.placement.position
        assert pos == pytest.approx((0.75, 0.25, 0.0))
