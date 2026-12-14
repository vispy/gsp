"""Standalone track arithmetic, strict owned records and opt-in scene boundaries."""

from dataclasses import fields, replace
from decimal import Decimal
import inspect
import json
import math
from pathlib import Path

import numpy as np
import pytest
from gsp.protocol import (
    CapabilitySnapshot,
    TransportKind,
    FigureTitleGuide,
    NormalizedRenderTargetRect,
    Panel,
    PlotTrackLayoutV1,
    ResolvedTrackFrameV1,
    TrackBoxV1,
    TrackCellV1,
    TrackKind,
    TrackMeasurementsV1,
    TrackRequestV1,
    TrackReserveV1,
    TrackTargetV1,
    TrackTitleV1,
    TrackV1,
    TrackViewV1,
    resolve_track_frame,
    resolve_track_plots,
    validate_track_frame,
    plot_track_layout_from_dict,
    plot_track_layout_to_dict,
    resolve_panel_layout_intent,
    View2D,
    full_target_panel_layout,
    LAYOUT_PLOT_TRACKS_CAPABILITY,
)
from gsp.scene import (
    Scene,
    track_request_for_scene,
    replace_plot_track_layout,
    require_plot_track_support,
)
from gsp.color_updates import color_scene_fingerprint, prepare_color_scene_update
from gsp.retained import prepare_retained_2d_update
from gsp.updates import prepare_visual_replacements

ORACLE = json.loads(
    (Path(__file__).parent / "fixtures/plot_track_numeric_oracles.json").read_text()
)


def box(values):
    return TrackBoxV1(*values)


def edges(value):
    return [value.left, value.top, value.right, value.bottom]


def intent(figure=0, revision=0):
    p, w = TrackKind.FIXED_PT, TrackKind.WEIGHT
    columns = (
        ((p, 72), (p, 36), (p, 108), (p, 36))
        if figure == 0
        else ((w, 1.5), (p, 36), (w, 1), (w, 0.5))
    )
    rows = ((p, 72), (p, 36), (p, 108)) if figure == 0 else ((w, 1.5), (p, 36), (w, 1))
    return PlotTrackLayoutV1(
        "layout:A",
        revision,
        NormalizedRenderTargetRect(0.1, 0.1, 0.8, 0.8),
        tuple(TrackV1(*v) for v in columns),
        tuple(TrackV1(*v) for v in rows),
        tuple(
            TrackCellV1(f"p{i}", *span, f"axes:{i}")
            for i, span in enumerate(((2, 3, 0, 1), (0, 1, 0, 1), (0, 1, 2, 3), (2, 3, 2, 4)))
        ),
    )


def target(width=600, height=600, dpi=100, viewport=None, framebuffer=None):
    viewport = (0, 0, width, height) if viewport is None else viewport
    framebuffer = (viewport[2], viewport[3]) if framebuffer is None else framebuffer
    return TrackTargetV1(width, height, dpi, *framebuffer, box(viewport))


def request(layout=None, output=None, title=None):
    layout = intent() if layout is None else layout
    return TrackRequestV1(
        "scene",
        1,
        2,
        layout,
        target() if output is None else output,
        tuple(
            TrackViewV1(c.panel_id, f"view:{i}", i, (0, 1), (0, 1))
            for i, c in enumerate(layout.cells)
        ),
        title,
    )


def measures(req, reserves=(0.1, 1.1, 2.1, 3.1), round_index=1, title_ink=None):
    return TrackMeasurementsV1(
        req,
        round_index,
        tuple(TrackReserveV1(c.panel_id, *reserves) for c in req.layout.cells),
        title_ink,
    )


def track_scene(layout=None, title=None):
    layout = intent() if layout is None else layout
    panels = tuple(Panel(c.panel_id) for c in reversed(layout.cells))
    views = tuple(
        View2D(f"view:{i}", c.panel_id, x_range=(0, 1), y_range=(0, 1))
        for i, c in enumerate(layout.cells)
    )
    return Scene(
        "scene",
        panels,
        layout,
        views2d=views,
        figure_title_guides=() if title is None else (title,),
    )


@pytest.mark.parametrize("case", ORACLE["cases"], ids=lambda c: f"{c['figure']}-{c['logical']}")
def test_six_independent_rational_oracles(case):
    req = request(
        intent(case["figure"]),
        target(*case["logical"], case["dpi"], case["viewport"], case["framebuffer"]),
    )
    assert list(map(edges, resolve_track_plots(req))) == case["plot_px"]
    measured = measures(req)
    frame = resolve_track_frame(req, measured)
    assert list(map(lambda p: edges(p.panel_px), frame.panels)) == case["panel_px"]
    assert list(map(lambda p: edges(p.plot_fb_px), frame.panels)) == case["plot_fb_px"]
    assert list(map(lambda p: edges(p.panel_fb_px), frame.panels)) == case["panel_fb_px"]
    assert frame.title_px is frame.title_fb_px is None
    validate_track_frame(req, frame)
    assert frame == replace(frame) and hash(frame) == hash(replace(frame))
    if case["figure"] == 0 and case["logical"] == [600, 600]:
        assert frame.panels[0].data_to_logical == (100, 0, 60, 0, -150, 540, 0, 0, 1)


@pytest.mark.parametrize(
    "dpi,expected", [(96, [0, 48, 59, 120, 301]), (144, [0, 72, 83, 138, 301])]
)
def test_synthetic_fixed_points_fixed_pixels_and_weights(dpi, expected):
    layout = PlotTrackLayoutV1(
        "layout",
        0,
        NormalizedRenderTargetRect(0, 0, 1, 1),
        (
            TrackV1(TrackKind.FIXED_PT, 36),
            TrackV1(TrackKind.FIXED_LOGICAL_PX, 11),
            TrackV1(TrackKind.WEIGHT, 1),
            TrackV1(TrackKind.WEIGHT, 3),
        ),
        (TrackV1(TrackKind.WEIGHT, 1),),
        tuple(TrackCellV1(f"p{i}", 0, 1, i, i + 1, f"a{i}") for i in range(4)),
    )
    req = request(layout, target(301, 201, dpi, (7, 5, 609, 608)))
    plots = resolve_track_plots(req)
    assert [plots[0].left, *(p.right for p in plots)] == expected
    frame = resolve_track_frame(req, measures(req, (0, 0, 0, 0)))
    if dpi == 96:
        assert [frame.panels[0].plot_fb_px.left, *(p.plot_fb_px.right for p in frame.panels)] == [
            7,
            103,
            125,
            247,
            609,
        ]
    assert all(p.plot_fb_px.top == 5 and p.plot_fb_px.bottom == 608 for p in frame.panels)
    with pytest.raises(ValueError, match="dpi"):
        replace(req, target=replace(req.target, dpi=None))


def test_title_exclusion_is_independent_of_tracks_and_full_target():
    title = TrackTitleV1("title", NormalizedRenderTargetRect(0, 0, 1, 0.05))
    req = request(intent(1), title=title)
    plain = request(intent(1))
    assert resolve_track_plots(req) == resolve_track_plots(plain)
    frame = resolve_track_frame(req, measures(req, title_ink=box((100, 4, 500, 24))))
    assert edges(frame.title_px) == [0, 0, 600, 30]
    with pytest.raises(ValueError, match="collision"):
        tall = replace(req, title=replace(title, region=NormalizedRenderTargetRect(0, 0, 1, 0.1)))
        resolve_track_frame(tall, measures(tall, title_ink=box((100, 4, 500, 24))))
    with pytest.raises(ValueError, match="ink"):
        resolve_track_frame(req, measures(req, title_ink=box((100, 4, 500, 31))))
    with pytest.raises(ValueError):
        measures(req)


@pytest.mark.parametrize("ranges", [((10, 20), (-5, 5)), ((20, 10), (5, -5))])
def test_ordered_reversed_ranges_and_affine_proof(ranges):
    req = request()
    req = replace(
        req, views=tuple(replace(v, x_range=ranges[0], y_range=ranges[1]) for v in req.views)
    )
    frame = resolve_track_frame(req, measures(req))
    p = frame.panels[0]
    sx, _, tx, _, sy, ty, *_ = p.data_to_logical
    assert sx * ranges[0][0] + tx == p.plot_px.left
    assert sx * ranges[0][1] + tx == p.plot_px.right
    assert sy * ranges[1][0] + ty == p.plot_px.bottom
    assert sy * ranges[1][1] + ty == p.plot_px.top


@pytest.mark.parametrize("limits", [(1e16, 1e16 + 2), (1e20, 1e20 + 32768), (-1e308, 1e308)])
def test_huge_cancellation_midpoint_and_difference_failures(limits):
    with pytest.raises(ValueError):
        req = request()
        req = replace(req, views=tuple(replace(v, x_range=limits) for v in req.views))
        resolve_track_frame(req, measures(req))


def test_all_fixed_slack_lower_left_anchor_zero_slack_and_collapsed_gaps():
    req = request()
    assert edges(resolve_track_plots(req)[0]) == [60, 390, 160, 540]
    one = PlotTrackLayoutV1(
        "layout",
        0,
        NormalizedRenderTargetRect(0, 0, 1, 1),
        (TrackV1(TrackKind.FIXED_LOGICAL_PX, 10),),
        (TrackV1(TrackKind.FIXED_LOGICAL_PX, 10),),
        (TrackCellV1("p", 0, 1, 0, 1, "axes"),),
    )
    assert edges(resolve_track_plots(request(one, target(10, 10, None)))[0]) == [0, 0, 10, 10]
    with pytest.raises(ValueError):
        bad = replace(one, columns=one.columns + (TrackV1(TrackKind.WEIGHT, 1),))
        resolve_track_plots(request(bad, target(10, 10, None)))
    with pytest.raises(ValueError, match="collapse"):
        small = replace(
            one, columns=(TrackV1(TrackKind.FIXED_LOGICAL_PX, 0.1), TrackV1(TrackKind.WEIGHT, 1))
        )
        resolve_track_plots(request(small, target(10, 10, None)))
    with pytest.raises(ValueError, match="physical"):
        resolve_track_plots(request(intent(1), target(600, 600, 100, (0, 0, 4, 4))))


class Meta(type):
    def __eq__(cls, other):
        raise AssertionError("metaclass equality hook")


class Hostile(metaclass=Meta):
    def __float__(self):
        raise AssertionError("conversion hook")

    def __eq__(self, other):
        raise AssertionError("comparison hook")


class ForeignList(list, metaclass=Meta):
    def __len__(self):
        raise AssertionError("length hook")

    def __iter__(self):
        raise AssertionError("iteration hook")


class ForeignDict(dict, metaclass=Meta):
    def __iter__(self):
        raise AssertionError("dictionary iteration hook")


class ForeignString(str, metaclass=Meta):
    pass


@pytest.mark.parametrize(
    "value",
    [
        True,
        np.float64(1),
        np.int64(1),
        Decimal(1),
        Hostile(),
        2**53 + 1,
        10**400,
        float("nan"),
        float("inf"),
        0,
        -1,
    ],
)
def test_exact_scalar_types_no_coercion_or_hooks(value):
    with pytest.raises((TypeError, ValueError)):
        TrackV1(TrackKind.WEIGHT, value)


@pytest.mark.parametrize("bad", ["weight", Hostile(), 0])
def test_exact_enum(bad):
    with pytest.raises(TypeError):
        TrackV1(bad, 1)


def test_all_fields_required_frozen_slots_region_copy_and_canonical_storage():
    classes = (
        TrackV1,
        TrackCellV1,
        PlotTrackLayoutV1,
        TrackBoxV1,
        TrackTargetV1,
        TrackViewV1,
        TrackTitleV1,
        TrackRequestV1,
        TrackReserveV1,
        TrackMeasurementsV1,
        ResolvedTrackFrameV1,
    )
    for cls in classes:
        assert all(
            p.default is inspect.Parameter.empty for p in inspect.signature(cls).parameters.values()
        )
    r = NormalizedRenderTargetRect(0, 0, 1, 1)
    layout = replace(intent(), region=r)
    assert layout.region is not r
    object.__setattr__(r, "width", 0.01)
    assert layout.region.width == 1
    assert type(layout.region.left) is float
    assert math.copysign(1, TrackBoxV1(-0.0, -0.0, 1, 1).left) == 1
    with pytest.raises((AttributeError, TypeError)):
        layout.extra = 1
    with pytest.raises(TypeError):
        replace(layout, columns=ForeignList(layout.columns))
    with pytest.raises(TypeError):
        replace(layout, rows=list(layout.rows))
    with pytest.raises(TypeError):
        replace(request().views[0], x_range=[0, 1])


@pytest.mark.parametrize(
    "changes",
    [
        {"id": "layout\n"},
        {"id": "a" * 256},
        {"id": ForeignString("id")},
        {"revision": True},
        {"revision": 2**63},
        {"revision": Hostile()},
        {"columns": ()},
        {"columns": tuple(TrackV1(TrackKind.WEIGHT, 1) for _ in range(33))},
        {"cells": ()},
        {"region": Hostile()},
    ],
)
def test_layout_invalid_fields(changes):
    with pytest.raises((TypeError, ValueError)):
        replace(intent(), **changes)


def test_cells_spans_namespaces_overlap_and_capacity():
    good = intent()
    for cells in (
        good.cells + (good.cells[0],),
        (replace(good.cells[0], row_stop=4),),
        (good.cells[0], replace(good.cells[1], source_id=good.cells[0].source_id)),
        (good.cells[0], replace(good.cells[1], row_start=2, row_stop=3)),
    ):
        with pytest.raises(ValueError):
            replace(good, cells=cells)
    with pytest.raises(ValueError):
        TrackCellV1("p", 1, 1, 0, 1, "a")
    # Source and panel namespaces remain independent.
    assert replace(good.cells[0], source_id=good.cells[0].panel_id).source_id == "p0"


def test_codec_exact_example_and_fresh_roundtrip():
    example = {
        "kind": "layout.panel.plot_tracks.v1",
        "id": "layout:A",
        "revision": "9223372036854775807",
        "region": {"left": 0.0, "top": 0.0, "width": 1.0, "height": 1.0},
        "columns": [{"kind": "weight", "value": 1.0}],
        "rows": [{"kind": "fixed_pt", "value": 72.0}],
        "cells": [
            {
                "panel_id": "p0",
                "row_start": 0,
                "row_stop": 1,
                "col_start": 0,
                "col_stop": 1,
                "source_id": "axes:0",
            }
        ],
    }
    layout = plot_track_layout_from_dict(example)
    assert plot_track_layout_to_dict(layout) == example
    assert (
        plot_track_layout_from_dict(json.loads(json.dumps(plot_track_layout_to_dict(layout))))
        == layout
    )
    encoded = plot_track_layout_to_dict(layout)
    encoded["columns"][0]["value"] = 99
    encoded["region"]["width"] = 0.5
    assert layout.columns[0].value == 1 and layout.region.width == 1
    for key in example:
        data = dict(example)
        del data[key]
        with pytest.raises(ValueError):
            plot_track_layout_from_dict(data)
    for nested in ((), ("region",), ("columns", 0), ("cells", 0)):
        data = json.loads(json.dumps(example))
        node = data
        for key in nested:
            node = node[key]
        node["unknown"] = 1
        with pytest.raises(ValueError):
            plot_track_layout_from_dict(data)


@pytest.mark.parametrize(
    "path,value",
    [
        (("revision",), 1),
        (("revision",), "01"),
        (("revision",), "1\n"),
        (("revision",), "١"),
        (("revision",), "9223372036854775808"),
        (("kind",), "layout.panel.plot_tracks.v2"),
        (("columns",), ForeignList()),
        (("region",), ForeignDict()),
        (("region", "left"), Hostile()),
        (("columns", 0, "kind"), Hostile()),
        (("columns", 0, "value"), Hostile()),
        (("cells", 0, "row_start"), True),
        (("cells", 0, "source_id"), ForeignString("source")),
    ],
)
def test_wire_adversaries_before_hooks(path, value):
    data = plot_track_layout_to_dict(intent())
    node = data
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises((TypeError, ValueError)):
        plot_track_layout_from_dict(data)
    with pytest.raises(TypeError):
        plot_track_layout_from_dict(ForeignDict(data))


@pytest.mark.parametrize("part", ["layout", "request", "measurements", "frame", "region", "box"])
def test_restored_uninitialized_and_corrupted_records_are_revalidated(part):
    req = request()
    measured = measures(req)
    frame = resolve_track_frame(req, measured)
    obj = {
        "layout": req.layout,
        "request": req,
        "measurements": measured,
        "frame": frame,
        "region": req.layout.region,
        "box": frame.panels[0].plot_px,
    }[part]
    if part == "region":
        object.__setattr__(obj, "left", Hostile())
    elif part == "box":
        object.__setattr__(obj, "left", Hostile())
    else:
        first = fields(obj)[0].name
        object.__setattr__(obj, first, Hostile())
    if part in ("layout", "request", "region"):
        with pytest.raises((TypeError, ValueError)):
            resolve_track_plots(req)
    with pytest.raises((TypeError, ValueError)):
        validate_track_frame(req, frame)
    with pytest.raises((TypeError, ValueError)):
        hash(frame)
    raw = object.__new__(TrackV1)
    with pytest.raises(TypeError, match="uninitialized"):
        hash(raw)


def test_frame_recomputes_order_boxes_matrix_measurements_and_entire_request():
    req = request()
    measured = measures(req)
    frame = resolve_track_frame(req, measured)
    with pytest.raises(ValueError, match="recomputed"):
        replace(frame, panels=tuple(reversed(frame.panels)))
    panel = frame.panels[0]
    wrong = replace(panel, data_to_logical=(100, 0, 61, 0, -150, 540, 0, 0, 1))
    with pytest.raises(ValueError, match="recomputed"):
        replace(frame, panels=(wrong, *frame.panels[1:]))
    with pytest.raises(ValueError, match="cell order"):
        replace(measured, reserves=tuple(reversed(measured.reserves)))
    changed = replace(req, generation=req.generation + 1)
    with pytest.raises(ValueError, match="request"):
        resolve_track_frame(changed, measured)
    with pytest.raises(ValueError, match="request"):
        validate_track_frame(changed, frame)
    for round_index in (0, 9):
        with pytest.raises(ValueError):
            replace(measured, round_index=round_index)
    for round_index in range(1, 9):
        assert (
            resolve_track_frame(req, replace(measured, round_index=round_index)).panels
            == frame.panels
        )


def test_scene_request_current_endpoints_cell_order_title_and_layout_revision_replacement():
    title = FigureTitleGuide("title", "A title", NormalizedRenderTargetRect(0, 0, 1, 0.05))
    old = track_scene(title=title)
    req = track_request_for_scene(
        old,
        target(),
        scene_revision=7,
        generation=9,
        view_revisions=tuple((f"view:{i}", i) for i in range(4)),
    )
    assert req.scene_revision == 7 and req.generation == 9
    assert tuple(v.panel_id for v in req.views) == tuple(c.panel_id for c in old.panel_layout.cells)
    assert req.title.guide_id == "title" and req.title.region is not title.rect
    before = color_scene_fingerprint(old)
    result = replace_plot_track_layout(old, intent(1, 1), expected_revision=0)
    assert (
        result.panel_layout.revision == 1
        and result.panels is old.panels
        and result.views2d is old.views2d
    )
    assert color_scene_fingerprint(old) == before
    for revision, expected in ((0, 0), (1, 1)):
        with pytest.raises(ValueError, match="stale"):
            replace_plot_track_layout(old, intent(1, revision), expected_revision=expected)
    changed = replace(
        intent(1, 1),
        cells=tuple(
            replace(c, source_id="changed") if i == 0 else c for i, c in enumerate(intent().cells)
        ),
    )
    with pytest.raises(ValueError, match="source"):
        replace_plot_track_layout(old, changed, expected_revision=0)
    with pytest.raises(ValueError):
        track_request_for_scene(
            old,
            target(),
            scene_revision=0,
            generation=0,
            view_revisions=tuple((f"view:{i}", i) for i in reversed(range(4))),
        )


def test_scene_profile_ownership_and_negotiation_legacy_paths_stay_closed():
    original = track_scene()
    for change in (
        {"panels": list(original.panels)},
        {"views2d": original.views2d[:-1]},
        {"views2d": (replace(original.views2d[0], panel_id="p3"), *original.views2d[1:])},
    ):
        with pytest.raises((TypeError, ValueError)):
            replace(original, **change)
    with pytest.raises(ValueError):
        replace(
            original,
            figure_title_guides=(
                FigureTitleGuide("layout:A", "Title", NormalizedRenderTargetRect(0, 0, 1, 0.05)),
            ),
        )
    caps = CapabilitySnapshot(
        "test", ("1",), (TransportKind.INPROC,), extensions=(LAYOUT_PLOT_TRACKS_CAPABILITY,)
    )
    require_plot_track_support(original, caps)
    for evidence in (
        None,
        replace(caps, extensions=()),
        replace(caps, extensions=(LAYOUT_PLOT_TRACKS_CAPABILITY,) * 2),
    ):
        with pytest.raises((TypeError, ValueError), match="GSP_LAYOUT_PLOT_TRACKS_UNSUPPORTED"):
            require_plot_track_support(original, evidence)
    with pytest.raises(TypeError, match="Explicit"):
        resolve_panel_layout_intent(original.panel_layout, None)
    for fn in (
        lambda: prepare_retained_2d_update(original, original),
        lambda: prepare_visual_replacements(original, ()),
        lambda: prepare_color_scene_update(
            original, original, expected_revision=0, current_revision=0
        ),
    ):
        with pytest.raises(ValueError, match="not enabled"):
            fn()
    legacy = Scene(
        "scene", (Panel("p"),), full_target_panel_layout("p"), views2d=(View2D("view", "p"),)
    )
    require_plot_track_support(legacy, None)
    with pytest.raises((TypeError, ValueError)):
        replace_plot_track_layout(legacy, intent(1, 1), expected_revision=0)


def test_legacy_initial_frame_and_generic_refresh_reject_before_preparer():
    from gsp.frames import initial_frame_layout, FrameCoordinator
    from gsp.protocol import CanvasSize

    size = CanvasSize.reference_px(600, 600)
    original = track_scene()
    with pytest.raises(TypeError, match="Explicit"):
        initial_frame_layout(original, size.resolve())
    # The current-state callback is mandatory; the backend preparer must not run.
    legacy = Scene(
        "legacy", (Panel("p"),), full_target_panel_layout("p"), views2d=(View2D("v", "p"),)
    )
    layout = initial_frame_layout(legacy, size.resolve())
    calls = []
    coordinator = FrameCoordinator(
        current=lambda: (original, 0, layout),
        resolve=lambda size: size.resolve(),
        apply=lambda *args: calls.append("apply"),
        accept=lambda scene: 1,
        hold=lambda: None,
        pause=lambda: None,
        resume=lambda: None,
    )
    subscription = coordinator.subscribe(lambda *args: calls.append("prepare"))
    with pytest.raises(ValueError, match="not enabled"):
        coordinator.refresh(expected_revision=0, source_generation=0)
    assert calls == []
    subscription.close()


def test_measurement_bounds_lost_reserves_and_gap_collision_are_refused():
    req = request()
    with pytest.raises(ValueError):
        resolve_track_frame(req, measures(req, (1000, 0, 0, 0)))
    with pytest.raises(ValueError, match="collision"):
        resolve_track_frame(req, measures(req, (0, 0, 60, 0)))
    # Plot boundaries survive, but a positive 1px reserve disappears at half scale.
    reduced = replace(req, target=target(600, 600, 100, (0, 0, 300, 300)))
    with pytest.raises(ValueError, match="reserve"):
        resolve_track_frame(reduced, measures(reduced, (0.1, 0, 0, 0)))
    for value in (-1, float("nan"), 2**31):
        with pytest.raises(ValueError):
            TrackReserveV1("p", value, 0, 0, 0)


def test_region_and_target_boundaries_reject_collapsed_or_noncanonical_restoration():
    for viewport in ((0, 0, 601, 600), (0.5, 0, 600, 600)):
        with pytest.raises(ValueError):
            TrackTargetV1(600, 600, 100, 600, 600, box(viewport))
    for width in (True, 0, 2**31):
        with pytest.raises((TypeError, ValueError)):
            target(width=width)
    corrupt = NormalizedRenderTargetRect(0, 0, 1, 1)
    object.__setattr__(corrupt, "left", 1.0)
    object.__setattr__(corrupt, "width", math.ulp(1.0) / 4)
    with pytest.raises(ValueError, match="collapsed"):
        replace(intent(), region=corrupt)
    good = intent()
    object.__setattr__(good.columns[0], "value", 72)  # stored scalars must be normalized floats
    with pytest.raises(TypeError):
        plot_track_layout_to_dict(good)
    with pytest.raises(TypeError):
        good == object()


def test_capacity_limits_and_no_implicit_source_ordinals():
    weights = tuple(TrackV1(TrackKind.WEIGHT, 1) for _ in range(32))
    layout = PlotTrackLayoutV1(
        "layout",
        0,
        NormalizedRenderTargetRect(0, 0, 1, 1),
        weights,
        weights,
        tuple(TrackCellV1(f"p{i}", 0, 1, i, i + 1, f"axes:{i}") for i in range(31)),
    )
    assert len(resolve_track_plots(request(layout, target(320, 320, None)))) == 31
    with pytest.raises(ValueError):
        replace(layout, cells=layout.cells + (TrackCellV1("p31", 0, 1, 31, 32, "axes:31"),))
    with pytest.raises(TypeError):
        TrackCellV1("p", 0, 1, 0, 1)
    with pytest.raises(ValueError, match="overflow"):
        huge = replace(intent(), columns=(TrackV1(TrackKind.FIXED_PT, 1e308),) * 4)
        resolve_track_plots(request(huge))


def test_restored_scene_and_capability_records_revalidate_before_hooks_and_hash():
    original = track_scene()

    class ForeignPanel(Panel):
        def __getattribute__(self, name):
            raise AssertionError("foreign panel attribute hook")

    with pytest.raises(TypeError):
        replace(original, panels=(object.__new__(ForeignPanel),))
    with pytest.raises(TypeError):
        track_request_for_scene(
            object.__new__(Scene), target(), scene_revision=0, generation=0, view_revisions=()
        )
    layout = replace(original.panel_layout)
    object.__setattr__(layout, "revision", Hostile())
    restored = replace(original)
    object.__setattr__(restored, "panel_layout", layout)
    with pytest.raises(TypeError):
        color_scene_fingerprint(restored)
    caps = CapabilitySnapshot(
        "test", ("1",), (TransportKind.INPROC,), extensions=(LAYOUT_PLOT_TRACKS_CAPABILITY,)
    )
    object.__setattr__(caps, "extensions", ForeignList())
    with pytest.raises(TypeError, match="GSP_LAYOUT_PLOT_TRACKS_UNSUPPORTED"):
        require_plot_track_support(original, caps)
