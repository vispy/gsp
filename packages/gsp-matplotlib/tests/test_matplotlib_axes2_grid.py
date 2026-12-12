"""Extra-axis grids in painter order (GSP-SCENE-037 with ARCH-AXES-2) in the reference.

Twin and secondary guides draw their major grid lines as host-axes lines at the converted
primary positions of their ticks, in the declared grid/data order. The oracle is the
independent painter model of ``conformance.axes2_grid_support``.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from gsp.backends import SessionRequest
from gsp.protocol import LogicalPixelRect, StrokeDash, navigate_axis_domains, pan_view2d
from gsp_matplotlib import _axes2
from gsp_matplotlib.session import MatplotlibSession

from conformance.axes2_grid_support import (
    OTHER_PANEL,
    PALETTE,
    VARIANTS,
    PlotRect,
    buried_free_grids,
    check_samples,
    classify,
    expected_samples,
    extra_line_mask,
    MINOR_EXPECTED,
    grid_scene,
    measured_line_offsets,
    minor_only_report,
    minor_only_scene,
)


def _plot(axes, height: int) -> PlotRect:
    box = axes.bbox
    return PlotRect(box.x0, height - box.y1, box.width, box.height)


def _render(scene):
    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(scene)
        result.figure.canvas.draw()
        image = np.asarray(result.figure.canvas.buffer_rgba())[..., :3].copy()
        return image, _plot(result.axes, image.shape[0])


def _assert_model(image, plot, variant, **model):
    samples = expected_samples(variant, plot, **model)
    assert check_samples(image, samples) == []
    # Every grid is on top somewhere unless the model buries it below all data.
    on_top = buried_free_grids(variant)
    assert {s.expected for s in samples if s.expected.startswith("guide:")} == on_top
    offsets = measured_line_offsets(image, plot, variant, **model)
    assert set(offsets) == on_top
    assert max((abs(v) for values in offsets.values() for v in values), default=0.0) < 1.0


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_reference_draws_extra_grids_in_the_declared_order(variant):
    image, plot = _render(grid_scene(variant))
    _assert_model(image, plot, variant)


def test_reference_extra_grids_follow_navigation_without_losing_their_place():
    scene = grid_scene("host_first")
    view = scene.views2d[0]
    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(scene)
        result.figure.canvas.draw()
        height = int(result.figure.canvas.get_width_height()[1])
        plot = _plot(result.axes, height)
        rect = LogicalPixelRect(plot.x, plot.y, plot.width, plot.height)
        for dx, dy in ((40.0, 0.0), (-30.0, 25.0), (0.0, 0.0)):
            panned = pan_view2d(view, rect, dx, dy)
            session._view2d_bindings[result.axes].apply_canonical_view(panned)
            (twin,) = navigate_axis_domains(view, panned, scene.axis_domains)
            result.figure.canvas.draw()
            image = np.asarray(result.figure.canvas.buffer_rgba())[..., :3].copy()
            samples = expected_samples("host_first", plot, view=panned, twin_range=twin.range)
            assert check_samples(image, samples) == []
            assert {"guide:y2", "guide:x", "guide:y"} <= {s.expected for s in samples}


def test_reference_host_grid_and_other_panel_are_unchanged_by_extra_grids():
    on, plot = _render(grid_scene("tie", other_panel=True))
    off, _ = _render(grid_scene("tie", other_panel=True, extra_grids=False))
    mask = extra_line_mask(on.shape[:2], plot)
    assert (on != off).any(axis=2)[mask].any()  # the extra lines are drawn
    assert np.array_equal(on[~mask], off[~mask])  # nothing else moves
    samples = expected_samples("tie", plot, extra_grids=False)
    assert check_samples(off, samples) == []


def test_reference_hidden_extra_guide_draws_no_grid():
    scene = grid_scene("tie")
    guides = tuple(
        replace(g, visible=False) if g.id == "guide:y2" else g for g in scene.axis_guides
    )
    image, plot = _render(replace(scene, axis_guides=guides))
    samples = [s for s in expected_samples("tie", plot) if s.expected == "guide:y2"]
    assert samples and all(classify(image[int(s.y), int(s.x)]) != "guide:y2" for s in samples)


def test_reference_dashed_extra_grid_keeps_its_gaps():
    scene = grid_scene("tie")
    dash = StrokeDash((8.0, 8.0))
    guides = tuple(
        replace(g, style=replace(g.style, grid_dash=dash)) if g.id == "guide:y2" else g
        for g in scene.axis_guides
    )
    image, plot = _render(replace(scene, axis_guides=guides))
    row = int(round(plot.y + (1.0 - 1.0 / 3.0) * plot.height))  # twin value 10
    names = [classify(image[row, x]) for x in range(int(plot.x) + 70, int(plot.x) + 230)]
    magenta, blue = names.count("guide:y2"), names.count("host:bar")
    assert magenta > 40 and blue > 40  # dashes with gaps over the host bar


def _naive_secondary_grid(axes, plan, guide, view, primary):
    # The tempting wrong realization: switch on the secondary axes' own grid bit.
    sec = plan.secondary_axes.get(guide.id)
    if sec is not None:
        sec.grid(guide.grid_visible)


@pytest.mark.parametrize(
    "mutation",
    [
        ("_update_extra_grid", lambda *args: None),  # grid ignored
        ("_update_extra_grid", _naive_secondary_grid),  # ignored grid bit
        ("_extra_grid_zorder", lambda plan, guide: (guide.grid_z_order or 0) - 0.5),  # band
    ],
    ids=["ignored", "secondary_grid_bit", "wrong_band"],
)
def test_reference_oracle_rejects_wrong_realizations(monkeypatch, mutation):
    name, replacement = mutation
    monkeypatch.setattr(_axes2, name, replacement)
    failures = 0
    for variant in ("host_first", "twin_first", "cuts"):
        image, plot = _render(grid_scene(variant))
        failures += len(check_samples(image, expected_samples(variant, plot)))
    assert failures > 0


def test_palette_colours_are_distinct():
    colours = list(PALETTE.values())
    assert len(set(colours)) == len(colours)
    assert OTHER_PANEL != "panel:grid"


@pytest.mark.parametrize("cut", [None, 0, 1], ids=["null", "cut0", "cut1"])
def test_reference_primary_minor_only_grid_takes_its_cut(cut):
    """A minor grid drawn without the major grid shares the guide's grid_z_order."""
    image, plot = _render(minor_only_scene(cut))
    report = minor_only_report(image, plot)
    low, high = MINOR_EXPECTED[cut]
    assert report["low"] == [low] * 4 and report["high"] == [high] * 4
    assert bool(report["offsets"]) == (cut is not None)  # a null grid is buried
    assert max((abs(v) for v in report["offsets"]), default=0.0) < 1.0
