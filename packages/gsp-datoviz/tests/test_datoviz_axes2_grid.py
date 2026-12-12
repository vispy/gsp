"""Extra-axis grids in painter order (GSP-SCENE-037 with ARCH-AXES-2) on native Datoviz.

Twin and secondary guides switch on the grid of their own native ``DvzAxis`` (added with
``dvz_panel_add_axis``) and place it with ``dvz_axis_set_grid_paint`` at the band of the
panel's cuts. Native ranks extra-axis grid slots after the primaries in add order (SPEC 3.2
rule 3). The oracle is the independent painter model of ``conformance.axes2_grid_support``.
"""

from __future__ import annotations

import ctypes
from dataclasses import replace
import io
import os
from types import SimpleNamespace

import numpy as np
import pytest
from gsp.protocol import (
    AXES2_CAPABILITIES,
    LogicalPixelRect,
    StrokeDash,
    navigate_axis_domains,
    pan_view2d,
)
from gsp_datoviz import _axes2, session as session_module
from gsp_datoviz._grid_order import panel_grid_cuts, require_grid_orders
from gsp_datoviz._state import DatovizV04Unsupported

from conformance.axes2_grid_support import (
    PANEL,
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

native = pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="native Datoviz capture runs in the GPU qualification lane",
)


# ---------------------------------------------------------------------------------------------
# GPU-free: refusals, cuts and old runtimes
# ---------------------------------------------------------------------------------------------


def test_extra_guide_grids_pass_preflight_and_minor_ticks_stay_refused():
    scene = grid_scene("host_first")
    _axes2.refuse_unrealized_axes2(scene, AXES2_CAPABILITIES, consumed_layout=False)
    # A runtime without dvz_axis_set_grid cannot draw them: refused by name, never dropped.
    with pytest.raises(DatovizV04Unsupported, match="grid lines of extra axis guide"):
        _axes2.refuse_unrealized_axes2(
            scene, AXES2_CAPABILITIES, consumed_layout=False, dvz=SimpleNamespace()
        )


def test_cuts_include_extra_guides():
    assert panel_grid_cuts(grid_scene("host_first"), PANEL) == (0, 1)
    assert panel_grid_cuts(grid_scene("cuts"), PANEL) == (-3, 1, 2, 4)
    assert panel_grid_cuts(grid_scene("null"), PANEL) == ()
    assert panel_grid_cuts(grid_scene("cuts", extra_grids=False), PANEL) == (-3, 2)


def test_old_runtime_refuses_a_placed_extra_grid_and_keeps_null_ones():
    old = SimpleNamespace()  # no dvz_axis_set_grid_paint: the pre-GRID-ORDER runtime
    require_grid_orders(old, grid_scene("null"))
    scene = grid_scene("null")
    placed = tuple(
        replace(g, grid_z_order=0) if g.id == "guide:x2" else g for g in scene.axis_guides
    )
    with pytest.raises(DatovizV04Unsupported, match="GSP_VIEW2D_GRID_ORDER_UNSUPPORTED"):
        require_grid_orders(old, replace(scene, axis_guides=placed))

    below = tuple(
        replace(g, grid_z_order=-100) if g.id == "guide:x2" else g for g in scene.axis_guides
    )
    diagnostics = require_grid_orders(old, replace(scene, axis_guides=below))
    assert len(diagnostics) == 1
    assert "guide:x2" in diagnostics[0]
    assert "grid_order_equivalent_below" in diagnostics[0]


# ---------------------------------------------------------------------------------------------
# Native captures
# ---------------------------------------------------------------------------------------------


def _session():
    import datoviz
    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession

    if _axes2.datoviz_axes2_diagnostics(datoviz):
        pytest.skip("Datoviz runtime is not AXES-2 qualified")
    from gsp_datoviz._grid_order import grid_order_ready

    if not grid_order_ready(datoviz):
        pytest.skip("Datoviz runtime predates dvz_axis_set_grid_paint")
    return DatovizSession(request=SessionRequest())


def _capture(renderer):
    from gsp_datoviz._fixed_aspect import native_plot_rect
    from PIL import Image

    png = bytes(renderer.capture_png_bytes())
    rect = native_plot_rect(renderer.dvz, renderer.panel)
    image = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    return image, PlotRect(rect.x, rect.y, rect.width, rect.height), png


def _render(scene, shots=None, name=None):
    session = _session()
    try:
        renderer = session.render(scene)
        renderer.activate_panel(PANEL)
        image, plot, png = _capture(renderer)
    finally:
        session.close()
    if shots is not None and name is not None:
        shots(name, png)
    return image, plot


@pytest.fixture
def grid_shots():
    """Save captures to ``GSP_AXES2_SHOTS_DIR`` when set (qualification evidence)."""
    root = os.environ.get("GSP_AXES2_SHOTS_DIR")

    def save(name: str, png: bytes) -> None:
        if root:
            os.makedirs(root, exist_ok=True)
            with open(os.path.join(root, f"grid_{name}.png"), "wb") as handle:
                handle.write(png)

    return save


def _assert_model(image, plot, variant, **model):
    samples = expected_samples(variant, plot, **model)
    assert check_samples(image, samples) == []
    on_top = buried_free_grids(variant)
    assert {s.expected for s in samples if s.expected.startswith("guide:")} == on_top
    offsets = measured_line_offsets(image, plot, variant, **model)
    assert set(offsets) == on_top
    assert max((abs(v) for values in offsets.values() for v in values), default=0.0) < 1.0


@native
@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_native_extra_grids_draw_in_the_declared_order(variant, grid_shots):
    image, plot = _render(grid_scene(variant), grid_shots, variant)
    _assert_model(image, plot, variant)


@native
def test_native_extra_grids_are_placed_on_their_own_axis_handles():
    import datoviz

    session = _session()
    try:
        renderer = session.render(grid_scene("cuts"))
        state = renderer.axes2_panels[PANEL]
        cuts = panel_grid_cuts(grid_scene("cuts"), PANEL)
        for extra in state.extras:
            paint = datoviz.DvzGridPaintState()
            assert datoviz.dvz_axis_grid_paint_state(extra.axis, ctypes.byref(paint))
            assert paint.effective
            assert paint.requested.z_layer == cuts.index(extra.guide.grid_z_order)
        for dim, guide_id in ((datoviz.DVZ_DIM_X, "guide:x"), (datoviz.DVZ_DIM_Y, "guide:y")):
            primary = datoviz.dvz_panel_axis(renderer.panel, dim)
            guide = next(g for g in grid_scene("cuts").axis_guides if g.id == guide_id)
            paint = datoviz.DvzGridPaintState()
            assert datoviz.dvz_axis_grid_paint_state(primary, ctypes.byref(paint))
            assert paint.effective and paint.requested.z_layer == cuts.index(guide.grid_z_order)
    finally:
        session.close()


@native
def test_native_extra_grids_follow_navigation_without_losing_their_place(grid_shots):
    scene = grid_scene("host_first")
    view = scene.views2d[0]
    session = _session()
    try:
        renderer = session.render(scene)
        _, plot, _ = _capture(renderer)
        rect = LogicalPixelRect(plot.x, plot.y, plot.width, plot.height)
        for step, (dx, dy) in enumerate(((40.0, 0.0), (-30.0, 25.0), (0.0, 0.0))):
            panned = pan_view2d(view, rect, dx, dy)
            renderer.apply_retained_view2d_navigation(panned)
            (twin,) = navigate_axis_domains(view, panned, scene.axis_domains)
            image, plot_now, png = _capture(renderer)
            grid_shots(f"pan_{step}", png)
            assert plot_now == plot
            samples = expected_samples("host_first", plot, view=panned, twin_range=twin.range)
            assert check_samples(image, samples) == []
            assert {"guide:y2", "guide:x", "guide:y"} <= {s.expected for s in samples}
    finally:
        session.close()


@native
def test_native_host_grid_and_other_panel_are_unchanged_by_extra_grids(grid_shots):
    on, plot = _render(grid_scene("tie", other_panel=True), grid_shots, "toggle_on")
    off, plot_off = _render(
        grid_scene("tie", other_panel=True, extra_grids=False), grid_shots, "toggle_off"
    )
    assert plot == plot_off
    mask = extra_line_mask(on.shape[:2], plot)
    assert (on != off).any(axis=2)[mask].any()  # the extra lines are drawn
    assert np.array_equal(on[~mask], off[~mask])  # nothing else moves, other panel included
    assert check_samples(off, expected_samples("tie", plot, extra_grids=False)) == []


@native
def test_native_hidden_extra_guide_draws_no_grid():
    scene = grid_scene("tie")
    guides = tuple(
        replace(g, visible=False) if g.id == "guide:y2" else g for g in scene.axis_guides
    )
    image, plot = _render(replace(scene, axis_guides=guides))
    samples = [s for s in expected_samples("tie", plot) if s.expected == "guide:y2"]
    assert samples and all(classify(image[int(s.y), int(s.x)]) != "guide:y2" for s in samples)


@native
def test_native_dashed_extra_grid_uses_the_gpu_grid_dash(grid_shots):
    scene = grid_scene("tie")
    dash = StrokeDash((8.0, 8.0))
    guides = tuple(
        replace(g, style=replace(g.style, grid_dash=dash)) if g.id == "guide:y2" else g
        for g in scene.axis_guides
    )
    image, plot = _render(replace(scene, axis_guides=guides), grid_shots, "dashed")
    row = int(round(plot.y + (1.0 - 1.0 / 3.0) * plot.height))  # twin value 10
    names = [classify(image[row, x]) for x in range(int(plot.x) + 70, int(plot.x) + 230)]
    magenta, blue = names.count("guide:y2"), names.count("host:bar")
    assert magenta > 40 and blue > 40  # dashes with gaps over the host bar


# Negative controls: each wrong lowering must fail the same oracle.


def _wrong_handle(monkeypatch):
    real = _axes2.apply_grid_paint
    renderers = []
    configure = session_module.configure_axes2_panel

    def capture(renderer, scene, panel_id):
        renderers.append(renderer)
        return configure(renderer, scene, panel_id)

    def primary_instead(dvz, axis, guide, cuts):
        dim = dvz.DVZ_DIM_X if guide.dimension.value == "x" else dvz.DVZ_DIM_Y
        real(dvz, dvz.dvz_panel_axis(renderers[-1].panel, dim), guide, cuts)

    monkeypatch.setattr(session_module, "configure_axes2_panel", capture)
    monkeypatch.setattr(_axes2, "apply_grid_paint", primary_instead)


def _wrong_band(monkeypatch):
    real = _axes2.apply_grid_paint

    def next_band(dvz, axis, guide, cuts):
        if guide.grid_visible and guide.grid_z_order is not None and len(cuts) > 1:
            i = cuts.index(guide.grid_z_order)
            guide = replace(guide, grid_z_order=cuts[i + 1 if i + 1 < len(cuts) else i - 1])
        real(dvz, axis, guide, cuts)

    monkeypatch.setattr(_axes2, "apply_grid_paint", next_band)


def _ignored_grid(monkeypatch):
    real = _axes2._update_extra_axis

    def no_grid(renderer, extra):
        real(renderer, extra)
        renderer.dvz.dvz_axis_set_grid(extra.axis, False)

    monkeypatch.setattr(_axes2, "_update_extra_axis", no_grid)


def _primary_only_cuts(monkeypatch):
    # The pre-change primary path: bands from the panel's primary x and y guides only.
    real = session_module.apply_grid_paint
    configure = session_module.DatovizSession._configure_guides
    scenes = []

    def keep_scene(renderer, scene, panel_id):
        scenes.append(scene)
        return configure(renderer, scene, panel_id)

    def primary_cuts(dvz, axis, guide, cuts):
        own = {
            g.grid_z_order
            for g in scenes[-1].axis_guides
            if g.id in ("guide:x", "guide:y") and g.grid_visible and g.grid_z_order is not None
        }
        real(dvz, axis, guide, tuple(sorted(own)))

    monkeypatch.setattr(
        session_module.DatovizSession, "_configure_guides", staticmethod(keep_scene)
    )
    monkeypatch.setattr(session_module, "apply_grid_paint", primary_cuts)


@native
@pytest.mark.parametrize(
    "mutation",
    [_wrong_handle, _wrong_band, _ignored_grid, _primary_only_cuts],
    ids=["primary_handle", "wrong_band", "ignored_grid", "primary_only_cuts"],
)
def test_native_oracle_rejects_wrong_lowerings(monkeypatch, mutation):
    mutation(monkeypatch)
    failures = 0
    for variant in ("host_first", "twin_first", "cuts"):
        try:
            image, plot = _render(grid_scene(variant))
        except DatovizV04Unsupported:
            failures += 1  # refused instead of drawn: also not the contract
            continue
        failures += len(check_samples(image, expected_samples(variant, plot)))
    assert failures > 0


@native
@pytest.mark.parametrize("cut", [None, 0, 1], ids=["null", "cut0", "cut1"])
def test_native_primary_minor_only_grid_takes_its_cut(cut, grid_shots):
    """A minor grid drawn without the major grid shares the guide's grid_z_order."""
    image, plot = _render(minor_only_scene(cut), grid_shots, f"minor_only_{cut}")
    report = minor_only_report(image, plot)
    low, high = MINOR_EXPECTED[cut]
    assert report["low"] == [low] * 4 and report["high"] == [high] * 4
    assert bool(report["offsets"]) == (cut is not None)  # a null grid is buried
    assert max((abs(v) for v in report["offsets"]), default=0.0) < 1.0
