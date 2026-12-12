"""ARCH-AXES-2 stage 5 in the Matplotlib reference adapter.

Twin-bound DATA positions are drawn in primary-domain values (new arrays), extra guides are
Matplotlib secondary axes with GSP-resolved ticks, picks report twin units and navigation moves
every twin by the shared F6 rule.
"""

from __future__ import annotations

from dataclasses import replace
import io
import math

import numpy as np
import pytest
from gsp.backends import SessionRequest
from gsp.protocol import (
    AXES2_CAPABILITIES,
    LINEAR_SCALE,
    Axes2DiagnosticCode,
    AxisConverter,
    AxisSide,
    ConverterStep,
    LogicalPixelRect,
    QueryCoordinateSpace,
    QueryPayload,
    QueryRequest,
    QueryScope,
    navigate_axis_domains,
    pan_view2d,
)
from gsp_matplotlib._axes2 import axes2_plan
from gsp_matplotlib.session import MatplotlibSession

from conformance.axes2_support import (
    PRIMARY_POINTS,
    TWIN_POINTS,
    TWIN_RANGE,
    X_RANGE,
    Y_RANGE,
    axes2_guides,
    axes2_scene,
    axes2_view,
    twin_domain,
)


def _image(png: bytes) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))


def _oracle(plot, points, *, x_range=X_RANGE, y_range=Y_RANGE, log=False):
    x = plot.x + plot.width * (points[:, 0] - x_range[0]) / (x_range[1] - x_range[0])
    if log:
        lo, hi = (math.log10(v) for v in y_range)
        fy = (np.log10(points[:, 1]) - lo) / (hi - lo)
    else:
        fy = (points[:, 1] - y_range[0]) / (y_range[1] - y_range[0])
    return list(zip(x, plot.y + plot.height * (1.0 - fy)))


def _centroid(image, centre, channel, radius=14):
    x0, y0 = int(centre[0]) - radius, int(centre[1]) - radius
    win = image[y0 : y0 + 2 * radius + 1, x0 : x0 + 2 * radius + 1, :3].astype(float)
    other = np.max(np.delete(win, channel, axis=2), axis=2)
    mask = (win[:, :, channel] - other) > 100
    if not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    return (x0 + float(xs.mean()) + 0.5, y0 + float(ys.mean()) + 0.5)


def _plot(result):
    return result.layout_snapshot.only_panel().plot_rect_px


def test_reference_advertises_every_axes2_capability():
    with MatplotlibSession(request=SessionRequest()) as session:
        assert session.capabilities.layout_capability.view2d_axes == AXES2_CAPABILITIES


def test_twin_markers_land_on_the_oracle_and_producer_arrays_stay_untouched():
    scene = axes2_scene()
    twin_visual = scene.visuals[1]
    before = twin_visual.positions.copy()
    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(scene)
        image = _image(session.capture())
        plot = _plot(result)
    assert np.array_equal(twin_visual.positions, before)
    for points, channel, log, y_range in (
        (PRIMARY_POINTS, 0, False, Y_RANGE),
        (TWIN_POINTS, 1, True, TWIN_RANGE),
    ):
        for centre in _oracle(plot, points, y_range=y_range, log=log):
            found = _centroid(image, centre, channel)
            assert found is not None
            # Matplotlib snaps markers to whole pixels.
            assert math.hypot(found[0] - centre[0], found[1] - centre[1]) < 1.0


def test_extra_guides_are_secondary_axes_with_gsp_ticks():
    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(axes2_scene())
        plan = axes2_plan(result.axes)
        twin = plan.secondary_axes["guide:y2"]
        secondary = plan.secondary_axes["guide:x2"]
        assert list(twin.get_yticks()) == [1.0, 10.0, 100.0, 1000.0, 10000.0]
        assert twin.yaxis.get_label_position() == "right"
        assert twin.get_ylabel() == "pressure"
        assert secondary.xaxis.get_label_position() == "top"
        ticks = secondary.get_xticks()
        assert ticks[0] == 0.0 and ticks[-1] <= 2 * math.pi
        # Each radian tick sits at the parent value inverse(t) (degrees).
        parent = result.axes.transData.transform([[math.degrees(1.0), 0.0]])[0][0]
        child = secondary.transData.transform([[1.0, 0.0]])[0][0]
        assert child == pytest.approx(parent, abs=1e-6)
        # Layout boxes of extra guides come from their own axes (right of the plot).
        boxes = [
            box
            for box in result.layout_snapshot.only_panel().guide_boxes
            if box.guide_id == "guide:y2" and box.kind == "tick_label"
        ]
        plot = _plot(result)
        assert boxes and all(box.rect_px.x >= plot.x + plot.width for box in boxes)


def test_primary_guides_take_the_top_and_right_sides():
    scene = axes2_scene(domain=False, secondary=False, x_side=AxisSide.TOP, y_side=AxisSide.RIGHT)
    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(scene)
        axes = result.axes
        assert axes.xaxis.get_ticks_position() == "top"
        assert axes.xaxis.get_label_position() == "top"
        assert axes.yaxis.get_ticks_position() == "right"
        assert axes.yaxis.get_label_position() == "right"


def test_queries_report_twin_units_on_twin_visuals():
    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(axes2_scene(point_size_px=24.0))
        plot = _plot(result)
        cases = (
            (
                "visual:twin",
                TWIN_POINTS[1],
                _oracle(plot, TWIN_POINTS, y_range=TWIN_RANGE, log=True),
            ),
            ("visual:primary", PRIMARY_POINTS[1], _oracle(plot, PRIMARY_POINTS)),
        )
        for visual_id, data, centres in cases:
            x, y = centres[1]
            hit = session.query(
                QueryRequest(
                    id=f"query:{visual_id}",
                    panel_id="panel:main",
                    coordinate=(float(x), float(y)),
                    coordinate_space=QueryCoordinateSpace.PANEL,
                    scope=QueryScope.DATA,
                    requested_payload=(QueryPayload.IDENTITY,),
                )
            )
            assert hit.hit and hit.visual_id == visual_id
            assert hit.data_coordinate == pytest.approx(tuple(data), rel=1e-9)


def test_navigation_moves_twin_ticks_by_the_shared_rule():
    scene = axes2_scene()
    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(scene)
        plot = _plot(result)
        view = scene.views2d[0]
        panned = pan_view2d(
            view, LogicalPixelRect(plot.x, plot.y, plot.width, plot.height), 64.0, -48.0
        )
        session._view2d_bindings[result.axes].apply_canonical_view(panned)
        (expected,) = navigate_axis_domains(view, panned, scene.axis_domains)
        twin = axes2_plan(result.axes).secondary_axes["guide:y2"]
        lo, hi = sorted(expected.range)
        ticks = twin.get_yticks()
        assert all(lo <= t <= hi for t in ticks) and 1.0 not in ticks
        # The twin axis limits are the navigated twin range.
        assert twin.get_ylim() == pytest.approx(expected.range, rel=1e-9)
        image = _image(session.capture())
        for centre in _oracle(
            plot, TWIN_POINTS, x_range=panned.x_range, y_range=expected.range, log=True
        ):
            if plot.x < centre[0] < plot.x + plot.width:
                found = _centroid(image, centre, 1)
                assert found is not None
                assert math.hypot(found[0] - centre[0], found[1] - centre[1]) < 1.0


def _secondary_ticks_px(result, secondary):
    """Display x of each drawn secondary tick, with its label text."""
    secondary.figure.canvas.draw()
    out = []
    for tick in secondary.xaxis.get_major_ticks():
        if tick.get_visible() and tick.label2.get_text():
            out.append((float(result.axes.transData.transform((tick.get_loc(), 0.0))[0]), tick))
    return out


@pytest.mark.parametrize(
    ("converter", "x_range", "singular"),
    [
        (AxisConverter((ConverterStep.reciprocal(1.0),)), (-2.0, 8.0), 0.0),
        (AxisConverter((ConverterStep.log10(),)), (0.0, 100.0), 0.0),
    ],
    ids=["reciprocal_across_zero", "log10_from_zero"],
)
def test_partially_undefined_secondary_keeps_spine_label_and_valid_ticks(
    converter, x_range, singular
):
    from gsp.protocol import CONVERTER_SINGULAR_EXCLUSION_PX

    view = axes2_view(x_range=x_range)
    scene = axes2_scene(
        view=view,
        domain=False,
        secondary_converter=converter,
        primary_points=np.array([[1.0, 5.0]]),
    )
    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(scene)
        plan = axes2_plan(result.axes)
        secondary = plan.secondary_axes["guide:x2"]
        assert secondary.get_visible()
        assert secondary.spines["top"].get_visible()
        assert secondary.get_xlabel() == "radians"
        ticks = _secondary_ticks_px(result, secondary)
        assert len(ticks) >= 2
        zero_px = float(result.axes.transData.transform((singular, 0.0))[0])
        scale = secondary.figure.dpi / 100.0  # reference_px canvases at 100 dpi
        for px, tick in ticks:
            # Never near the singular parent value; only the widest valid piece (the
            # positive side in both cases) is ticked, like native Datoviz (AX2-04).
            assert abs(px - zero_px) >= CONVERTER_SINGULAR_EXCLUSION_PX * scale - 0.5
            assert tick.get_loc() > singular
            # Labels read back as their tick values (no label-precision allowance).
            text = tick.label2.get_text().replace("\u2212", "-")
            expected = float(converter.forward(np.array([tick.get_loc()]))[0])
            assert abs(float(text) - expected) <= 1e-9 * max(1.0, abs(expected))
        diagnostics = [
            item
            for item in session.diagnostics
            if item.startswith(Axes2DiagnosticCode.CONVERTER_UNDEFINED_RANGE.value)
        ]
        assert len(diagnostics) == 1 and "spine and label stay" in diagnostics[0]
        session.capture()
        # Navigating to a defined range switches back to converter ticks; no new diagnostic.
        moved = replace(scene.views2d[0], x_range=(10.0, 100.0))
        session._view2d_bindings[result.axes].apply_canonical_view(moved)
        secondary = plan.secondary_axes["guide:x2"]
        ticks = secondary.get_xticks()
        low, high = sorted(float(v) for v in converter.forward(np.array([10.0, 100.0])))
        assert len(ticks) and all(low - 1e-12 <= t <= high + 1e-12 for t in ticks)
        session.capture()
        # And back across the singularity: one more diagnostic (one per transition).
        session._view2d_bindings[result.axes].apply_canonical_view(scene.views2d[0])
        session.capture()
        assert (
            sum(
                item.startswith(Axes2DiagnosticCode.CONVERTER_UNDEFINED_RANGE.value)
                for item in plan.diagnostics
            )
            == 2
        )


def test_partial_secondary_ticks_only_the_widest_piece_or_none():
    """Native AX2-04 matching policy: 1/x over [-8, 1] ticks the negative side only; log10
    over negatives keeps spine and label with no ticks."""
    recip = AxisConverter((ConverterStep.reciprocal(1.0),))
    log = AxisConverter((ConverterStep.log10(),))
    with MatplotlibSession(request=SessionRequest()) as session:
        for converter, x_range, side in ((recip, (-8.0, 1.0), -1.0), (log, (-5.0, -1.0), 0.0)):
            scene = axes2_scene(
                view=axes2_view(x_range=x_range),
                domain=False,
                secondary_converter=converter,
                primary_points=np.array([[-1.5, 5.0]]),
            )
            result = session.render(scene)
            secondary = axes2_plan(result.axes).secondary_axes["guide:x2"]
            assert secondary.get_visible() and secondary.spines["top"].get_visible()
            assert secondary.get_xlabel() == "radians"
            locs = [float(t) for t in secondary.get_xticks()]
            if side:
                assert len(locs) >= 2 and all(loc < 0.0 for loc in locs)
            else:
                assert locs == []


def test_secondary_over_a_log_parent_has_decade_ticks():
    """Native AX2-02 matching policy: automatic secondary ticks over a log parent are
    base-10 log ticks (Matplotlib's secondary_axis), not linear ticks."""
    from conformance.axes2_support import LOG_PARENT_DECADES, log_parent_secondary_scene

    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(log_parent_secondary_scene())
        secondary = axes2_plan(result.axes).secondary_axes["guide:x2"]
        lo, hi = sorted(secondary.get_xlim())
        shown = [float(t) for t in secondary.get_xticks() if lo <= t <= hi]
        assert shown == pytest.approx(list(LOG_PARENT_DECADES))
        result.figure.canvas.draw()
        labels = [t.get_text() for t in secondary.get_xticklabels() if t.get_text()]
        assert len(labels) == len(LOG_PARENT_DECADES)


def test_reference_refuses_unrealized_fields_by_name():
    from gsp.protocol import MinorTickSpec, TickSpec

    view = axes2_view()
    twin = twin_domain(view, scale=LINEAR_SCALE, range=(0.0, 100.0))
    minor = tuple(
        replace(g, tick_spec=TickSpec(minor=MinorTickSpec.auto_linear()))
        if g.id == "guide:y2"
        else g
        for g in axes2_guides(view, twin, secondary=False)
    )
    with MatplotlibSession(request=SessionRequest()) as session:
        # Extra-guide grids are drawn (test_matplotlib_axes2_grid); minor ticks stay refused.
        with pytest.raises(ValueError, match="GSP_AXES2_FIELD_UNSUPPORTED: minor ticks"):
            session.render(axes2_scene(view=view, domain=twin, guides=minor))
        plain = axes2_scene(domain=False, secondary=False)
        result = session.render(plain)
        snapshot = result.layout_snapshot
        with pytest.raises(ValueError, match="GSP_AXES2_FIELD_UNSUPPORTED.*consumed"):
            session.render(axes2_scene(), layout_snapshot=snapshot)


def test_twin_bound_data_text_is_placed_in_twin_units():
    """Producer contract: DATA text binds to a twin through its attachment, never pre-mapped."""
    from gsp.protocol import CoordinateSpace, TextVisual, VisualAttachment, domain_to_primary

    scene = axes2_scene(secondary=False)
    text = TextVisual(
        id="visual:label",
        positions=np.array([[270.0, 100.0]]),
        texts=("p=100",),
        coordinate_space=CoordinateSpace.DATA,
    )
    scene = replace(
        scene,
        visuals=(*scene.visuals, text),
        attachments=(
            *scene.attachments,
            VisualAttachment("visual:label", "panel:main", "view:axes2", y_domain_id="domain:y2"),
        ),
    )
    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(scene)
        (artist,) = [t for t in result.axes.texts if t.get_gid() == "visual:label"]
        expected = domain_to_primary(scene.views2d[0], scene.axis_domains[0], 100.0)
        assert artist.get_position() == pytest.approx((270.0, float(expected)))
        assert float(expected) == pytest.approx(5.0)
    assert text.positions[0, 1] == 100.0
