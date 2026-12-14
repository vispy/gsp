"""Private capability-injected probes exercising the closed-rectangle selection lifecycle."""

import os
import math
from dataclasses import replace
from gsp.backends import SessionRequest
import gsp.protocol as gp
from gsp_datoviz.session import DatovizSession
from conformance.p038_support import single_panel_scene
import pytest
import numpy as np


pytestmark = pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1", reason="native leased query fixture"
)


def rectangle_scene(*, reverse=False, shift=0):
    corners = (
        np.array([[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75], [0.25, 0.25]]) + shift
    )
    visual = gp.PathVisual(
        "bars",
        np.concatenate([corners, corners]),
        (5, 5),
        np.array([[255, 0, 0, 128], [255, 0, 0, 128]], np.uint8),
        8.0,
        coordinate_space=gp.CoordinateSpace.DATA,
        coverage=gp.PathCoverage.SINGLE_PAINT_RECTANGLE,
        paint_operations=(gp.PathPaintOperation(0, 1, 1), gp.PathPaintOperation(1, 1, 2**63 - 1)),
    )
    limits = (float(shift), float(shift + 1))
    view = gp.View2D("view", "panel", x_range=limits[::-1] if reverse else limits, y_range=limits)
    return single_panel_scene(
        id="scene",
        view2d=view,
        visuals=(visual,),
        canvas_size=gp.CanvasSize.reference_px(300, 200, reference_dpi=96),
    )


def consumed(scene, scale):
    target = gp.RenderTarget(300, 200, scale, 96 * scale)
    (panel,) = gp.resolve_panel_layout_intent(scene.panel_layout, target)
    return gp.ResolvedLayoutSnapshot(
        "layout",
        target,
        (replace(panel, view_id="view", plot_rect_px=gp.LogicalPixelRect(30, 20, 240, 160)),),
    )


@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("reverse", [False, True])
def test_query(scale, reverse):
    s = rectangle_scene(reverse=reverse)
    layout = consumed(s, scale)
    with DatovizSession(request=SessionRequest()) as session:
        assert "query.pathvisual.single_paint.rectangle.v1" not in session.capabilities.extensions
        qualified = gp.path_rectangle_required_capabilities(s, query=True)
        session.capabilities = replace(
            session.capabilities,
            extensions=tuple(dict.fromkeys((*session.capabilities.extensions, *qualified))),
        )
        result = session.render(s, layout_snapshot=layout)
        req = gp.QueryRequest(
            "pick",
            "panel",
            (149.0, 140.25),
            coordinate_space=gp.QueryCoordinateSpace.PANEL,
            requested_payload=(
                gp.QueryPayload.IDENTITY,
                gp.QueryPayload.COORDINATE,
                gp.QueryPayload.VALUE,
            ),
        )
        stale = session.query(req)
        assert stale.status is gp.QueryStatus.STALE
        req = replace(
            req,
            view_snapshot_id=stale.view_snapshot_id,
            layout_snapshot_id=stale.layout_snapshot_id,
        )
        hit = session.query(req)
        assert hit.hit, hit
        assert hit.value.source_id == 2**63 - 1 and hit.item_id == 4
        np.testing.assert_allclose(
            hit.data_coordinate, [(121 if reverse else 119) / 240, 39.75 / 160]
        )
        assert session.query(replace(req, coordinate=(150.0, 100.0))).status == gp.QueryStatus.MISS
        assert session.query(replace(req, coordinate=(150.0, 5.0))).status == gp.QueryStatus.MISS
        assert (
            session.query(replace(req, coordinate=(-1.0, 100.0))).status
            == gp.QueryStatus.OUTSIDE_PANEL
        )
        result.live_layout_stale = True
        assert session.query(req).status is gp.QueryStatus.STALE


@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("start", range(4))
@pytest.mark.parametrize("sign", [1, -1])
def test_authored_edge_identity(scale, start, sign):
    s = rectangle_scene()
    layout = consumed(s, scale)
    v = s.visuals[0]
    cycle = np.array([(start + sign * i) % 4 for i in range(5)])
    corners = v.positions[cycle]
    visual = replace(v, positions=np.tile(corners, (2, 1)))
    s = replace(s, visuals=(visual,))
    with DatovizSession(request=SessionRequest()) as session:
        qualified = gp.path_rectangle_required_capabilities(s, query=True)
        session.capabilities = replace(
            session.capabilities,
            extensions=tuple(dict.fromkeys((*session.capabilities.extensions, *qualified))),
        )
        session.render(s, layout_snapshot=layout)
        req = gp.QueryRequest(
            "pick",
            "panel",
            (149.0, 140.25),
            coordinate_space=gp.QueryCoordinateSpace.PANEL,
            requested_payload=(
                gp.QueryPayload.IDENTITY,
                gp.QueryPayload.COORDINATE,
                gp.QueryPayload.VALUE,
            ),
        )
        stale = session.query(req)
        req = replace(
            req,
            view_snapshot_id=stale.view_snapshot_id,
            layout_snapshot_id=stale.layout_snapshot_id,
        )
        for edge, (a, b) in enumerate(zip(corners[:-1], corners[1:], strict=True)):
            x, y = (a + b) / 2
            point = (float(30 + 240 * x), float(180 - 160 * y))
            hit = session.query(replace(req, coordinate=point))
            assert hit.hit and hit.value.source_id == 2**63 - 1 and hit.item_id == 4 + edge, hit
            np.testing.assert_allclose(hit.data_coordinate, [x, y])
        with pytest.raises(ValueError):
            session.render(
                replace(s, visuals=(replace(visual, widths=1.0),)), layout_snapshot=layout
            )
        assert session.query(req).hit
        replacement = replace(
            visual,
            paint_revision=1,
            colors=np.array([[255, 0, 0, 255], [0, 255, 255, 0]], np.uint8),
        )
        next_scene = gp.prepare_path_rectangle_replacement(s, replacement)
        session.render(next_scene, layout_snapshot=layout)
        stale = session.query(req)
        assert stale.status == gp.QueryStatus.STALE
        req = replace(req, view_snapshot_id=stale.view_snapshot_id)
        assert session.query(req).value.source_id == 1


def test_per_operation_render_node_capacity_and_stale_controller():
    from gsp_datoviz._state import DatovizV04Unsupported

    s = rectangle_scene()
    layout = consumed(s, 1)
    v = s.visuals[0]
    with DatovizSession(request=SessionRequest()) as session:
        qualified = gp.path_rectangle_required_capabilities(s, query=True)
        session.capabilities = replace(
            session.capabilities,
            extensions=tuple(dict.fromkeys((*session.capabilities.extensions, *qualified))),
        )
        r = session.render(s, layout_snapshot=layout)
        prior = r.capture_png_bytes()
        with pytest.raises(DatovizV04Unsupported, match="fresh offscreen"):
            r.apply_retained_view2d_navigation(replace(s.views2d[0], x_range=(0.24, 0.26)))
        assert prior == r.capture_png_bytes()
        for n in (129, 257):
            more = replace(
                v,
                paint_operations=tuple(gp.PathPaintOperation(i, 1, i + 1) for i in range(n)),
                positions=np.tile(v.positions[:5], (n, 1)),
                path_lengths=(5,) * n,
                colors=np.tile(v.colors[:1], (n, 1)),
                paint_revision=1,
            )
            new = gp.prepare_path_rectangle_replacement(s, more)
            with pytest.raises(DatovizV04Unsupported, match="slots"):
                session.render(new, layout_snapshot=layout)
            assert session.scene_revision(s.id) == 0 and prior == r.capture_png_bytes()


def test_replacement_zoom_precision_recheck_before_publication():
    from gsp_datoviz._state import DatovizV04Unsupported

    s = rectangle_scene()
    v = s.visuals[0]
    v = replace(v, positions=v.positions + 0.000000007)
    s = replace(s, visuals=(v,))
    layout = consumed(s, 2)
    with DatovizSession(request=SessionRequest()) as session:
        qualified = gp.path_rectangle_required_capabilities(s, query=True)
        session.capabilities = replace(
            session.capabilities,
            extensions=tuple(dict.fromkeys((*session.capabilities.extensions, *qualified))),
        )
        r = session.render(s, layout_snapshot=layout)
        prior = r.capture_png_bytes()
        zoom = replace(s, views2d=(replace(s.views2d[0], x_range=(0.2499997, 0.2500003)),))
        with pytest.raises((DatovizV04Unsupported, ValueError), match="precision|range"):
            session.render(zoom, layout_snapshot=layout)
        assert session.scene_revision(s.id) == 0 and prior == r.capture_png_bytes()


@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("origin", list(gp.PixelOrigin))
def test_rectangle_physical_row_and_unsnapped_inverse(scale, origin, monkeypatch):
    from gsp_datoviz import _rectangle_query as q

    scene = rectangle_scene()
    layout = consumed(scene, scale)
    layout = replace(layout, render_target=replace(layout.render_target, pixel_origin=origin))
    captured = []
    poll = q._scene_poll_query

    def observe(dvz, scene, raw):
        ok = poll(dvz, scene, raw)
        captured.append((tuple(raw.panel_position), tuple(raw.framebuffer_position)))
        return ok

    monkeypatch.setattr(q, "_scene_poll_query", observe)
    with DatovizSession(request=SessionRequest()) as session:
        qualified = gp.path_rectangle_required_capabilities(scene, query=True)
        session.capabilities = replace(
            session.capabilities,
            extensions=tuple(dict.fromkeys((*session.capabilities.extensions, *qualified))),
        )
        renderer = session.render(scene, layout_snapshot=layout)
        req = gp.QueryRequest(
            "pick",
            "panel",
            (149.0, 140.0),
            coordinate_space=gp.QueryCoordinateSpace.PANEL,
            requested_payload=(
                gp.QueryPayload.IDENTITY,
                gp.QueryPayload.COORDINATE,
                gp.QueryPayload.VALUE,
            ),
        )
        stale = session.query(req)
        req = replace(
            req,
            view_snapshot_id=stale.view_snapshot_id,
            layout_snapshot_id=stale.layout_snapshot_id,
        )
        for y in (math.nextafter(140.0, 0.0), 140.0, math.nextafter(140.0, 200.0), 140.1875):
            hit = session.query(replace(req, coordinate=(149.125, y)))
            assert hit.hit, hit
            row = math.floor(y * scale)
            bottom = origin is gp.PixelOrigin.BOTTOM_LEFT
            if bottom:
                row = 200 * scale - 1 - row
            assert captured[-1] == (
                ((149 * scale + 0.5) / scale - 30, (row + 0.5) / scale - 20),
                (149, row // scale),
            )
            assert hit.panel_coordinate == (149.125, y)
            assert hit.item_id == (6 if bottom else 4)
            np.testing.assert_allclose(
                hit.data_coordinate,
                ((149.125 - 30) / 240, ((y if bottom else 200 - y) - 20) / 160),
                rtol=0,
                atol=1e-7,
            )
        for x, y, status in (
            (270, 140, gp.QueryStatus.MISS),
            (150, 180, gp.QueryStatus.MISS),
            (300, 0, gp.QueryStatus.OUTSIDE_PANEL),
            (0, 200, gp.QueryStatus.OUTSIDE_PANEL),
            (-1, 0, gp.QueryStatus.OUTSIDE_PANEL),
        ):
            assert session.query(replace(req, coordinate=(float(x), float(y)))).status is status
        assert len(captured) == 4

        for fault in (
            "wrong_row",
            "wrong_pointer",
            "missing",
            "invalid",
            "misplaced",
            "handle",
            "dropped",
        ):

            def corrupt(dvz, scene, raw):
                ok = poll(dvz, scene, raw)
                if fault == "wrong_row":
                    raw.framebuffer_position[1] += 1
                elif fault == "wrong_pointer":
                    raw.panel_position[0] += 0.125
                elif fault == "missing":
                    raw.has_data_position = False
                elif fault == "invalid":
                    raw.data_position[1] = math.nan
                elif fault == "misplaced":
                    raw.data_position[0] += 0.125
                elif fault == "handle":
                    raw.visual_id = 0
                elif fault == "dropped":
                    return False
                return ok

            monkeypatch.setattr(q, "_scene_poll_query", corrupt)
            result = session.query(req)
            assert result.status is (
                gp.QueryStatus.DROPPED if fault == "dropped" else gp.QueryStatus.FAILED
            )
            assert not result.hit and not result.hits and result.value is None

        from gsp_datoviz import _rectangle_pixels as pixels

        convert = pixels._convert

        def fail_inverse(renderer, op, pair):
            if op is renderer.dvz.dvz_panel_position_to_data:
                return None
            return convert(renderer, op, pair)

        monkeypatch.setattr(q, "_scene_poll_query", poll)
        monkeypatch.setattr(pixels, "_convert", fail_inverse)
        assert session.query(req).status is gp.QueryStatus.FAILED
        monkeypatch.setattr(pixels, "_convert", convert)

        def mutate(dvz, scene, raw):
            ok = poll(dvz, scene, raw)
            for close in (renderer.close, session.close):
                with pytest.raises(RuntimeError, match="reading a rectangle"):
                    close()
            renderer.live_layout_stale = True
            return ok

        monkeypatch.setattr(q, "_scene_poll_query", mutate)
        assert session.query(req).status is gp.QueryStatus.STALE


@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("origin", list(gp.PixelOrigin))
def test_odd_target_outer_pixel_and_boundaries(scale, origin):
    s = replace(
        rectangle_scene(reverse=True),
        canvas_size=gp.CanvasSize.reference_px(301, 201, reference_dpi=96),
    )
    layout = consumed(s, scale)
    target = gp.RenderTarget(301, 201, scale, 96 * scale, pixel_origin=origin)
    (panel,) = gp.resolve_panel_layout_intent(s.panel_layout, target)
    layout = gp.ResolvedLayoutSnapshot(
        "odd",
        target,
        (replace(panel, view_id="view", plot_rect_px=gp.LogicalPixelRect(32, 0, 240, 160)),),
    )
    v = s.visuals[0]
    corners = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]])
    s = replace(s, visuals=(replace(v, positions=np.tile(corners, (2, 1))),))
    with DatovizSession(request=SessionRequest()) as session:
        qualified = gp.path_rectangle_required_capabilities(s, query=True)
        session.capabilities = replace(
            session.capabilities,
            extensions=tuple(dict.fromkeys((*session.capabilities.extensions, *qualified))),
        )
        session.render(s, layout_snapshot=layout)
        req = gp.QueryRequest(
            "pick",
            "panel",
            (149.0, 0.0),
            coordinate_space=gp.QueryCoordinateSpace.PANEL,
            requested_payload=(
                gp.QueryPayload.IDENTITY,
                gp.QueryPayload.COORDINATE,
                gp.QueryPayload.VALUE,
            ),
        )
        stale = session.query(req)
        req = replace(
            req,
            view_snapshot_id=stale.view_snapshot_id,
            layout_snapshot_id=stale.layout_snapshot_id,
        )
        for x in (32.0, 149.0, 271.875):
            for y in (0.0, 159.875):
                hit = session.query(replace(req, coordinate=(x, y)))
                assert hit.hit, hit
                np.testing.assert_allclose(
                    hit.data_coordinate,
                    (
                        1 - (x - 32) / 240,
                        y / 160 if origin is gp.PixelOrigin.BOTTOM_LEFT else 1 - y / 160,
                    ),
                    atol=1e-6,
                    rtol=0,
                )
