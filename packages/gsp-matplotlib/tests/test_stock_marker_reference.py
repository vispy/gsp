"""Agg reference and atomic submission for retained nominal marker paint."""

from dataclasses import replace

import numpy as np
import pytest
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from conformance.p038_support import single_panel_scene
from gsp.backends import SessionRequest
from gsp.protocol import (
    StockMarkerProfile as Profile,
    StockMarkerBatchV1,
    StockMarkerStyleV1,
    CanvasSize,
    View2D,
    QueryRequest,
    QueryStatus,
)
from gsp_matplotlib.session import MatplotlibSession
from gsp_matplotlib._stock_markers import render_stock_markers


def _panel(dpi):
    f = Figure(figsize=(3, 2), dpi=dpi)
    FigureCanvasAgg(f)
    a = f.add_axes([0.1, 0.1, 0.8, 0.8])
    a.set_xlim(0, 4)
    a.set_ylim(0, 4)
    a.set_axis_off()
    return f, a


def _image(f):
    f.canvas.draw()
    return np.asarray(f.canvas.buffer_rgba()).copy()


def _batch(profile, turns, dpi, varied=False):
    colors = np.array(
        [[255, 0, 0, 128], [0, 0, 255, 128], [255, 0, 0, 128], [0, 255, 0, 128]], np.uint8
    )
    if not varied:
        colors[:] = [0, 102, 204, 128]
    sizes = np.array([1.0, 13.0, 14.0, 9.0]) if varied else np.full(4, 13.0)
    return StockMarkerBatchV1(
        "marks",
        np.array([[0.01, 1], [2.1, 3], [2.2, 3], [3.98, 2]]),
        np.array([0, 2, 3, 4], np.uint32),
        sizes * (dpi / 72),
        StockMarkerStyleV1(profile, quarter_turns=turns, stroke_width_px=dpi / 72),
        5,
        face_rgba8=None if profile is Profile.OPEN_PLUS else colors,
        edge_rgba8=colors,
    )


@pytest.mark.parametrize("dpi", [72, 144])
@pytest.mark.parametrize(
    ("key", "series"),
    [
        (key, series)
        for key in ("o", "+", "^", "<", "v", ">")
        for series in (("line",) if key == "+" else ("line", "scatter", "uniform"))
    ],
)
def test_stock_marker_reference_matches_source_rgba(key, series, dpi):
    line = series == "line"
    profile = {"+": Profile.OPEN_PLUS, "o": Profile.DISC}.get(
        key, Profile.TRIANGLE_MITER if line else Profile.TRIANGLE_ROUND
    )
    v = _batch(profile, 0 if key in ("o", "+") else "^<v>".index(key), dpi, series == "scatter")
    f, a = _panel(dpi)
    x = [0.01, np.nan, 2.1, 2.2, 3.98]
    y = [1, 2, 3, 3, 2]
    if line:
        a.plot(x, y, marker=key, markersize=13, linestyle="none", color="#0066cc", alpha=128 / 255)
    elif series == "uniform":
        a.scatter(x, y, marker=key, c="#0066cc", s=169, alpha=128 / 255)
    else:
        a.scatter(
            x,
            y,
            marker=key,
            c=["r", "b", "b", "r", "#00ff00"],
            s=[1, 4, 169, 196, 81],
            alpha=128 / 255,
        )
    g, b = _panel(dpi)
    rendered = render_stock_markers(b, v)
    assert all(artist.get_gid() == v.id for artist in rendered)
    np.testing.assert_array_equal(_image(f), _image(g))


@pytest.mark.parametrize("profile", list(Profile))
def test_reference_does_not_publish_failed_or_stale_revision(profile, monkeypatch):
    v = _batch(profile, 0, 72)
    view = View2D("view:stock", "panel:main", x_range=(0.0, 4.0), y_range=(0.0, 4.0))
    scene = single_panel_scene(
        id="scene:stock", view2d=view, visuals=(v,), canvas_size=CanvasSize.pixel_exact(300, 200)
    )
    with MatplotlibSession(request=SessionRequest()) as session:
        first = session.render(scene)
        changed = replace(v, positions=v.positions + 0.01)
        with pytest.raises(ValueError, match="revision"):
            session.render(replace(scene, visuals=(changed,)))
        update = replace(scene, visuals=(replace(changed, revision=1),))
        with monkeypatch.context() as mp:

            def fault(*args, **kwargs):
                raise RuntimeError("no image")

            mp.setattr(type(first.figure.canvas), "draw", fault)
            with pytest.raises(RuntimeError, match="no image"):
                session.render(update)
        assert session._query_target(scene.id)[1] is first
        req = QueryRequest("request", "panel:main", (2.1, 3.0))
        assert session.query(req).status is QueryStatus.UNSUPPORTED
        session.render(update)
        session.render(update)
        assert len(session._results) == 1


@pytest.mark.parametrize("width", [4.0, 8.0, 12.0, 16.0, 24.0])
def test_disc_wide_centered_stroke_retains_nominal_face_and_reopens(width):
    f, a = _panel(144)
    style = StockMarkerStyleV1(Profile.DISC, stroke_width_px=width)
    v = StockMarkerBatchV1(
        "disc",
        np.array([[2.0, 2.0]]),
        np.array([0], np.uint32),
        np.array([8.0]),
        style,
        1,
        face_rgba8=np.array([[0, 0, 255, 128]], np.uint8),
        edge_rgba8=np.array([[255, 0, 0, 128]], np.uint8),
    )
    render_stock_markers(a, v)
    pixels = _image(f)
    h, w, _ = pixels.shape
    center = pixels[h // 2, w // 2]
    if width == 8.0:
        np.testing.assert_array_equal(center, [191, 63, 127, 255])
    else:
        np.testing.assert_array_equal(center, [127, 127, 255, 255])
    if width == 24.0:
        np.testing.assert_array_equal(pixels[h // 2, w // 2 + 6], [255, 255, 255, 255])
        np.testing.assert_array_equal(pixels[h // 2, w // 2 + 11], [255, 127, 127, 255])


@pytest.mark.parametrize("event", ["stale", "failed", "crop", "dpi", "ok"])
def test_stock_marker_export_publishes_only_valid_generation(monkeypatch, tmp_path, event):
    v = _batch(Profile.OPEN_PLUS, 0, 72)
    view = View2D("view:stock", "panel:main", x_range=(0.0, 4.0), y_range=(0.0, 4.0))
    scene = single_panel_scene(
        id="scene:stock", view2d=view, visuals=(v,), canvas_size=CanvasSize.pixel_exact(300, 200)
    )
    path = tmp_path / "proof.png"
    path.write_bytes(b"prior")
    with MatplotlibSession(request=SessionRequest()) as session:
        first = session.render(scene)
        revision = session.scene_revision(scene.id)
        original = type(first.figure).savefig

        def export(fig, target, **kwargs):
            original(fig, target, **kwargs)
            assert path.read_bytes() == b"prior"
            if event == "stale":
                session.render(scene)
            elif event == "failed":
                raise OSError("staged output failure")

        monkeypatch.setattr(type(first.figure), "savefig", export)
        options = {"crop": {"bbox_inches": "tight"}, "dpi": {"dpi": 333}}.get(event, {})
        if event == "ok":
            session.render(scene, target=path)
            assert path.read_bytes().startswith(b"\x89PNG")
        else:
            with pytest.raises({"stale": RuntimeError, "failed": OSError}.get(event, ValueError)):
                session.render(scene, target=path, **options)
            assert path.read_bytes() == b"prior"
        if event not in ("stale", "ok"):
            assert session._query_target(scene.id)[1] is first
            assert session.scene_revision(scene.id) == revision
        else:
            assert session.scene_revision(scene.id) == revision + 1
        assert list(tmp_path.iterdir()) == [path]


def test_stock_reference_caps_runs_across_batches_before_creation():
    from gsp_matplotlib._stock_markers import preflight_stock_artists

    v = _batch(Profile.OPEN_PLUS, 0, 72)

    def batch(n):
        return replace(
            v,
            positions=np.zeros((n, 2)),
            source_indices=np.arange(n, dtype=np.uint32),
            source_count=n,
            nominal_sizes_px=np.arange(n, dtype=float) % 2 + 1.0,
            edge_rgba8=np.tile(v.edge_rgba8[0], (n, 1)),
        )

    preflight_stock_artists((batch(128), batch(128)))
    with pytest.raises(ValueError, match="run budget"):
        preflight_stock_artists((batch(128), batch(129)))
    fig, ax = _panel(72)
    with pytest.raises(ValueError, match="run budget"):
        render_stock_markers(ax, batch(65536))
    assert not ax.lines and not ax.collections
