"""Static Agg realization and transactional publication of validated plot tracks."""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gsp.protocol import ResolvedTrackFrameV1, TrackRequestV1, TrackReserveV1
    from gsp.scene import Scene
    from matplotlib.artist import Artist
    from matplotlib.text import Text
    from .session import MatplotlibSession

    _Proof = tuple[ResolvedTrackFrameV1, str, bytes]

import math
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from gsp._plot_track_profile import (
    _ERROR,
    _MAX_PIXELS,
    _preflight,
    _require,
    preflight,
    request_for,
)
from gsp.color_updates import color_scene_fingerprint
from gsp.protocol import (
    AxisSide,
    TrackBoxV1,
    TrackMeasurementsV1,
    resolve_track_frame,
    resolve_track_plots,
    validate_track_frame,
)
from matplotlib.backends.backend_agg import FigureCanvasAgg
from . import _agg
from matplotlib.figure import Figure
from matplotlib.font_manager import findfont, get_font
from matplotlib.transforms import Affine2D

from ._figure_title import render_figure_title_guides
from .protocol_renderer import MatplotlibProtocolRenderResult, _configure_matplotlib_canvas


def _ink_box(rgba: np.ndarray) -> TrackBoxV1:
    ys, xs = np.nonzero(rgba[..., 3])
    _require(len(xs) > 0, "required artist has no actual ink")
    return TrackBoxV1(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def _artist_ink(artist: Artist, width: int, height: int, dpi: float) -> TrackBoxV1:
    """Measure actual Agg coverage and compare every AA pixel to a padded draw."""
    normal = _agg.new_renderer(width, height, dpi)
    artist.draw(normal)
    actual = _agg.renderer_rgba(normal).copy()
    bounds = artist.get_window_extent(normal)
    _require(all(math.isfinite(v) for v in bounds.extents), "nonfinite actual artist bounds")
    if hasattr(artist, "get_fontsize"):
        outset = math.ceil(artist.get_fontsize() * dpi / 72) + 2
    else:
        outset = math.ceil(getattr(artist, "get_linewidth")() * dpi / 72) + 2
    padding = max(
        4,
        math.ceil(max(0, -bounds.x0, -bounds.y0, bounds.x1 - width, bounds.y1 - height)) + outset,
    )
    _require(
        (width + 2 * padding) * (height + 2 * padding) <= 2 * _MAX_PIXELS,
        "padded artist raster budget exceeded",
    )
    padded = _agg.new_renderer(width + 2 * padding, height + 2 * padding, dpi)
    transform, clipped = artist.get_transform(), artist.get_clip_on()
    try:
        artist.set_transform(transform + Affine2D().translate(padding, padding))
        artist.set_clip_on(False)
        artist.draw(padded)
    finally:
        artist.set_transform(transform)
        artist.set_clip_on(clipped)
    reference = _agg.renderer_rgba(padded)
    crop = reference[padding : padding + height, padding : padding + width]
    _require(np.array_equal(actual, crop), "artist clipping differs from padded reference")
    ink = _ink_box(reference)
    _require(
        padding <= ink.left
        and ink.right <= padding + width
        and padding <= ink.top
        and ink.bottom <= padding + height,
        "AA/glyph ink reaches outside target",
    )
    return _ink_box(actual)


def _contained(outer: TrackBoxV1, inner: TrackBoxV1) -> bool:
    return (
        outer.left <= inner.left < inner.right <= outer.right
        and outer.top <= inner.top < inner.bottom <= outer.bottom
    )


def _glyphs(text: Text) -> None:
    path = findfont(text.get_fontproperties(), fallback_to_default=False)
    font = get_font(path)
    _require(
        all(
            character.isspace() or font.get_char_index(ord(character))
            for character in text.get_text()
        ),
        "actual resolved font lacks a required glyph",
    )


def render_plot_tracks(
    scene: Scene, request: TrackRequestV1, bands: tuple[TrackReserveV1, ...]
) -> tuple[ResolvedTrackFrameV1, MatplotlibProtocolRenderResult]:
    """Consume one isolated static candidate; retain two identical complete observations."""
    labels, guides, original = _preflight(scene, request, bands)
    target = request.target
    w, h, dpi = target.logical_width_px, target.logical_height_px, target.dpi
    assert dpi is not None
    plots = resolve_track_plots(request)
    fig = Figure(figsize=(w / dpi, h / dpi), dpi=dpi, facecolor=scene.background_rgba)
    try:
        fig.patch.set_edgecolor("none")
        fig.patch.set_linewidth(0)
        fig.set_layout_engine("none")
        FigureCanvasAgg(fig)
        canvas = _configure_matplotlib_canvas(
            fig, canvas_size=scene.canvas_size, output_dpi=dpi, device_scale=1.0
        )
        artists = []
        for view, plot, label, sides in zip(request.views, plots, labels, guides):
            ax = fig.add_axes(
                (
                    plot.left / w,
                    1 - plot.bottom / h,
                    (plot.right - plot.left) / w,
                    (plot.bottom - plot.top) / h,
                ),
                facecolor="white",
            )
            ax.patch.set_edgecolor("none")
            ax.patch.set_linewidth(0)
            ax.set_xlim(*view.x_range)
            ax.set_ylim(*view.y_range)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False, which="both")
            for g in sides:
                spine = ax.spines[g.side.value]
                spine.set_visible(True)
                assert g.style.spine_width_px is not None
                spine.set_linewidth(g.style.spine_width_px * 72 / dpi)
                spine.set_edgecolor(g.style.spine_rgba)
            assert label.offset_px is not None
            text = ax.text(
                0.5,
                0.5 + label.offset_px[0, 1] / (plot.bottom - plot.top),
                label.texts[0],
                transform=ax.transAxes,
                ha="center",
                va="baseline",
                color=label.rgba / 255.0,
                fontsize=label.font_size_px * 72 / dpi,
                clip_on=True,
                usetex=False,
                parse_math=False,
            )
            artists.append((ax, text))
        render_figure_title_guides(fig, scene.figure_title_guides)
        (title,) = fig.texts
        for text in (title, *(text for _, text in artists)):
            _glyphs(text)
        previous = None
        for round_index in range(1, 9):
            _require(_preflight(scene, request, bands)[2] == original, "source changed before draw")
            fig.canvas.draw()
            _require(
                fig.canvas.get_width_height() == (w, h) and fig.dpi == dpi,
                "target changed during draw",
            )
            title_ink = _artist_ink(title, w, h, dpi)
            measured = TrackMeasurementsV1(request, round_index, bands, title_ink)
            frame = resolve_track_frame(request, measured)
            validate_track_frame(request, frame)
            ink = []
            for panel, view, (ax, text) in zip(frame.panels, request.views, artists):
                b = ax.get_window_extent(_agg.canvas_renderer(fig.canvas))
                actual = (b.x0, h - b.y1, b.x1, h - b.y0)
                expected = (
                    panel.plot_px.left,
                    panel.plot_px.top,
                    panel.plot_px.right,
                    panel.plot_px.bottom,
                )
                _require(
                    tuple(math.floor(v + 0.5) for v in actual) == expected,
                    "consumed plot edges differ",
                )
                _require(
                    tuple(ax.get_xlim()) == view.x_range and tuple(ax.get_ylim()) == view.y_range,
                    "consumed view range differs",
                )
                matrix = np.array([[1, 0, 0], [0, -1, h], [0, 0, 1]]) @ ax.transData.get_matrix()
                _require(
                    np.allclose(matrix.ravel(), panel.data_to_logical, rtol=0, atol=1e-7),
                    "consumed data matrix differs",
                )
                glyph = _artist_ink(text, w, h, dpi)
                _require(_contained(panel.plot_px, glyph), "actual AXES glyph ink exceeds plot")
                spines = tuple(_artist_ink(ax.spines[side.value], w, h, dpi) for side in AxisSide)
                _require(
                    all(_contained(panel.panel_px, item) for item in spines),
                    "actual spine/AA ink exceeds reserves",
                )
                ink.append((glyph, spines))
            _require(_preflight(scene, request, bands)[2] == original, "source changed during draw")
            current = (
                frame.panels,
                frame.title_px,
                frame.title_fb_px,
                title_ink,
                tuple(ink),
                bytes(_agg.canvas_rgba(fig.canvas)),
            )
            if current == previous:
                break
            previous = current
        else:
            raise ValueError(
                f"{_ERROR}: Agg no identical consecutive observations within eight rounds"
            )
        from gsp._plot_track_profile import consumed_snapshot

        snapshot = consumed_snapshot(frame)
        result = MatplotlibProtocolRenderResult(
            fig,
            artists[0][0],
            snapshot,
            canvas,
            panel_axes=tuple((v.panel_id, ax) for v, (ax, _) in zip(request.views, artists)),
            layout_was_consumed=True,
        )
        return frame, result
    except BaseException:
        fig.clear()
        raise


def _pixels(fig: Figure) -> bytes:
    return sha256(_agg.canvas_rgba(fig.canvas)).digest()


def verified_capture(scene: Scene, result: MatplotlibProtocolRenderResult, proof: _Proof) -> bytes:
    frame, digest, pixels = proof
    fig = result.figure
    request = frame.measurements.request

    def check() -> None:
        _require(color_scene_fingerprint(scene) == digest, "stale semantic state")
        req, bands = request_for(scene, request.generation)
        validate_track_frame(req, frame)
        from gsp._plot_track_profile import consumed_snapshot
        from gsp.protocol import CanvasMetricsSource

        assert scene.canvas_size is not None
        expected_canvas = scene.canvas_size.resolve(
            output_dpi=req.target.dpi, device_scale=1.0, metrics_source=CanvasMetricsSource.EXPLICIT
        )
        _require(
            result.resolved_canvas == expected_canvas
            and result.layout_was_consumed is True
            and result.layout_snapshot == consumed_snapshot(frame)
            and result.figure is fig
            and len(fig.axes) > 0
            and result.axes is fig.axes[0]
            and tuple((v.panel_id, ax) for v, ax in zip(req.views, fig.axes)) == result.panel_axes,
            "stale consumed layout",
        )
        w, h = req.target.logical_width_px, req.target.logical_height_px
        _require(
            fig.canvas.get_width_height() == (w, h)
            and fig.dpi == req.target.dpi
            and len(fig.axes) == len(req.views)
            and _pixels(fig) == pixels,
            "stale render target",
        )
        for ax, view, panel in zip(fig.axes, req.views, frame.panels, strict=True):
            _require(result.axes_for_panel(view.panel_id) is ax, "changed panel mapping")
            _require(
                tuple(ax.get_xlim()) == view.x_range and tuple(ax.get_ylim()) == view.y_range,
                "changed range",
            )
            mat = np.array([[1, 0, 0], [0, -1, h], [0, 0, 1]]) @ ax.transData.get_matrix()
            _require(
                np.allclose(mat.ravel(), panel.data_to_logical, rtol=0, atol=1e-7),
                "changed transform",
            )

    out = BytesIO()
    check()
    _agg.print_png(fig.canvas, out)
    check()
    return out.getvalue()


def publish(
    session: MatplotlibSession,
    scene: Scene,
    prior: tuple[Scene, MatplotlibProtocolRenderResult] | None,
    target: str | Path | None,
) -> MatplotlibProtocolRenderResult:
    _require(
        not session._results
        or prior is not None
        and len(session._results) == 1
        and session._results[0] is prior[1]
        and getattr(session, "_track_proof", None) is not None,
        "isolated offscreen session required",
    )
    revision = session._scene_revisions.get(scene.id, -1)
    if prior:
        _require(color_scene_fingerprint(prior[0]) == session._track_proof[1], "stale prior")
    snapshot, digest = preflight(session, scene, prior, revision)
    candidate = None
    session._track_active = True

    def check() -> None:
        _require(
            not session._closed
            and session._scene_results.get(scene.id) is prior
            and session._scene_revisions.get(scene.id, -1) == revision
            and color_scene_fingerprint(scene) == digest
            and color_scene_fingerprint(snapshot) == digest,
            "stale plot candidate",
        )

    try:
        req, bands = request_for(snapshot, revision + 1)
        frame, candidate = render_plot_tracks(snapshot, req, bands)
        proof = (frame, digest, _pixels(candidate.figure))
        png = verified_capture(snapshot, candidate, proof)
        check()
        if target is not None:
            dest = Path(target)
            with TemporaryDirectory(dir=dest.parent) as tmp:
                staged = Path(tmp) / "candidate.png"
                staged.write_bytes(png)
                check()
                staged.replace(dest)
        session._track_proof = proof
        session._results = [candidate]
        session._scene_results[scene.id] = (snapshot, candidate)
        session._scene_revisions[scene.id] = revision + 1
        session._latest_scene_id = scene.id
    except BaseException:
        if candidate is not None:
            retire(session, candidate)
        raise
    else:
        if prior is not None:
            retire(session, prior[1])
    finally:
        session._track_active = False
    return candidate


def retire(session: MatplotlibSession, result: MatplotlibProtocolRenderResult) -> None:
    # Unregister axes without notifying application observers on a superseded
    # figure. Cleanup cannot invalidate a successfully published replacement.
    try:
        with getattr(result.figure, "_axobservers").blocked():
            result.figure.clear()
    except Exception as exc:
        session._diagnostics.append(f"plot tracks retired Figure cleanup: {type(exc).__name__}")
