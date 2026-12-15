"""Measure and commit an offscreen native plot-track candidate."""

from __future__ import annotations
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .protocol_renderer import DatovizV04ProtocolRenderer as Renderer
    from gsp.scene import Scene
    from .session import DatovizSession
    from gsp.protocol.plot_tracks import TrackRequestV1, ResolvedTrackFrameV1
from collections.abc import Iterable

import ctypes as ct
import math
import sys
from dataclasses import astuple, dataclass, replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import get_ident

from gsp._plot_track_profile import _require, request_for
from gsp.color_updates import color_scene_fingerprint
from gsp.protocol import (
    AxisSide,
    ExplicitPanelLayoutV1,
    NormalizedRenderTargetRect,
    PanelPlacement,
)
from gsp.protocol.plot_tracks import (
    PlotTrackLayoutV1,
    TrackBoxV1,
    TrackMeasurementsV1,
    TrackReserveV1,
    resolve_track_frame,
    resolve_track_plots,
    validate_track_frame,
)

from . import capture_execution as _capture_execution
from ._stock_markers import _capacity, _live

_Row = dict[str, Any]


_CFUNC_PTR: type[Any] = getattr(ct, "_CFuncPtr")


_Bands = tuple[TrackReserveV1, ...]


def frame(api: Any, panel: Any, figure: Any, *, data: bool = True) -> _Row:
    def edges(r: Any) -> list[float]:
        return [r.x, r.y, r.x + r.width, r.y + r.height]

    h = api.dvz_panel_resolve_frame(panel)
    _require(bool(h), "missing panel frame")
    try:
        info = api.DvzPanelFrameInfo()
        info.struct_size = ct.sizeof(info)
        _require(api.dvz_panel_frame_info(h, ct.byref(info)), "missing panel geometry")
        _require(
            info.figure_id == api.dvz_figure_id(figure)
            and info.panel_id == api.dvz_panel_id(panel)
            and info.has_view2d is data,
            "wrong frame owner",
        )
        if data:
            state = api.DvzPanelView2DState()
            state.struct_size = ct.sizeof(state)
            _require(
                api.dvz_panel_view2d_state(panel, ct.byref(state))
                and state.enabled
                and state.view_id == info.view_id != 0
                and info.view_kind == 1
                and info.has_valid_source_x
                and info.has_valid_source_y
                and info.has_valid_visible_x
                and info.has_valid_visible_y
                and tuple(info.source_data_x) == tuple(info.source_data_y) == (0.0, 1.0),
                "wrong frame view",
            )
        gids = []
        for j in range(api.dvz_panel_frame_guide_count(h)):
            g = api.DvzGuideLayout()
            g.struct_size = ct.sizeof(g)
            _require(api.dvz_panel_frame_guide_layout(h, j, ct.byref(g)), "missing guide")
            _require(g.snapshot_id == info.snapshot_id, "stale guide")
            gids.append(
                dict(
                    id=g.guide_id,
                    kind=g.kind,
                    role=g.role,
                    part=g.part,
                    axis=g.has_axis,
                    box=edges(g.box_px) if g.has_box else None,
                    side=g.axis_side,
                    label=g.label.decode(),
                )
            )
        dims = (
            info.logical_width_px,
            info.logical_height_px,
            info.framebuffer_width_px,
            info.framebuffer_height_px,
            info.device_scale_x,
            info.device_scale_y,
        )
        return dict(
            panel=info.panel_id,
            fig=info.figure_id,
            view=info.view_id,
            generation=(
                info.layout_revision,
                info.panel_revision,
                info.view_revision,
                info.visual_revision,
                info.guide_revision,
            ),
            bounds=edges(info.panel_rect_px),
            plot=edges(info.plot_rect_px),
            clip=edges(info.grid_clip_rect_px),
            dims=dims,
            source_ranges=[list(info.source_data_x), list(info.source_data_y)],
            visible_ranges=[list(info.visible_data_x), list(info.visible_data_y)],
            matrix=[list(a) for a in info.data_to_view],
            guides=gids,
        )
    finally:
        api.dvz_panel_frame_unref(h)


def all_frames(ren: Renderer, ss: Scene) -> list[_Row]:
    frames = []
    # Activation saves the outgoing view. Reject stale bindings before it
    # can overwrite the evidence of a missing or misdirected primary.
    _require(
        set(ren._panel_states) == {p.id for p in ss.panels}
        and ren.panel_id in ren._panel_states
        and ren.view == ss.primary_view_for_panel(ren.panel_id)
        and all(ren._panel_states[p.id].view == ss.primary_view_for_panel(p.id) for p in ss.panels),
        "wrong primary view",
    )
    for p in ss.panels:
        ren.activate_panel(p.id)
        state = ren._panel_states[p.id]
        expected = ss.primary_view_for_panel(p.id)
        _require(
            ren.panel_id == p.id
            and state.panel is ren.panel
            and state.view == ren.view == expected,
            "wrong primary view",
        )
        frames.append(frame(ren.dvz, ren.panel, ren.figure))
    _require(len({row["view"] for row in frames}) == len(frames), "duplicate native view")
    (title,) = ren.figure_title_handles.values()
    frames.append(frame(ren.dvz, title[0], ren.figure, data=False))
    return frames


def _seed(req: TrackRequestV1, bands: _Bands) -> ExplicitPanelLayoutV1:
    w, h = req.target.logical_width_px, req.target.logical_height_px
    placements = []
    for panel, band in zip(resolve_track_plots(req), bands):
        x, y, X, Y = astuple(panel)
        x -= band.left_px
        y -= band.top_px
        X += band.right_px
        Y += band.bottom_px
        placements.append(
            PanelPlacement(
                band.panel_id, NormalizedRenderTargetRect(x / w, y / h, (X - x) / w, (Y - y) / h)
            )
        )
    return ExplicitPanelLayoutV1(tuple(placements))


def _styles(ren: Renderer, scene: Scene, bands: _Bands) -> None:
    api = ren.dvz
    for band in bands:
        ren.activate_panel(band.panel_id)
        view = scene.primary_view_for_panel(band.panel_id)
        assert view is not None and ren.view2d_axis_state is not None
        guides = {g.side: g for g in scene.axis_guides if g.view_id == view.id}
        axis2 = ren.axes2_panels[band.panel_id]
        other = [g for g in scene.axis_guides if g.view_id == view.id and g.converter]
        axes = {
            AxisSide.BOTTOM: ren.view2d_axis_state.x_axis,
            AxisSide.LEFT: ren.view2d_axis_state.y_axis,
        }
        axes.update((g.side, e.axis) for g, e in zip(other, axis2.extras, strict=True))
        _require(axes.keys() == guides.keys(), "unexpected axis mapping")
        for side, axis in axes.items():
            src = guides[side].style
            assert src.spine_width_px is not None and src.spine_rgba is not None
            style = api.dvz_axis_style()
            style.reserve_px = math.ceil(src.spine_width_px + 1)
            style.show_spine = True
            style.show_tick_labels = False
            style.show_major_ticks = False
            style.show_minor_ticks = False
            style.spine_width = src.spine_width_px
            style.spine_color[:] = tuple(round(c * 255) for c in src.spine_rgba)
            _require(api.dvz_axis_set_style(axis, style) == 0, "spine style rejected")
            _require(api.dvz_axis_set_plot_margins(axis, 0, 0, 0, 0) == 0, "plot margin rejected")
        for setter in [api.dvz_panel_set_reserve, api.dvz_panel_set_padding]:
            _require(
                setter(ren.panel, api.DvzPanelReserve(0, 0, 0, 0)) == 0, "panel margin rejected"
            )
        native = api.DvzPanelReserve(band.left_px, band.right_px, band.top_px, band.bottom_px)
        _require(api.dvz_panel_set_min_reserve(ren.panel, native) == 0, "minimum reserve rejected")
    ren.activate_panel(scene.panels[0].id)


def _measure(
    req: TrackRequestV1, rows: list[_Row], bands: _Bands, ri: int, scene: Scene
) -> ResolvedTrackFrameV1:
    def q(vs: Iterable[float]) -> tuple[int, ...]:
        return tuple(math.floor(v + 0.5) for v in vs)

    w, h = req.target.logical_width_px, req.target.logical_height_px
    _require(
        len({r["fig"] for r in rows}) == 1 and len({r["panel"] for r in rows}) == len(rows),
        "mixed ownership",
    )
    _require(all(r["dims"] == (w, h, w, h, 1.0, 1.0) for r in rows), "unproved target")
    measured = []
    keyed = {p.id: r for p, r in zip(scene.panels, rows[:-1], strict=True)}
    for view, band in zip(req.views, bands, strict=True):
        row = keyed[view.panel_id]
        x, y, X, Y = q(row["bounds"])
        left, t, R, B = q(row["plot"])
        _require(q(row["clip"]) == (left, t, R, B), "wrong clip")
        sides = row["guides"]
        _require(len(sides) == 4 and {a["side"] for a in sides} == {1, 2, 3, 4}, "missing side")
        _require(
            all(
                a["axis"] and a["part"] == 1 and q(a["box"]) == (left, t, R, B) and not a["label"]
                for a in sides
            ),
            "unexpected guide content",
        )
        _require(
            all(
                tuple(val) == expected
                for val, expected in zip(
                    row["visible_ranges"], (view.x_range, view.y_range), strict=True
                )
            ),
            "range mismatch",
        )
        _require(
            row["matrix"] == [[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 1, 0], [-1, -1, 0, 1]],
            "transform mismatch",
        )
        measured.append(
            TrackReserveV1(
                view.panel_id,
                max(left - x, band.left_px),
                max(t - y, band.top_px),
                max(X - R, band.right_px),
                max(Y - B, band.bottom_px),
            )
        )
    title = rows[-1]
    (g,) = title["guides"]
    _require(
        g["label"] == scene.figure_title_guides[0].text and not g["axis"] and title["view"] == 0,
        "wrong title",
    )
    a, b, c, d = g["box"]
    ink = TrackBoxV1(math.floor(a), math.floor(b), math.ceil(c), math.ceil(d))
    result = resolve_track_frame(req, TrackMeasurementsV1(req, ri, tuple(measured), ink))
    for panel in result.panels:
        row = keyed[panel.panel_id]
        _require(
            q(row["plot"]) == astuple(panel.plot_px)
            and q(row["bounds"]) == astuple(panel.panel_px),
            "actual plot mismatch",
        )
    assert result.title_px is not None
    _require(q(title["bounds"]) == astuple(result.title_px), "title band mismatch")
    validate_track_frame(req, result)
    return result


def render(
    session: DatovizSession, scene: Scene, generation: int
) -> tuple[ResolvedTrackFrameV1, Renderer, bytes, list[_Row], tuple[object, ...]]:
    req, bands = request_for(scene, generation)
    _require(all(v.x_range == v.y_range == (0.0, 1.0) for v in req.views), "unit domain")
    _require(
        all(
            g.style.spine_width_px is not None and 1 <= g.style.spine_width_px <= 7
            for g in scene.axis_guides
        ),
        "unsupported native spine width",
    )
    # Each tick-free axis may own five paths and a dormant text handle.
    # No label/offset text gets materialized. Each centered label needs the
    # parent text visual and up to two glyph children. Allow two backgrounds.
    demand = 29 * len(req.views) + 8
    _require(demand <= 128, "too many scene or render pass slots required")
    candidate = session._build_renderer(
        replace(scene, panel_layout=_seed(req, bands)), track_demand=demand
    )
    try:
        _styles(candidate, scene, bands)
        previous = None
        for ri in range(1, 9):
            png = candidate.capture_png_bytes()
            rows = all_frames(candidate, scene)
            frame = _measure(req, rows, bands, ri, scene)
            signature = (
                rows,
                frame.panels,
                frame.title_px,
                frame.measurements.title_ink_px,
                png,
                _inventory(candidate, scene, frame),
            )
            if signature == previous:
                candidate.activate_panel(scene.panels[0].id)
                return frame, candidate, png, rows, signature[-1]
            previous = signature
        raise ValueError("non-convergent candidate")
    except BaseException:
        candidate.close()
        raise


def _extent(ren: Renderer, text: str, size: float, bold: bool) -> tuple[tuple[float, float], ...]:
    from .text import _text_renderer_value

    api = ren.dvz
    style = api.dvz_text_style()
    style.renderer = _text_renderer_value(api)
    style.size_px = ren._scale_canvas_px(size)
    style.bold = bold
    style.markup = 0
    metrics = []
    for token in [text, *sorted(set(text) - {" "})]:
        extent = api.DvzTextExtent(struct_size=ct.sizeof(api.DvzTextExtent))
        check = api.DvzTextMarkupCheck(struct_size=ct.sizeof(api.DvzTextMarkupCheck))
        _require(
            api.dvz_text_measure_check(
                ren.scene, ct.byref(style), token.encode(), ct.byref(extent), ct.byref(check)
            )
            == 0
            and check.status == 0,
            "missing native glyph",
        )
        measure = (extent.width_px, extent.box_ascent_px + extent.box_descent_px)
        _require(all(math.isfinite(x) and x > 0 for x in measure), "empty native text")
        metrics.append(measure)
    return tuple(metrics)


def _inventory(ren: Renderer, scene: Scene, frame: ResolvedTrackFrameV1) -> tuple[object, ...]:
    from .guides import NATIVE_THEME_TITLE_PT, native_theme_px, renderer_native_theme_scale

    previous = ren.panel_id
    signature = []
    try:
        for panel, reserve in zip(frame.panels, frame.measurements.reserves, strict=True):
            ren.activate_panel(panel.panel_id)
            counts = _capacity(ren, 0)
            _require(
                256 - counts[0] <= 29 * len(frame.panels) + 8 and 256 - counts[1] <= 29,
                "deferred visual budget exceeded",
            )
            from gsp.protocol import TextVisual

            (label,) = scene.visuals_for_panel(panel.panel_id)
            assert isinstance(label, TextVisual) and label.offset_px is not None
            metrics = _extent(ren, label.texts[0], float(label.font_size_values()[0]), False)
            w, h = metrics[0]
            box = panel.plot_px
            pad = max(astuple(reserve)[1:])
            _require(
                w + 2 * pad <= box.right - box.left
                and h + 2 * (pad + abs(label.offset_px[0, 1])) <= box.bottom - box.top,
                "label touches frame",
            )
            signature.append((counts, metrics))
        (title,) = scene.figure_title_guides
        size = title.style.font_size_px or native_theme_px(
            NATIVE_THEME_TITLE_PT, renderer_native_theme_scale(ren)
        )
        metrics = _extent(ren, title.text, size, title.style.bold)
        w, h = metrics[0]
        assert frame.title_px is not None
        box = frame.title_px
        _require(w <= box.right - box.left and h <= box.bottom - box.top, "title overflow")
        return tuple(signature) + (metrics,)
    finally:
        ren.activate_panel(previous)


@dataclass(frozen=True)
class _Proof:
    scene: Scene
    digest: str
    frame: ResolvedTrackFrameV1
    snapshots: list[_Row]
    metrics: tuple[object, ...]
    png_digest: bytes
    owner: int


def verified_capture(renderer: Renderer) -> bytes:
    proof = renderer.track_proof
    _require(get_ident() == proof.owner and not renderer._closed, "inactive owner")
    frame = proof.frame
    scene = proof.scene
    request = frame.measurements.request

    def check() -> None:
        from gsp._plot_track_profile import consumed_snapshot

        _require(
            renderer.panel_layout == scene.panel_layout
            and renderer.authoritative_layout_snapshot() == consumed_snapshot(frame),
            "stale layout authority",
        )
        _require(color_scene_fingerprint(scene) == proof.digest, "stale semantic state")
        req, bands = request_for(scene, request.generation)
        validate_track_frame(req, frame)
        active = renderer.panel_id
        try:
            rows = all_frames(renderer, scene)
            _require(
                rows == proof.snapshots
                and frame == _measure(req, rows, bands, frame.measurements.round_index, scene),
                "stale consumed frame",
            )
            _require(
                proof.metrics == _inventory(renderer, scene, frame), "stale consumed resources"
            )
        finally:
            renderer.activate_panel(active)

    check()
    png = _capture_execution.capture_png_bytes(renderer)
    check()
    _require(sha256(png).digest() == proof.png_digest, "nonrepeatable capture")
    return png


def publish(
    session: DatovizSession,
    scene: Scene,
    prior: tuple[Scene, Renderer] | None,
    target: str | Path | None,
) -> Renderer:
    _require(
        get_ident() == session._host_owner and not getattr(session, "_track_active", False),
        "owner or reentrancy",
    )
    _require(not getattr(session, "_track_retirement_failed", False), "prior retirement failure")
    _require(ready(session._dvz), "native runtime required")
    _require(type(scene.panel_layout) is PlotTrackLayoutV1, "incompatible replacement")
    _require(
        not session._renderers
        or prior is not None
        and len(session._renderers) == 1
        and session._renderers[0] is prior[1],
        "isolated offscreen session required",
    )

    from gsp._plot_track_profile import preflight

    if prior is not None:
        _require(
            prior[1].track_proof is not None
            and color_scene_fingerprint(prior[0]) == prior[1].track_proof.digest,
            "stale prior",
        )
    revision = session._scene_revisions.get(scene.id, -1)
    snapshot, digest = preflight(session, scene, prior, revision)
    diagnostics = session._diagnostics[:]
    session._track_active = True
    candidate = None

    def check() -> None:
        _require(
            not session._closed
            and session._scene_renderers.get(scene.id) is prior
            and session._scene_revisions.get(scene.id, -1) == revision
            and color_scene_fingerprint(scene) == digest
            and color_scene_fingerprint(snapshot) == digest,
            "stale plot candidate",
        )

    try:
        frame, candidate, png, rows, metrics = render(session, snapshot, revision + 1)
        from gsp._plot_track_profile import consumed_snapshot

        candidate.panel_layout = snapshot.panel_layout
        candidate.set_authoritative_scene_layout_snapshot(consumed_snapshot(frame))
        candidate.track_proof = _Proof(
            snapshot, digest, frame, rows, metrics, sha256(png).digest(), get_ident()
        )
        check()
        if target is not None:
            destination = Path(target)
            with TemporaryDirectory(dir=destination.parent) as tmp:
                staged = Path(tmp) / "candidate.png"
                staged.write_bytes(png)
                check()
                staged.replace(destination)
        session._renderers = [candidate]
        session._renderer_scenes = {id(candidate): snapshot}
        session._scene_renderers[scene.id] = (snapshot, candidate)
        session._scene_revisions[scene.id] = revision + 1
        session._latest_scene_id = scene.id
    except BaseException:
        session._diagnostics[:] = diagnostics
        if candidate is not None:
            candidate.close()
        raise
    else:
        if prior is not None:
            try:
                prior[1].close()
            except Exception as exc:
                # The replacement has committed. Do not retry potentially partial
                # native teardown, or allow another generation after an error.
                session._track_retirement_failed = True
                session._diagnostics.append(
                    f"plot tracks native retirement failed: {type(exc).__name__}"
                )
    finally:
        session._track_active = False
    return candidate


def ready(dvz: Any) -> bool:
    """Match the live module and typed frame, reserve, text and slot operations."""
    from ._titles import title_api_ready
    from .capabilities import (
        _axes_text_ready,
        _tick_label_visibility_ready,
        datoviz_v04_capture_ready,
        datoviz_v04_panel_frame_snapshot_diagnostics,
    )

    api = _live(dvz)
    if api is None:
        return False
    try:
        if (
            datoviz_v04_panel_frame_snapshot_diagnostics(api)
            or not datoviz_v04_capture_ready(api)
            or not _axes_text_ready(api)
            or not _tick_label_visibility_ready(api)
            or not title_api_ready(api)
        ):
            return False
        raw = sys.modules.get("datoviz._ctypes")
        if raw is None or not isinstance(getattr(raw, "dvz", None), ct.CDLL):
            return False
        ptr = ct.POINTER
        axis, panel, scene, snap = map(
            ptr, (raw.DvzAxis, raw.DvzPanel, raw.DvzScene, raw.DvzPanelFrameSnapshot)
        )
        specs = (
            ("axis_set_style", [axis, ptr(raw.DvzAxisStyle)], ct.c_int32),
            ("axis_set_plot_margins", [axis, *[ct.c_float] * 4], ct.c_int32),
            ("panel_frame_guide_count", [snap], ct.c_uint32),
            ("panel_frame_guide_layout", [snap, ct.c_uint32, ptr(raw.DvzGuideLayout)], ct.c_bool),
            ("panel_id", [panel], ct.c_uint64),
            ("figure_id", [ptr(raw.DvzFigure)], ct.c_uint64),
            ("panel_view2d_state", [panel, ptr(raw.DvzPanelView2DState)], ct.c_bool),
            ("panel_frame_info", [snap, ptr(raw.DvzPanelFrameInfo)], ct.c_bool),
            ("panel_frame_unref", [snap], None),
            ("panel_resolve_frame", [panel], snap),
            *(
                ("panel_set_" + key, [panel, ptr(raw.DvzPanelReserve)], ct.c_int32)
                for key in ("min_reserve", "padding", "reserve")
            ),
            ("panel_visual_slots_remaining", [panel], ct.c_uint32),
            ("scene_visual_slots_remaining", [scene], ct.c_uint32),
            (
                "text_measure_check",
                [
                    scene,
                    ptr(raw.DvzTextStyle),
                    ct.c_char_p,
                    ptr(raw.DvzTextExtent),
                    ptr(raw.DvzTextMarkupCheck),
                ],
                ct.c_int32,
            ),
        )
        for name, args, ret in specs:
            symbol = "dvz_" + name
            op = getattr(api, symbol)
            if (
                not isinstance(op, _CFUNC_PTR)
                or op is not getattr(raw, symbol)
                or op is not getattr(raw.dvz, symbol)
                or op.argtypes != args
                or op.restype is not ret
            ):
                return False
        return True
    except (AttributeError, TypeError, ValueError, OSError):
        return False
