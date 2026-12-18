"""Ordinary retained scene updates, independent of coordinated figure layers."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from threading import get_ident
from typing import TYPE_CHECKING

from gsp import Scene
from gsp.protocol import View2D, View2DNavigationInputAdapter
from gsp.retained import (
    RETAINED_2D_CAPABILITY,
    _ranges_only,
    prepare_retained_2d_update,
    require_retained_2d,
    same_value,
)
from . import frame_data
from .navigation import _zoom_bounds
from .native_api import _require_datoviz_success

if TYPE_CHECKING:
    from .session import DatovizSession
    from .protocol_renderer import DatovizV04ProtocolRenderer


def target(
    session: DatovizSession, scene_id: str | None
) -> tuple[Scene, DatovizV04ProtocolRenderer]:
    session._require_open()
    if get_ident() != session._host_owner:
        raise RuntimeError("retained 2D operations require the owning GUI thread")
    if RETAINED_2D_CAPABILITY not in session.capabilities.extensions:
        raise ValueError("native runtime lacks retained 2D value transactions")
    scene, renderer = session._query_target(scene_id)
    require_retained_2d(scene)
    if renderer.consumed_layout_snapshot is not None:
        raise ValueError("retained 2D value transactions require native-owned guide layout")
    return scene, renderer


def snapshot(session: DatovizSession, scene_id: str | None) -> tuple[View2D, ...]:
    scene, renderer = target(session, scene_id)
    return _current_views(scene, renderer)


def _current_views(scene: Scene, renderer: DatovizV04ProtocolRenderer) -> tuple[View2D, ...]:
    live = {n.view.id: n.view for n in renderer.live_navigations.values()}
    shown = renderer.fixed_aspect_views
    return tuple(live.get(v.id, shown.get(v.id, v)) for v in scene.views2d)


def update(
    session: DatovizSession, proposed: Scene, expected_revision: int, scene_id: str | None
) -> int:
    old, renderer = target(session, scene_id)
    from gsp.zoom_scale import has_zoom_scale

    if (has_zoom_scale(old) or has_zoom_scale(proposed)) and (
        len(old.visuals) != len(proposed.visuals)
        or any(a is not b for a, b in zip(old.visuals, proposed.visuals))
    ):
        raise ValueError("zoom-scaled retained updates require unchanged visual objects")
    if any(view.constrains_plot_box for view in (*old.views2d, *proposed.views2d)):
        raise ValueError(
            "GSP_VIEW2D_ASPECT_UNSUPPORTED: Datoviz resolves fixed aspect once at render; "
            "retained 2D updates of fixed-aspect views require a new render"
        )
    revision = session._scene_revisions[old.id]
    if type(expected_revision) is not int or expected_revision != revision:
        raise ValueError("retained 2D update has a stale or invalid expected_revision")
    # Complete semantic and upload preflight before any mutation.
    shown = _current_views(old, renderer)
    if _ranges_only(old, proposed) and all(a is b for a, b in zip(shown, old.views2d)):
        # target() has validated the shared layout and visuals. Still run the
        # adapter checks below (including calendar, fixed aspect and markers).
        current, updated = old, proposed
    else:
        current = replace(old, views2d=shown)
        updated = prepare_retained_2d_update(current, proposed)
    from gsp.protocol import StockMarkerBatchV1

    if any(isinstance(v, StockMarkerBatchV1) for v in old.visuals) and not same_value(
        current.views2d, updated.views2d
    ):
        raise ValueError("retained stock marker range changes require full scene replacement")
    plan = frame_data.prepare(updated, old, renderer, renderer.resolved_canvas)
    views = {v.id: v for v in updated.views2d}
    active = renderer.panel_id
    try:
        frame_data.apply(plan, renderer, defaultdict(int))
        for before in current.views2d:
            view = views[before.id]
            if same_value(before, view):
                continue
            renderer.activate_panel(view.panel_id)
            renderer.apply_retained_view2d_navigation(view)
            renderer._store_active_panel_state()
            for nav in renderer.live_navigations.values():
                if nav.view.id != view.id:
                    continue
                nav.restore_reserve()
                nav.view = view
                nav.controller = replace(
                    nav.controller,
                    current_view2d_revision=f"view-rev:source-{revision + 1}",
                    home_view=view,
                )
                zoom_min, zoom_max = _zoom_bounds(renderer)
                nav.adapter = View2DNavigationInputAdapter(
                    zoom_min=zoom_min,
                    zoom_max=zoom_max,
                    controller_id=nav.controller.id,
                    view2d_revision=nav.controller.current_view2d_revision,
                    panel_rect=nav.panel_rect,
                    layout_snapshot_id=nav.layout_snapshot_id,
                )
        renderer.activate_panel(active)
        if renderer.live_view is not None:
            _require_datoviz_success(
                renderer.dvz.dvz_view_request_frame(renderer.live_view),
                "retained 2D redraw failed",
            )
    except BaseException:
        session.close()
        raise
    session._renderer_scenes[id(renderer)] = updated
    session._scene_renderers[old.id] = (updated, renderer)
    session._scene_revisions[old.id] = revision + 1
    return revision + 1
