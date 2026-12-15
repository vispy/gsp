"""GSP-SCENE-020 tick visibility and GSP-SCENE-021 linked ranges on Datoviz."""

from __future__ import annotations

from dataclasses import replace
import os
from types import SimpleNamespace
from typing import Any

import pytest
from conformance.view_links_support import shared_x_scene
from gsp.protocol import View2D, View2DLink
from gsp_datoviz.capabilities import gsp_capability_snapshot_from_datoviz
from gsp_datoviz.guides import _configure_axis_review_style, tick_label_visibility_ready
from gsp_datoviz.protocol_renderer import DatovizV04ProtocolRenderer
from gsp_datoviz._state import DatovizV04Unsupported

native = pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native runtime and shared GPU lease",
)


class _Nav:
    def __init__(self, view: View2D) -> None:
        self.view = view
        self.accepted: list[View2D] = []

    def accept_linked_view(self, view: View2D) -> None:
        self.accepted.append(view)
        self.view = view


class _Renderer:
    stock_scene = False
    track_proof = None
    _require_mutable_stock_view = DatovizV04ProtocolRenderer._require_mutable_stock_view
    propagate_view2d_links = DatovizV04ProtocolRenderer.propagate_view2d_links

    def __init__(self, views: tuple[View2D, ...], links: tuple[View2DLink, ...]) -> None:
        self.view2d_links = links
        self.live_navigations = {view.panel_id: _Nav(view) for view in views}
        self.active = views[0].panel_id
        self.applied: list[tuple[str, View2D]] = []

    def activate_panel(self, panel_id: str) -> None:
        self.active = panel_id

    def apply_retained_view2d_navigation(self, view: View2D) -> None:
        self.applied.append((self.active, view))


def test_navigation_propagates_only_the_linked_range_and_restores_the_panel() -> None:
    scene = shared_x_scene()
    renderer = _Renderer(scene.views2d, scene.view2d_links)
    top, bottom = scene.views2d
    moved = replace(top, x_range=(2.0, 5.0), y_range=(-0.5, 0.5))
    renderer.active = top.panel_id
    updated = renderer.propagate_view2d_links(moved)
    expected = replace(bottom, x_range=(2.0, 5.0))
    assert updated == (expected,)
    assert renderer.applied == [(bottom.panel_id, expected)]
    assert renderer.live_navigations[bottom.panel_id].accepted == [expected]
    assert renderer.active == top.panel_id
    # Equal ranges do not re-apply anything.
    assert renderer.propagate_view2d_links(moved) == ()


def test_propagation_refuses_links_without_live_navigation_on_every_view() -> None:
    scene = shared_x_scene()
    renderer = _Renderer(scene.views2d[:1], scene.view2d_links)
    with pytest.raises(DatovizV04Unsupported, match="live navigation"):
        renderer.propagate_view2d_links(scene.views2d[0])


def test_stock_view_link_refusal_precedes_propagation() -> None:
    scene = shared_x_scene()
    renderer = _Renderer(scene.views2d, scene.view2d_links)
    renderer.stock_scene = True
    top = scene.views2d[0]
    with pytest.raises(DatovizV04Unsupported, match="fresh offscreen scene"):
        renderer.propagate_view2d_links(replace(top, x_range=(-2.0, 7.0)))
    assert renderer.active == top.panel_id
    assert renderer.applied == []
    assert all(not nav.accepted for nav in renderer.live_navigations.values())


def test_unlinked_renderer_does_nothing() -> None:
    scene = shared_x_scene(linked=False)
    renderer = _Renderer(scene.views2d, ())
    assert renderer.propagate_view2d_links(replace(scene.views2d[0], x_range=(1.0, 2.0))) == ()
    assert renderer.applied == []


class _Style:
    def __init__(self, with_labels: bool) -> None:
        self.show_spine = True
        self.show_major_ticks = True
        self.show_minor_ticks = True
        if with_labels:
            self.show_tick_labels = True


def _fake_dvz(with_labels: bool) -> Any:
    fields = [("show_grid", bool)] + ([("show_tick_labels", bool)] if with_labels else [])
    captured: list[_Style] = []
    return SimpleNamespace(
        DvzAxisStyle=SimpleNamespace(_fields_=fields),
        dvz_axis_style=lambda: _Style(with_labels),
        dvz_axis_set_style=lambda axis, style: captured.append(style) or 0,
        captured=captured,
    )


def test_style_lowering_sets_or_refuses_tick_label_visibility() -> None:
    dvz = _fake_dvz(True)
    assert tick_label_visibility_ready(dvz)
    _configure_axis_review_style(dvz, object(), show_tick_marks=False, show_tick_labels=False)
    style = dvz.captured[-1]
    assert not style.show_tick_labels and not style.show_major_ticks and style.show_spine
    old = _fake_dvz(False)
    assert not tick_label_visibility_ready(old) and not tick_label_visibility_ready(None)
    _configure_axis_review_style(old, object())  # Defaults need no new field.
    with pytest.raises(DatovizV04Unsupported, match="show_tick_labels"):
        _configure_axis_review_style(old, object(), show_tick_labels=False)


def test_capabilities_advertise_links_and_follow_the_style_field() -> None:

    datoviz = pytest.importorskip("datoviz")
    caps = gsp_capability_snapshot_from_datoviz(None, dvz=datoviz)
    assert caps.layout_capability.view2d_links == "native"
    provider = caps.axis_providers[0]
    assert provider.supports_tick_visibility == tick_label_visibility_ready(datoviz)


def _render_top(scene):
    from gsp.backends import SessionRequest
    from gsp_datoviz._fixed_aspect import native_plot_rect
    from gsp_datoviz.session import DatovizSession

    with DatovizSession(request=SessionRequest()) as session:
        renderer = session.render(scene)
        png = renderer.capture_png_bytes()
        renderer.activate_panel("panel:top")
        plot = native_plot_rect(renderer.dvz, renderer.panel)
    return plot, png


@native
def test_hidden_tick_labels_free_the_top_reserve_and_keep_the_axis() -> None:
    import datoviz

    if not tick_label_visibility_ready(datoviz):
        pytest.skip("Datoviz wheel lacks DvzAxisStyle.show_tick_labels")
    hidden_plot, hidden_png = _render_top(shared_x_scene(hide_top_labels=True))
    shown_plot, shown_png = _render_top(shared_x_scene(hide_top_labels=False))
    assert hidden_png != shown_png
    # Without tick labels the bottom reserve shrinks to the tick length plus spacing.
    assert hidden_plot.height > shown_plot.height + 8.0
    assert hidden_plot.width == pytest.approx(shown_plot.width, abs=0.5)


def test_live_navigation_adopts_a_linked_view_with_a_new_revision() -> None:
    from gsp.protocol import (
        LogicalPixelRect,
        View2DNavigationController,
        View2DNavigationInputAdapter,
    )
    from gsp_datoviz.navigation import _DatovizLiveView2DNavigation

    view = shared_x_scene().views2d[1]
    nav = _DatovizLiveView2DNavigation.__new__(_DatovizLiveView2DNavigation)
    nav.view = view
    nav.revision_index = 1
    nav.layout_snapshot_id = "layout:datoviz-live"
    nav.controller = View2DNavigationController(
        id="nav:x",
        panel_id=view.panel_id,
        view_id=view.id,
        current_view2d_revision="view-rev:datoviz-live-1",
        home_view=view,
    )
    nav.adapter = View2DNavigationInputAdapter(
        controller_id="nav:x",
        view2d_revision="view-rev:datoviz-live-1",
        panel_rect=LogicalPixelRect(0.0, 0.0, 100.0, 100.0),
        layout_snapshot_id="layout:datoviz-live",
    )
    linked = replace(view, x_range=(3.0, 4.0))
    nav.accept_linked_view(linked)
    assert nav.view == linked
    assert nav.controller.current_view2d_revision == "view-rev:datoviz-live-2"
    assert nav.controller.home_view == view
    with pytest.raises(ValueError, match="different View2D"):
        nav.accept_linked_view(shared_x_scene().views2d[0])


def test_title_alignment_needs_the_native_align_flags() -> None:
    from gsp_datoviz._titles import title_alignment_ready

    names = ("dvz_panel_title_desc", "dvz_panel_title", "dvz_panel_title_set_style")
    base = {name: (lambda *a: None) for name in (*names, "dvz_text_style")}
    assert not title_alignment_ready(SimpleNamespace(**base))
    flags = {"DVZ_PANEL_TITLE_ALIGN_LEFT": 2, "DVZ_PANEL_TITLE_ALIGN_RIGHT": 4}
    assert title_alignment_ready(SimpleNamespace(**base, **flags))
    assert not title_alignment_ready(None)
