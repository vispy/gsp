"""Native call ordering, capability rejection and partial-failure containment."""

from dataclasses import replace
import ctypes
from types import SimpleNamespace

import numpy as np
import pytest

from gsp import FigureLayerSession, Scene
from gsp.backends import SessionRequest
from gsp.protocol import (
    CanvasSize,
    FigureImageLayer,
    FigureLayerPhase,
    Panel,
    full_target_panel_layout,
)
from gsp.updates import FIGURE_LAYERS_CAPABILITY
from gsp_datoviz import session as session_module
from gsp_datoviz._state import DatovizV04Unsupported
from gsp_datoviz.capabilities import datoviz_v04_capability_snapshot
from gsp_datoviz.figure_layers import figure_layers_ready
from gsp_datoviz.session import DatovizSession
from test_datoviz_v04_protocol_renderer import FakeDatovizV04


class LayerFacade(FakeDatovizV04):
    DVZ_ALPHA_BLENDED = 1

    def __init__(self):
        super().__init__()
        self.uploads = 0
        self.fail_at = None
        self.fields = 0
        self.panels = 0
        self.images = 0

    def dvz_panel_full(self, figure):
        self.panels += 1
        panel = f"panel:{self.panels}"
        self.calls.append(("panel_full", figure, panel))
        return panel

    def dvz_panel_clear_background(self, panel):
        self.calls.append(("clear_background", panel))
        return 0

    def dvz_visual_attach_desc(self):
        return SimpleNamespace(coord_space=0)

    def dvz_visual_set_depth_test(self, visual, enabled):
        self.calls.append(("depth", visual, enabled))
        return 0

    def dvz_view_set_render_enabled(self, view, enabled):
        self.calls.append(("render_enabled", view, enabled))
        return 0

    def dvz_image(self, scene, flags):
        self.images += 1
        return f"image:{self.images}"

    def dvz_sampled_field(self, scene, desc):
        self.fields += 1
        return f"field:{self.fields}"

    def dvz_sampled_field_set_data(self, field, view):
        self.uploads += 1
        self.calls.append(("sampled_field_set_data", field, view))
        return self.uploads != self.fail_at


def snapshot():
    return Scene(
        "scene:layers",
        (Panel("panel:main"),),
        full_target_panel_layout("panel:main"),
        canvas_size=CanvasSize.pixel_exact(10, 8),
        figure_layers=(
            FigureImageLayer(
                "layer:under", np.zeros((8, 10, 4), np.uint8), FigureLayerPhase.UNDERLAY
            ),
            FigureImageLayer(
                "layer:over", np.zeros((8, 10, 4), np.uint8), FigureLayerPhase.OVERLAY
            ),
        ),
    )


def test_native_order_retained_resources_and_suspended_failure(monkeypatch):
    fake = LayerFacade()
    monkeypatch.setattr(session_module, "import_datoviz_v04", lambda: fake)
    scene = snapshot()
    with DatovizSession(request=SessionRequest()) as session:
        assert isinstance(session, FigureLayerSession)
        assert FIGURE_LAYERS_CAPABILITY in session.capabilities.extensions
        renderer = session.render(scene)
        panels = [c[2] for c in fake.calls if c[0] == "panel_full"]
        assert [c[0] for c in fake.calls if c[0] in ("panel", "panel_full")] == [
            "panel_full",
            "panel",
            "panel_full",
        ]
        attachments = [c for c in fake.calls if c[0] == "add_visual"]
        assert [c[1] for c in attachments] == panels
        assert all(c[3].coord_space == fake.DVZ_VISUAL_COORD_VIEW for c in attachments)
        handles = dict(renderer.figure_layer_handles)
        renderer.offscreen_view = "offscreen"
        updated = tuple(replace(x, image=np.full_like(x.image, 128)) for x in scene.figure_layers)
        before_update = len(fake.calls)
        assert session.update_figure_layers(updated, expected_revision=0) == 1
        assert not any(c[0] == "set_data" for c in fake.calls[before_update:])
        assert renderer.figure_layer_handles == handles
        assert fake.fields == 2
        assert [c[2] for c in fake.calls if c[0] == "render_enabled"] == [False, True]
        before = len(fake.calls)
        with pytest.raises(ValueError, match="revision"):
            session.update_figure_layers(updated, expected_revision=0)
        assert len(fake.calls) == before
        fake.fail_at = fake.uploads + 2
        with pytest.raises(DatovizV04Unsupported, match="upload failed"):
            session.update_figure_layers(scene.figure_layers, expected_revision=1)
        assert renderer.figure_layers_held
        assert [c for c in fake.calls if c[0] == "render_enabled"][-1][2] is False
        assert session._scene_revisions[scene.id] == 1
        with pytest.raises(RuntimeError, match="held"):
            renderer.capture_png_bytes()
        with pytest.raises(RuntimeError, match="close or render"):
            session.scene_revision()
    assert fake.destroyed


def test_missing_api_and_size_reject_before_scene_allocation(monkeypatch):
    fake = LayerFacade()
    fake.dvz_panel_clear_background = None
    assert not figure_layers_ready(fake)
    assert FIGURE_LAYERS_CAPABILITY not in datoviz_v04_capability_snapshot(fake).extensions
    monkeypatch.setattr(session_module, "import_datoviz_v04", lambda: fake)
    with DatovizSession(request=SessionRequest()) as session:
        with pytest.raises(ValueError, match="does not support"):
            session.render(snapshot())
    assert not any(c[0] == "scene" for c in fake.calls)
    fake = LayerFacade()
    monkeypatch.setattr(session_module, "import_datoviz_v04", lambda: fake)
    with DatovizSession(request=SessionRequest()) as session:
        with pytest.raises(ValueError, match="physical target"):
            session.render(replace(snapshot(), canvas_size=CanvasSize.pixel_exact(11, 8)))
    assert not any(c[0] == "scene" for c in fake.calls)


def test_initial_layer_upload_failure_releases_scene(monkeypatch):
    fake = LayerFacade()
    fake.fail_at = 1
    monkeypatch.setattr(session_module, "import_datoviz_v04", lambda: fake)
    with DatovizSession(request=SessionRequest()) as session:
        with pytest.raises(DatovizV04Unsupported, match="upload failed"):
            session.render(snapshot())
    assert fake.destroyed


@pytest.mark.parametrize("factory", ["dvz_panel_full", "dvz_image", "dvz_sampled_field"])
def test_null_layer_allocation_stops_before_upload_and_releases_scene(monkeypatch, factory):
    fake = LayerFacade()
    monkeypatch.setattr(fake, factory, lambda *args: ctypes.c_void_p())
    monkeypatch.setattr(session_module, "import_datoviz_v04", lambda: fake)
    with DatovizSession(request=SessionRequest()) as session:
        with pytest.raises(DatovizV04Unsupported, match="allocation failed"):
            session.render(snapshot())
    assert fake.destroyed
    assert fake.uploads == 0
