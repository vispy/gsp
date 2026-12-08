"""RC3 batched-upload contract: metadata follows successful copied writes."""

from types import SimpleNamespace

import numpy as np
import pytest
from gsp.protocol import PointVisual
from gsp_datoviz.frame_data import apply


@pytest.mark.parametrize("batched", [True, False])
def test_data_upload_path_commits_retained_metadata_only_after_success(batched):
    calls = []
    positions = np.array([[0, 0], [1, 1]], dtype=np.float64)
    visual = PointVisual("points", positions, colors=np.full((2, 4), 255, np.uint8))
    attrs = [
        ("position", np.column_stack((positions, [0, 0])).astype(np.float32)),
        ("color", np.full((2, 4), 255, dtype=np.uint8)),
        ("size", np.ones(2, dtype=np.float32)),
    ]
    api = SimpleNamespace(
        dvz_visual_set_data=lambda *args: calls.append(("single", args)) or 0,
        dvz_visual_set_alpha_mode=lambda *args: 0,
    )
    if batched:
        api.dvz_visual_set_data_many = lambda *args: calls.append(("batch", args)) or 0
    prior = np.zeros_like(positions)
    upload = SimpleNamespace(visual_id="points", positions=prior)
    renderer = SimpleNamespace(
        dvz=api, panel_id="original", retained_view2d_position_uploads=[upload], scalar_visuals={}
    )
    renderer.activate_panel = lambda panel: setattr(renderer, "panel_id", panel)
    counts = {"point_visual_updates": 0, "point_items_uploaded": 0}
    apply([(visual, "target", "native", attrs, False, None)], renderer, counts)
    assert [kind for kind, _ in calls] == (["batch"] if batched else ["single"] * 3)
    if batched:
        assert calls[0][1][1] is attrs
    assert upload.positions is visual.positions
    assert counts == {"point_visual_updates": 1, "point_items_uploaded": 2}
    assert renderer.panel_id == "original"


def test_rejected_atomic_batch_preserves_metadata_and_restores_active_panel():
    prior = np.zeros((2, 2))
    upload = SimpleNamespace(visual_id="points", positions=prior)
    calls = []
    api = SimpleNamespace(
        dvz_visual_set_data_many=lambda *args: -1,
        dvz_visual_set_alpha_mode=lambda *args: calls.append("alpha") or 0,
    )
    renderer = SimpleNamespace(
        dvz=api, panel_id="original", retained_view2d_position_uploads=[upload], scalar_visuals={}
    )
    renderer.activate_panel = lambda panel: setattr(renderer, "panel_id", panel)
    counts = {"point_visual_updates": 0, "point_items_uploaded": 0}
    visual = PointVisual("points", np.ones((2, 2)), colors=np.full((2, 4), 255, np.uint8))
    with pytest.raises(ValueError, match="frame attribute update failed"):
        apply(
            [
                (
                    visual,
                    "target",
                    "native",
                    [("position", np.ones((2, 3), np.float32))],
                    False,
                    None,
                )
            ],
            renderer,
            counts,
        )
    assert upload.positions is prior
    assert counts == {"point_visual_updates": 0, "point_items_uploaded": 0}
    assert not calls
    assert renderer.panel_id == "original"
