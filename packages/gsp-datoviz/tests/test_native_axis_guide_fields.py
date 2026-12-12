"""Native realization of AxisGuide visible, spine_visible, per-axis grid and TickSpecKind.NONE."""

from io import BytesIO
import json
import os

import numpy as np
import pytest
from conformance.p038_support import single_panel_scene
from gsp.backends import SessionRequest
from gsp.protocol import (
    AxisDimension,
    AxisGuide,
    AxisGuideStyle,
    AxisSide,
    CanvasSize,
    CoordinateSpace,
    PointVisual,
    TickSpec,
    TickSpecKind,
    View2D,
)
from gsp_datoviz.session import DatovizSession

pytestmark = pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native runtime and shared GPU lease",
)

CASES = {
    "default": ({}, {}),
    "x-hidden": ({"visible": False}, {}),
    "y-hidden": ({}, {"visible": False}),
    "both-hidden": ({"visible": False}, {"visible": False}),
    "x-no-ticks": (
        {
            "tick_spec": TickSpec(TickSpecKind.NONE, target_count=None),
            "style": AxisGuideStyle(axis_label_rgba=(0.0, 0.0, 1.0, 1.0)),
        },
        {},
    ),
    "spines-hidden": ({"spine_visible": False}, {"spine_visible": False}),
    "y-grid-only": ({"grid_visible": False}, {"grid_visible": True}),
    "x-grid-only": ({"grid_visible": True}, {"grid_visible": False}),
}


def _render(name, tmp_path):
    import datoviz as dvz
    from PIL import Image

    x_kw, y_kw = CASES[name]
    view = View2D("view:fields", "panel:main", x_range=(0, 10), y_range=(0, 10))
    scene = single_panel_scene(
        id=f"scene:{name}",
        view2d=view,
        canvas_size=CanvasSize.host_logical_px(480, 360),
        axis_guides=(
            AxisGuide("guide:x", view.id, AxisDimension.X, AxisSide.BOTTOM, label_text="X", **x_kw),
            AxisGuide("guide:y", view.id, AxisDimension.Y, AxisSide.LEFT, label_text="Y", **y_kw),
        ),
        visuals=(
            PointVisual(
                "visual:marker",
                np.asarray([[5, 5]], dtype=np.float32),
                colors=np.asarray([[230, 60, 60, 255]], dtype=np.uint8),
                sizes=12,
                coordinate_space=CoordinateSpace.DATA,
            ),
        ),
    )
    with DatovizSession(request=SessionRequest()) as session:
        renderer = session.render(scene)
        png = renderer.capture_png_bytes()
        (tmp_path / f"{name}.png").write_bytes(png)
        snapshot = dvz.dvz_panel_resolve_frame(renderer.panel)
        assert snapshot
        try:
            info = dvz.DvzPanelFrameInfo()
            assert dvz.dvz_panel_frame_info(snapshot, info)
            roles = []
            for index in range(dvz.dvz_panel_frame_guide_count(snapshot)):
                guide = dvz.DvzGuideLayout()
                assert dvz.dvz_panel_frame_guide_layout(snapshot, index, guide)
                roles.append((int(guide.role), int(guide.guide_id), bool(guide.has_box)))
            plot = tuple(getattr(info.plot_rect_px, k) for k in ("x", "y", "width", "height"))
        finally:
            dvz.dvz_panel_frame_unref(snapshot)
    rgba = np.asarray(Image.open(BytesIO(png)).convert("RGBA"))
    axis_ids = {
        "x": [g for r, g, _ in roles if r == dvz.DVZ_GUIDE_ROLE_X_AXIS],
        "y": [g for r, g, _ in roles if r == dvz.DVZ_GUIDE_ROLE_Y_AXIS],
    }
    labels = {
        k: sum(1 for r, g, _ in roles if r == dvz.DVZ_GUIDE_ROLE_AXIS_TICK_LABEL and g in ids)
        for k, ids in axis_ids.items()
    }
    return {"plot": plot, "labels": labels, "rgba": rgba}


def _dark_fraction(rgba, rows, cols, along):
    """Largest fraction of dark pixels along one line (``along`` = 1: rows, 0: columns)."""
    dark = rgba[rows, cols, :3].astype(int).sum(axis=-1) < 200
    return float(dark.mean(axis=along).max())


def _grey_lines(rgba, plot, axis):
    """Count interior grey grid-like lines crossing the plot along ``axis``."""
    x, y, w, h = (int(round(v)) for v in plot)
    inner = rgba[y + 4 : y + h - 4, x + 4 : x + w - 4, :3].astype(int)
    grey = (
        (np.abs(inner - inner.mean(axis=-1, keepdims=True)).max(-1) < 12)
        & (inner.mean(-1) < 225)
        & (inner.mean(-1) > 60)
    )
    profile = grey.mean(axis=0 if axis == "x" else 1)  # x grid = vertical lines (columns)
    return int(np.sum(np.diff((profile > 0.5).astype(int)) == 1))


def test_native_axis_guide_fields(tmp_path):
    results = {name: _render(name, tmp_path) for name in CASES}
    evidence = {name: {"plot": r["plot"], "labels": r["labels"]} for name, r in results.items()}
    base = results["default"]
    assert base["labels"]["x"] > 0 and base["labels"]["y"] > 0
    # Hidden axes have no tick labels and give their reserve back to the plot.
    assert results["x-hidden"]["labels"]["x"] == 0 and results["x-hidden"]["labels"]["y"] > 0
    assert results["x-hidden"]["plot"][3] > base["plot"][3]
    assert results["y-hidden"]["labels"]["y"] == 0 and results["y-hidden"]["labels"]["x"] > 0
    assert results["y-hidden"]["plot"][2] > base["plot"][2]
    both = results["both-hidden"]
    assert both["labels"] == {"x": 0, "y": 0}
    # TickSpecKind.NONE: no X tick labels, the axis itself stays.
    assert results["x-no-ticks"]["labels"]["x"] == 0
    assert results["x-no-ticks"]["labels"]["y"] > 0
    # The blue X must survive an empty tick record, with its ink below the plot.
    empty = results["x-no-ticks"]
    x, y, w, h = (int(round(v)) for v in empty["plot"])
    rgb = empty["rgba"][y + h :, x : x + w, :3].astype(int)
    ink = (rgb[:, :, 2] - rgb[:, :, :2].max(axis=2)) > 60
    assert np.count_nonzero(ink) >= 5
    # Spines: the dark line along the plot's bottom/left edge disappears.
    for name in ("default", "spines-hidden"):
        x, y, w, h = (int(round(v)) for v in results[name]["plot"])
        rgba = results[name]["rgba"]
        bottom = _dark_fraction(rgba, slice(y + h - 3, y + h + 3), slice(x + 10, x + w - 10), 1)
        left = _dark_fraction(rgba, slice(y + 10, y + h - 10), slice(x - 3, x + 3), 0)
        evidence[name]["spine_dark_fraction"] = {"bottom": bottom, "left": left}
    assert evidence["default"]["spine_dark_fraction"]["bottom"] > 0.8
    assert evidence["spines-hidden"]["spine_dark_fraction"]["bottom"] < 0.2
    assert evidence["spines-hidden"]["spine_dark_fraction"]["left"] < 0.2
    # Per-axis grids: only the requested family of lines is drawn.
    for name in ("default", "y-grid-only", "x-grid-only"):
        r = results[name]
        evidence[name]["grid_lines"] = {a: _grey_lines(r["rgba"], r["plot"], a) for a in "xy"}
    assert evidence["y-grid-only"]["grid_lines"]["y"] >= 3
    assert evidence["y-grid-only"]["grid_lines"]["x"] == 0
    assert evidence["x-grid-only"]["grid_lines"]["x"] >= 3
    assert evidence["x-grid-only"]["grid_lines"]["y"] == 0
    (tmp_path / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
