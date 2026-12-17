from dataclasses import fields

import pytest

from gsp.protocol import (
    ClipScope,
    EXPLICIT_PANEL_LAYOUT_V1_KIND,
    ExplicitPanelLayoutV1,
    LogicalPixelRect,
    NormalizedRenderTargetRect,
    Panel,
    PanelPlacement,
    RenderTarget,
    ResolvedLayoutSnapshot,
    ResolvedPanelLayout,
    VisualAttachment,
    quantize_normalized_edge,
    resolve_panel_layout_intent,
    resolved_attachment_clip_rect,
)


def test_panel_is_identity_only() -> None:
    # Identity plus the one optional C-ALPHA render hint (GSP-SCENE-060); still closed.
    assert tuple(field.name for field in fields(Panel)) == ("id", "msaa_samples")
    assert Panel(id="panel:main").id == "panel:main"
    with pytest.raises(TypeError):
        Panel(id="panel:main", figure_id="figure:main")  # type: ignore[call-arg]


def test_explicit_layout_resolves_with_canonical_quantizer() -> None:
    layout = ExplicitPanelLayoutV1(
        placements=(
            PanelPlacement(
                panel_id="panel:left",
                allocation_rect=NormalizedRenderTargetRect(0.0, 0.0, 0.5, 1.0),
            ),
            PanelPlacement(
                panel_id="panel:right",
                allocation_rect=NormalizedRenderTargetRect(0.5, 0.0, 0.5, 1.0),
            ),
        )
    )
    assert layout.kind == EXPLICIT_PANEL_LAYOUT_V1_KIND
    resolved = resolve_panel_layout_intent(layout, RenderTarget(801, 601))
    assert resolved[0].panel_rect_px == LogicalPixelRect(0, 0, 401, 601)
    assert resolved[1].panel_rect_px == LogicalPixelRect(401, 0, 400, 601)


@pytest.mark.parametrize(
    ("coordinate", "extent", "expected"),
    [(0.0, 5, 0), (0.1, 5, 1), (0.5, 5, 3), (0.9, 5, 5), (1.0, 5, 5)],
)
def test_quantize_normalized_edge_golden(coordinate: float, extent: int, expected: int) -> None:
    assert quantize_normalized_edge(coordinate, extent) == expected


def test_touching_is_allowed_but_overlap_is_rejected() -> None:
    touching = (
        PanelPlacement("panel:a", NormalizedRenderTargetRect(0.0, 0.0, 0.5, 1.0)),
        PanelPlacement("panel:b", NormalizedRenderTargetRect(0.5, 0.0, 0.5, 1.0)),
    )
    ExplicitPanelLayoutV1(touching)
    with pytest.raises(ValueError, match="overlap"):
        ExplicitPanelLayoutV1(
            (
                touching[0],
                PanelPlacement("panel:b", NormalizedRenderTargetRect(0.49, 0.0, 0.51, 1.0)),
            )
        )


def test_zero_resolved_area_fails_closed() -> None:
    layout = ExplicitPanelLayoutV1(
        (
            PanelPlacement(
                "panel:tiny",
                NormalizedRenderTargetRect(0.0, 0.0, 0.001, 1.0),
            ),
        )
    )
    with pytest.raises(ValueError, match="zero logical-pixel area"):
        resolve_panel_layout_intent(layout, RenderTarget(10, 10))


@pytest.mark.parametrize("scope", list(ClipScope))
def test_attachment_clip_scope_is_explicit_and_closed(scope: ClipScope) -> None:
    attachment = VisualAttachment(
        visual_id="visual:main",
        panel_id="panel:main",
        view_id="view:main",
        clip_scope=scope,
    )
    assert attachment.clip_scope is scope


def test_attachment_clip_scope_defaults_to_plot_and_rejects_unknown() -> None:
    attachment = VisualAttachment(
        visual_id="visual:main",
        panel_id="panel:main",
        view_id="view:main",
    )
    assert attachment.clip_scope is ClipScope.PLOT
    with pytest.raises(ValueError, match="clip_scope"):
        VisualAttachment(
            visual_id="visual:main",
            panel_id="panel:main",
            view_id="view:main",
            clip_scope="viewport",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("scope", "expected"),
    [
        (ClipScope.PLOT, LogicalPixelRect(30, 40, 100, 80)),
        (ClipScope.PANEL, LogicalPixelRect(10, 20, 160, 120)),
        (ClipScope.RENDER_TARGET, LogicalPixelRect(0, 0, 200, 150)),
    ],
)
def test_resolved_attachment_clip_rect_selects_exact_scope(
    scope: ClipScope, expected: LogicalPixelRect
) -> None:
    snapshot = ResolvedLayoutSnapshot(
        snapshot_id="layout:clip",
        render_target=RenderTarget(200, 150),
        panels=(
            ResolvedPanelLayout(
                panel_id="panel:main",
                panel_rect_px=LogicalPixelRect(10, 20, 160, 120),
                plot_rect_px=LogicalPixelRect(30, 40, 100, 80),
            ),
        ),
    )
    attachment = VisualAttachment(
        visual_id="visual:main",
        panel_id="panel:main",
        view_id="view:main",
        clip_scope=scope,
    )
    assert resolved_attachment_clip_rect(attachment, snapshot) == expected


def _two_rows(**grid_kw):
    from gsp.protocol import AlignedPanelGridV1, PanelGridCell

    grid = AlignedPanelGridV1(
        2, 1, (PanelGridCell("panel:a", 0, 0), PanelGridCell("panel:b", 1, 0)), **grid_kw
    )
    placements = (
        PanelPlacement("panel:a", NormalizedRenderTargetRect(0.0, 0.0, 1.0, 0.5)),
        PanelPlacement("panel:b", NormalizedRenderTargetRect(0.0, 0.5, 1.0, 0.5)),
    )
    return ExplicitPanelLayoutV1(placements, aligned_grids=(grid,))


def test_aligned_grid_groups_placed_panels():
    layout = _two_rows(row_weights=(2.0, 1.0), row_gap_px=4.0)
    assert layout.aligned_grid_for("panel:b").row_weights == (2.0, 1.0)
    assert layout.aligned_grid_for("panel:c") is None
    assert layout.without_aligned_grids().aligned_grids == ()
    assert layout.without_aligned_grids().placements == layout.placements


@pytest.mark.parametrize(
    "kw, message",
    [
        ({"row_weights": (1.0,)}, "one weight per track"),
        ({"col_weights": (0.0,)}, "must be positive"),
        ({"row_gap_px": -1.0}, "non-negative"),
        ({"col_gap_px": float("nan")}, "finite"),
    ],
)
def test_aligned_grid_rejects_bad_tracks(kw, message):
    with pytest.raises(ValueError, match=message):
        _two_rows(**kw)


def test_aligned_grid_carries_script_set_plot_margins():
    from gsp.protocol import GridPlotMargins

    margins = GridPlotMargins(left=0.2, top=0.1)
    layout = _two_rows(min_plot_margins=margins)
    assert layout.aligned_grid_for("panel:a").min_plot_margins == margins
    assert (margins.right, margins.bottom) == (0.0, 0.0)
    assert _two_rows().aligned_grid_for("panel:a").min_plot_margins is None


@pytest.mark.parametrize(
    "kw, message",
    [
        ({"left": -0.1}, r"in \[0, 1\)"),
        ({"top": 1.0}, r"in \[0, 1\)"),
        ({"bottom": float("inf")}, "finite"),
        ({"left": 0.6, "right": 0.4}, "positive plot extent"),
        ({"top": 0.5, "bottom": 0.5}, "positive plot extent"),
    ],
)
def test_grid_plot_margins_reject_bad_values(kw, message):
    from gsp.protocol import GridPlotMargins

    with pytest.raises(ValueError, match=message):
        GridPlotMargins(**kw)


def test_aligned_grid_plot_margins_must_be_grid_plot_margins():
    with pytest.raises(TypeError, match="GridPlotMargins"):
        _two_rows(min_plot_margins=(0.1, 0.1, 0.1, 0.1))


def test_aligned_grid_cells_stay_inside_and_do_not_overlap():
    from gsp.protocol import AlignedPanelGridV1, PanelGridCell

    with pytest.raises(ValueError, match="outside the grid"):
        AlignedPanelGridV1(1, 1, (PanelGridCell("panel:a", 0, 0, row_span=2),))
    with pytest.raises(ValueError, match="overlaps"):
        AlignedPanelGridV1(
            2, 2, (PanelGridCell("panel:a", 0, 0, 2, 1), PanelGridCell("panel:b", 1, 0))
        )
    with pytest.raises(ValueError, match="at least one track"):
        PanelGridCell("panel:a", 0, 0, row_span=0)


def test_aligned_grid_panels_need_placements_and_one_grid():
    from gsp.protocol import AlignedPanelGridV1, PanelGridCell

    placement = (PanelPlacement("panel:a", NormalizedRenderTargetRect(0.0, 0.0, 1.0, 1.0)),)
    grid = AlignedPanelGridV1(1, 1, (PanelGridCell("panel:x", 0, 0),))
    with pytest.raises(ValueError, match="has no placement"):
        ExplicitPanelLayoutV1(placement, aligned_grids=(grid,))
    one = AlignedPanelGridV1(1, 1, (PanelGridCell("panel:a", 0, 0),))
    with pytest.raises(ValueError, match="two aligned grids"):
        ExplicitPanelLayoutV1(placement, aligned_grids=(one, one))


def test_cached_protocol_fields_never_bypass_value_validation():
    from gsp.scene import _validate_inert_annotation

    layout = ExplicitPanelLayoutV1(placements=())
    _validate_inert_annotation(layout, ExplicitPanelLayoutV1, "layout")
    object.__setattr__(layout, "kind", "unexpected")
    with pytest.raises(TypeError, match="invalid literal"):
        _validate_inert_annotation(layout, ExplicitPanelLayoutV1, "layout")
