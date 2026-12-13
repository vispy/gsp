"""Both adapters preserve source bands independently of normalization."""

from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from matplotlib.figure import Figure
import pytest
from gsp.protocol import (
    BoundaryNormalize,
    ColorScale,
    ListedPalette,
    ColorbarBody,
    ColorbarBodyKind,
    ColorbarGuide,
    ColorbarSpacing,
    ContourBands,
    PrimitiveVisual,
    PrimitiveTopology,
    ScalarColorEncoding,
    ScalarColorDomain,
    ScalarColorSlot,
    QueryResult,
    QueryStatus,
)
from gsp_matplotlib.protocol_renderer import render_colorbar_guide
from gsp_datoviz._color_plan import check_color_plan
from gsp_datoviz._state import DatovizV04Unsupported, _ScalarVisualData
from gsp_datoviz.colors import _scalar_payload_for_query_result


def _case():
    palette = ListedPalette(
        np.array([[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]], dtype=np.uint8)
    )
    scale = ColorScale(
        "scale", palette, BoundaryNormalize(np.array([0.0, 2.0, 8.0]), np.array([0, 2]))
    )
    bands = ContourBands("bands", np.array([0.0, 1.0, 3.0, 8.0]), np.array([0.5, 2.0, 5.5]))
    guide = ColorbarGuide(
        "guide",
        "panel",
        "scale",
        body=ColorbarBody(ColorbarBodyKind.BANDS, "bands"),
        ticks=(0.0, 1.0, 3.0, 8.0),
        tick_labels=("a", "b", "c", "d"),
        inverted=True,
    )
    return scale, bands, guide


@pytest.mark.parametrize("spacing", list(ColorbarSpacing))
def test_band_guide_positions_and_inversion(spacing):
    scale, bands, guide = _case()
    bar = render_colorbar_guide(
        Figure().subplots(),
        replace(guide, spacing=spacing),
        color_scales={scale.id: scale},
        bands=bands,
    )
    assert bar.long_axis.get_inverted()
    expected = bands.edges / 8 if spacing is ColorbarSpacing.PROPORTIONAL else np.linspace(0, 1, 4)
    np.testing.assert_allclose(bar.get_ticks(), expected)
    assert tuple(t.get_text() for t in bar.long_axis.get_ticklabels()) == guide.tick_labels
    with pytest.raises(DatovizV04Unsupported, match="missing dvz_colorbar_set_plan"):
        check_color_plan(SimpleNamespace(), guide, scale, bands)


def test_native_triangle_identity_skips_empty_band():
    scale, bands, _ = _case()
    values = np.repeat(bands.representatives[[0, 2]], 3)
    encoding = ScalarColorEncoding(
        ScalarColorSlot.COLOR,
        values,
        scale.id,
        domain=ScalarColorDomain.VERTEX,
        bands_id=bands.id,
        band_ordinals=np.array([0, 2]),
    )
    visual = PrimitiveVisual(
        "v",
        PrimitiveTopology.TRIANGLE_LIST,
        np.array([[0.0, 0.0], [1, 0], [1, 1], [1, 2], [1, 1], [0, 2]]),
        colors=None,
        color_encoding=encoding,
    )
    metadata = _ScalarVisualData(
        "v", "primitive", "triangle", encoding.slot, values, scale, triangles=visual, bands=bands
    )

    def hit(index):
        return _scalar_payload_for_query_result(
            metadata,
            QueryResult(
                "q",
                QueryStatus.HIT,
                True,
                (0.5, 0.5),
                visual_id="v",
                visual_family="primitive",
                item_id=index,
            ),
        )

    payload = hit(1)
    assert payload.source_value is None and payload.representative_value == 5.5
    assert payload.face_index == 1 and payload.band_ordinal == 2 and payload.lut_index == 2
    assert hit(2) is None


def test_bad_color_and_missing_source_survive_both_adapter_queries():
    from gsp.protocol import ImageVisual, ExtremeColors
    from gsp_datoviz.geometry import _rgba8_image_visual
    from gsp_matplotlib.protocol_query import _image_color_query_payload

    scale, _, _ = _case()
    scale = replace(scale, extremes=ExtremeColors(bad=(40, 100, 170, 255)))
    visual = ImageVisual(
        "image",
        np.array([[2.0, 0.0]]),
        extent=(0.0, 2.0, 0.0, 1.0),
        color_scale_id=scale.id,
        valid=np.array([[False, False]]),
        invalid_reasons=np.array([[1, 2]], dtype=np.uint8),
    )
    scales = {scale.id: scale}
    data = _rgba8_image_visual(visual, color_scales=scales)
    np.testing.assert_array_equal(data, [[[40, 100, 170, 255]] * 2])
    metadata = _ScalarVisualData(
        "image",
        "image",
        "texel",
        ScalarColorSlot.IMAGE,
        visual.image,
        scale,
        image=visual,
        valid=visual.valid,
        invalid_reasons=visual.invalid_reasons,
    )
    for col, reason in enumerate(("masked", "nonfinite")):
        _, mpl = _image_color_query_payload(
            visual, visual.image[0, col], 0, col, color_scales=scales
        )
        native = _scalar_payload_for_query_result(
            metadata,
            QueryResult(
                "q",
                QueryStatus.HIT,
                True,
                (0.5, 0.5),
                visual_id="image",
                visual_family="image",
                texel=(0, col),
            ),
        )
        assert mpl == native
        assert mpl.invalid_reason == reason and mpl.source_value == (2 if col == 0 else None)


def test_log_tick_positions_and_literal_dollar_text():
    from gsp.protocol import ColorbarAxisTransform, LogNormalize, TextMarkup

    scale, _, _ = _case()
    scale = replace(scale, normalize=LogNormalize(0.1, 100))
    guide = ColorbarGuide(
        "guide",
        "panel",
        "scale",
        axis_transform=ColorbarAxisTransform.LOG,
        ticks=(0.1, 1.0, 100.0),
        tick_labels=("$value$", "$10^0$", "100"),
        tick_label_markups=(TextMarkup.PLAIN, TextMarkup.MATHTEXT, TextMarkup.PLAIN),
        minor_ticks=(3.0, 10.0, 30.0),
        minor_tick_labels=("three", "$10^1$", ""),
        minor_tick_label_markups=(TextMarkup.PLAIN, TextMarkup.MATHTEXT, TextMarkup.PLAIN),
    )
    bar = render_colorbar_guide(Figure().subplots(), guide, color_scales={scale.id: scale})
    np.testing.assert_allclose(bar.get_ticks(), [0, 1 / 3, 1])
    np.testing.assert_allclose(bar.get_ticks(minor=True), (np.log10(guide.minor_ticks) + 1) / 3)
    assert [t.get_parse_math() for t in bar.long_axis.get_majorticklabels()] == [False, True, False]
    assert [t.get_parse_math() for t in bar.long_axis.get_minorticklabels()] == [False, True, False]


def test_measured_guide_query_and_atomic_color_replacement(monkeypatch):
    from gsp import Scene
    from gsp.backends import SessionRequest
    from gsp.protocol import (
        COLORBAR_QUERY_V2_KIND,
        ImageVisual,
        Panel,
        VisualAttachment,
        full_target_panel_layout,
        QueryRequest,
        QueryCoordinateSpace,
        QueryScope,
    )
    from gsp_matplotlib.session import MatplotlibSession

    scale, bands, guide = _case()
    visual = ImageVisual(
        "image", np.array([[0.4, 2.0, 5.0]]), (0, 1, 0, 1), color_scale_id=scale.id
    )
    guide = replace(
        guide,
        linked_visual_ids=(visual.id,),
        body=ColorbarBody(ColorbarBodyKind.BINS),
        ticks=(0.0, 2.0, 8.0),
        tick_labels=("small", "medium", "large"),
    )
    scene = Scene(
        "scene",
        (Panel("panel"),),
        full_target_panel_layout("panel"),
        visuals=(visual,),
        attachments=(VisualAttachment(visual.id, "panel"),),
        color_scales=(scale,),
        colorbar_guides=(guide,),
    )
    updated = replace(
        scene,
        visuals=(replace(visual, valid=np.array([[False, True, True]])),),
        colorbar_guides=(replace(guide, inverted=False, label="new"),),
    )
    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(scene)
        x, y, w, h = session._colorbar_rects(scene, result)[guide.id]
        request = QueryRequest(
            "guide-query",
            "panel",
            (x + 0.5 * w, y + 0.25 * h),
            QueryCoordinateSpace.PANEL,
            scope=QueryScope.GUIDES,
            requested_extension_payload_kinds=(COLORBAR_QUERY_V2_KIND,),
        )
        assert session.update_color_scene(replace(scene), expected_revision=0) == 0
        assert len(session._results) == 1
        first = session.query(request)
        assert first.hit and first.hits[0].extension_payload.interval_index == 0
        request = replace(request, layout_snapshot_id=first.layout_snapshot_id)

        def fail(*args):
            raise ValueError("late layout failure")

        with monkeypatch.context() as m:
            m.setattr(session, "_colorbar_rects", fail)
            assert session.query(request).status is QueryStatus.UNSUPPORTED
            with pytest.raises(ValueError, match="late layout failure"):
                session.update_color_scene(updated, expected_revision=0)
        assert session.query(request).hit and session.scene_revision() == 0
        assert session.update_color_scene(updated, expected_revision=0) == 1
        assert session.query(request).status is QueryStatus.STALE
        assert not session.inspect_scalar_color("image", index=(0, 0)).valid
        with pytest.raises(ValueError, match="stale"):
            session.update_color_scene(scene, expected_revision=0)
        assert len(session._results) == 1
        assert session.update_color_scene(scene, expected_revision=1) == 2
        assert session.inspect_scalar_color("image", index=(0, 0)).valid


def test_old_color_plan_struct_does_not_advertise_new_lifecycle():
    import ctypes
    from gsp_datoviz._color_plan import color_plan_ready

    class OldPlan(ctypes.Structure):
        _fields_ = [("struct_size", ctypes.c_uint32), ("flags", ctypes.c_uint32)]

    old = SimpleNamespace(
        DvzColorbarPlan=OldPlan,
        DvzColor=tuple,
        DvzRect=tuple,
        dvz_colorbar_plan=lambda: OldPlan(ctypes.sizeof(OldPlan), 0),
        dvz_colorbar_set_plan=lambda *args: 0,
        dvz_colorbar_body_rect_px=lambda *args: True,
    )
    assert not color_plan_ready(old)
    scale, bands, guide = _case()
    with pytest.raises(DatovizV04Unsupported, match="incompatible DvzColorbarPlan ABI"):
        check_color_plan(old, guide, scale, bands)
