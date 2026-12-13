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
