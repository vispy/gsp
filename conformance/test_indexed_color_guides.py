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
