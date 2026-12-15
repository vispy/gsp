"""GSP-VIS-021: Datoviz realizes Hanning images with DVZ_IMAGE_SAMPLING_HANNING."""

from __future__ import annotations

import io
import os

import numpy as np
import pytest
from conformance.image_hanning_support import hanning_row, two_texel_scene
from gsp.protocol import IMAGE_VISUAL_HANNING_CAPABILITY, ImageInterpolation
from gsp_datoviz.capabilities import gsp_capability_snapshot_from_datoviz
from gsp_datoviz.native_api import image_hanning_ready

native = pytest.mark.skipif(
    os.environ.get("GSP_NATIVE_AXIS_QUALIFICATION") != "1",
    reason="requires native runtime and shared GPU lease",
)


def test_capability_follows_the_sampling_enum() -> None:

    datoviz = pytest.importorskip("datoviz")
    caps = gsp_capability_snapshot_from_datoviz(None, dvz=datoviz)
    advertised = IMAGE_VISUAL_HANNING_CAPABILITY in caps.view3d_capabilities
    assert advertised == image_hanning_ready(datoviz)


def test_engines_without_hanning_refuse_it() -> None:
    from gsp_datoviz.native_api import DatovizV04Unsupported, _image_sampling_value

    class _Old:
        DVZ_IMAGE_SAMPLING_NEAREST = 0
        DVZ_IMAGE_SAMPLING_LINEAR = 1

        @staticmethod
        def dvz_image_set_sampling(visual, value):
            return 0

    with pytest.raises(DatovizV04Unsupported, match="Hanning"):
        _image_sampling_value(_Old(), ImageInterpolation.HANNING)


@native
def test_upsampled_hanning_is_a_cosine_ramp() -> None:
    import datoviz
    from PIL import Image
    from gsp.backends import SessionRequest
    from gsp_datoviz.session import DatovizSession

    if not image_hanning_ready(datoviz):
        pytest.skip("Datoviz wheel lacks Hanning image sampling")
    rows = {}
    for mode in (ImageInterpolation.NEAREST, ImageInterpolation.HANNING):
        with DatovizSession(request=SessionRequest()) as session:
            png = session.render(two_texel_scene(mode)).capture_png_bytes()
        rgba = np.asarray(Image.open(io.BytesIO(png)).convert("RGBA")).astype(float)
        rows[mode] = rgba[rgba.shape[0] // 2, :, 0]
    # The NEAREST render locates the image: its black left texel is half the width.
    black = np.flatnonzero(rows[ImageInterpolation.NEAREST] < 128)
    start, width = int(black[0]), 2 * len(black)
    row = rows[ImageInterpolation.HANNING][start : start + width]
    assert np.max(np.abs(row - hanning_row(width))) <= 4.0
