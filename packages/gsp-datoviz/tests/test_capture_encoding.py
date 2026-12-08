"""Validate lossless capture pixels with an independent PNG decoder."""

from io import BytesIO

import numpy as np
import pytest

from gsp_datoviz.capture import _encode_rgba8_png


@pytest.mark.parametrize("size", [(1, 1), (7, 3), (131, 257)])
def test_capture_png_preserves_pixels_alpha_and_row_order(size):
    Image = pytest.importorskip("PIL.Image")
    width, height = size
    rng = np.random.default_rng(42)
    rgba = rng.integers(0, 256, (height, width, 4), dtype=np.uint8)
    rgba[0, 0] = (255, 0, 127, 0)
    if height > 1:
        rgba[-1, -1] = (0, 128, 255, 255)
    encoded = _encode_rgba8_png(width, height, rgba.tobytes())
    with Image.open(BytesIO(encoded)) as decoded:
        assert decoded.format == "PNG"
        assert decoded.mode == "RGBA"
        assert decoded.size == size
        np.testing.assert_array_equal(np.asarray(decoded), rgba)


@pytest.mark.parametrize("size", [(0, 1), (1, 0), (-1, 2)])
def test_capture_png_rejects_nonpositive_dimensions(size):
    with pytest.raises(ValueError, match="dimensions must be positive"):
        _encode_rgba8_png(*size, b"")


@pytest.mark.parametrize("payload", [b"", b"123", b"12345"])
def test_capture_png_rejects_incorrect_payload_length(payload):
    with pytest.raises(ValueError, match="exactly 4 bytes"):
        _encode_rgba8_png(1, 1, payload)
