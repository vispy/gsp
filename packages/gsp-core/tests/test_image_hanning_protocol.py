"""GSP-VIS-021 Hanning image interpolation contract values."""

from gsp.protocol import IMAGE_VISUAL_HANNING_CAPABILITY, ImageInterpolation


def test_hanning_is_a_named_interpolation_with_a_capability() -> None:
    assert ImageInterpolation("hanning") is ImageInterpolation.HANNING
    assert IMAGE_VISUAL_HANNING_CAPABILITY == "imagevisual.interpolation.hanning.v1"
