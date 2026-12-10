"""GSP-VIS-021: Matplotlib draws Hanning images at the rgba stage."""

from conformance.image_hanning_support import two_texel_scene
from gsp.protocol import IMAGE_VISUAL_HANNING_CAPABILITY, ImageInterpolation


def test_hanning_maps_to_agg_hanning_at_the_rgba_stage() -> None:
    from gsp.backends import SessionRequest
    from gsp_matplotlib.capabilities import capability_snapshot
    from gsp_matplotlib.session import MatplotlibSession

    assert IMAGE_VISUAL_HANNING_CAPABILITY in capability_snapshot().view3d_capabilities
    with MatplotlibSession(request=SessionRequest()) as session:
        result = session.render(two_texel_scene(ImageInterpolation.HANNING))
        (image,) = result.axes_for_panel("panel:main").images
        assert image.get_interpolation() == "hanning"
        assert image.get_interpolation_stage() == "rgba"
