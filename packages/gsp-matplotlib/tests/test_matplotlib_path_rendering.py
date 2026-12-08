"""Matplotlib rejects path representations it cannot honor."""

import pytest

from gsp import PathRenderingOptions
from gsp.backends import BackendCapabilityError, SessionRequest
from gsp_matplotlib.session import MatplotlibSession


@pytest.mark.parametrize("mode", ["auto", "envelope"])
def test_unsupported_path_modes_are_rejected(mode):
    with pytest.raises(BackendCapabilityError, match="stroked"):
        MatplotlibSession(request=SessionRequest(path_rendering=PathRenderingOptions(mode)))


def test_default_thresholds_remain_compatible():
    request = SessionRequest(path_rendering=PathRenderingOptions(min_samples=5))
    with MatplotlibSession(request=request):
        pass
