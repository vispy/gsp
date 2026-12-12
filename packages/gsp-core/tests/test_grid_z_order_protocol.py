"""GSP-SCENE-037: AxisGuide.grid_z_order."""

import pytest
from gsp.protocol import AxisDimension, AxisGuide, AxisProviderCapability, AxisSide


def test_grid_z_order_is_an_optional_integer():
    assert AxisGuide("g", "v", AxisDimension.X, AxisSide.BOTTOM).grid_z_order is None
    for value in (-3, 0, 7):
        guide = AxisGuide("g", "v", AxisDimension.X, AxisSide.BOTTOM, grid_z_order=value)
        assert guide.grid_z_order == value
    for bad in (True, 1.0, "1"):
        with pytest.raises(TypeError, match="grid_z_order"):
            AxisGuide("g", "v", AxisDimension.X, AxisSide.BOTTOM, grid_z_order=bad)
    # Allowed (and ignored) without a visible grid.
    assert (
        AxisGuide("g", "v", AxisDimension.X, AxisSide.BOTTOM, grid_z_order=2).grid_visible is False
    )


def test_capability_defaults_to_unsupported():
    caps = AxisProviderCapability(provider_id="p", backend_id="b", provider_status="supported")
    assert caps.supports_grid_z_order is False
