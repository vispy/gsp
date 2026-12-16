"""Reusable normalized marker geometry and strict paint validation."""

from dataclasses import replace
import numpy as np
import pytest
from gsp.protocol import CoordinateSpace, MarkerShape, MarkerSymbol, MarkerVisual


def test_symbol_marker_requires_explicit_2d_geometry():
    symbol = MarkerSymbol("polygon", ((0.0, 0.5), (-0.5, -0.5), (0.5, -0.5)))
    v = MarkerVisual(
        "triangle",
        np.zeros((1, 2)),
        symbol,
        np.full((1, 4), 255, dtype=np.uint8),
        coordinate_space=CoordinateSpace.DATA,
    )
    with pytest.raises(ValueError, match="built-in"):
        v.shape_values()
    with pytest.raises(ValueError, match="2D DATA"):
        replace(v, coordinate_space=CoordinateSpace.NDC)
    assert v.symbol is symbol
    assert replace(v, shape=MarkerShape.DISC).shape_values() == (MarkerShape.DISC,)


@pytest.mark.parametrize(
    "codes", [(2, 2), (1, 3, 2), (1, 4, 4), (1, 2, 79, 2), (1, 79), (1, 1, 2), (1, 2, 1)]
)
def test_bad_path_codes(codes):
    with pytest.raises(ValueError):
        MarkerSymbol("path", tuple((0.0, 0.1 * i) for i in range(len(codes))), codes)


def test_symbol_path_contours_and_curves():
    codes = (1, 3, 3, 2, 79, 1, 4, 4, 4, 79)
    MarkerSymbol("path", tuple((float(i % 2), 0.1 * i) for i in range(len(codes))), codes)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(kind="disc", split="top"),
        dict(kind="disc", split="top", alternate_rgba=(0, 0, 0, 256)),
        dict(kind="spokes", vertices=((0.0, 0.0), (0.1, 0.2), (0.2, 0.3))),
        dict(kind="polyline", vertices=((0.0, 0.0), (0.0, 0.0))),
        dict(kind="polygon", vertices=((0.0, 0.0), (0.1, 0.2), (0.0, float("nan")))),
        dict(kind="path", vertices=((0.0, 0.0), (0.2, 0.3)), codes=()),
    ],
)
def test_bad_symbols(kwargs):
    with pytest.raises(ValueError):
        MarkerSymbol(**kwargs)
