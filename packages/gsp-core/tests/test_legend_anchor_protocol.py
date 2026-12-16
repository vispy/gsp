"""Anchor points of guide.legend.v1 legends."""

from dataclasses import replace
import math

import pytest
from conformance.legend_support import legend_scene


def test_anchor_defaults_to_none_and_may_leave_the_plot() -> None:
    guide = legend_scene().legend_guides[0]
    assert guide.anchor is None
    assert replace(guide, anchor=(1, -0.25)).anchor == (1.0, -0.25)


@pytest.mark.parametrize(
    ("anchor", "error"),
    [
        ((1.0,), TypeError),
        ((0.0, 0.0, 1.0, 1.0), TypeError),
        ([1.0, 0.0], TypeError),
        (("1", 0.0), TypeError),
        ((True, 0.0), TypeError),
        ((math.nan, 0.0), ValueError),
        ((0.0, math.inf), ValueError),
    ],
)
def test_invalid_anchors_are_refused(anchor, error) -> None:
    with pytest.raises(error, match="anchor"):
        replace(legend_scene().legend_guides[0], anchor=anchor)
