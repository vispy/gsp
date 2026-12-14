"""Matrix guides (DESIGN-r2): auto-maxn-integer-v1 ticks and mirrored marks/spine."""

import pytest
from gsp.protocol import (
    AxisConverter,
    AxisDimension,
    AxisGuide,
    AxisScale,
    AxisSide,
    ConverterStep,
    ExplicitPanelLayoutV1,
    MinorTickSpec,
    NormalizedRenderTargetRect,
    Panel,
    PanelPlacement,
    TickSpec,
    TickSpecKind,
    View2D,
)
from gsp.protocol.ticks import resolve_ticks
from gsp.scene import Scene

MINUS = "−"
VALUES = (-5.0, 0.0, 5.0, 10.0, 15.0, 20.0)
LABELS = (f"{MINUS}5", "0", "5", "10", "15", "20")


def _spec():
    return TickSpec.auto_maxn_integer(VALUES, LABELS)


def test_maxn_spec_is_parameter_free_with_a_source_witness():
    spec = _spec()
    assert spec.kind is TickSpecKind.AUTO_MAXN_INTEGER_V1
    assert spec.target_count is None and spec.minor is None and not spec.explicit_values
    assert spec.source_values == VALUES and spec.source_labels == LABELS
    for kwargs in (
        {"target_count": 7},
        {"explicit_values": (1.0,)},
        {"explicit_labels": ()},
        {"minor": MinorTickSpec.auto_linear()},
        {"minor_visible": True},
    ):
        with pytest.raises(ValueError):
            TickSpec(
                TickSpecKind.AUTO_MAXN_INTEGER_V1,
                **{"target_count": None, **kwargs},
                source_values=VALUES,
                source_labels=LABELS,
            )


@pytest.mark.parametrize(
    ("values", "labels", "error"),
    [
        ((), (), ValueError),
        ((0.0, 1.0), ("0",), ValueError),
        ((1.0, 0.0), ("1", "0"), ValueError),
        ((0.0, 0.0), ("0", "0"), ValueError),
        (tuple(float(i) for i in range(33)), tuple(str(i) for i in range(33)), ValueError),
        ((0.0,), ("x" * 32,), ValueError),
        ((float("nan"),), ("nan",), ValueError),
        ((True,), ("1",), TypeError),
        ((0.0,), (0,), TypeError),
    ],
)
def test_maxn_witness_is_bounded_and_strictly_increasing(values, labels, error):
    with pytest.raises(error):
        TickSpec.auto_maxn_integer(values, labels)


def test_witness_fields_belong_to_maxn_only():
    with pytest.raises(ValueError, match="auto-maxn-integer-v1 only"):
        TickSpec(source_values=(0.0,), source_labels=("0",))


def test_reference_resolver_refuses_maxn():
    with pytest.raises(ValueError, match="committed native ticks"):
        resolve_ticks(_spec(), (-0.5, 19.5))


def _guide(**kwargs):
    base = {"tick_spec": _spec()}
    base.update(kwargs)
    return AxisGuide("g:x", "view:a", AxisDimension.X, AxisSide.TOP, **base)


def test_mirror_fields_are_validated():
    guide = _guide(mirror_tick_marks=True, mirror_spine_visible=True)
    assert guide.mirror_tick_marks and guide.mirror_spine_visible
    assert not AxisGuide("g", "v", AxisDimension.X, AxisSide.BOTTOM).mirror_tick_marks
    with pytest.raises(TypeError):
        _guide(mirror_tick_marks=1)
    with pytest.raises(TypeError):
        _guide(mirror_spine_visible="yes")
    with pytest.raises(ValueError, match="visible tick marks"):
        _guide(mirror_tick_marks=True, tick_marks_visible=False)
    with pytest.raises(ValueError, match="visible tick marks"):
        _guide(mirror_tick_marks=True, visible=False)
    with pytest.raises(ValueError, match="primary guides"):
        AxisGuide(
            "g",
            "v",
            AxisDimension.X,
            AxisSide.BOTTOM,
            mirror_tick_marks=True,
            tick_spec=TickSpec(minor=MinorTickSpec.auto_linear()),
        )
    with pytest.raises(ValueError, match="primary guides"):
        AxisGuide(
            "g",
            "v",
            AxisDimension.X,
            AxisSide.BOTTOM,
            mirror_spine_visible=True,
            converter=AxisConverter((ConverterStep.affine(1.0),)),
        )


def test_maxn_applies_to_primary_guides_only():
    with pytest.raises(ValueError, match="primary guides only"):
        _guide(domain_id="dom:x2")


def _scene(*guides, view=None):
    view = view or View2D("view:a", "panel:a", x_range=(-0.5, 19.5), y_range=(19.5, -0.5))
    return Scene(
        "scene:matrix",
        (Panel("panel:a"),),
        ExplicitPanelLayoutV1((PanelPlacement("panel:a", NormalizedRenderTargetRect(0, 0, 1, 1)),)),
        views2d=(view,),
        axis_guides=guides,
    )


def test_scene_reserves_the_mirrored_side():
    y = AxisGuide("g:y", "view:a", AxisDimension.Y, AxisSide.LEFT, tick_spec=_spec())
    _scene(_guide(mirror_tick_marks=True, mirror_spine_visible=True), y)
    _scene(_guide(), y)
    spine = AxisGuide(
        "g:x:spine",
        "view:a",
        AxisDimension.X,
        AxisSide.BOTTOM,
        tick_spec=TickSpec(TickSpecKind.NONE, target_count=None),
        tick_marks_visible=False,
        tick_labels_visible=False,
        converter=AxisConverter((ConverterStep.affine(1.0),)),
    )
    _scene(_guide(), y, spine)
    for flags in ({"mirror_tick_marks": True}, {"mirror_spine_visible": True}):
        with pytest.raises(ValueError, match="mirrors onto the bottom side"):
            _scene(_guide(**flags), y, spine)


def test_scene_refuses_maxn_on_a_nonlinear_axis():
    view = View2D(
        "view:a", "panel:a", x_range=(1.0, 100.0), y_range=(0.0, 1.0), x_scale=AxisScale.log()
    )
    y = AxisGuide("g:y", "view:a", AxisDimension.Y, AxisSide.LEFT)
    with pytest.raises(ValueError, match="auto-maxn-integer-v1 ticks on a log axis"):
        _scene(_guide(), y, view=view)
