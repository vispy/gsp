"""GSP-SCENE-034 minor ticks and auto-symlog-v1 ticks; GSP-SCENE-035 minor tick style.

Expected values were produced by Matplotlib 3.11.2 (``Axis.get_majorticklocs`` and
``get_minorticklocs`` restricted to the view, as Matplotlib draws them).
"""

import pytest
from gsp.protocol import (
    AxisGuideStyle,
    AxisProviderCapability,
    AxisScale,
    MinorTickKind,
    MinorTickSpec,
    TickSpec,
    TickSpecKind,
    resolve_minor_ticks,
    resolve_ticks,
    symlog_tick_label,
)


def test_minor_tick_spec_validation():
    assert MinorTickSpec.auto_linear().divisions is None
    assert MinorTickSpec.auto_linear(4).divisions == 4
    assert MinorTickSpec.auto_symlog((2, 5)).subs == (2.0, 5.0)
    assert MinorTickSpec.explicit((1, 2)).values == (1.0, 2.0)
    assert MinorTickSpec("explicit", values=(1.0,)).kind is MinorTickKind.EXPLICIT
    for bad in (
        lambda: MinorTickSpec.auto_linear(0),
        lambda: MinorTickSpec.auto_linear(101),
        lambda: MinorTickSpec.auto_symlog(()),
        lambda: MinorTickSpec.auto_symlog((1.0,)),  # Matplotlib default: no minors
        lambda: MinorTickSpec.auto_symlog((0.0, 2.0)),
        lambda: MinorTickSpec.auto_symlog(tuple(range(1, 18))),
        lambda: MinorTickSpec.explicit(()),
        lambda: MinorTickSpec.explicit(tuple(range(129))),
        lambda: MinorTickSpec.explicit((float("nan"),)),
        lambda: MinorTickSpec(MinorTickKind.EXPLICIT, divisions=2, values=(1.0,)),
        lambda: MinorTickSpec("bogus"),
    ):
        with pytest.raises((TypeError, ValueError)):
            bad()


def test_minor_kinds_pair_with_major_kinds():
    TickSpec(minor=MinorTickSpec.auto_linear())
    TickSpec(
        TickSpecKind.EXPLICIT, (0.0, 1.0), target_count=None, minor=MinorTickSpec.auto_linear()
    )
    TickSpec.auto_symlog(minor=MinorTickSpec.auto_symlog((2.0,)))
    TickSpec.auto_log(minor_visible=False).__class__(
        kind=TickSpecKind.AUTO_LOG_V1, target_count=None, minor=MinorTickSpec.explicit((3.0,))
    )
    with pytest.raises(ValueError, match="not defined"):
        TickSpec(minor=MinorTickSpec.auto_symlog((2.0,)))
    with pytest.raises(ValueError, match="not defined"):
        TickSpec.auto_symlog(minor=MinorTickSpec.auto_linear())
    with pytest.raises(ValueError, match="not defined"):
        TickSpec(TickSpecKind.NONE, target_count=None, minor=MinorTickSpec.explicit((1.0,)))
    with pytest.raises(ValueError, match="not both"):
        TickSpec(
            kind=TickSpecKind.AUTO_LOG_V1,
            target_count=None,
            minor_visible=True,
            minor=MinorTickSpec.explicit((3.0,)),
        )
    with pytest.raises(ValueError, match="numticks 15"):
        TickSpec(kind=TickSpecKind.AUTO_SYMLOG_V1, target_count=7)


def test_auto_symlog_majors_and_labels_follow_matplotlib():
    resolved = resolve_ticks(TickSpec.auto_symlog(), (-60.0, 60.0), scale=AxisScale.symlog())
    assert resolved.values == (-10.0, -1.0, 0.0, 1.0, 10.0)
    assert resolved.labels == ("-10¹", "-10⁰", "0", "10⁰", "10¹")
    assert resolved.minor_values == ()
    # A linear-only view: Matplotlib's vmin, 0, vmax with non-decade labels.
    linear_only = resolve_ticks(
        TickSpec.auto_symlog(), (-3.0, 4.0), scale=AxisScale.symlog(linthresh=5.0)
    )
    assert linear_only.values == (-3.0, 0.0, 4.0)
    assert linear_only.labels == ("-3×10⁰", "0", "4×10⁰")
    assert symlog_tick_label(1.5) == "1.5×10⁰"
    with pytest.raises(ValueError, match="symlog axis scale"):
        resolve_ticks(TickSpec.auto_symlog(), (-1.0, 1.0), scale=AxisScale.log())


def test_auto_symlog_minor_subs_follow_matplotlib():
    spec = TickSpec.auto_symlog(minor=MinorTickSpec.auto_symlog((2.0, 5.0)))
    resolved = resolve_ticks(spec, (-60.0, 60.0), scale=AxisScale.symlog(linthresh=1.0))
    assert sorted(resolved.minor_values) == [-50.0, -20.0, -5.0, -2.0, 2.0, 5.0, 20.0, 50.0]


@pytest.mark.parametrize(
    ("majors", "view", "divisions", "expected"),
    [
        (
            (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
            (0.0, 1.0),
            None,
            (0.05, 0.1, 0.15, 0.25, 0.3, 0.35, 0.45, 0.5, 0.55, 0.65, 0.7, 0.75, 0.85, 0.9, 0.95),
        ),
        (
            (-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5),
            (-0.3, 2.6),
            3,
            (-1 / 6, 1 / 6, 1 / 3, 2 / 3, 5 / 6, 7 / 6, 4 / 3, 5 / 3, 11 / 6, 13 / 6, 7 / 3),
        ),
        (
            (0.0, 2.5, 5.0),
            (0.0, 10.0),
            None,
            (
                0.5,
                1.0,
                1.5,
                2.0,
                3.0,
                3.5,
                4.0,
                4.5,
                5.5,
                6.0,
                6.5,
                7.0,
                7.5,
                8.0,
                8.5,
                9.0,
                9.5,
                10.0,
            ),
        ),
    ],
)
def test_auto_linear_minors_follow_auto_minor_locator(majors, view, divisions, expected):
    got = resolve_minor_ticks(MinorTickSpec.auto_linear(divisions), majors, view)
    assert got == pytest.approx(expected, abs=1e-12)


def test_explicit_minors_drop_majors_and_out_of_view_values():
    spec = TickSpec(
        TickSpecKind.EXPLICIT,
        (0.0, 1.0, 2.0),
        target_count=None,
        minor=MinorTickSpec.explicit((-1.0, 0.5, 1.0 + 1e-9, 1.5, 3.0)),
    )
    assert resolve_ticks(spec, (0.0, 2.0)).minor_values == (0.5, 1.5)
    assert resolve_minor_ticks(MinorTickSpec.auto_linear(), (1.0,), (0.0, 2.0)) == ()


def test_scene_refuses_minor_and_symlog_kinds_on_other_scales():
    from gsp import Scene
    from gsp.protocol import (
        AxisDimension,
        AxisGuide,
        AxisSide,
        ExplicitPanelLayoutV1,
        NormalizedRenderTargetRect,
        Panel,
        PanelPlacement,
        View2D,
    )

    def scene(tick_spec, **scale):
        view = View2D("v", "p", x_range=(1.0, 10.0), y_range=(1.0, 10.0), **scale)
        guide = AxisGuide("gx", "v", AxisDimension.X, AxisSide.BOTTOM, tick_spec=tick_spec)
        return Scene(
            "s",
            (Panel("p"),),
            ExplicitPanelLayoutV1((PanelPlacement("p", NormalizedRenderTargetRect(0, 0, 1, 1)),)),
            views2d=(view,),
            axis_guides=(guide,),
        )

    scene(TickSpec.auto_symlog(), x_scale=AxisScale.symlog())
    scene(TickSpec(minor=MinorTickSpec.auto_linear()))
    with pytest.raises(ValueError, match="auto-symlog-v1 ticks on a log axis"):
        scene(TickSpec.auto_symlog(), x_scale=AxisScale.log())
    with pytest.raises(ValueError, match="auto-linear-v1 minor ticks on a log axis"):
        scene(
            TickSpec(
                TickSpecKind.EXPLICIT,
                (1.0, 10.0),
                target_count=None,
                minor=MinorTickSpec.auto_linear(),
            ),
            x_scale=AxisScale.log(),
        )


def test_minor_tick_style_and_capabilities_validate():
    style = AxisGuideStyle(
        minor_tick_length_px=4.0,
        minor_tick_width_px=2.0,
        tick_rgba=(0, 0, 0, 1),
        minor_tick_rgba=(1, 0, 0, 1),
    )
    assert style.minor_tick_rgba == (1.0, 0.0, 0.0, 1.0)
    for bad in (
        {"minor_tick_length_px": -1.0},
        {"tick_rgba": (1.0, 0.0, 0.0)},
        {"minor_tick_rgba": (2.0, 0.0, 0.0, 1.0)},
        {"grid_rgba": (0.0, 0.0, 0.0)},
        {"spine_width_px": -1.0},
    ):
        with pytest.raises((TypeError, ValueError)):
            AxisGuideStyle(**bad)
    base = {"provider_id": "p", "backend_id": "b", "provider_status": "supported"}
    caps = AxisProviderCapability(**base, minor_tick_kinds=["explicit", "auto-linear-v1"])
    assert caps.minor_tick_kinds == ("explicit", "auto-linear-v1")
    with pytest.raises(ValueError, match="MinorTickKind"):
        AxisProviderCapability(**base, minor_tick_kinds=("bogus",))
