"""GSP-SCENE-030 automatic log ticks against Matplotlib 3.11's LogLocator."""

import itertools
import math

import pytest

from gsp import Scene
from gsp.protocol import (
    AxisDimension,
    AxisGuide,
    AxisScale,
    AxisSide,
    ExplicitPanelLayoutV1,
    NormalizedRenderTargetRect,
    Panel,
    PanelPlacement,
    TickSpec,
    TickSpecKind,
    View2D,
    log_tick_label,
    log_tick_space,
    resolve_ticks,
)

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.ticker import AutoLocator, LogLocator  # noqa: E402

RANGES = [
    (1e-2, 1e2),
    (1.0, 1e10),
    (0.5, 50.0),
    (3.0, 7.0),
    (0.2, 0.8),
    (1e-5, 1e5),
    (1e-300, 1e300),
    (2.0, 2e3),
    (1e-3, 1e-2),
    (7e-3, 3e4),
    (0.9, 1.1e9),
]
SIZES = [(2.0, 1.5), (6.4, 4.8), (12.0, 3.0)]


def _in_view(axis, values):
    vmin, vmax = sorted(axis.get_view_interval())
    lo, hi = math.log10(vmin), math.log10(vmax)
    tol = 1e-10 * (hi - lo)
    finite = (float(v) for v in values if 0.0 < v < math.inf)
    return tuple(v for v in finite if lo - tol <= math.log10(v) <= hi + tol)


@pytest.mark.filterwarnings("ignore:overflow encountered in power:RuntimeWarning")
@pytest.mark.parametrize(
    ("data_range", "size", "base"),
    [(r, s, b) for r, s, b in itertools.product(RANGES, SIZES, (10.0, 2.0))],
)
def test_auto_log_ticks_match_matplotlib(data_range, size, base):
    fig, ax = plt.subplots(figsize=size, dpi=100)
    try:
        ax.set_xscale("log", base=base)
        ax.set_yscale("log", base=base)
        ax.set_xlim(data_range)
        ax.set_ylim(data_range)
        for axis, dimension in ((ax.xaxis, AxisDimension.X), (ax.yaxis, AxisDimension.Y)):
            bbox = ax.get_window_extent()
            length_px = bbox.width if dimension is AxisDimension.X else bbox.height
            font_px = axis.get_major_ticks()[0].label1.get_fontsize() * fig.dpi / 72.0
            tick_space = log_tick_space(length_px, font_px, dimension)
            assert tick_space == axis.get_tick_space()
            resolved = resolve_ticks(
                TickSpec.auto_log(),
                data_range,
                scale=AxisScale.log(base=base),
                tick_space=tick_space,
            )
            assert resolved.values == pytest.approx(_in_view(axis, axis.get_majorticklocs()))
            minor_locator = axis.get_minor_locator()
            assert isinstance(minor_locator, LogLocator)
            mpl_minor = minor_locator()
            vmin, vmax = sorted(axis.get_view_interval())
            if _autolocator_fallback(minor_locator, vmin, vmax, mpl_minor):
                # Version 1 draws no minor ticks where Matplotlib falls back to AutoLocator.
                assert resolved.minor_values == ()
            else:
                assert resolved.minor_values == pytest.approx(_in_view(axis, mpl_minor))
            assert resolved.labels == tuple(log_tick_label(v, base) for v in resolved.values)
    finally:
        plt.close(fig)


def _autolocator_fallback(locator, vmin, vmax, mpl_minor):
    del locator
    auto = AutoLocator().tick_values(vmin, vmax)
    return (
        len(mpl_minor) == len(auto)
        and all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-300) for a, b in zip(mpl_minor, auto))
        and len(mpl_minor) > 0
    )


@pytest.mark.parametrize(
    ("value", "base", "label"),
    [(1e-3, 10.0, "10⁻³"), (1.0, 10.0, "10⁰"), (1e12, 10.0, "10¹²"), (32.0, 2.0, "2⁵")],
)
def test_log_tick_labels_use_unicode_superscripts(value, base, label):
    assert log_tick_label(value, base) == label


def test_log_tick_labels_match_matplotlib_text():
    formatter = matplotlib.ticker.LogFormatterSciNotation(10.0)
    for exponent in range(-12, 13):
        mathtext = formatter(10.0**exponent)
        assert mathtext == r"$\mathdefault{10^{%d}}$" % exponent
        assert log_tick_label(10.0**exponent) == "10" + str(exponent).translate(
            str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
        )


def test_fixed_numticks_matches_matplotlib():
    for numticks in (2, 3, 4, 6):
        locator = LogLocator(numticks=numticks)
        expected = [v for v in locator.tick_values(1e-7, 1e7) if 1e-7 <= v <= 1e7]
        resolved = resolve_ticks(
            TickSpec.auto_log(numticks=numticks, minor_visible=False),
            (1e-7, 1e7),
            scale=AxisScale.log(),
        )
        assert resolved.values == pytest.approx(expected)
        assert resolved.minor_values == ()


def test_auto_log_spec_validation():
    spec = TickSpec.auto_log()
    assert spec.kind is TickSpecKind.AUTO_LOG_V1
    assert spec.target_count is None and spec.minor_visible
    with pytest.raises(ValueError, match="for auto-log-v1 ticks only"):
        TickSpec(minor_visible=True)
    with pytest.raises(ValueError, match="no explicit values"):
        TickSpec(kind=TickSpecKind.AUTO_LOG_V1, explicit_values=(1.0,), target_count=None)
    with pytest.raises(ValueError, match="require a log axis scale"):
        resolve_ticks(spec, (1.0, 10.0))
    with pytest.raises(ValueError, match="require a log axis scale"):
        resolve_ticks(spec, (1.0, 10.0), scale=AxisScale())
    assert len(resolve_ticks(spec, (1e-3, 1e3), scale=AxisScale.log()).values) == 7


def _scene(x_scale: AxisScale) -> Scene:
    view = View2D("v", "p", x_range=(1e-2, 1e2), y_range=(0.0, 1.0), x_scale=x_scale)
    return Scene(
        "s",
        (Panel("p"),),
        ExplicitPanelLayoutV1((PanelPlacement("p", NormalizedRenderTargetRect(0, 0, 1, 1)),)),
        views2d=(view,),
        axis_guides=(
            AxisGuide("gx", "v", AxisDimension.X, AxisSide.BOTTOM, tick_spec=TickSpec.auto_log()),
        ),
    )


def test_auto_log_ticks_need_a_log_axis():
    _scene(AxisScale.log())
    with pytest.raises(ValueError, match="auto-log-v1 ticks on a linear axis"):
        _scene(AxisScale())
    with pytest.raises(ValueError, match="auto-log-v1 ticks on a symlog axis"):
        _scene(AxisScale.symlog(linthresh=1.0))
