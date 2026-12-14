"""Whole-interval precision certificates and closed restored authority dispatch."""

from dataclasses import fields, replace
from fractions import Fraction
import math

import pytest
from gsp.color_updates import color_scene_fingerprint
from gsp.protocol import (
    CapabilitySnapshot,
    ExplicitPanelLayoutV1,
    LAYOUT_PLOT_TRACKS_CAPABILITY,
    NormalizedRenderTargetRect,
    Panel,
    PlotTrackLayoutV1,
    TrackBoxV1,
    TrackCellV1,
    TrackKind,
    TrackMeasurementsV1,
    TrackReserveV1,
    TrackTargetV1,
    TrackV1,
    TransportKind,
    View2D,
    full_target_panel_layout,
    resolve_track_frame,
)
from gsp.scene import Scene, require_plot_track_support, track_request_for_scene
from gsp.updates import prepare_visual_replacements
from gsp.retained import prepare_retained_2d_update


def scene():
    layout = PlotTrackLayoutV1(
        "layout",
        0,
        NormalizedRenderTargetRect(0, 0, 1, 1),
        (TrackV1(TrackKind.WEIGHT, 1),),
        (TrackV1(TrackKind.WEIGHT, 1),),
        (TrackCellV1("p", 0, 1, 0, 1, "axes"),),
    )
    return Scene("scene", (Panel("p"),), layout, views2d=(View2D("v", "p"),))


def reading(limits, physical=(384, 384), reversed_y=False):
    original = scene()
    target = TrackTargetV1(
        384,
        384,
        100,
        physical[0] + 7,
        physical[1] + 11,
        TrackBoxV1(7, 11, physical[0] + 7, physical[1] + 11),
    )
    req = track_request_for_scene(
        original, target, scene_revision=0, generation=0, view_revisions=(("v", 0),)
    )
    view = replace(req.views[0], x_range=limits, y_range=(1, 0) if reversed_y else (0, 1))
    req = replace(req, views=(view,))
    measured = TrackMeasurementsV1(req, 1, (TrackReserveV1("p", 0, 0, 0, 0),), None)
    return resolve_track_frame(req, measured)


@pytest.mark.parametrize(
    "start",
    [
        2**52,
        math.nextafter(float(2**52), -math.inf),
        math.nextafter(float(2**52), math.inf),
        -(2**52),
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
def test_exact_reviewer_and_adjacent_unsafe_intervals_reject(start, reverse):
    limits = (start, start + 256)
    if reverse:
        limits = tuple(reversed(limits))
    with pytest.raises(ValueError, match="whole-interval precision"):
        reading(limits)


@pytest.mark.parametrize(
    "start,span,physical",
    [
        (2**48, 256, (384, 384)),
        (2**48, 256, (768, 192)),
        (2**52, 2048, (384, 384)),
        (2**52, 4096, (768, 192)),
        (-(2**52), 4096, (768, 192)),
        (0, 256, (1536, 768)),
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
def test_safe_range_and_translated_anisotropic_controls_obey_dense_interior_error(
    start, span, physical, reverse
):
    limits = (start, start + span)
    if reverse:
        limits = tuple(reversed(limits))
    frame = reading(limits, physical, reversed_y=reverse)
    sx, _, tx, *_ = frame.panels[0].data_to_logical
    a, b = map(float, limits)
    budget = min(0.25, 0.25 * 384 / physical[0])
    for i in range(1025):
        # Compare actual binary64 data against the independent exact endpoint map.
        datum = a + (b - a) * i / 1024
        expected = (Fraction(datum) - Fraction(a)) * 384 / (Fraction(b) - Fraction(a))
        assert abs(Fraction(sx * datum + tx) - expected) <= Fraction(budget)
        pixel = i * 384 / 1024
        inverse = (pixel - tx) / sx
        assert abs(sx * inverse + tx - pixel) <= budget


def test_precision_budget_changes_with_range_and_physical_scale_not_coordinate_cutoff():
    reading((2**52, 2**52 + 2048))
    with pytest.raises(ValueError, match="whole-interval precision"):
        reading((2**52, 2**52 + 1024))
    with pytest.raises(ValueError, match="whole-interval precision"):
        reading((2**52, 2**52 + 2048), (768, 384))
    reading((2**52, 2**52 + 4096), (768, 384))


class HooksMeta(type):
    def __eq__(cls, other):
        raise AssertionError("metaclass equality callback")


class Hostile(metaclass=HooksMeta):
    def __getattribute__(self, name):
        raise AssertionError("attribute callback")

    def __bool__(self):
        raise AssertionError("truth callback")

    def __repr__(self):
        raise AssertionError("repr callback")


@pytest.mark.parametrize(
    "kind", ["track-subclass", "explicit-subclass", "foreign", "uninitialized-explicit"]
)
def test_unknown_or_restored_authority_cannot_bypass_support_mutation_or_hash(kind):
    original = scene()
    if kind == "track-subclass":

        class Foreign(PlotTrackLayoutV1):
            pass

        value = object.__new__(Foreign)
        for f in fields(original.panel_layout):
            object.__setattr__(value, f.name, getattr(original.panel_layout, f.name))
    elif kind == "explicit-subclass":

        class Foreign(ExplicitPanelLayoutV1):
            pass

        value = object.__new__(Foreign)
    elif kind == "foreign":
        value = Hostile()
    else:
        value = object.__new__(ExplicitPanelLayoutV1)
    object.__setattr__(original, "panel_layout", value)
    for call in (
        lambda: require_plot_track_support(original, None),
        lambda: prepare_visual_replacements(original, ()),
        lambda: color_scene_fingerprint(original),
        lambda: prepare_retained_2d_update(original, original),
    ):
        with pytest.raises(TypeError):
            call()


@pytest.mark.parametrize(
    "corrupt",
    [
        "only-extensions",
        "missing-unrelated-field",
        "hostile-name",
        "hostile-metadata",
        "hostile-transports",
        "empty-protocol",
    ],
)
def test_capability_gate_revalidates_complete_initialized_inert_snapshot(corrupt):
    original = scene()
    caps = CapabilitySnapshot(
        "test", ("1",), (TransportKind.INPROC,), extensions=(LAYOUT_PLOT_TRACKS_CAPABILITY,)
    )
    if corrupt == "only-extensions":
        caps = object.__new__(CapabilitySnapshot)
        object.__setattr__(caps, "extensions", (LAYOUT_PLOT_TRACKS_CAPABILITY,))
    elif corrupt == "missing-unrelated-field":
        object.__delattr__(caps, "max_tiles_per_request")
    else:
        name, value = {
            "hostile-name": ("server_name", Hostile()),
            "hostile-metadata": ("metadata", {"bad": Hostile()}),
            "hostile-transports": ("transports", Hostile()),
            "empty-protocol": ("protocol_versions", ()),
        }[corrupt]
        object.__setattr__(caps, name, value)
    with pytest.raises((TypeError, ValueError), match="GSP_LAYOUT_PLOT_TRACKS_UNSUPPORTED"):
        require_plot_track_support(original, caps)


def test_exact_valid_legacy_remains_noop_and_range_updates_keep_hashes():
    legacy = Scene(
        "scene", (Panel("p"),), full_target_panel_layout("p"), views2d=(View2D("v", "p"),)
    )
    digest = color_scene_fingerprint(legacy)
    require_plot_track_support(legacy, None)
    updated = prepare_retained_2d_update(
        legacy, replace(legacy, views2d=(replace(legacy.views2d[0], x_range=(-2, 3)),))
    )
    assert updated.views2d[0].x_range == (-2, 3)
    assert color_scene_fingerprint(legacy) == digest
    assert prepare_visual_replacements(legacy, ()) is legacy.visuals
    with pytest.raises(TypeError):
        replace(legacy, panel_layout=None)
    for missing in (False, True):
        restored = replace(legacy)
        if missing:
            object.__delattr__(restored, "panel_layout")
        else:
            object.__setattr__(restored, "panel_layout", None)
        for call in (
            lambda: require_plot_track_support(restored, None),
            lambda: prepare_visual_replacements(restored, ()),
            lambda: color_scene_fingerprint(restored),
            lambda: prepare_retained_2d_update(restored, restored),
        ):
            with pytest.raises(TypeError):
                call()
    assert color_scene_fingerprint(legacy) == digest
