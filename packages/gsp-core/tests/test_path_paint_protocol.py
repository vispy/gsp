"""One authored paint owns one closed rectangle run, with no legacy inference."""

from dataclasses import fields, replace
import inspect
from itertools import permutations
from types import SimpleNamespace
import json

import numpy as np
import pytest
from gsp.color_updates import color_scene_fingerprint, prepare_color_scene_update
from gsp.retained import prepare_retained_2d_update, same_value
from gsp.scene import Scene
from gsp.protocol import (
    AxisScale,
    AspectPolicy,
    CoordinateTransform,
    ViewKind,
    ScalarColorEncoding,
    ScalarColorSlot,
    ClipScope,
    CoordinateMapping2D,
    CoordinateSpace,
    Interpolation,
    Panel,
    PathCoverage,
    PathPaintOperation,
    PathVisual,
    StrokeCap,
    StrokeDash,
    StrokeJoin,
    View2D,
    VisualAttachment,
    VisualTransformBinding,
    full_target_panel_layout,
    PATH_SINGLE_PAINT_RECTANGLE_CAPABILITY,
    PATH_SINGLE_PAINT_RECTANGLE_QUERY_CAPABILITY,
    SCENE_PAINT_ORDER_2D_CAPABILITY,
    path_rectangle_to_dict,
    path_rectangle_from_dict,
    path_rectangle_required_capabilities,
    negotiate_path_rectangle_capabilities,
    prepare_path_rectangle_replacement,
)
from gsp.protocol import path_paint


RUN = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0], [0.0, 0.0]])


def rectangle(ids=(18,), **changes):
    count = len(ids)
    values = dict(
        id="bars",
        positions=np.tile(RUN, (count, 1)),
        path_lengths=(5,) * count,
        colors=np.tile(np.array([[0, 0, 255, 128]], np.uint8), (count, 1)),
        widths=3.0,
        coordinate_space=CoordinateSpace.DATA,
        coverage=PathCoverage.SINGLE_PAINT_RECTANGLE,
        paint_operations=tuple(PathPaintOperation(i, 1, source) for i, source in enumerate(ids)),
    )
    values.update(changes)
    return PathVisual(**values)


def scene(visual=None, view=None, **attachment):
    visual = visual or rectangle()
    return Scene(
        "scene",
        (Panel("panel"),),
        full_target_panel_layout("panel"),
        visuals=(visual,),
        views2d=(view or View2D("view", "panel", x_range=(-1.0, 3.0), y_range=(-1.0, 2.0)),),
        attachments=(VisualAttachment(visual.id, "panel", "view", **attachment),),
    )


def test_legacy_positional_signature_defaults_and_digest_are_preserved():
    signature = inspect.signature(PathVisual)
    positional = tuple(
        name for name, p in signature.parameters.items() if p.kind is not p.KEYWORD_ONLY
    )
    assert positional == (
        "id",
        "positions",
        "path_lengths",
        "colors",
        "widths",
        "cap",
        "join",
        "miter_limit",
        "coordinate_space",
        "transform",
        "color_encoding",
        "dash",
        "coordinate_mapping",
    )
    assert all(
        signature.parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
        for name in ("coverage", "paint_operations", "paint_revision")
    )
    legacy = PathVisual(
        "path",
        np.array([[0.0, 0.0], [1.0, 1.0]]),
        (2,),
        np.array([[255, 0, 0, 255]], np.uint8),
        1.0,
        coordinate_space=CoordinateSpace.DATA,
    )
    prior = Scene(
        "scene",
        (Panel("panel"),),
        full_target_panel_layout("panel"),
        visuals=(legacy,),
        views2d=(View2D("view", "panel"),),
        attachments=(VisualAttachment("path", "panel", "view"),),
    )
    assert (
        legacy.coverage is PathCoverage.LEGACY
        and legacy.paint_operations == ()
        and legacy.paint_revision == 0
    )
    assert (
        color_scene_fingerprint(prior)
        == "scene-color:sha256:36a55f8c34dbe831fd8a5e65687f093b77b0d2292fadd4ccd857ab17116edf44"
    )
    closed = PathVisual("closed", RUN, (5,), np.array([[0, 0, 0, 255]], np.uint8), 0.0)
    assert closed.coverage is PathCoverage.LEGACY
    assert closed.width_values()[0] == 0
    with pytest.raises(ValueError, match="explicitly opted-in"):
        path_rectangle_to_dict(closed)


@pytest.mark.parametrize(
    "values",
    (
        (True, 1, 1),
        (-1, 1, 1),
        (65536, 1, 1),
        (0, True, 1),
        (0, 0, 1),
        (0, 2, 1),
        (0, 1, True),
        (0, 1, -1),
        (0, 1, 2**63),
    ),
)
def test_operation_ranges_are_plain_bounded_one_run_records(values):
    with pytest.raises(ValueError):
        PathPaintOperation(*values)


def test_all_24_corner_orders_have_exactly_eight_closed_rectangle_cycles():
    corners = RUN[:4]
    accepted = []
    for order in permutations(range(4)):
        points = corners[list(order)]
        closed = np.vstack((points, points[0]))
        expected = all(np.count_nonzero(points[(i + 1) % 4] != points[i]) == 1 for i in range(4))
        try:
            actual = rectangle(positions=closed)
        except ValueError:
            assert not expected
        else:
            assert expected
            np.testing.assert_array_equal(actual.positions, closed)
            accepted.append(order)
    assert len(accepted) == 8


def test_owned_run_style_and_operation_identity_survive_caller_mutation_and_transparency():
    positions = RUN.copy()
    colors = np.array([[0, 0, 255, 0]], np.uint8)
    widths = np.array([2.0])
    visual = rectangle(positions=positions, colors=colors, widths=widths, paint_revision=2**63 - 1)
    positions[:] = 99
    colors[:] = 255
    widths[:] = 0
    np.testing.assert_array_equal(visual.positions, RUN)
    assert (
        visual.colors[0, 3] == 0
        and visual.widths[0] == 2
        and visual.paint_operations[0].source_id == 18
    )
    for payload in (visual.positions, visual.colors, visual.widths):
        with pytest.raises(ValueError):
            payload.flags.writeable = True
    with pytest.raises((AttributeError, TypeError)):
        visual.paint_operations[0].source_id = 0


@pytest.mark.parametrize(
    "changes",
    (
        {"coverage": "single-paint-rectangle"},
        {"coverage": "legacy"},
        {"paint_operations": []},
        {"paint_operations": (object(),)},
        {"paint_operations": (PathPaintOperation(1, 1, 18),)},
        {"paint_revision": True},
        {"paint_revision": -1},
        {"paint_revision": 2**63},
        {"path_lengths": [5]},
        {"path_lengths": (True,)},
        {"path_lengths": (4,)},
        {"positions": RUN[:4]},
        {"positions": np.column_stack((RUN, np.zeros(5)))},
        {"colors": np.array([[0.0, 0.0, 1.0, 0.5]])},
        {"widths": True},
        {"widths": 1 + 0j},
        {"widths": "3"},
        {"widths": 0.0},
        {"widths": 4097.0},
        {"widths": np.array([3], np.int32)},
        {"widths": np.array([[3.0]])},
        {"cap": StrokeCap.ROUND},
        {"join": StrokeJoin.BEVEL},
        {"miter_limit": True},
        {"miter_limit": 3.0},
        {"dash": StrokeDash((2.0, 1.0))},
        {"coordinate_space": CoordinateSpace.NDC},
        {"coordinate_mapping": CoordinateMapping2D("data", "plot-fraction")},
        {"transform": VisualTransformBinding.inline_affine(np.eye(3))},
    ),
)
def test_profile_rejects_all_unreviewed_channels_geometry_and_style(changes):
    with pytest.raises((TypeError, ValueError)):
        rectangle(**changes)


def test_legacy_cannot_carry_opt_in_ownership_and_duplicate_paints_are_not_unions():
    for changes in ({"coverage": PathCoverage.LEGACY}, {"paint_revision": False}):
        with pytest.raises((TypeError, ValueError)):
            rectangle(**changes)
    with pytest.raises(ValueError, match="unique"):
        rectangle(ids=(1, 1))
    with pytest.raises(ValueError, match="ordinal"):
        rectangle(
            ids=(1, 2), paint_operations=(PathPaintOperation(1, 1, 2), PathPaintOperation(0, 1, 1))
        )
    visual = rectangle(ids=(91, 92))
    assert len(visual.paint_operations) == 2 and visual.path_lengths == (5, 5)
    np.testing.assert_array_equal(visual.positions[:5], visual.positions[5:])
    assert color_scene_fingerprint(scene(visual)) != color_scene_fingerprint(
        scene(rectangle(ids=(91, 93)))
    )


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
@pytest.mark.parametrize("widths_kind", ("scalar", "float32", "float64"))
def test_strict_wire_roundtrip_preserves_storage_and_wide_source_ids(dtype, widths_kind):
    widths = 3 if widths_kind == "scalar" else np.array([3.0], dtype=widths_kind)
    visual = rectangle(
        ids=(2**63 - 1,),
        positions=RUN.astype(dtype),
        widths=widths,
        paint_revision=2**63 - 1,
        miter_limit=4,
    )
    wire = json.loads(json.dumps(path_rectangle_to_dict(visual)))
    assert wire["paint_operations"][0]["source_id"] == "9223372036854775807"
    assert wire["paint_revision"] == "9223372036854775807" and wire["widths_dtype"] == widths_kind
    restored = path_rectangle_from_dict(wire)
    assert same_value(restored, visual)
    assert type(restored.miter_limit) is float
    if widths_kind == "scalar":
        assert type(restored.widths) is float


def test_malformed_wire_and_float32_loss_refuse_before_array_allocation(monkeypatch):
    cases = []
    for updates in (
        {"unknown": True},
        {"schema": "old"},
        {"coverage": "legacy"},
        {"paint_revision": 0},
        {"paint_revision": "01"},
        {"positions_dtype": "complex128"},
        {"path_lengths": (5,)},
        {"path_lengths": [True]},
        {"path_lengths": [5] * 65537},
        {"colors": [[0, 0, 0, True]]},
        {"colors": [[0, 0, 0, 256]]},
        {"widths": True},
        {"widths_dtype": "float32", "widths": [1e-300]},
        {"positions": [["0", 0]] * 5},
    ):
        cases.append({**path_rectangle_to_dict(rectangle()), **updates})
    wire = path_rectangle_to_dict(rectangle())
    wire["paint_operations"][0]["unknown"] = 0
    cases.append(wire)
    wire = path_rectangle_to_dict(rectangle(positions=RUN + 1e12))
    wire["positions_dtype"] = "float32"
    cases.append(wire)
    _ = np.finfo(np.float32)

    def allocate(*args, **kwargs):
        pytest.fail("malformed wire allocated an array")

    monkeypatch.setattr(path_paint.np, "array", allocate)
    for wire in cases:
        with pytest.raises((ValueError, TypeError)):
            path_rectangle_from_dict(wire)


def test_float64_logical_width_preserved_but_f32_fallback_cannot_silently_disappear():
    visual = rectangle(widths=1e-300)
    assert path_rectangle_to_dict(visual)["widths"] == 1e-300
    with pytest.raises(ValueError, match="lose positive widths"):
        visual.width_values()


def test_scene_capabilities_include_paint_order_and_separate_queries_and_refuse_bad_bindings():
    original = scene()
    required = (PATH_SINGLE_PAINT_RECTANGLE_CAPABILITY, SCENE_PAINT_ORDER_2D_CAPABILITY)
    assert path_rectangle_required_capabilities(original) == required
    assert path_rectangle_required_capabilities(original, query=True) == required + (
        PATH_SINGLE_PAINT_RECTANGLE_QUERY_CAPABILITY,
    )
    assert negotiate_path_rectangle_capabilities(original, required) == ()
    assert len(negotiate_path_rectangle_capabilities(original, ())) == 2
    assert len(negotiate_path_rectangle_capabilities(original, required, query=True)) == 1
    for changes in (
        {"x_domain_id": "twin"},
        {"clip_scope": ClipScope.RENDER_TARGET},
        {"interpolation": Interpolation.DATA},
    ):
        with pytest.raises(ValueError, match="primary linear Cartesian"):
            scene(**changes)
    for view in (
        View2D("view", "panel", x_range=(1.0, 10.0), x_scale=AxisScale.log()),
        View2D("view", "panel", y_scale=AxisScale.symlog()),
    ):
        with pytest.raises(ValueError, match="primary linear Cartesian"):
            scene(view=view)
    descending = replace(original.views2d[0], x_range=(3.0, -1.0), y_range=(2.0, -1.0))
    assert replace(original, views2d=(descending,)).views2d[0] is descending


def test_dedicated_replacement_and_generic_update_refusals_preserve_previous_state():
    original = scene(rectangle(ids=(1, 2)))
    before = color_scene_fingerprint(original)
    with pytest.raises(ValueError, match="strictly greater"):
        prepare_path_rectangle_replacement(original, replace(original.visuals[0]))
    proposed = rectangle(ids=(1, 3, 2), paint_revision=1, widths=2.0)
    updated = prepare_path_rectangle_replacement(original, proposed)
    assert updated.visuals[0] is proposed and updated.attachments == original.attachments
    assert (
        color_scene_fingerprint(updated) != before and color_scene_fingerprint(original) == before
    )
    for bad in (
        rectangle(ids=(2, 1), paint_revision=1),
        rectangle(ids=(1, 2), paint_revision=0),
        rectangle(id="new", paint_revision=1),
    ):
        with pytest.raises(ValueError):
            prepare_path_rectangle_replacement(original, bad)
    moved = replace(
        original.visuals[0],
        positions=original.visuals[0].positions + np.array([0.1, 0.0]),
        paint_revision=1,
    )
    with pytest.raises(ValueError, match="prepare_path_rectangle_replacement"):
        prepare_retained_2d_update(original, replace(original, visuals=(moved,)))
    range_only = replace(original, views2d=(replace(original.views2d[0], x_range=(-2.0, 4.0)),))
    assert prepare_retained_2d_update(original, range_only).visuals is original.visuals


def test_profile_resource_count_boundary_is_explicit_and_never_thins():
    count = 65536
    visual = rectangle(ids=tuple(range(count)))
    assert len(visual.paint_operations) == count and visual.positions.shape == (5 * count, 2)
    operations = tuple(PathPaintOperation(i % count, 1, i) for i in range(count + 1))
    with pytest.raises(ValueError, match="count"):
        rectangle(paint_operations=operations)


def test_invalid_closure_degenerate_visible_runs_and_scalar_color_never_upgrade_or_drop():
    malformed = []
    opened = RUN.copy()
    opened[-1] = (1.0, 0.0)
    malformed.append(opened)
    degenerate = RUN.copy()
    degenerate[:, 0] = 0.0
    malformed.append(degenerate)
    skewed = RUN.copy()
    skewed[2, 0] += 0.1
    malformed.append(skewed)
    for points in malformed:
        for alpha in (0, 255):
            with pytest.raises(ValueError):
                rectangle(positions=points, colors=np.array([[0, 0, 255, alpha]], np.uint8))
    with pytest.raises(ValueError, match="uint8 RGBA"):
        rectangle(
            colors=None,
            color_encoding=ScalarColorEncoding(ScalarColorSlot.COLOR, np.array([1.0]), "scale"),
        )

    class ArraySubclass(np.ndarray):
        pass

    for name in ("positions", "colors", "widths"):
        source = getattr(rectangle(widths=np.array([3.0])), name)
        with pytest.raises(ValueError):
            rectangle(**{name: source.view(ArraySubclass)})


def test_profile_digests_track_revision_source_order_dtype_and_width_storage():
    original = rectangle(ids=(1, 2))
    fingerprint = color_scene_fingerprint(scene(original))
    alternatives = (
        replace(original, paint_revision=1),
        rectangle(ids=(2, 1)),
        replace(original, positions=original.positions.astype(np.float32)),
        replace(original, widths=np.array([3.0, 3.0])),
    )
    assert all(color_scene_fingerprint(scene(value)) != fingerprint for value in alternatives)
    proposed = replace(
        original, colors=np.array([[255, 0, 0, 128]] * 2, np.uint8), paint_revision=1
    )
    with pytest.raises(ValueError):
        prepare_color_scene_update(
            scene(original), scene(proposed), expected_revision=0, current_revision=0
        )


def test_projection_and_unrequested_profiles_fail_closed_without_requiring_new_caps():
    projected = View2D(
        "view",
        "panel",
        x_range=(0.0, 6.0),
        y_range=(0.0, 2.0),
        kind=ViewKind.VIEW2D_PROJECTED,
        projection=CoordinateTransform.polar(),
        aspect_policy=AspectPolicy.EQUAL,
    )
    with pytest.raises(ValueError, match="primary linear Cartesian"):
        scene(view=projected)
    legacy = PathVisual(
        "legacy",
        RUN,
        (5,),
        np.array([[0, 0, 255, 128]], np.uint8),
        3.0,
        coordinate_space=CoordinateSpace.DATA,
    )
    ordinary = scene(legacy)
    assert path_rectangle_required_capabilities(ordinary, query=True) == ()
    changed = replace(legacy, widths=4.0)
    assert (
        prepare_retained_2d_update(ordinary, replace(ordinary, visuals=(changed,)))
        .visuals[0]
        .widths
        == 4.0
    )
    with pytest.raises(TypeError):
        prepare_path_rectangle_replacement(scene(), legacy)


def test_opt_in_subclasses_are_rejected_at_construction_scene_ingress_and_capability_scan():
    class Child(PathVisual):
        pass

    values = {field.name: getattr(rectangle(), field.name) for field in fields(PathVisual)}
    with pytest.raises(TypeError, match="exact PathVisual"):
        Child(**values)
    # Model an object retained from a reader that did not enforce the new rule.
    legacy = Child(
        **{**values, "coverage": PathCoverage.LEGACY, "paint_operations": (), "paint_revision": 0}
    )
    object.__setattr__(legacy, "coverage", PathCoverage.SINGLE_PAINT_RECTANGLE)
    object.__setattr__(legacy, "paint_operations", values["paint_operations"])
    for clip in (ClipScope.PLOT, ClipScope.PANEL):
        with pytest.raises(TypeError, match="exact PathVisual"):
            scene(legacy, clip_scope=clip)
    with pytest.raises(TypeError, match="exact PathVisual"):
        path_rectangle_required_capabilities(SimpleNamespace(visuals=(legacy,)), query=True)


def test_legacy_subclass_constructor_scene_and_pre_profile_digest_are_preserved():
    class Child(PathVisual):
        pass

    Child.__module__ = "rectangle_legacy_fixture"
    Child.__qualname__ = "Child"
    legacy = Child(
        "path",
        np.array([[0.0, 0.0], [1.0, 1.0]]),
        (2,),
        np.array([[255, 0, 0, 255]], np.uint8),
        1.0,
        coordinate_space=CoordinateSpace.DATA,
    )
    original = Scene(
        "scene",
        (Panel("panel"),),
        full_target_panel_layout("panel"),
        visuals=(legacy,),
        views2d=(View2D("view", "panel"),),
        attachments=(VisualAttachment("path", "panel", "view"),),
    )
    assert path_rectangle_required_capabilities(original, query=True) == ()
    # Pinned independently using archived parent 3b3985f, before these fields existed.
    assert (
        color_scene_fingerprint(original)
        == "scene-color:sha256:caed84409cd86d0414b57681546f13a0b252140335ae43d55464b3da730ab838"
    )


@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_raw_integer_closure_and_target_precision_are_checked_before_array_allocation(
    dtype, monkeypatch
):
    origin = 2**53
    payload = path_rectangle_to_dict(rectangle())
    payload["positions_dtype"] = dtype

    def allocate(*args, **kwargs):
        pytest.fail("invalid integer geometry allocated an array")

    monkeypatch.setattr(path_paint.np, "array", allocate)
    for rows in (
        [
            [origin, 0],
            [origin + 4, 0],
            [origin + 4, 1],
            [origin, 1],
            [origin + 1, 0],
        ],  # raw open closure
        [
            [origin, 0],
            [origin + 1, 0],
            [origin + 1, 1],
            [origin, 1],
            [origin, 0],
        ],  # closed, but F64 collapses
    ):
        with pytest.raises(ValueError, match="distinct corners|explicit closure"):
            path_rectangle_from_dict({**payload, "positions": rows})


@pytest.mark.parametrize(
    "field,value",
    (
        ("widths", np.timedelta64(3, "ns")),
        ("miter_limit", np.timedelta64(4, "ns")),
        ("widths", np.datetime64("2026-01-01")),
        ("miter_limit", np.datetime64("2026-01-01")),
    ),
)
def test_numpy_duration_and_datetime_scalars_are_not_numeric_styles(field, value):
    with pytest.raises(ValueError, match="finite real"):
        rectangle(**{field: value})


@pytest.mark.parametrize("value", (np.int32(3), np.uint64(3), np.float32(3), np.float64(3)))
def test_supported_numpy_numeric_kinds_remain_normalized_scalar_widths(value):
    visual = rectangle(widths=value, miter_limit=np.float64(4))
    assert type(visual.widths) is float and visual.widths == 3.0
    assert type(visual.miter_limit) is float and visual.miter_limit == 4.0
    assert same_value(path_rectangle_from_dict(path_rectangle_to_dict(visual)), visual)


def test_opt_in_ids_require_plain_strings_while_legacy_ids_keep_previous_acceptance():
    with pytest.raises(TypeError, match="plain string ID"):
        rectangle(id=np.str_("bars"))
    visual = rectangle(id="bars")
    assert type(path_rectangle_to_dict(visual)["id"]) is str
    legacy = PathVisual(np.str_("legacy"), RUN, (5,), np.array([[0, 0, 0, 255]], np.uint8), 3.0)
    assert legacy.id == "legacy" and legacy.coverage is PathCoverage.LEGACY


@pytest.mark.parametrize(
    "space,coverage",
    [
        (CoordinateSpace.NDC, PathCoverage.SINGLE_PAINT_RECTANGLE),
        (CoordinateSpace.DATA, PathCoverage.SINGLE_PAINT_RECTANGLE.value),
        (CoordinateSpace.NDC, PathCoverage.LEGACY),
    ],
)
def test_unchecked_reader_cannot_disguise_a_rectangle_as_legacy(space, coverage):
    class Unchecked(PathVisual):
        def __post_init__(self):
            pass

    values = {f.name: getattr(rectangle(), f.name) for f in fields(PathVisual)}
    item = Unchecked(**dict(values, coordinate_space=space, coverage=coverage))
    with pytest.raises((TypeError, ValueError), match="exact Path|legacy paths"):
        Scene(
            "s",
            (Panel("panel"),),
            full_target_panel_layout("panel"),
            visuals=(item,),
            views2d=(View2D("view", "panel", x_range=(0.0, 2.0), y_range=(0.0, 2.0)),),
            attachments=(
                VisualAttachment(
                    item.id,
                    "panel",
                    "view" if space is CoordinateSpace.DATA else None,
                    clip_scope=ClipScope.PANEL if space is CoordinateSpace.DATA else ClipScope.PLOT,
                ),
            ),
        )
    for query in [False, True]:
        with pytest.raises((TypeError, ValueError), match="exact Path|legacy paths"):
            path_rectangle_required_capabilities(
                SimpleNamespace(visuals=(rectangle(), item)), query=query
            )
