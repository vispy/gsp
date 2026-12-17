"""Four stock profiles: strict detached payloads, wire authority and atomic revisions."""

from dataclasses import FrozenInstanceError, fields, replace
from decimal import Decimal
from enum import IntEnum
import inspect
import json
import math

import numpy as np
import pytest
from gsp.color_updates import color_scene_fingerprint
from gsp.protocol import (
    AxisScale,
    AxisScaleKind,
    ClipScope,
    CoordinateSpace,
    Interpolation,
    Panel,
    PointVisual,
    StockMarkerBatchV1,
    StockMarkerOrigin,
    StockMarkerProfile,
    StockMarkerStyleV1,
    View2D,
    VisualAttachment,
    full_target_panel_layout,
    negotiate_stock_marker_capabilities,
    prepare_stock_marker_replacement,
    stock_marker_required_capabilities,
)
from gsp.retained import prepare_retained_2d_update, same_value
from gsp.scene import Scene
from gsp.updates import prepare_visual_replacements, prepare_point_update


PROFILES = tuple(StockMarkerProfile)
CAPS = (
    "marker.stock.disc.v1",
    "marker.stock.plus.v1",
    "marker.stock.triangle.round.v1",
    "marker.stock.triangle.miter.v1",
    "scene.paint_order_2d.v1",
)
EXAMPLE = {
    "schema": "gsp.stock_marker_batch.v1",
    "id": "marks:0",
    "positions": [[0.0, 1.0], [2.0, 3.0]],
    "source_indices": [0, 4294967294],
    "nominal_sizes_px": [0.25, 8.0],
    "style": {
        "profile": "disc",
        "quarter_turns": 0,
        "origin": "source-offset",
        "stroke_width_px": 1.0,
        "antialiased": True,
    },
    "source_count": 4294967295,
    "face_rgba8": [[0, 0, 255, 128], [255, 0, 0, 128]],
    "edge_rgba8": [[0, 0, 255, 128], [0, 0, 0, 255]],
    "revision": "9223372036854775807",
    "order": 0.0,
}


def batch(profile=StockMarkerProfile.DISC, **changes):
    args = dict(
        id="marks",
        positions=np.array([[0, 1], [2, 3]], dtype=np.float64),
        source_indices=np.array([0, 3], dtype=np.uint32),
        nominal_sizes_px=np.array([0.001, 8], dtype=np.float64),
        style=StockMarkerStyleV1(profile, stroke_width_px=10),
        source_count=4,
        face_rgba8=None
        if profile is StockMarkerProfile.OPEN_PLUS
        else np.array([[0, 0, 255, 0], [255, 0, 0, 128]], dtype=np.uint8),
        edge_rgba8=np.array([[0, 0, 255, 0], [0, 0, 0, 255]], dtype=np.uint8),
    )
    args.update(changes)
    return StockMarkerBatchV1(**args)


def scene(visual=None, **attachment_changes):
    visual = batch() if visual is None else visual
    return Scene(
        "scene",
        (Panel("panel"),),
        full_target_panel_layout("panel"),
        visuals=(visual,),
        views2d=(View2D("view", "panel"),),
        attachments=(VisualAttachment(visual.id, "panel", "view", **attachment_changes),),
    )


def test_exact_signature_fixed_properties_and_wire_example():
    params = inspect.signature(StockMarkerBatchV1).parameters
    assert list(params) == [
        "id",
        "positions",
        "source_indices",
        "nominal_sizes_px",
        "style",
        "source_count",
        "face_rgba8",
        "edge_rgba8",
        "revision",
        "order",
    ]
    assert all(
        item.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD for item in list(params.values())[:6]
    )
    assert all(item.kind is inspect.Parameter.KEYWORD_ONLY for item in list(params.values())[6:])
    assert params["face_rgba8"].default is inspect.Parameter.empty
    assert params["edge_rgba8"].default is inspect.Parameter.empty
    visual = StockMarkerBatchV1.from_dict(EXAMPLE)
    assert visual.to_dict() == EXAMPLE
    assert StockMarkerBatchV1.from_dict(json.loads(json.dumps(visual.to_dict()))) == visual
    assert visual.coordinate_space is CoordinateSpace.DATA
    assert visual.transform is visual.coordinate_mapping is None
    assert not {"coordinate_space", "transform", "coordinate_mapping"} & {
        item.name for item in fields(visual)
    }
    assert not hasattr(visual, "__dict__")
    with pytest.raises(FrozenInstanceError):
        visual.revision = 2
    with pytest.raises(TypeError):
        hash(visual)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("edge", [False, True])
def test_every_profile_width_channels_and_round_trip(profile, edge):
    if profile is StockMarkerProfile.OPEN_PLUS and not edge:
        with pytest.raises(ValueError):
            StockMarkerStyleV1(profile)
        return
    style = StockMarkerStyleV1(profile, stroke_width_px=20 if edge else -0.0)
    visual = batch(profile, style=style, edge_rgba8=batch().edge_rgba8 if edge else None)
    assert visual.style.profile is profile
    assert visual.style.origin is StockMarkerOrigin.SOURCE_OFFSET
    assert visual.style.antialiased is True
    assert math.copysign(1, style.stroke_width_px) == 1
    assert StockMarkerBatchV1.from_dict(visual.to_dict()) == visual
    assert visual.nominal_sizes_px[0] == 0.001
    assert visual.style.stroke_width_px == (20 if edge else 0)
    # Saturated strokes retain nominal geometry; present transparent rows persist.
    if visual.face_rgba8 is not None:
        assert visual.face_rgba8[0, 3] == 0


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("turn", range(4))
def test_triangle_turns_have_exact_up_left_down_right_wire_orientation(profile, turn):
    if turn and profile in (StockMarkerProfile.DISC, StockMarkerProfile.OPEN_PLUS):
        with pytest.raises(ValueError, match="triangles"):
            StockMarkerStyleV1(profile, quarter_turns=turn, stroke_width_px=1)
    else:
        visual = batch(
            profile, style=StockMarkerStyleV1(profile, quarter_turns=turn, stroke_width_px=1)
        )
        assert visual.to_dict()["style"]["quarter_turns"] == turn
        assert StockMarkerBatchV1.from_dict(visual.to_dict()).style.quarter_turns == turn
        # Quarter turns encode the exact y-up CCW direction without a free angle.
        expected = ((0, 0.5), (-0.5, 0), (0, -0.5), (0.5, 0))[turn]
        point = (0, 0.5)
        for _ in range(visual.style.quarter_turns):
            point = (-point[1], point[0])
        assert point == expected


def test_ownership_detaches_strides_and_disables_all_write_aliases():
    source = np.arange(8, dtype=np.float64).reshape(2, 4)[:, ::2]
    faces = np.array([[1, 2, 3, 0]] * 2, dtype=np.uint8)
    visual = batch(positions=source, face_rgba8=faces, edge_rgba8=faces)
    assert visual.face_rgba8 is not visual.edge_rgba8
    source[:] = 99
    faces[:] = 99
    assert visual.positions.tolist() == [[0, 2], [4, 6]]
    assert visual.face_rgba8.tolist() == [[1, 2, 3, 0]] * 2
    for name in ("positions", "source_indices", "nominal_sizes_px", "face_rgba8", "edge_rgba8"):
        value = getattr(visual, name)
        assert value.flags.c_contiguous and not value.flags.writeable
        with pytest.raises(ValueError):
            value.setflags(write=True)
        with pytest.raises(ValueError):
            value.flat[0] = 0
    encoded = visual.to_dict()
    encoded["positions"][0][0] = -1
    assert visual.positions[0, 0] == 0


class HooksMeta(type):
    def __eq__(cls, other):
        raise AssertionError("metaclass equality hook")


class Hostile(metaclass=HooksMeta):
    def __float__(self):
        raise AssertionError("float hook")

    def __int__(self):
        raise AssertionError("int hook")

    def __array__(self, *args, **kwargs):
        raise AssertionError("array hook")

    def __eq__(self, other):
        raise AssertionError("equality hook")


class HostileList(list, metaclass=HooksMeta):
    def __iter__(self):
        raise AssertionError("iteration hook")

    def __len__(self):
        raise AssertionError("length hook")


class HostileDict(dict, metaclass=HooksMeta):
    def __iter__(self):
        raise AssertionError("dict iteration hook")


class HostileString(str, metaclass=HooksMeta):
    def __len__(self):
        raise AssertionError("string length hook")


class ArraySubclass(np.ndarray):
    def __array_function__(self, *args, **kwargs):
        raise AssertionError("array function hook")


class Ordinal(IntEnum):
    ONE = 1


@pytest.mark.parametrize(
    "value",
    [
        True,
        np.float64(1),
        np.int64(1),
        Decimal(1),
        Ordinal.ONE,
        Hostile(),
        2**53 + 1,
        10**400,
        float("nan"),
        float("inf"),
    ],
)
@pytest.mark.parametrize("field_name", ["order", "stroke_width_px"])
def test_plain_real_guards_before_any_hook(value, field_name):
    with pytest.raises((ValueError, TypeError)):
        if field_name == "order":
            batch(order=value)
        else:
            StockMarkerStyleV1(StockMarkerProfile.DISC, stroke_width_px=value)


@pytest.mark.parametrize(
    "changes",
    [
        {"id": "marks\n"},
        {"id": ""},
        {"id": "1mark"},
        {"id": HostileString("marks")},
        {"source_count": True},
        {"source_count": np.int64(4)},
        {"source_count": 0},
        {"source_count": 2**32},
        {"revision": -1},
        {"revision": 2**63},
        {"revision": True},
        {"revision": Hostile()},
        {"style": Hostile()},
        {"positions": Hostile()},
        {"positions": np.ones((2, 3))},
        {"positions": np.ones((2, 2), dtype=np.float32)},
        {"positions": np.ones((2, 2)).view(ArraySubclass)},
        {"positions": np.ones((2, 2), dtype=np.dtype(np.float64, metadata={"x": 1}))},
        {"positions": np.ones((2, 2), dtype=">f8")},
        {"positions": np.array([[0, 1], [2, np.nan]])},
        {"source_indices": np.array([3, 0], dtype=np.uint32)},
        {"source_indices": np.array([0, 0], dtype=np.uint32)},
        {"source_indices": np.array([0, 4], dtype=np.uint32)},
        {"source_indices": np.array([0, 3], dtype=np.int64)},
        {"nominal_sizes_px": np.array([0.0, 1])},
        {"nominal_sizes_px": np.array([-1.0, 1])},
        {"nominal_sizes_px": np.array([float("inf"), 1])},
        {"nominal_sizes_px": np.ones((2, 1))},
        {"face_rgba8": np.zeros((1, 4), dtype=np.uint8)},
        {"face_rgba8": np.zeros((2, 4), dtype=np.int64)},
        {"face_rgba8": None},
        {"edge_rgba8": None},
    ],
)
def test_typed_batch_invalid_fields_and_hostile_values(changes):
    with pytest.raises((ValueError, TypeError)):
        batch(**changes)


@pytest.mark.parametrize(
    "changes",
    [
        {"profile": "disc"},
        {"profile": Hostile()},
        {"origin": "source-offset"},
        {"quarter_turns": True},
        {"quarter_turns": 4},
        {"quarter_turns": np.int64(0)},
        {"quarter_turns": Hostile()},
        {"antialiased": False},
        {"antialiased": 1},
        {"antialiased": Hostile()},
        {"stroke_width_px": -1},
    ],
)
def test_invalid_style_fields(changes):
    args = {"profile": StockMarkerProfile.DISC, **changes}
    with pytest.raises((ValueError, TypeError)):
        StockMarkerStyleV1(**args)


@pytest.mark.parametrize("revision", [0, 9223372036854775807])
def test_revision_and_sparse_source_count_boundaries(revision):
    visual = batch(
        source_count=2**32 - 1,
        source_indices=np.array([0, 2**32 - 2], np.uint32),
        revision=revision,
    )
    assert visual.source_count == 4294967295
    assert visual.positions.nbytes == 32
    assert visual.to_dict()["revision"] == str(revision)


@pytest.mark.parametrize("count", [0, 1, 65536, 65537])
def test_submitted_count_boundaries(count):
    args = dict(
        positions=np.zeros((count, 2), np.float64),
        source_indices=np.arange(count, dtype=np.uint32),
        nominal_sizes_px=np.full(count, np.nextafter(0.0, 1.0), np.float64),
        source_count=max(1, count),
        face_rgba8=np.zeros((count, 4), np.uint8),
        edge_rgba8=None,
        style=StockMarkerStyleV1(StockMarkerProfile.DISC),
    )
    if count in (1, 65536):
        assert batch(**args).positions.shape == (count, 2)
    else:
        with pytest.raises(ValueError):
            batch(**args)


@pytest.mark.parametrize(
    "revision",
    [
        0,
        1,
        -1,
        "01",
        " 1",
        "+1",
        "1\n",
        "١",
        "",
        "9223372036854775808",
        "0" * 20,
        HostileString("1"),
    ],
    ids=lambda value: type(value).__name__,
)
def test_wire_revision_only_canonical_uint63_string(revision):
    data = json.loads(json.dumps(EXAMPLE))
    data["revision"] = revision
    with pytest.raises((ValueError, TypeError)):
        StockMarkerBatchV1.from_dict(data)


@pytest.mark.parametrize("key", tuple(EXAMPLE))
def test_wire_every_field_required_and_no_extras(key):
    data = json.loads(json.dumps(EXAMPLE))
    del data[key]
    with pytest.raises(ValueError):
        StockMarkerBatchV1.from_dict(data)
    data = json.loads(json.dumps(EXAMPLE))
    data["unexpected"] = None
    with pytest.raises(ValueError):
        StockMarkerBatchV1.from_dict(data)


@pytest.mark.parametrize(
    "path,value",
    [
        (("schema",), "gsp.stock_marker_batch.v2"),
        (("id",), "marks\n"),
        (("positions",), HostileList([[0, 1], [2, 3]])),
        (("positions", 0), HostileList([0, 1])),
        (("positions", 0, 0), Hostile()),
        (("positions", 0, 0), 2**53 + 1),
        (("nominal_sizes_px", 0), True),
        (("positions",), ((0, 1), (2, 3))),
        (("source_indices", 0), -1),
        (("source_indices", 0), True),
        (("source_indices", 1), 0),
        (("source_indices", 1), 4294967295),
        (("face_rgba8", 0, 0), 256),
        (("face_rgba8", 0, 0), -1),
        (("face_rgba8", 0, 0), 0.0),
        (("edge_rgba8", 1, 3), Hostile()),
        (("source_count",), Hostile()),
        (("style",), HostileDict()),
        (("style", "profile"), HostileString("disc")),
        (("style", "profile"), "triangle-up"),
        (("style", "origin"), "centroid"),
        (("style", "stroke_width_px"), Hostile()),
        (("style", "extra"), "round"),
        (("order",), Hostile()),
        (("style", "antialiased"), 1),
        (("face_rgba8",), None),
        (("edge_rgba8",), None),
    ],
    ids=lambda value: type(value).__name__,
)
def test_wire_validates_plain_bounded_primitives_before_numpy_conversion(path, value, monkeypatch):
    data = json.loads(json.dumps(EXAMPLE))
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value

    def forbidden(*args, **kwargs):
        raise AssertionError("conversion happened before full wire validation")

    monkeypatch.setattr(np, "array", forbidden)
    with pytest.raises((ValueError, TypeError)):
        StockMarkerBatchV1.from_dict(data)


def test_hostile_wire_record_and_keys_and_extra_style_fields():
    with pytest.raises(ValueError):
        StockMarkerBatchV1.from_dict(HostileDict(EXAMPLE))
    data = json.loads(json.dumps(EXAMPLE))
    data[HostileString("extra")] = 1
    with pytest.raises(ValueError):
        StockMarkerBatchV1.from_dict(data)
    for key in tuple(EXAMPLE["style"]):
        data = json.loads(json.dumps(EXAMPLE))
        del data["style"][key]
        with pytest.raises(ValueError):
            StockMarkerBatchV1.from_dict(data)


@pytest.mark.parametrize(
    "changes",
    [
        {"clip_scope": ClipScope.PANEL},
        {"clip_scope": ClipScope.RENDER_TARGET},
        {"interpolation": Interpolation.DATA},
        {"x_domain_id": "twin"},
        {"y_domain_id": "twin"},
    ],
)
@pytest.mark.parametrize("visible", [True, False])
def test_scene_rejects_nonprimary_or_nonstandard_attachments_even_hidden(changes, visible):
    with pytest.raises(ValueError):
        scene(visible=visible, **changes)


def test_scene_rejects_nonlinear_view_and_wrong_panel_view_and_duplicate_attachment():
    original = scene()
    with pytest.raises(ValueError, match="linear"):
        replace(
            original,
            views2d=(
                replace(original.views2d[0], x_range=(1, 2), x_scale=AxisScale(AxisScaleKind.LOG)),
            ),
        )
    with pytest.raises(ValueError):
        replace(original, attachments=(replace(original.attachments[0], view_id=None),))
    with pytest.raises(ValueError):
        replace(original, attachments=original.attachments * 2)
    with pytest.raises(ValueError):
        replace(original, attachments=(replace(original.attachments[0], panel_id="absent"),))

    class DerivedBatch(StockMarkerBatchV1):
        pass

    with pytest.raises(TypeError):
        DerivedBatch(
            **{
                item.name: getattr(original.visuals[0], item.name)
                for item in fields(StockMarkerBatchV1)
            }
        )


def test_capability_order_deduplicates_hidden_profiles_and_no_default_support():
    visuals = tuple(
        batch(profile, id=f"mark:{index}") for index, profile in enumerate(reversed(PROFILES))
    )
    visuals += (batch(id="duplicate-disc"),)
    original = scene()
    full = replace(
        original,
        visuals=visuals,
        attachments=tuple(VisualAttachment(v.id, "panel", "view", visible=False) for v in visuals),
    )
    assert stock_marker_required_capabilities(full) == CAPS
    assert negotiate_stock_marker_capabilities(full, ()) == tuple(
        f"stock_marker_unsupported: backend lacks {cap}" for cap in CAPS
    )
    assert negotiate_stock_marker_capabilities(full, CAPS) == ()
    assert negotiate_stock_marker_capabilities(full, (CAPS[0],)) == tuple(
        f"stock_marker_unsupported: backend lacks {cap}" for cap in CAPS[1:]
    )
    assert stock_marker_required_capabilities(replace(original, visuals=(), attachments=())) == ()


@pytest.mark.parametrize(
    "field_name",
    [
        "id",
        "positions",
        "source_indices",
        "nominal_sizes_px",
        "style",
        "source_count",
        "face_rgba8",
        "edge_rgba8",
        "revision",
        "order",
    ],
)
def test_every_retained_field_changes_semantic_fingerprint(field_name):
    original = scene()
    visual = original.visuals[0]
    changes = {
        "id": "other",
        "positions": visual.positions + 1,
        "source_indices": np.array([1, 3], np.uint32),
        "nominal_sizes_px": visual.nominal_sizes_px + 1,
        "style": replace(visual.style, profile=StockMarkerProfile.TRIANGLE_MITER),
        "source_count": 5,
        "face_rgba8": np.full((2, 4), 1, np.uint8),
        "edge_rgba8": np.full((2, 4), 2, np.uint8),
        "revision": 1,
        "order": 2.0,
    }
    changed = scene(replace(visual, **{field_name: changes[field_name]}))
    assert color_scene_fingerprint(changed) != color_scene_fingerprint(original)


def test_strict_new_revision_complete_replacement_preserves_slot_attachments_and_rollback():
    old = scene()
    before = color_scene_fingerprint(old)
    for revision in (0,):
        with pytest.raises(ValueError, match="strictly greater"):
            prepare_stock_marker_replacement(old, replace(old.visuals[0], revision=revision))
    new = batch(
        StockMarkerProfile.OPEN_PLUS,
        revision=1,
        source_count=2**32 - 1,
        source_indices=np.array([7, 2**32 - 2], np.uint32),
        order=-100,
    )
    result = prepare_stock_marker_replacement(old, new)
    assert result.visuals[0] is new
    assert result.attachments is old.attachments
    assert result.visuals[0].source_count == 2**32 - 1
    assert color_scene_fingerprint(old) == before
    with pytest.raises(ValueError, match="strictly greater"):
        prepare_stock_marker_replacement(result, replace(new, revision=0))
    maximum = scene(batch(revision=2**63 - 1))
    with pytest.raises(ValueError, match="strictly greater"):
        prepare_stock_marker_replacement(maximum, maximum.visuals[0])
    with pytest.raises(ValueError, match="same ID"):
        prepare_stock_marker_replacement(old, batch(id="unknown", revision=1))


def test_generic_partial_mutations_refuse_stock_but_unchanged_range_updates_work():
    original = scene()
    visual = original.visuals[0]
    with pytest.raises(TypeError):
        prepare_visual_replacements(original, (replace(visual, revision=1),))
    with pytest.raises(TypeError):
        prepare_point_update(original, visual)
    proposed = replace(original, visuals=(replace(visual, revision=1),))
    with pytest.raises(ValueError, match="prepare_stock_marker_replacement"):
        prepare_retained_2d_update(original, proposed)
    ranges = replace(original, views2d=(replace(original.views2d[0], x_range=(-5, 10)),))
    result = prepare_retained_2d_update(original, ranges)
    assert result.visuals is original.visuals
    assert result.views2d[0].x_range == (-5, 10)
    legacy = PointVisual(
        "marks",
        np.zeros((2, 2), np.float32),
        np.full((2, 4), 255, np.uint8),
        coordinate_space=CoordinateSpace.DATA,
    )
    with pytest.raises(ValueError):
        prepare_stock_marker_replacement(scene(legacy), replace(visual, revision=1))
    with pytest.raises(TypeError):
        prepare_stock_marker_replacement(original, legacy)


@pytest.mark.parametrize(
    "corruption", ["width", "positions", "revision", "indices", "color", "style", "id"]
)
def test_restored_malformed_records_refuse_all_boundaries_without_mutating_scene(corruption):
    good = batch()
    broken = replace(good)
    if corruption == "width":
        style = replace(good.style)
        object.__setattr__(style, "stroke_width_px", Hostile())
        object.__setattr__(broken, "style", style)
    else:
        field_name, value = {
            "positions": ("positions", np.zeros((2, 2), np.float64)),
            "revision": ("revision", -1),
            "indices": ("source_indices", Hostile()),
            "color": ("edge_rgba8", None),
            "style": ("style", Hostile()),
            "id": ("id", "marks\n"),
        }[corruption]
        object.__setattr__(broken, field_name, value)
    with pytest.raises((ValueError, TypeError)):
        broken.to_dict()
    with pytest.raises((ValueError, TypeError)):
        scene(broken)
    original = scene(good)
    with pytest.raises((ValueError, TypeError)):
        prepare_stock_marker_replacement(original, broken)
    restored_scene = replace(original)
    object.__setattr__(restored_scene, "visuals", (broken,))
    with pytest.raises((ValueError, TypeError)):
        stock_marker_required_capabilities(restored_scene)
    with pytest.raises((ValueError, TypeError)):
        negotiate_stock_marker_capabilities(restored_scene, CAPS)
    with pytest.raises((ValueError, TypeError)):
        prepare_stock_marker_replacement(restored_scene, replace(good, revision=1))
    assert original.visuals[0] is good


def test_structural_equality_is_array_safe_and_includes_style_and_transparency():
    original = batch()
    assert original == replace(original)
    assert same_value(original, replace(original))
    assert original != batch(StockMarkerProfile.TRIANGLE_ROUND)
    assert original != replace(original, face_rgba8=np.ones((2, 4), np.uint8))
    assert original != object()


@pytest.mark.parametrize(
    "kind,expected",
    [
        (
            "empty",
            "scene-color:sha256:ea21c4d47e02b4805fb8afd6e3f4a97ee4d224356af75368cc980e7b6ad59a57",
        ),
        (
            "point",
            "scene-color:sha256:d1d63ce9072581c045f72fc03dd031a6b497496cb87c6b75ffdcfc8bf53864ed",
        ),
        (
            "marker",
            "scene-color:sha256:23c29b44097e9833d88696a886b006853ac06248f8d0e93df4b54c04e7609ba6",
        ),
    ],
)
def test_legacy_scene_hashes_match_exact_prechange_3bb8f49(kind, expected):
    from gsp.protocol import MarkerShape, MarkerVisual

    positions = np.array([[0, 1], [2, 3]], np.float32)
    colors = np.full((2, 4), 255, np.uint8)
    if kind == "empty":
        original = replace(scene(), visuals=(), attachments=())
    elif kind == "point":
        original = scene(
            PointVisual("legacy", positions, colors, coordinate_space=CoordinateSpace.DATA)
        )
    else:
        original = scene(
            MarkerVisual(
                "legacy",
                positions,
                MarkerShape.DISC,
                fill_colors=colors,
                coordinate_space=CoordinateSpace.DATA,
            )
        )
    assert color_scene_fingerprint(original) == expected


def test_projection_and_extra_binding_fields_have_no_implicit_route():
    from gsp.protocol import AspectPolicy, CoordinateTransform, TransformKind, ViewKind

    original = scene()
    projected = View2D(
        "view",
        "panel",
        x_range=(0, 2 * math.pi),
        y_range=(0, 1),
        aspect_policy=AspectPolicy.EQUAL,
        kind=ViewKind.VIEW2D_PROJECTED,
        projection=CoordinateTransform(TransformKind.POLAR, {}),
    )
    with pytest.raises(ValueError, match="Cartesian"):
        replace(original, views2d=(projected,))
    for key in ("transform", "coordinate_mapping", "color_encoding", "fill_color_encoding"):
        args = {
            item.name: getattr(original.visuals[0], item.name)
            for item in fields(StockMarkerBatchV1)
        }
        args[key] = Hostile()
        with pytest.raises(TypeError):
            StockMarkerBatchV1(**args)
    for key in ("shape", "join", "cap", "angle", "edge_placement", "miter_limit"):
        with pytest.raises(TypeError):
            StockMarkerStyleV1(StockMarkerProfile.DISC, **{key: Hostile()})


def test_complete_replacement_can_change_count_masks_and_nonpainting_channels():
    original = scene()
    visual = batch(
        StockMarkerProfile.OPEN_PLUS,
        positions=np.zeros((1, 2), np.float64),
        source_indices=np.array([17], np.uint32),
        nominal_sizes_px=np.array([0.25], np.float64),
        source_count=99,
        edge_rgba8=np.zeros((1, 4), np.uint8),
        revision=1,
    )
    result = prepare_stock_marker_replacement(original, visual)
    assert result.visuals[0] is visual
    assert visual.face_rgba8 is None and np.all(visual.edge_rgba8 == 0)
    identical_new_revision = prepare_stock_marker_replacement(result, replace(visual, revision=2))
    assert identical_new_revision.visuals[0].revision == 2


def test_hidden_second_attachment_is_checked_and_paint_order_does_not_follow_metadata():
    first = batch(id="first", order=100)
    second = batch(StockMarkerProfile.TRIANGLE_ROUND, id="second", order=-100)
    original = scene(first)
    pair = replace(
        original,
        visuals=(first, second),
        attachments=(
            VisualAttachment("first", "panel", "view", z_order=0),
            VisualAttachment("second", "panel", "view", z_order=0, visible=False),
        ),
    )
    assert pair.visuals_for_panel("panel") == (first,)  # default excludes hidden
    with pytest.raises(ValueError):
        replace(
            pair,
            attachments=(
                pair.attachments[0],
                replace(pair.attachments[1], clip_scope=ClipScope.PANEL),
            ),
        )
    visible = replace(
        pair, attachments=(pair.attachments[0], replace(pair.attachments[1], visible=True))
    )
    assert visible.visuals_for_panel("panel") == (first, second)


def test_scene_preflight_refuses_foreign_view_attachment_and_restored_ids_before_hooks():
    class ForeignView(View2D):
        def __getattribute__(self, name):
            raise AssertionError("foreign view attribute hook")

    class ForeignAttachment(VisualAttachment):
        def __getattribute__(self, name):
            raise AssertionError("foreign attachment attribute hook")

    original = scene()
    with pytest.raises(TypeError):
        replace(original, views2d=(object.__new__(ForeignView),))
    with pytest.raises(TypeError):
        replace(original, attachments=(object.__new__(ForeignAttachment),))
    for kind in ("view", "attachment"):
        value = replace(original.views2d[0] if kind == "view" else original.attachments[0])
        object.__setattr__(value, "id" if kind == "view" else "visual_id", Hostile())
        with pytest.raises(ValueError):
            replace(original, **{("views2d" if kind == "view" else "attachments"): (value,)})


def test_unrelated_legend_is_allowed_but_stock_handles_stay_refused():
    from gsp._stock_session import preflight_stock_scene
    from gsp.protocol import LegendEntry, LegendGuide, LegendHandle, LegendHandleKind

    handle = LegendHandle(LegendHandleKind.LINE, width_px=1.0)
    entry = LegendEntry("line", handle)
    legend = LegendGuide("key", "panel", (entry,))
    assert preflight_stock_scene(replace(scene(), legend_guides=(legend,)), None, CAPS)
    linked = replace(entry, linked_visual_ids=("marks",))
    with pytest.raises(ValueError, match="cannot supply legend handles"):
        preflight_stock_scene(
            replace(scene(), legend_guides=(replace(legend, entries=(linked,)),)), None, CAPS
        )


def test_additive_points_change_the_color_fingerprint():
    from gsp.protocol import Camera3D, PerspectiveProjection3D, View3D

    positions = np.array([[0, 1, 0], [2, 3, 0]], np.float32)
    points = PointVisual(
        "cloud", positions, np.full((2, 4), 255, np.uint8), coordinate_space=CoordinateSpace.DATA
    )
    camera = Camera3D(eye=(0, 0, 5), target=(0, 0, 0), up=(0, 1, 0))
    original = Scene(
        "scene",
        (Panel("panel"),),
        full_target_panel_layout("panel"),
        visuals=(points,),
        views3d=(View3D("view", "panel", camera, PerspectiveProjection3D()),),
        attachments=(VisualAttachment("cloud", "panel", "view"),),
    )
    additive = replace(original, visuals=(replace(points, blend="additive"),))
    assert color_scene_fingerprint(original) != color_scene_fingerprint(additive)
