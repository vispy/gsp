"""Detached figure-program authority, strict wire and closed arithmetic controls."""

import base64
from dataclasses import fields, replace
from decimal import Decimal
import inspect
import json
import math

import numpy as np
import pytest
from gsp.protocol.figure_composition import (
    FigureCompositionV1,
    FigureProgramV1,
    FigureCanvasV1,
    FigureTextV1,
    FigureLineV1,
    FigureImageV1,
    FigurePanelV1,
    Markup,
    Font,
    Horizontal,
    Vertical,
    Cap,
    Origin,
    figure_program_to_dict,
    figure_program_from_dict,
    required_figure_capabilities,
    _figure_program_from_json,
    _paint_order,
    _resolve_target,
    _fraction_to_physical,
    _points_to_physical,
    _retained_logical,
    _image_clip,
)
from gsp.protocol import (
    AxisGuide,
    AxisDimension,
    AxisSide,
    CanvasSize,
    CoordinateSpace,
    NormalizedRenderTargetRect,
    Panel,
    PanelPlacement,
    ExplicitPanelLayoutV1,
    PathVisual,
    PointVisual,
    View2D,
    VisualAttachment,
    full_target_panel_layout,
)
from gsp.scene import Scene
from gsp.color_updates import color_scene_fingerprint


def text(id="text", ordinal=0, **changes):
    args = dict(
        id=id,
        z=0.0,
        ordinal=ordinal,
        visible=True,
        anchor=(0.5, 0.5),
        text="−12.5 and -12.5",
        markup=Markup.PLAIN,
        font=Font.DEJAVU_SANS_REGULAR,
        size_pt=20.0,
        horizontal=Horizontal.LEFT,
        vertical=Vertical.BASELINE,
        rgba=(0.0, 0.0, 0.0, 1.0),
    )
    args.update(changes)
    return FigureTextV1(**args)


def line(id="line", ordinal=0, **changes):
    args = dict(
        id=id,
        z=0.0,
        ordinal=ordinal,
        visible=True,
        start=(0.0, 0.47),
        end=(1.0, 0.47),
        width_pt=3.0,
        cap=Cap.SQUARE,
        rgba=(1.0, 0.0, 0.0, 0.7),
    )
    args.update(changes)
    return FigureLineV1(**args)


def image(id="image", ordinal=0, **changes):
    args = dict(
        id=id,
        z=0.0,
        ordinal=ordinal,
        visible=True,
        x_px=-1,
        y_px=1,
        origin=Origin.LOWER,
        rgba8=np.arange(24, dtype=np.uint8).reshape((2, 3, 4)),
    )
    args.update(changes)
    return FigureImageV1(**args)


def program(items=None, **changes):
    args = dict(
        id="figure",
        revision=0,
        canvas=FigureCanvasV1(600, 400, 100),
        background_rgba=(1.0, 1.0, 1.0, 1.0),
        items=(text(),) if items is None else items,
    )
    args.update(changes)
    return FigureProgramV1(**args)


def bound_scene(count=1):
    panels = tuple(Panel(f"panel:{i}") for i in range(count))
    views = tuple(
        View2D(f"view:{i}", p.id, x_range=(0, 1), y_range=(0, 1)) for i, p in enumerate(panels)
    )
    paths = tuple(
        PathVisual(
            f"path:{i}",
            np.array([[0, 0], [1, 1]], np.float64),
            (2,),
            np.array([[0, 0, 255, 255]], np.uint8),
            1.0,
            coordinate_space=CoordinateSpace.DATA,
        )
        for i in range(count)
    )
    layout = ExplicitPanelLayoutV1(
        tuple(
            PanelPlacement(p.id, NormalizedRenderTargetRect(i / count, 0, 1 / count, 1))
            for i, p in enumerate(panels)
        )
    )
    return Scene(
        "figure",
        panels,
        layout,
        visuals=paths,
        views2d=views,
        attachments=tuple(
            VisualAttachment(v.id, p.id, w.id) for p, w, v in zip(panels, views, paths)
        ),
        axis_guides=tuple(
            g
            for view in views
            for g in (
                AxisGuide(f"x:{view.id}", view.id, AxisDimension.X, AxisSide.BOTTOM),
                AxisGuide(f"y:{view.id}", view.id, AxisDimension.Y, AxisSide.LEFT),
            )
        ),
        canvas_size=CanvasSize.reference_px(600, 400, reference_dpi=100),
    )


def composition(count=1):
    scene = bound_scene(count)
    items = (
        line("under", 0, z=-1),
        *(FigurePanelV1(p.id, 0.0, i + 1) for i, p in enumerate(scene.panels)),
        text("over", count + 1, z=1),
    )
    return FigureCompositionV1(program(items), scene)


def test_exact_required_fields_enum_values_frozen_slots_unhashable_and_no_exports():
    expected = {
        FigureCompositionV1: ("program", "scene"),
        FigureProgramV1: ("id", "revision", "canvas", "background_rgba", "items"),
        FigureCanvasV1: ("width_ref_px", "height_ref_px", "reference_dpi"),
        FigurePanelV1: ("panel_id", "z", "ordinal"),
        FigureTextV1: (
            "id",
            "z",
            "ordinal",
            "visible",
            "anchor",
            "text",
            "markup",
            "font",
            "size_pt",
            "horizontal",
            "vertical",
            "rgba",
        ),
        FigureLineV1: ("id", "z", "ordinal", "visible", "start", "end", "width_pt", "cap", "rgba"),
        FigureImageV1: ("id", "z", "ordinal", "visible", "x_px", "y_px", "origin", "rgba8"),
    }
    for cls, names in expected.items():
        assert tuple(f.name for f in fields(cls)) == names
        assert tuple(inspect.signature(cls).parameters) == names
        assert all(
            p.default is inspect.Parameter.empty
            and p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
            for p in inspect.signature(cls).parameters.values()
        )
        assert cls.__dataclass_params__.frozen and tuple(cls.__slots__) == names
    for value in (program(), FigureCompositionV1(program(), None), image(), text(), line()):
        with pytest.raises(TypeError):
            hash(value)
        assert not hasattr(value, "__dict__")
    assert Font.DEJAVU_SANS_REGULAR.value == "dejavu-sans-regular"
    import gsp.protocol as public

    assert not hasattr(public, "FigureProgramV1")


def test_root_order_is_z_then_original_ordinal_with_contiguous_panel_paint_unit():
    comp = composition(2)
    assert tuple(type(i) for i in _paint_order(comp.program)) == (
        FigureLineV1,
        FigurePanelV1,
        FigurePanelV1,
        FigureTextV1,
    )
    assert (
        FigureCompositionV1(
            figure_program_from_dict(figure_program_to_dict(comp.program)), comp.scene
        )
        == comp
    )
    with pytest.raises(ValueError, match="contiguous"):
        program(
            (
                FigurePanelV1("panel:0", 0, 0),
                text(ordinal=1, z=0.5, visible=False),
                FigurePanelV1("panel:1", 1, 2),
            )
        )
    with pytest.raises(ValueError, match="order"):
        bad = program(
            (line("under", 0, z=-1), FigurePanelV1("panel:1", 0, 1), FigurePanelV1("panel:0", 0, 2))
        )
        FigureCompositionV1(bad, comp.scene)
    for items in (
        (text("same", 0), line("same", 1)),
        (text("a", 1), line("b", 0)),
        (text("a", 0), line("b", 0)),
        (FigurePanelV1("p", 0, 0),),
    ):
        with pytest.raises(ValueError):
            program(items)


def test_empty_and_bound_capabilities_count_hidden_families_in_prescribed_order():
    p = program(
        (
            text(visible=False, markup=Markup.MATHTEXT),
            line(ordinal=1, visible=False),
            image(ordinal=2, visible=False),
        )
    )
    assert required_figure_capabilities(FigureCompositionV1(p, None)) == (
        "figure.composition.v1",
        "figure.composition.empty_axes.v1",
        "figure.composition.text.v1",
        "figure.composition.mathtext.v1",
        "figure.composition.line.v1",
        "figure.composition.image.v1",
        "text.markup.mathtext.v1",
    )
    comp = composition()
    assert required_figure_capabilities(comp) == (
        "figure.composition.v1",
        "figure.composition.panel_stack.v1",
        "figure.composition.text.v1",
        "figure.composition.line.v1",
        "scene.paint_order_2d.v1",
    )
    with pytest.raises(ValueError, match="require"):
        FigureCompositionV1(comp.program, None)
    with pytest.raises(ValueError, match="references/order"):
        FigureCompositionV1(program(), comp.scene)


def test_private_image_snapshot_is_byte_owned_and_preserves_rgba_row_order():
    source = np.arange(24, dtype=np.uint8).reshape((2, 3, 4))
    v = image(rgba8=source)
    source[:] = 0
    assert v.rgba8.tolist() == np.arange(24, dtype=np.uint8).reshape((2, 3, 4)).tolist()
    assert not v.rgba8.flags.writeable
    with pytest.raises(ValueError):
        v.rgba8.setflags(write=True)
    encoded = figure_program_to_dict(program((v,)))
    assert encoded["items"][0]["rgba8"] == {
        "height": 2,
        "width": 3,
        "data": base64.b64encode(bytes(range(24))).decode("ascii"),
    }
    restored = figure_program_from_dict(encoded)
    encoded["items"][0]["rgba8"]["height"] = 3
    assert restored == program((v,))
    assert v != replace(v, origin=Origin.UPPER)


class Meta(type):
    def __eq__(cls, other):
        raise AssertionError("type equality callback")


class Hostile(metaclass=Meta):
    def __float__(self):
        raise AssertionError("float callback")

    def __int__(self):
        raise AssertionError("int callback")

    def __eq__(self, other):
        raise AssertionError("comparison callback")

    def __array__(self, *args, **kwargs):
        raise AssertionError("array callback")


class ForeignList(list, metaclass=Meta):
    def __len__(self):
        raise AssertionError("length callback")

    def __iter__(self):
        raise AssertionError("iteration callback")


class ForeignDict(dict, metaclass=Meta):
    def __iter__(self):
        raise AssertionError("dictionary iteration callback")


class ForeignString(str, metaclass=Meta):
    pass


class ForeignArray(np.ndarray):
    def __array_function__(self, *args, **kwargs):
        raise AssertionError("array function callback")


@pytest.mark.parametrize(
    "value",
    [
        True,
        np.int64(1),
        np.float64(1),
        Decimal(1),
        Hostile(),
        2**53 + 1,
        10**400,
        float("nan"),
        float("inf"),
    ],
)
def test_real_guards_reject_before_callbacks(value):
    for constructor in (
        lambda: text(z=value),
        lambda: line(width_pt=value),
        lambda: FigureCanvasV1(value, 400, 100),
    ):
        with pytest.raises((ValueError, TypeError)):
            constructor()


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", "a\n"),
        ("id", "a" * 129),
        ("id", ForeignString("id")),
        ("ordinal", True),
        ("ordinal", 65536),
        ("visible", 1),
        ("anchor", [0, 1]),
        ("anchor", ForeignList([0, 1])),
        ("anchor", (17, 0)),
        ("markup", "plain"),
        ("font", "dejavu-sans-regular"),
        ("horizontal", "center"),
        ("vertical", "baseline"),
        ("size_pt", 0),
        ("size_pt", 513),
        ("rgba", (0, 0, 0, True)),
        ("rgba", (0, 0, 0, 1.1)),
        ("text", ""),
        ("text", "line\nnext"),
        ("text", "a\x7f"),
        ("text", "a\x85"),
        ("text", "a\u2028"),
        ("text", "\ud800"),
        ("text", "𐀀" * 257),
    ],
)
def test_text_closed_fields_and_strict_unicode(field, value):
    with pytest.raises((ValueError, TypeError)):
        text(**{field: value})


@pytest.mark.parametrize(
    "changes",
    [
        {"start": (0, 0), "end": (0, 0)},
        {"cap": "square"},
        {"width_pt": -1},
        {"rgba8": Hostile()},
        {"rgba8": np.zeros((2, 3, 4), np.uint8).view(ForeignArray)},
        {"rgba8": np.zeros((2, 3, 4), dtype=np.dtype(np.uint8, metadata={"x": 1}))},
        {"rgba8": np.zeros((2, 3, 4), np.float32)},
        {"rgba8": np.zeros((2, 3, 3), np.uint8)},
        {"rgba8": np.zeros((2, 3, 4), np.uint8)[:, ::-1]},
        {"rgba8": np.zeros((0, 3, 4), np.uint8)},
        {"x_px": True},
        {"x_px": 16777217},
        {"y_px": -16777217},
        {"origin": "lower"},
    ],
)
def test_line_image_shape_bounds_and_types(changes):
    constructor = line if "start" in changes or "cap" in changes or "width_pt" in changes else image
    with pytest.raises((ValueError, TypeError)):
        constructor(**changes)


def test_scalar_boundaries_positive_zero_and_all_text_alignment_enums():
    assert text(z=2**53).z == float(2**53)
    assert text(z=1e100).z == 1e100
    assert math.copysign(1, text(z=-0.0, anchor=(-0.0, 0)).anchor[0]) == 1
    assert text(id="a" * 128, ordinal=65535, text="𐀀" * 256, size_pt=512).size_pt == 512
    for h in Horizontal:
        for v in Vertical:
            assert text(horizontal=h, vertical=v).horizontal is h
    assert FigureCanvasV1(16384, 16384, 2400).reference_dpi == 2400
    for canvas in ((0, 1, 1), (16385, 1, 100), (1, 1, 0.5), (1, 1, 2401)):
        with pytest.raises(ValueError):
            FigureCanvasV1(*canvas)


def test_item_and_hidden_text_budgets():
    maximum = program(tuple(text(f"text:{i}", i) for i in range(64)))
    assert len(maximum.items) == 64
    for items in (
        (),
        maximum.items + (text("extra", 64),),
        tuple(text(f"hidden:{i}", i, text="x" * 1024, visible=False) for i in range(9)),
    ):
        with pytest.raises(ValueError):
            program(items)
    assert len(program(tuple(text(f"text:{i}", i, text="x" * 1024) for i in range(8))).items) == 8


def test_codec_canonical_complete_fields_and_fresh_roundtrip():
    original = program((text(), line(ordinal=1), image(ordinal=2)), revision=2**63 - 1)
    wire = figure_program_to_dict(original)
    assert set(wire) == {"schema", "id", "revision", "canvas", "background_rgba", "items"}
    assert wire["revision"] == "9223372036854775807" and wire["items"][0]["markup"] == "plain"
    assert figure_program_from_dict(json.loads(json.dumps(wire))) == original
    assert _figure_program_from_json(json.dumps(wire)) == original
    wire["background_rgba"][0] = 0.5
    assert original.background_rgba == (1.0, 1.0, 1.0, 1.0)
    for key in figure_program_to_dict(original):
        broken = figure_program_to_dict(original)
        del broken[key]
        with pytest.raises(ValueError):
            figure_program_from_dict(broken)
    for path in ((), ("canvas",), ("items", 0), ("items", 1), ("items", 2), ("items", 2, "rgba8")):
        broken = figure_program_to_dict(original)
        node = broken
        for key in path:
            node = node[key]
        node["unknown"] = 1
        with pytest.raises(ValueError):
            figure_program_from_dict(broken)


@pytest.mark.parametrize(
    "revision", [0, "01", "-1", "+1", "1\n", "١", "9223372036854775808", "0" * 20]
)
def test_wire_revision_only_canonical_ascii_u63_string(revision):
    wire = figure_program_to_dict(program())
    wire["revision"] = revision
    with pytest.raises((ValueError, TypeError)):
        figure_program_from_dict(wire)


@pytest.mark.parametrize("where", ["root", "canvas", "item", "image"])
def test_private_json_boundary_rejects_duplicate_names_before_dict_conversion(where):
    wire = figure_program_to_dict(program((image(),)))
    encoded = json.dumps(wire, separators=(",", ":"))
    key = {"root": "schema", "canvas": "reference_dpi", "item": "visible", "image": "width"}[where]
    value = {"root": '"gsp.figure_program.v1"', "canvas": "100.0", "item": "true", "image": "3"}[
        where
    ]
    needle = f'"{key}":{value}'
    assert needle in encoded
    broken = encoded.replace(needle, needle + "," + needle, 1)
    with pytest.raises(ValueError, match="duplicate key"):
        _figure_program_from_json(broken)


@pytest.mark.parametrize("data", ["!" * 32, "AA==" * 8, "A" * 31 + "\n", "A" * 32 + "=", "é" * 32])
def test_base64_strict_standard_length_alphabet_and_padding(data):
    wire = figure_program_to_dict(program((image(),)))
    wire["items"][0]["rgba8"]["data"] = data
    with pytest.raises(ValueError):
        figure_program_from_dict(wire)


def test_noncanonical_base64_pad_bits_and_hidden_aggregate_before_decode(monkeypatch):
    one = image(rgba8=np.zeros((1, 1, 4), np.uint8))
    wire = figure_program_to_dict(program((one,)))
    wire["items"][0]["rgba8"]["data"] = "AAAAAB=="  # same decoded bytes, nonzero ignored pad bits
    with pytest.raises(ValueError, match="noncanonical"):
        figure_program_from_dict(wire)

    def forbidden(*args, **kwargs):
        raise AssertionError("decoded before aggregate/header validation")

    monkeypatch.setattr(base64, "b64decode", forbidden)
    wire = figure_program_to_dict(program((one,)))
    byte_count = 4 * 4097 * 2048
    padding = (-byte_count) % 3
    encoded = "A" * (4 * ((byte_count + 2) // 3) - padding) + "=" * padding
    first = {
        **wire["items"][0],
        "visible": False,
        "rgba8": {"height": 4097, "width": 2048, "data": encoded},
    }
    second = {**first, "id": "second", "ordinal": 1}
    wire["items"] = [first, second]
    with pytest.raises(ValueError, match="aggregate hidden"):
        figure_program_from_dict(wire)


@pytest.mark.parametrize(
    "path,value",
    [
        (("canvas",), ForeignDict()),
        (("canvas", "width_ref_px"), Hostile()),
        (("items",), ForeignList()),
        (("items", 0, "z"), Hostile()),
        (("items", 0, "ordinal"), True),
        (("items", 0, "anchor"), ForeignList()),
        (("items", 0, "markup"), Hostile()),
        (("items", 0, "text"), ForeignString("text")),
        (("schema",), "unknown"),
        (("items", 0, "kind"), "unknown"),
    ],
)
def test_hostile_wire_routes_before_callbacks(path, value):
    wire = figure_program_to_dict(program())
    node = wire
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises((TypeError, ValueError)):
        figure_program_from_dict(wire)
    with pytest.raises(TypeError):
        figure_program_from_dict(ForeignDict(wire))


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", Hostile()),
        ("revision", True),
        ("items", ForeignList()),
        ("background_rgba", (0.0, 0.0, 0.0, 0.5)),
    ],
)
def test_restored_program_revalidates_all_public_boundaries(field, value):
    original = program()
    object.__setattr__(original, field, value)
    for fn in (
        lambda: figure_program_to_dict(original),
        lambda: FigureCompositionV1(original, None),
        lambda: original == program(),
    ):
        with pytest.raises((TypeError, ValueError)):
            fn()
    raw = object.__new__(FigureImageV1)
    with pytest.raises(TypeError, match="uninitialized"):
        program((raw,))


def test_restored_mutable_image_and_subclasses_are_refused():
    v = image()
    object.__setattr__(v, "rgba8", np.zeros((2, 3, 4), np.uint8))
    with pytest.raises(ValueError, match="immutable"):
        program((v,))

    class Foreign(FigureTextV1, metaclass=Meta):
        pass

    foreign = object.__new__(Foreign)
    with pytest.raises(TypeError):
        program((foreign,))


@pytest.mark.parametrize(
    "bad",
    [
        "canvas",
        "root",
        "point",
        "tick",
        "layout",
        "background",
        "optional",
        "placement",
        "view",
        "id",
    ],
)
def test_bound_scene_deep_closed_authority_rejection(bad):
    comp = composition()
    scene = comp.scene
    if bad == "canvas":
        scene = replace(scene, canvas_size=CanvasSize.reference_px(601, 400, reference_dpi=100))
    elif bad == "root":
        scene = replace(scene, id="other")
    elif bad == "point":
        value = PointVisual(
            "path:0",
            np.array([[0, 0], [1, 1]], np.float64),
            np.array([[0, 0, 0, 255]] * 2, np.uint8),
            coordinate_space=CoordinateSpace.DATA,
        )
        scene = replace(scene, visuals=(value,))
    elif bad == "tick":
        scene = replace(
            scene,
            axis_guides=(replace(scene.axis_guides[0], grid_visible=True), scene.axis_guides[1]),
        )
    elif bad == "layout":
        object.__setattr__(scene, "panel_layout", None)
    elif bad == "background":
        scene = replace(scene, background_rgba=(0.5, 0.5, 0.5, 1.0))
    elif bad == "optional":
        object.__setattr__(scene.visuals[0], "dash", Hostile())
    elif bad == "placement":
        object.__setattr__(scene.panel_layout.placements[0], "allocation_rect", Hostile())
    elif bad == "view":
        object.__setattr__(scene.views2d[0], "x_range", Hostile())
    else:
        object.__setattr__(scene.visuals[0], "id", Hostile())
    with pytest.raises((ValueError, TypeError)):
        FigureCompositionV1(comp.program, scene)


def test_base_entity_collisions_and_uninitialized_scene_reject_before_callbacks():
    comp = composition()
    for ident in ("view:0", "path:0", "x:view:0"):
        changed = replace(
            comp.program, items=(replace(comp.program.items[0], id=ident), *comp.program.items[1:])
        )
        with pytest.raises(ValueError, match="collision"):
            FigureCompositionV1(changed, comp.scene)
    with pytest.raises(TypeError, match="uninitialized"):
        FigureCompositionV1(comp.program, object.__new__(Scene))


def test_arithmetic_control_fraction_points_physical_texels_and_resize():
    resolved = _resolve_target(FigureCanvasV1(240, 160, 96), 144, 2)
    assert (resolved.framebuffer_width, resolved.framebuffer_height) == (360, 240)
    assert (resolved.host_logical_width, resolved.host_logical_height) == (180, 120)
    point = _fraction_to_physical((0.25, 0.75), 360, 240)
    assert point == (90, 60)
    assert tuple(_retained_logical(c, 2) for c in point) == (45, 30)
    assert _points_to_physical(3, 144) == 6
    v = image()
    assert _image_clip(v, 360, 240) == ((0, 237, 2, 239), (1, 1, -1))
    assert _image_clip(replace(v, origin=Origin.UPPER), 360, 240) == ((0, 237, 2, 239), (1, 0, 1))
    assert _image_clip(v, 720, 480) == ((0, 477, 2, 479), (1, 1, -1))
    assert _image_clip(replace(v, x_px=500), 360, 240) is None
    assert _fraction_to_physical((0, 1), 360, 240) == (0, 0)  # continuous edge, never subtract one


def test_target_and_retained_arithmetic_refusals():
    for args in (
        (FigureCanvasV1(16384, 16384, 100), 100, 1),
        (FigureCanvasV1(600, 400, 100), 2401, 1),
        (FigureCanvasV1(601, 400, 100), 100, 2),
        (FigureCanvasV1(1, 1, 2400), 1, 1),
        (FigureCanvasV1(400, 400, 100), 100, 1e308),
        (FigureCanvasV1(400, 400, 100), 100, math.nextafter(0.0, 1.0)),
    ):
        with pytest.raises(ValueError):
            _resolve_target(*args)
    with pytest.raises((TypeError, ValueError)):
        _resolve_target(FigureCanvasV1(600, 400, 100), 100, True)
    with pytest.raises(ValueError):
        _retained_logical(1e30, 1)
    with pytest.raises((TypeError, ValueError)):
        _points_to_physical(Hostile(), 100)


def test_legacy_scene_hash_and_original_bound_scene_remain_unchanged():
    legacy = Scene(
        "scene",
        (Panel("panel"),),
        full_target_panel_layout("panel"),
        views2d=(View2D("view", "panel"),),
    )
    assert (
        color_scene_fingerprint(legacy)
        == "scene-color:sha256:ea21c4d47e02b4805fb8afd6e3f4a97ee4d224356af75368cc980e7b6ad59a57"
    )
    comp = composition(2)
    before = color_scene_fingerprint(comp.scene)
    wire = figure_program_to_dict(comp.program)
    restored = FigureCompositionV1(figure_program_from_dict(wire), comp.scene)
    assert restored == comp and color_scene_fingerprint(comp.scene) == before
    assert not hasattr(comp, "to_dict")


def test_image_alignment_and_side_bounds_are_checked_before_snapshot():
    value = np.zeros((1, 1, 4), np.uint8)
    value.setflags(align=False)
    with pytest.raises(ValueError, match="aligned"):
        image(rgba8=value)
    with pytest.raises(ValueError, match="dimensions"):
        image(rgba8=np.zeros((8193, 1, 4), np.uint8))


def test_private_json_nonfinite_constants_and_deep_nesting_are_refused():
    for value in ("NaN", "Infinity", "-Infinity"):
        encoded = json.dumps(figure_program_to_dict(program())).replace('"z": 0.0', f'"z": {value}')
        with pytest.raises(ValueError, match="nonfinite"):
            _figure_program_from_json(encoded)
    with pytest.raises(ValueError):
        _figure_program_from_json("[" * 10000 + "0" + "]" * 10000)


@pytest.mark.parametrize("dpi", [72, 100, 144])
@pytest.mark.parametrize("device", [1, 2])
def test_reference_target_dpi_and_device_are_independent(dpi, device):
    resolved = _resolve_target(FigureCanvasV1(600, 400, 100), dpi, device)
    expected = (round(600 * dpi / 100), round(400 * dpi / 100))
    assert (resolved.framebuffer_width, resolved.framebuffer_height) == expected
    assert (resolved.host_logical_width, resolved.host_logical_height) == tuple(
        v // device for v in expected
    )
    assert _points_to_physical(3, dpi) == 3 * dpi / 72
    assert _image_clip(image(), *expected)[0][2] == 2  # physical texels never acquire DPR


@pytest.mark.parametrize("origin", list(Origin))
@pytest.mark.parametrize("x,y", [(-1, -1), (7, -1), (-1, 5), (7, 5)])
def test_image_corner_clipping_matches_independent_source_texel_enumeration(origin, x, y):
    value = image(x_px=x, y_px=y, origin=origin)
    width, height = 8, 6
    destination, source = _image_clip(value, width, height)
    left, top, right, bottom = destination
    source_x, source_y, step = source
    actual = {
        (col, row): (source_x + col - left, source_y + (row - top) * step)
        for row in range(top, bottom)
        for col in range(left, right)
    }
    expected = {}
    for i in range(2):
        for j in range(3):
            col = x + j
            row = height - y - 2 + i if origin is Origin.UPPER else height - y - 1 - i
            if 0 <= col < width and 0 <= row < height:
                expected[(col, row)] = (j, i)
    assert actual == expected


def _independent_linear_composition(guides):
    from gsp.protocol.scales import AxisScale

    original = composition()
    scene = replace(
        original.scene,
        views2d=tuple(
            replace(view, x_scale=AxisScale(), y_scale=AxisScale())
            for view in original.scene.views2d
        ),
        axis_guides=original.scene.axis_guides if guides else (),
    )
    return FigureCompositionV1(original.program, scene)


def _assert_scale_rejected_at_boundaries(damaged, valid):
    # The detached program codec carries no Scene and must never serialize or
    # repair a damaged scale. Its decoded program remains incomplete until bind.
    wire = figure_program_to_dict(damaged.program)
    decoded = figure_program_from_dict(wire)
    for boundary in (
        lambda: FigureCompositionV1(damaged.program, damaged.scene),
        lambda: required_figure_capabilities(damaged),
        lambda: damaged == valid,
        lambda: valid == damaged,
        lambda: FigureCompositionV1(decoded, damaged.scene),
    ):
        with pytest.raises((TypeError, ValueError)):
            boundary()


@pytest.mark.parametrize("guides", [False, True])
@pytest.mark.parametrize(
    "field,damage",
    [
        ("base", -3.0),
        ("base", float("nan")),
        ("base", 10),
        ("kind", "linear"),
        ("kind", "symlog"),
        ("nonpositive", "bogus"),
        ("linthresh", 3.0),
        ("linscale", 2.0),
        ("base", Hostile()),
        ("base", None),
    ],
)
def test_shared_default_scale_damage_never_becomes_trusted_comparator(guides, field, damage):
    from gsp.protocol.scales import LINEAR_SCALE, AxisScaleKind

    original = composition()
    scene = replace(original.scene, axis_guides=original.scene.axis_guides if guides else ())
    damaged = FigureCompositionV1(original.program, scene)
    valid = _independent_linear_composition(guides)
    shared = damaged.scene.views2d[0].x_scale
    assert shared is LINEAR_SCALE and damaged.scene.views2d[0].y_scale is shared
    saved = object.__getattribute__(shared, field)
    try:
        if field == "base" and damage is None:
            object.__delattr__(shared, field)
        else:
            # Exact nonlinear enum, separate from the raw-string adversary.
            value = AxisScaleKind.SYMLOG if field == "kind" and damage == "symlog" else damage
            object.__setattr__(shared, field, value)
        # A separate exact linear graph must stay valid even while the shared
        # default is damaged; expected views must not import that alias either.
        assert FigureCompositionV1(valid.program, valid.scene) == valid
        assert required_figure_capabilities(valid)[0] == "figure.composition.v1"
        _assert_scale_rejected_at_boundaries(damaged, valid)
        # Validation must not repair caller/global state as a side effect.
        if damage is None:
            with pytest.raises(AttributeError):
                object.__getattribute__(shared, field)
        else:
            assert object.__getattribute__(shared, field) is value
    finally:
        object.__setattr__(shared, field, saved)
    assert FigureCompositionV1(damaged.program, damaged.scene) == damaged
    assert required_figure_capabilities(valid)[0] == "figure.composition.v1"


@pytest.mark.parametrize("axis", ["x_scale", "y_scale"])
@pytest.mark.parametrize("guides", [False, True])
@pytest.mark.parametrize("damage", ["enum", "raw", "hook"])
def test_both_independent_axes_revalidate_before_any_legacy_method(axis, guides, damage):
    from gsp.protocol.scales import AxisScaleKind

    damaged = _independent_linear_composition(guides)
    valid = _independent_linear_composition(guides)
    scale = getattr(damaged.scene.views2d[0], axis)
    saved = scale.kind
    try:
        object.__setattr__(
            scale,
            "kind",
            {"enum": AxisScaleKind.SYMLOG, "raw": "linear", "hook": Hostile()}[damage],
        )
        _assert_scale_rejected_at_boundaries(damaged, valid)
    finally:
        object.__setattr__(scale, "kind", saved)


def test_foreign_scale_attribute_hooks_are_not_read_and_valid_authority_is_unchanged():
    from gsp.protocol.scales import AxisScale, LINEAR_SCALE

    class ForeignScale(AxisScale):
        def __getattribute__(self, name):
            raise AssertionError("incoming scale attribute callback")

    damaged = _independent_linear_composition(False)
    valid = _independent_linear_composition(False)
    view = damaged.scene.views2d[0]
    saved = view.y_scale
    try:
        object.__setattr__(view, "y_scale", object.__new__(ForeignScale))
        _assert_scale_rejected_at_boundaries(damaged, valid)
    finally:
        object.__setattr__(view, "y_scale", saved)
    original = composition()
    before = color_scene_fingerprint(original.scene)
    assert original.scene.views2d[0].x_scale is LINEAR_SCALE
    assert valid.scene.views2d[0].x_scale is not LINEAR_SCALE
    assert FigureCompositionV1(original.program, original.scene) == original
    assert FigureCompositionV1(valid.program, valid.scene) == valid
    assert color_scene_fingerprint(original.scene) == before
    assert original.scene.views2d[0].x_scale is LINEAR_SCALE
