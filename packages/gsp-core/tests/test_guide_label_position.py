"""Physical guide positions on the wire and in retained scene transactions."""

from dataclasses import asdict, fields, replace
import json

import pytest

from conformance.text_markup_support import math_scene
from gsp.protocol import AxisDimension, AxisGuide, AxisSide, ColorbarGuide, GuideLabelPosition
from gsp.retained import prepare_retained_2d_update


@pytest.fixture(params=[AxisGuide, ColorbarGuide])
def guide(request):
    if request.param is AxisGuide:
        return AxisGuide("guide:x", "view:a", AxisDimension.X, AxisSide.BOTTOM)
    return ColorbarGuide("guide:c", "panel:a", "scale:a")


def _decode_guide(cls, payload):
    """Reconstruct every typed field in the JSON fixtures, including nested records."""
    import gsp.protocol as gp

    data = json.loads(payload)
    if cls is AxisGuide:
        data["dimension"] = AxisDimension(data["dimension"])
        data["side"] = AxisSide(data["side"])
        data["query_policy"] = gp.GuideQueryPolicy(data["query_policy"])
        style = data["style"]
        style["tick_direction"] = gp.TickDirection(style["tick_direction"])
        data["style"] = gp.AxisGuideStyle(**style)
        ticks = data["tick_spec"]
        ticks["kind"] = gp.TickSpecKind(ticks["kind"])
        ticks["explicit_values"] = tuple(ticks["explicit_values"])
        data["tick_spec"] = gp.TickSpec(**ticks)
    else:
        data["orientation"] = gp.ColorbarOrientation(data["orientation"])
        data["placement"] = gp.ColorbarPlacement(data["placement"])
        data["linked_visual_ids"] = tuple(data["linked_visual_ids"])
        data["ticks"] = tuple(data["ticks"])
        data["style"] = gp.ColorbarGuideStyle(**data["style"])
        if "body" in data:
            body = data["body"]
            data["body"] = gp.ColorbarBody(gp.ColorbarBodyKind(body["kind"]), body["bands_id"])
            data["spacing"] = gp.ColorbarSpacing(data["spacing"])
            data["axis_transform"] = gp.ColorbarAxisTransform(data["axis_transform"])
        if "ends" in data:
            ends = data["ends"]
            data["ends"] = gp.GuideEnds(
                gp.ColorbarExtend(ends["side"]),
                gp.ColorbarEndShape(ends["shape"]),
                ends["low_fraction"],
                ends["high_fraction"],
                gp.GuideEndLength(ends.get("length_policy", "fixed")),
            )
    return cls(**data)


def test_legacy_json_without_position(guide):
    legacy = asdict(guide)
    del legacy["label_position"]
    decoded = _decode_guide(type(guide), json.dumps(legacy))
    assert decoded == guide
    assert decoded.label_position is GuideLabelPosition.CENTER


@pytest.mark.parametrize("position", list(GuideLabelPosition))
def test_position_json(guide, position):
    assert guide.label_position is GuideLabelPosition.CENTER
    # Additive color-plan fields follow the original positional record layout.
    # Matrix guides (DESIGN-r2) append mirror_tick_marks and mirror_spine_visible.
    legacy_fields = fields(guide)[:20] if isinstance(guide, AxisGuide) else fields(guide)[:12]
    assert legacy_fields[-1].name == "label_position"
    authored = replace(guide, label_position=position.value)
    assert authored.label_position is position
    payload = json.loads(json.dumps(asdict(authored)))
    assert payload["label_position"] == position.value
    assert _decode_guide(type(guide), json.dumps(payload)) == authored


@pytest.mark.parametrize("invalid", ["centre", "top", "START", "", None, 1, False])
def test_bad_position(guide, invalid):
    with pytest.raises(ValueError, match="GuideLabelPosition"):
        replace(guide, label_position=invalid)


@pytest.mark.parametrize("family", ["axis_guides", "colorbar_guides"])
def test_retained_view_preserves_position_but_guide_change_requires_new_scene(family):
    scene = math_scene()
    first, *others = getattr(scene, family)
    guides = (replace(first, label_position="end"), *others)
    old = replace(scene, **{family: guides})
    moved = replace(old, views2d=(replace(old.views2d[0], x_range=(1.0, 5.0)),))
    published = prepare_retained_2d_update(old, moved)
    assert getattr(published, family)[0].label_position is GuideLabelPosition.END
    with pytest.raises(ValueError, match=family):
        prepare_retained_2d_update(published, scene)
    assert getattr(published, family) == guides


@pytest.mark.parametrize("extended", [False, True])
def test_colorbar_title_direction_has_a_separate_wire_capability(extended):
    from gsp.protocol import COLORBAR_TITLE_DIRECTION_CAPABILITY, ColorbarOrientation

    guide = ColorbarGuide("guide:c", "panel:a", "scale:a", inverted=extended)
    legacy = guide.to_dict()
    assert legacy["schema"] == ("gsp.colorbar@0.2" if extended else "gsp.colorbar@0.1")
    assert "title_direction" not in legacy
    downward = replace(guide, title_direction="reverse")
    data = json.loads(json.dumps(downward.to_dict()))
    assert data["schema"] == "gsp.colorbar@0.3"
    assert COLORBAR_TITLE_DIRECTION_CAPABILITY in data["required_capabilities"]
    assert ColorbarGuide.from_dict(data) == downward
    with pytest.raises(ValueError):
        ColorbarGuide.from_dict(data, supported_schemas=("gsp.colorbar@0.1", "gsp.colorbar@0.2"))
    for bad in [
        dict(data, required_capabilities=[]),
        dict(data, title_direction="backward"),
        dict(legacy, title_direction="reverse"),
    ]:
        with pytest.raises(ValueError):
            ColorbarGuide.from_dict(bad)
    with pytest.raises(ValueError, match="vertical"):
        replace(downward, orientation=ColorbarOrientation.HORIZONTAL, placement=None)
