"""Strict, versioned JSON codec for scalar color resources."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .color import ContourBands, ColorbarGuide

import numpy as np

from .color import (
    COLOR_PLAN_CAPABILITY,
    COLORBAR_TITLE_DIRECTION_CAPABILITY,
    ColorbarTitleDirection,
    COLOR_SCALE_SCHEMA_V1,
    COLOR_SCALE_SCHEMA_V2,
    MAX_LISTED_PALETTE_ROWS,
    BoundaryNormalize,
    ColorbarExtend,
    ColorMapId,
    ColorMapRef,
    ColorScale,
    ExtremeColors,
    LinearNormalize,
    ListedPalette,
    LogNormalize,
    Normalization,
    PowerNormalize,
    SymLogNormalize,
    TransformedNormalize,
    TwoSlopeNormalize,
)
from .color_mapping import requires_color_plan, guide_requires_color_plan

_TRANSFORMED: dict[str, tuple[type[TransformedNormalize], tuple[str, ...]]] = {
    "power": (PowerNormalize, ("vmin", "vmax", "gamma")),
    "symlog": (SymLogNormalize, ("vmin", "vmax", "linthresh", "linscale", "base")),
    "two_slope": (TwoSlopeNormalize, ("vmin", "vcenter", "vmax")),
}


def _record(
    payload: object, required: set[str], optional: set[str] | None = None
) -> dict[str, Any]:
    if not isinstance(payload, dict) or any(not isinstance(key, str) for key in payload):
        raise TypeError("color record must be an object with string keys")
    if not required <= payload.keys() or payload.keys() - required - (optional or set()):
        raise ValueError("missing or unknown color record fields")
    return payload


def color_scale_to_dict(scale: ColorScale) -> dict[str, object]:
    """Emit v1 for legacy semantics, v2 with a mandatory capability otherwise."""
    extended = requires_color_plan(scale)
    palette: dict[str, object]
    if isinstance(scale.colormap, ListedPalette):
        palette = {
            "kind": "listed",
            "rgba8": scale.colormap.rgba8.tolist(),
            "label": scale.colormap.label,
        }
    else:
        palette = {"kind": "named", "id": scale.colormap.id.value}
    result: dict[str, object] = {
        "schema": COLOR_SCALE_SCHEMA_V2 if extended else COLOR_SCALE_SCHEMA_V1,
        "id": scale.id,
        "colormap": palette,
        "normalize": _normalize_to_dict(scale),
        "description": scale.description,
    }
    if extended:
        result["required_capabilities"] = [COLOR_PLAN_CAPABILITY]
        result["extremes"] = {
            name: list(value) if value is not None else None
            for name in ("under", "over", "bad")
            for value in (getattr(scale.extremes, name),)
        }
    return result


def color_scale_from_dict(payload: object, *, supported_schemas: tuple[str, ...]) -> ColorScale:
    """Validate revision/capability before constructing or copying array payloads."""
    if not isinstance(payload, dict):
        raise TypeError("color scale must be an object")
    schema = payload.get("schema")
    if (
        schema not in (COLOR_SCALE_SCHEMA_V1, COLOR_SCALE_SCHEMA_V2)
        or schema not in supported_schemas
    ):
        raise ValueError("unsupported color scale schema")
    required = {"schema", "id", "colormap", "normalize"}
    if schema == COLOR_SCALE_SCHEMA_V2:
        required |= {"required_capabilities", "extremes"}
        if payload.get("required_capabilities") != [COLOR_PLAN_CAPABILITY]:
            raise ValueError("unsupported color scale required capabilities")
    data = _record(payload, required, {"description"})
    cmap = data["colormap"]
    if not isinstance(cmap, dict):
        raise TypeError("colormap must be an object")
    if cmap.get("kind", "named") == "named":
        cmap = _record(cmap, {"id"}, {"kind"})
        palette: ColorMapRef | ListedPalette = ColorMapRef(ColorMapId(cmap["id"]))
    elif schema == COLOR_SCALE_SCHEMA_V2 and cmap.get("kind") == "listed":
        cmap = _record(cmap, {"kind", "rgba8"}, {"label"})
        rows = cmap["rgba8"]
        if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_LISTED_PALETTE_ROWS:
            raise ValueError("invalid listed palette row count")
        if any(
            not isinstance(row, list)
            or len(row) != 4
            or any(type(c) is not int or not 0 <= c <= 255 for c in row)
            for row in rows
        ):
            raise ValueError("listed palette requires RGBA8 rows")
        palette = ListedPalette(np.asarray(rows, dtype=np.uint8), cmap.get("label"))
    else:
        raise ValueError("unsupported colormap kind for color scale schema")
    normalize = _normalize_from_dict(data["normalize"], schema)
    extremes = ExtremeColors()
    if schema == COLOR_SCALE_SCHEMA_V2:
        colors = _record(data["extremes"], {"under", "over", "bad"})
        for value in colors.values():
            if value is not None and not isinstance(value, list):
                raise TypeError("serialized extreme color must be a list or null")
        extremes = ExtremeColors(
            **{k: tuple(v) if v is not None else None for k, v in colors.items()}
        )
    return ColorScale(data["id"], palette, normalize, data.get("description"), extremes)


def _normalize_to_dict(scale: ColorScale) -> dict[str, object]:
    norm = scale.normalize
    if isinstance(norm, BoundaryNormalize):
        return dict(
            kind="boundary",
            edges=norm.edges.tolist(),
            indices=norm.indices.tolist(),
            clip=norm.clip,
            extend=norm.extend.value,
        )
    if isinstance(norm, TransformedNormalize):
        numbers = {name: getattr(norm, name) for name in _TRANSFORMED[norm.kind.value][1]}
        return dict(kind=norm.kind.value, clip=norm.clip, **numbers)
    return dict(kind=norm.kind.value, vmin=norm.vmin, vmax=norm.vmax, clip=norm.clip)


def _normalize_from_dict(payload: object, schema: str) -> Normalization:
    if isinstance(payload, dict) and payload.get("kind") == "boundary":
        if schema != COLOR_SCALE_SCHEMA_V2:
            raise ValueError("boundary normalization requires v2")
        norm = _record(payload, {"kind", "edges", "indices", "clip", "extend"})
        edges, indices = norm["edges"], norm["indices"]
        if (
            not isinstance(edges, list)
            or not 2 <= len(edges) <= MAX_LISTED_PALETTE_ROWS + 1
            or any(type(value) not in (int, float) for value in edges)
        ):
            raise ValueError("invalid serialized boundary edges")
        if (
            not isinstance(indices, list)
            or len(indices) != len(edges) - 1
            or any(
                type(value) is not int or not 0 <= value < MAX_LISTED_PALETTE_ROWS
                for value in indices
            )
        ):
            raise ValueError("invalid serialized boundary indices")
        return BoundaryNormalize(
            np.asarray(edges, dtype=np.float64),
            np.asarray(indices, dtype=np.int64),
            norm["clip"],
            ColorbarExtend(norm["extend"]),
        )
    if isinstance(payload, dict) and payload.get("kind") in _TRANSFORMED:
        if schema != COLOR_SCALE_SCHEMA_V2:
            raise ValueError("transformed normalization requires v2")
        record, names = _TRANSFORMED[payload["kind"]]
        norm = _record(payload, {"kind", "clip", *names})
        if any(type(norm[name]) not in (int, float) for name in names):
            raise TypeError("normalization parameters must be numbers")
        return record(**{name: norm[name] for name in (*names, "clip")})
    norm = _record(payload, {"vmin", "vmax"}, {"kind", "clip"})
    kind = norm.get("kind", "linear")
    if kind not in ("linear", "log") or (kind == "log" and schema != COLOR_SCALE_SCHEMA_V2):
        raise ValueError("unsupported normalization kind")
    for key in ("vmin", "vmax"):
        if type(norm[key]) not in (float, int):
            raise TypeError("normalization limits must be numbers")
    if schema == COLOR_SCALE_SCHEMA_V1 and norm.get("clip", True) is not True:
        raise ValueError("legacy color scale requires clip=True")
    return (LogNormalize if kind == "log" else LinearNormalize)(
        norm["vmin"], norm["vmax"], clip=norm.get("clip", False if kind == "log" else True)
    )


def contour_bands_to_dict(bands: ContourBands) -> dict[str, object]:
    return dict(
        schema="gsp.contour-bands@0.1",
        id=bands.id,
        edges=bands.edges.tolist(),
        representatives=bands.representatives.tolist(),
        low=None
        if bands.low is None
        else dict(side=bands.low.side, representative=bands.low.representative),
        high=None
        if bands.high is None
        else dict(side=bands.high.side, representative=bands.high.representative),
    )


def contour_bands_from_dict(payload: object) -> ContourBands:
    from .color import ContourBands, ContourBandEnd

    data = _record(payload, {"schema", "id", "edges", "representatives", "low", "high"})
    if data["schema"] != "gsp.contour-bands@0.1":
        raise ValueError("unsupported contour bands schema")
    arrays = []
    for key in ("edges", "representatives"):
        values = data[key]
        if (
            not isinstance(values, list)
            or not 1 <= len(values) <= MAX_LISTED_PALETTE_ROWS + 1
            or any(type(value) not in (int, float) for value in values)
        ):
            raise ValueError("invalid serialized contour arrays")
        arrays.append(np.asarray(values, dtype=np.float64))
    ends = []
    for key in ("low", "high"):
        end = data[key]
        if end is not None:
            end = _record(end, {"side", "representative"})
            end = ContourBandEnd(end["side"], end["representative"])
        ends.append(end)
    return ContourBands(data["id"], arrays[0], arrays[1], ends[0], ends[1])


def colorbar_to_dict(guide: ColorbarGuide) -> dict[str, object]:
    from dataclasses import asdict

    assert guide.placement is not None
    extended = guide_requires_color_plan(guide)
    result: dict[str, Any] = dict(
        schema="gsp.colorbar@0.2" if extended else "gsp.colorbar@0.1",
        id=guide.id,
        panel_id=guide.panel_id,
        color_scale_id=guide.color_scale_id,
        linked_visual_ids=list(guide.linked_visual_ids),
        orientation=guide.orientation.value,
        placement=guide.placement.value,
        label=guide.label,
        ticks=list(guide.ticks),
        tick_labels=None if guide.tick_labels is None else list(guide.tick_labels),
        style=asdict(guide.style),
        label_markup=guide.label_markup.value,
        label_position=guide.label_position.value,
    )
    if not extended:
        for name in ("minor_tick_length_px", "minor_tick_width_px", "minor_tick_label_size_px"):
            result["style"].pop(name)
    if extended:
        result.update(
            required_capabilities=[COLOR_PLAN_CAPABILITY],
            body=dict(kind=guide.body.kind.value, bands_id=guide.body.bands_id),
            spacing=guide.spacing.value,
            axis_transform=guide.axis_transform.value,
            inverted=guide.inverted,
            ends=asdict(guide.ends),
            anchor_fraction=guide.anchor_fraction,
            auto_ticks=guide.auto_ticks,
            tick_label_markups=None
            if guide.tick_label_markups is None
            else [mode.value for mode in guide.tick_label_markups],
            minor_ticks=list(guide.minor_ticks),
            minor_tick_labels=None
            if guide.minor_tick_labels is None
            else list(guide.minor_tick_labels),
            minor_tick_label_markups=None
            if guide.minor_tick_label_markups is None
            else [mode.value for mode in guide.minor_tick_label_markups],
        )
    if guide.title_direction is ColorbarTitleDirection.REVERSE:
        result.update(
            schema="gsp.colorbar@0.3",
            title_direction=guide.title_direction.value,
            required_capabilities=[
                *result.get("required_capabilities", ()),
                COLORBAR_TITLE_DIRECTION_CAPABILITY,
            ],
        )
    return result


def colorbar_from_dict(payload: object, *, supported_schemas: tuple[str, ...]) -> ColorbarGuide:
    from .color import (
        ColorbarGuide,
        ColorbarGuideStyle,
        ColorbarOrientation,
        ColorbarPlacement,
        ColorbarBody,
        ColorbarBodyKind,
        ColorbarSpacing,
        ColorbarAxisTransform,
        GuideEnds,
        ColorbarEndShape,
        GuideEndLength,
    )

    if (
        not isinstance(payload, dict)
        or payload.get("schema") not in ("gsp.colorbar@0.1", "gsp.colorbar@0.2", "gsp.colorbar@0.3")
        or payload.get("schema") not in supported_schemas
    ):
        raise ValueError("unsupported colorbar schema")
    directional = payload["schema"] == "gsp.colorbar@0.3"
    extended = payload["schema"] == "gsp.colorbar@0.2" or (directional and "body" in payload)
    required = {"schema", "id", "panel_id", "color_scale_id"}
    optional = {
        "linked_visual_ids",
        "orientation",
        "placement",
        "label",
        "ticks",
        "tick_labels",
        "style",
        "label_markup",
        "label_position",
    }
    if extended:
        required |= {"required_capabilities", "body", "spacing", "axis_transform", "inverted"}
        optional |= {
            "ends",
            "anchor_fraction",
            "auto_ticks",
            "tick_label_markups",
            "minor_ticks",
            "minor_tick_labels",
            "minor_tick_label_markups",
        }
    if directional:
        required |= {"title_direction", "required_capabilities"}
    checked = _record(payload, required, optional)
    data: dict[str, Any] = dict(
        linked_visual_ids=[],
        orientation="vertical",
        placement=None,
        label="",
        ticks=[],
        tick_labels=None,
        style={},
        label_markup="plain",
        label_position="center",
    )
    data.update(checked)
    expected = [COLOR_PLAN_CAPABILITY] if extended else []
    if directional:
        if data["title_direction"] != ColorbarTitleDirection.REVERSE.value:
            raise ValueError("directional colorbar requires a reverse title")
        expected.append(COLORBAR_TITLE_DIRECTION_CAPABILITY)
    if expected and data["required_capabilities"] != expected:
        raise ValueError("unsupported colorbar capabilities")
    style_keys = {
        "ramp_width_px",
        "tick_length_px",
        "label_gap_px",
        "min_length_px",
        "length_fraction",
    }
    if extended:
        style_keys |= {"minor_tick_length_px", "minor_tick_width_px", "minor_tick_label_size_px"}
    style = _record(data["style"], set(), style_keys)
    for name in (
        "linked_visual_ids",
        "ticks",
        "tick_labels",
        "tick_label_markups",
        "minor_ticks",
        "minor_tick_labels",
        "minor_tick_label_markups",
    ):
        values = data.get(name)
        if values is None and name not in ("linked_visual_ids", "ticks"):
            continue
        if not isinstance(values, list) or len(values) > MAX_LISTED_PALETTE_ROWS:
            raise ValueError("invalid serialized colorbar array")
    extra: dict[str, Any] = {}
    if extended:
        body = _record(data["body"], {"kind", "bands_id"})
        extra = dict(
            body=ColorbarBody(ColorbarBodyKind(body["kind"]), body["bands_id"]),
            spacing=ColorbarSpacing(data["spacing"]),
            axis_transform=ColorbarAxisTransform(data["axis_transform"]),
            inverted=data["inverted"],
            anchor_fraction=data.get("anchor_fraction", 0.5),
            auto_ticks=data.get("auto_ticks", True),
            tick_label_markups=data.get("tick_label_markups"),
            minor_ticks=tuple(data.get("minor_ticks", ())),
            minor_tick_labels=data.get("minor_tick_labels"),
            minor_tick_label_markups=data.get("minor_tick_label_markups"),
        )
        if "ends" in data:
            ends = _record(
                data["ends"], {"side", "shape", "low_fraction", "high_fraction"}, {"length_policy"}
            )
            extra["ends"] = GuideEnds(
                ColorbarExtend(ends["side"]),
                ColorbarEndShape(ends["shape"]),
                ends["low_fraction"],
                ends["high_fraction"],
                GuideEndLength(ends.get("length_policy", "fixed")),
            )
    return ColorbarGuide(
        id=data["id"],
        panel_id=data["panel_id"],
        color_scale_id=data["color_scale_id"],
        linked_visual_ids=tuple(data["linked_visual_ids"]),
        orientation=ColorbarOrientation(data["orientation"]),
        placement=None if data["placement"] is None else ColorbarPlacement(data["placement"]),
        label=data["label"],
        ticks=tuple(data["ticks"]),
        tick_labels=None if data["tick_labels"] is None else tuple(data["tick_labels"]),
        style=ColorbarGuideStyle(**style),
        label_markup=data["label_markup"],
        label_position=data["label_position"],
        title_direction=data.get("title_direction", "forward"),
        **extra,
    )
