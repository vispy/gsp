"""Strict, versioned JSON codec for scalar color resources."""

from __future__ import annotations

from typing import Any

import numpy as np

from .color import (
    COLOR_PLAN_CAPABILITY,
    COLOR_SCALE_SCHEMA_V1,
    COLOR_SCALE_SCHEMA_V2,
    MAX_LISTED_PALETTE_ROWS,
    ColorMapId,
    ColorMapRef,
    ColorScale,
    ExtremeColors,
    LinearNormalize,
    ListedPalette,
)
from .color_mapping import requires_color_plan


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
        "normalize": {
            "kind": scale.normalize.kind.value,
            "vmin": scale.normalize.vmin,
            "vmax": scale.normalize.vmax,
            "clip": scale.normalize.clip,
        },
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
    norm = _record(data["normalize"], {"vmin", "vmax"}, {"kind", "clip"})
    if norm.get("kind", "linear") != "linear":
        raise ValueError("unsupported normalization kind")
    for key in ("vmin", "vmax"):
        if type(norm[key]) not in (float, int):
            raise TypeError("normalization limits must be numbers")
    if schema == COLOR_SCALE_SCHEMA_V1 and norm.get("clip", True) is not True:
        raise ValueError("legacy color scale requires clip=True")
    normalize = LinearNormalize(norm["vmin"], norm["vmax"], clip=norm.get("clip", True))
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
