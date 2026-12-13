"""Checked Datoviz lowering for physical guide label positions."""

from typing import Any

from gsp.protocol import GuideLabelPosition, ColorbarTitleDirection

from ._state import DatovizV04Unsupported

AXIS_SETTER = "dvz_axis_set_label_position"
COLORBAR_SETTER = "dvz_colorbar_set_title_position"

# DvzGuideLabelPosition, independent of the order of the GSP strings.
_NATIVE_POSITION = {
    GuideLabelPosition.CENTER: 0,
    GuideLabelPosition.START: 1,
    GuideLabelPosition.END: 2,
}


def label_position_ready(dvz: Any) -> bool:
    return all(callable(getattr(dvz, name, None)) for name in (AXIS_SETTER, COLORBAR_SETTER))


def require_position(dvz: Any, name: str, position: GuideLabelPosition) -> None:
    if position is not GuideLabelPosition.CENTER and not callable(getattr(dvz, name, None)):
        raise DatovizV04Unsupported(
            f"guide.label_position.v1: label_position={position.value!r} requires {name}"
        )


def apply_position(
    dvz: Any, name: str, handle: Any, position: GuideLabelPosition, *, reset: bool = False
) -> None:
    from .native_api import _require_datoviz_success

    if position is GuideLabelPosition.CENTER and not reset:
        return
    require_position(dvz, name, position)
    _require_datoviz_success(
        getattr(dvz, name)(handle, _NATIVE_POSITION[position]),
        f"guide.label_position.v1: {name} failed for {position.value!r}",
    )


def title_direction_ready(dvz: Any) -> bool:
    return (
        all(
            callable(getattr(dvz, f"dvz_colorbar_{op}_title_direction", None))
            for op in ("set", "get")
        )
        and getattr(dvz, "DVZ_COLORBAR_TITLE_DIRECTION_REVERSE", None) == 1
    )


def require_title_direction(dvz: Any, direction: ColorbarTitleDirection) -> None:
    if direction is ColorbarTitleDirection.REVERSE and not title_direction_ready(dvz):
        raise DatovizV04Unsupported(
            "guide.colorbar_title_direction.v1 requires native title direction accessors"
        )


def apply_title_direction(dvz: Any, handle: Any, direction: ColorbarTitleDirection) -> None:
    from .native_api import _require_datoviz_success

    if direction is ColorbarTitleDirection.FORWARD:
        return
    require_title_direction(dvz, direction)
    _require_datoviz_success(
        dvz.dvz_colorbar_set_title_direction(handle, int(dvz.DVZ_COLORBAR_TITLE_DIRECTION_REVERSE)),
        "guide.colorbar_title_direction.v1: native title direction failed",
    )
