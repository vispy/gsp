"""Generic text roles backed by fonts embedded in Datoviz."""

from __future__ import annotations

import ctypes
from functools import lru_cache
from importlib.metadata import distribution, PackageNotFoundError
import os
from pathlib import Path
from typing import Any

from ._native_abi import wasm32_layout_gaps
from ._state import DatovizV04Unsupported


def font_api_ready(dvz: Any) -> bool:
    return (
        callable(getattr(dvz, "dvz_font", None))
        and hasattr(dvz, "DvzFontDesc")
        and hasattr(getattr(dvz, "DvzTextStyle", None), "font")
        and not wasm32_layout_gaps(dvz, "DvzFontDesc")
        and not wasm32_layout_gaps(dvz, "DvzTextStyle")
    )


@lru_cache(maxsize=1)
def serif_path() -> bytes | None:
    """Use a known regular face if installed. Never alias serif to the default sans."""
    try:
        # The optional distribution ships DejaVu on all three platforms. Do not
        # import a plotting backend or perform system font matching at startup.
        path = Path(
            str(
                distribution("matplotlib").locate_file(
                    "matplotlib/mpl-data/fonts/ttf/DejaVuSerif.ttf"
                )
            )
        )
    except PackageNotFoundError:
        return None
    data = os.fsencode(path)
    return data if len(data) < 512 and path.is_file() else None


def role_extensions(dvz: Any) -> tuple[str, ...]:
    if not font_api_ready(dvz):
        return ()
    roles = ["textvisual.font.monospace.v1"]
    if serif_path() is not None:
        roles.append("textvisual.font.serif.v1")
    return tuple(roles)


def text_font(renderer: Any, role: str) -> Any:
    """Return one scene-owned font per role, shared by measurement and drawing."""
    if role in ("default", "sans"):
        return None
    from .native_api import _ctypes_pointer_arg, _is_null_handle

    dvz = renderer.dvz
    path = serif_path() if role == "serif" else None
    if not font_api_ready(dvz) or (role != "monospace" and path is None):
        raise DatovizV04Unsupported(f"Datoviz TextVisual font role {role!r} is unsupported")
    attr = f"_{role}_font"
    font = getattr(renderer, attr, None)
    if font is None:
        desc = dvz.DvzFontDesc()
        desc.struct_size = ctypes.sizeof(desc)
        desc.family = b"Source Code Pro" if path is None else b"DejaVu Serif"
        desc.path = path
        desc.style = b"Regular"
        font = dvz.dvz_font(renderer.scene, _ctypes_pointer_arg(desc))
        if _is_null_handle(font):
            raise DatovizV04Unsupported(f"Datoviz could not allocate the {role} font")
        setattr(renderer, attr, font)
    return font
