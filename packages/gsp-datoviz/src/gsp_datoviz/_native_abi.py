"""Pinned record layouts of the two supported Datoviz ABIs.

The probe modules pin their records for 64-bit hosts. On wasm32 (Emscripten) only records that
hold pointers can differ; of the records these probes pin, the ones below do. Their values come
from the ``emcc`` layout facts of ``tools/bindings/generate_ctypes_abi.py``. Any other target
keeps the 64-bit pins, so its records are refused.
"""

from __future__ import annotations

import ctypes
import sys
from typing import Any, Literal

# Record -> (size, alignment, field offsets).
WASM32_RECORDS: dict[str, tuple[int, int, dict[str, int]]] = {
    "DvzAxisTicks": (
        20,
        4,
        {"struct_size": 0, "flags": 4, "count": 8, "values": 12, "labels": 16},
    ),
    "DvzFontDesc": (
        28,
        4,
        {
            "struct_size": 0,
            "flags": 4,
            "path": 8,
            "family": 12,
            "style": 16,
            "face_index": 20,
            "font_flags": 24,
        },
    ),
    "DvzTextStyle": (
        40,
        4,
        {
            "struct_size": 0,
            "flags": 4,
            "font": 8,
            "size_px": 12,
            "renderer": 16,
            "color": 20,
            "style_flags": 24,
            "bold": 28,
            "italic": 29,
            "underline": 30,
            "markup": 32,
            "reserved0": 36,
        },
    ),
}


def native_abi() -> Literal["64-bit", "wasm32"] | None:
    """The pinned ABI of this interpreter, or ``None`` on an unknown target."""
    pointer_size = ctypes.sizeof(ctypes.c_void_p)
    if sys.platform == "emscripten":
        return "wasm32" if pointer_size == 4 else None
    return "64-bit" if pointer_size == 8 else None


def record_size(name: str, size: int) -> int:
    """The pinned size of a record whose 64-bit size is ``size``."""
    if native_abi() == "wasm32" and name in WASM32_RECORDS:
        return WASM32_RECORDS[name][0]
    return size


def field_offset(name: str, field: str, offset: int) -> int:
    """The pinned offset of a field whose 64-bit offset is ``offset``."""
    if native_abi() == "wasm32" and name in WASM32_RECORDS:
        return WASM32_RECORDS[name][2][field]
    return offset


def wasm32_layout_gaps(dvz: Any, name: str) -> list[str]:
    """Mismatches of a pointer-bearing record with its wasm32 layout; empty on other targets."""
    if native_abi() != "wasm32":
        return []
    cls = getattr(dvz, name, None)
    if not (isinstance(cls, type) and issubclass(cls, ctypes.Structure)):
        return [f"{name} missing"]
    size, alignment, offsets = WASM32_RECORDS[name]
    out = []
    if ctypes.sizeof(cls) != size:
        out.append(f"{name} size {ctypes.sizeof(cls)} != {size}")
    if ctypes.alignment(cls) != alignment:
        out.append(f"{name} alignment {ctypes.alignment(cls)} != {alignment}")
    for field, offset in offsets.items():
        actual = getattr(getattr(cls, field, None), "offset", None)
        if actual != offset:
            out.append(f"{name}.{field} offset {actual} != {offset}")
    return out
