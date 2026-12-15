"""Private, independent per-layer straight-alpha compositor controls."""

from collections.abc import Callable
from typing import Literal, TypedDict
import numpy as np
from numpy.typing import NDArray
from gsp.protocol.canvas_size import ResolvedCanvas
from gsp.protocol import figure_composition as fc


from .evidence import require, sha


class _Blend(TypedDict):
    layers: list[dict[str, str]]
    rgba: str
    rule: str


def observe(
    c: fc.FigureCompositionV1,
    target: ResolvedCanvas,
    role: Literal["reference", "native"],
    actual: NDArray[np.uint8],
    convert: Callable[[NDArray[np.uint8]], NDArray[np.uint8]] | None,
) -> _Blend:
    # The detached bytes are the sole source. For the reference, predict the
    # documented second identity conversion on the uint8 artist, before blend.
    p = c.program
    w, h = target.framebuffer_width, target.framebuffer_height
    result = np.empty((h, w, 4), dtype=np.uint8)
    agg = role == "reference"
    if agg:
        result[:] = [int(x * 255 + 0.5) for x in p.background_rgba]
    else:
        result[:] = [round(x * 255) for x in p.background_rgba]
    layers = []
    for item in fc._paint_order(p):
        assert isinstance(item, fc.FigureImageV1)
        if not item.visible:
            continue
        ny, nx = item.rgba8.shape[:2]
        x = item.x_px
        y = h - item.y_px - ny
        left, t = max(0, x), max(0, y)
        r, b = min(w, x + nx), min(h, y + ny)
        if left >= r or t >= b:
            continue
        pixels = item.rgba8
        if agg:
            assert convert is not None
            pixels = convert(pixels)
        if item.origin.value == "lower":
            pixels = pixels[::-1]
        visible = pixels[t - y : b - y, left - x : r - x]
        require(visible.shape == (b - t, r - left, 4), "invalid visible shape")
        for j in range(0, b - t, 64):
            block = visible[j : j + 64].astype(np.int32)
            A = block[:, :, 3:]
            C = block[:, :, :3]
            dest = result[t + j : t + j + len(block), left:r, :3]
            D = dest.astype(np.int32)
            if agg:
                mixed = (C * A * 256 + D * 255 * (256 - A)) // (65280 + A)
                dest[:] = np.where(A == 255, C, mixed)
            else:
                dest[:] = (C * A + D * (255 - A) + 127) // 255
        layers.append(
            dict(
                id=item.id,
                visible=sha(np.ascontiguousarray(visible)),
                rendered=sha(np.ascontiguousarray(result[t:b, left:r])),
            )
        )
    require(
        np.array_equal(result, actual),
        "readback differs from independent straight-byte composition",
    )
    return _Blend(
        layers=layers,
        rgba=sha(result),
        rule="agg-u8-plain-second-pass" if agg else "native-u8-rounded",
    )
