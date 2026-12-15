"""Independent, axis-free reference for detached image or text proofs."""

from __future__ import annotations
from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.artist import Artist
    from gsp.protocol.canvas_size import ResolvedCanvas
import base64
import io
import math
import warnings

import matplotlib
import numpy as np
from gsp.protocol import figure_composition as fc
from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties, get_font

from pathlib import Path
from PIL import Image
from matplotlib import _image
from matplotlib.text import Text
from matplotlib.image import FigureImage
from . import _agg
from matplotlib.transforms import Affine2D
from gsp._composition.evidence import REGULAR_SHA, array_record, digest, require, sha


def can_render(c: fc.FigureCompositionV1, target: ResolvedCanvas) -> bool:
    require(matplotlib.__version__ == "3.11.2" and c.scene is None, "reference context")
    w, h = target.framebuffer_width, target.framebuffer_height
    # Retain two complete readbacks, renderer, one active per-item ink buffer
    # and independent raw/composited temporary storage.
    peak = (
        8 * (w + 1040) * (h + 1040) * 4
        + 4 * 80_000_000
        + sum(o.rgba8.size * 32 for o in c.program.items if type(o) is fc.FigureImageV1)
    )
    require(peak <= 1024**3, "reference retained allocation estimate")
    font = get_font(regular_path())
    work = 0
    for item in c.program.items:
        if type(item) is fc.FigureTextV1:
            size = item.size_pt * target.output_dpi / 72
            require(0 < size <= 256, "oversized text")
            pad = math.ceil(size * 2) + 8
            work += (w + 2 * pad) * (h + 2 * pad)
            require(work <= 32_000_000, "reference isolated ink budget")
            require(
                all(font.get_char_index(ord(ch)) for ch in item.text),
                "missing reference glyph",
            )
    return True


def _image_state(artist: FigureImage, target: ResolvedCanvas) -> dict[str, object]:
    pixels = np.asanyarray(artist.get_array())
    require(
        not np.ma.is_masked(pixels) and artist.get_alpha() is None,
        "unexpected image conversion",
    )
    raw = np.asarray(pixels)
    rows = raw if artist.origin == "upper" else raw[::-1]
    h, w, _ = raw.shape
    x, y = artist.ox, target.framebuffer_height - artist.oy - h
    left, t, r, b = (
        max(0, x),
        max(0, y),
        min(target.framebuffer_width, x + w),
        min(target.framebuffer_height, y + h),
    )
    state: dict[str, object] = dict(
        original=array_record(raw), offset=[x, artist.oy], origin=artist.origin
    )
    if left >= r or t >= b:
        return dict(state, outcome="empty-clip")
    state.update(
        outcome="painted",
        visible_edges=[left, t, r, b],
        visible_sha256=sha(np.ascontiguousarray(rows[t - y : b - y, left - x : r - x])),
    )
    return state


def _text_state(
    artist: Text,
    target: ResolvedCanvas,
    renderer: RendererAgg,
    background: np.ndarray,
    assembled: np.ndarray,
) -> dict[str, object]:
    w, h, dpi = target.framebuffer_width, target.framebuffer_height, target.output_dpi
    text = artist.get_text()
    tx, ty = artist.get_transform().transform(artist.get_position())
    (line,) = getattr(artist, "_get_layout")(renderer)[1]
    _, (advance, asc, desc), (dx, dy) = line
    x, y = float(tx + dx), float(h - ty - dy)
    font = artist.get_fontproperties()
    require(font.get_file() == str(regular_path()), "physical reference font changed")
    # Render one unoccluded item onto a transparent, enlarged target. Its
    # measured ink is evidence only and never feeds the composition.
    pad = math.ceil(font.get_size_in_points() * dpi / 36) + 8
    require(0 <= x and x + advance <= w and 0 <= y <= h, "unproven text extent")
    padded = _agg.new_renderer(w + 2 * pad, h + 2 * pad, dpi)
    pixels = _agg.renderer_rgba(padded)
    pixels[:] = background
    gc = padded.new_gc()
    try:
        gc.set_antialiased(True)
        gc.set_foreground(artist.get_color(), isRGBA=True)
        _agg.draw_text(padded, gc, x + pad, y + pad, text, font, 0, ismath=False)
    finally:
        gc.restore()
    changed = np.any(pixels != background, axis=2)
    row = np.flatnonzero(changed.any(axis=1))
    col = np.flatnonzero(changed.any(axis=0))
    require(row.size > 0, "empty glyph output")
    box = [
        int(col[0] - pad),
        int(row[0] - pad),
        int(col[-1] + 1 - pad),
        int(row[-1] + 1 - pad),
    ]
    require(
        0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h,
        "unproved clipped reference text",
    )
    mask = changed[pad : pad + h, pad : pad + w]
    part = pixels[pad : pad + h, pad : pad + w]
    require(np.all(assembled[mask] == background), "overlapping reference ink")
    assembled[mask] = part[mask]
    region = mask[box[1] : box[3], box[0] : box[2]]
    packed = np.packbits(region, bitorder="little").tobytes()
    return dict(
        outcome="painted",
        rgba=list(artist.get_color()),
        string=sha(text.encode()),
        codepoints=list(map(ord, text)),
        anchor=[float(tx), float(h - ty)],
        baseline=[x, y],
        font=sha(regular_path().read_bytes()),
        size_pt=float(artist.get_fontsize()),
        advance=float(advance),
        ascent=float(asc),
        descent=float(desc),
        ink=box,
        item_ink_pixels=int(mask.sum()),
        item_ink_mask_b64=base64.b64encode(packed).decode(),
        item_ink_mask_sha256=sha(packed),
        item_ink_mask_shape=list(region.shape),
        item_ink_bbox=box,
        item_ink_sha256=sha(np.ascontiguousarray(part[mask])),
        ha=artist.get_horizontalalignment(),
        va=artist.get_verticalalignment(),
    )


def render_candidate(
    c: fc.FigureCompositionV1,
    target: ResolvedCanvas,
    *,
    check: Callable[[], None],
    poison: Callable[[], None],
) -> tuple[bytes, dict[str, object]]:
    can_render(c, target)
    p = c.program
    w, h, dpi = target.framebuffer_width, target.framebuffer_height, target.output_dpi
    check()
    fig = Figure(
        figsize=(w / dpi, h / dpi),
        dpi=dpi,
        facecolor=p.background_rgba,
        edgecolor="none",
        linewidth=0,
    )
    fig.set_layout_engine("none")
    canvas = FigureCanvasAgg(fig)
    ordered = fc._paint_order(p)
    artists: dict[str, Artist] = {}
    a: Artist
    try:
        require(
            canvas.get_width_height() == (w, h) and not fig.axes,
            "reference target drift",
        )
        fig.suppressComposite = True
        for item in ordered:
            assert isinstance(item, (fc.FigureImageV1, fc.FigureTextV1))
            if not item.visible:
                continue
            if type(item) is fc.FigureImageV1:
                a = fig.figimage(
                    item.rgba8,
                    xo=item.x_px,
                    yo=item.y_px,
                    origin=item.origin.value,
                    interpolation="nearest",
                )
            else:
                assert isinstance(item, fc.FigureTextV1)
                font = FontProperties(fname=str(regular_path()), size=item.size_pt)
                a = fig.text(
                    item.anchor[0],
                    item.anchor[1],
                    item.text,
                    ha=item.horizontal.value,
                    va=item.vertical.value,
                    fontproperties=font,
                    color=item.rgba,
                    parse_math=False,
                    usetex=False,
                    antialiased=True,
                )
            a.set_gid(item.id)
            a.set_zorder(item.z)
            artists[item.id] = a
        prior = None
        for attempt in range(1, 5):
            check()
            output = io.BytesIO()
            with warnings.catch_warnings():
                warnings.filterwarnings("error", message="Glyph .* missing.*")
                _agg.print_png(canvas, output)
            check()
            png = output.getvalue()
            require(
                canvas.get_width_height() == (w, h) and not fig.axes and fig.dpi == dpi,
                "reference frame mutation",
            )
            actual = getattr(fig, "_get_draw_artists")(_agg.canvas_renderer(canvas))
            require(
                tuple(a.get_gid() for a in actual) == tuple(artists),
                "reference paint sequence",
            )
            assembled = None
            if type(ordered[0]) is fc.FigureTextV1:
                background = np.floor(np.asarray(p.background_rgba) * 255 + 0.5).astype("uint8")
                assembled = np.empty((h, w, 4), dtype="uint8")
                assembled[:] = background
            rows = []
            for index, item in enumerate(ordered):
                assert isinstance(item, (fc.FigureImageV1, fc.FigureTextV1))
                base = dict(id=item.id, index=index, ordinal=item.ordinal)
                if not item.visible:
                    rows.append(dict(base, outcome="hidden"))
                    continue
                a = artists[item.id]
                require(
                    a.get_figure() is fig and a.get_visible() and a.get_zorder() == item.z,
                    "reference identity changed",
                )
                if type(item) is fc.FigureImageV1:
                    assert isinstance(a, FigureImage)
                    observed = _image_state(a, target)
                    require(
                        observed["original"] == array_record(item.rgba8),
                        "reference lost authored texels",
                    )
                else:
                    assert isinstance(a, Text) and assembled is not None
                    observed = _text_state(
                        a, target, _agg.canvas_renderer(canvas), background, assembled
                    )
                rows.append(dict(base, **observed))
            if assembled is not None:
                require(
                    np.array_equal(assembled, np.asarray(_agg.canvas_rgba(canvas))),
                    "unexplained reference ink",
                )
            signature = digest((rows, png, canvas.get_width_height(), tuple(id(a) for a in actual)))
            check()
            if signature == prior:
                return png, dict(
                    items=rows,
                    submissions=attempt,
                    captures=attempt,
                    width=w,
                    height=h,
                    observation=signature,
                )
            prior = signature
        raise ValueError("unsettled reference")
    finally:
        try:
            with getattr(fig, "_axobservers").blocked():
                fig.clear()
        except BaseException:
            poison()
            raise


def regular_path() -> Path:
    font = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    require(sha(font.read_bytes()) == REGULAR_SHA, "untrusted regular face")
    return font


def ready() -> bool:
    return (
        matplotlib.__version__ == "3.11.2"
        and regular_path().is_file()
        and all(vars(module).get(name) is original for module, name, original in _PINNED)
    )


def decode(png: bytes, target: ResolvedCanvas) -> np.ndarray:
    with Image.open(io.BytesIO(png), formats=["PNG"]) as image:
        require(
            image.size == (target.framebuffer_width, target.framebuffer_height)
            and image.mode in ("RGB", "RGBA"),
            "invalid PNG target",
        )
        return np.array(image.convert("RGBA"), dtype=np.uint8, order="C")


def reference_bytes(pixels: np.ndarray) -> np.ndarray:
    # Reproduce the renderer's unit-scale identity pass on detached RGBA8.
    a = np.divide(pixels, 255, dtype=np.float32)
    al = a[:, :, 3].copy()
    if (al != 1).any():
        a *= al[..., None]
        a[:, :, 3] = al
    result = np.zeros_like(a)
    getattr(_image, "resample")(
        a, result, Affine2D(), getattr(_image, "NEAREST"), True, 1.0, True, 4.0
    )
    result /= np.where(al != 0, al, 1)[..., None]
    result[:, :, 3] = al
    return np.asarray(result * 255, dtype=np.uint8)


_PINNED = tuple(
    (module, name, vars(module)[name])
    for module, name in (
        (Figure, "draw"),
        (Figure, "figimage"),
        (FigureCanvasAgg, "draw"),
        (RendererAgg, "draw_text"),
        (_image, "resample"),
        (Image, "open"),
        (matplotlib, "get_data_path"),
    )
)
