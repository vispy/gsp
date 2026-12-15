"""Typed boundary over Matplotlib's unannotated Agg backend module.

``matplotlib.backends.backend_agg`` ships without annotations or a stub, so its
callables are untyped. They are reached dynamically here and given precise
signatures once, instead of at every call site. Bound-method lookup keeps the
original dispatch (instance attributes and subclasses) unchanged.
"""

from __future__ import annotations

import importlib
from typing import IO, Any

import numpy as np
from matplotlib.backend_bases import FigureCanvasBase, GraphicsContextBase
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path
from matplotlib.transforms import Transform
from numpy.typing import NDArray

# Dynamic third-party boundary: the module has no type information.
_backend_agg: Any = importlib.import_module("matplotlib.backends.backend_agg")


def new_renderer(width: int, height: int, dpi: float) -> RendererAgg:
    renderer: RendererAgg = _backend_agg.RendererAgg(width, height, dpi)
    return renderer


def clear(renderer: RendererAgg) -> None:
    getattr(renderer, "clear")()


def renderer_rgba(renderer: RendererAgg) -> NDArray[np.uint8]:
    """Writable RGBA8 view of a renderer's framebuffer (no copy)."""
    return np.asarray(getattr(renderer, "buffer_rgba")(), dtype=np.uint8)


def draw_path(
    renderer: RendererAgg,
    gc: GraphicsContextBase,
    path: Path,
    transform: Transform,
) -> None:
    getattr(renderer, "draw_path")(gc, path, transform)


def draw_text(
    renderer: RendererAgg,
    gc: GraphicsContextBase,
    x: float,
    y: float,
    text: str,
    prop: FontProperties,
    angle: float,
    *,
    ismath: bool,
) -> None:
    getattr(renderer, "draw_text")(gc, x, y, text, prop, angle, ismath=ismath)


def canvas_renderer(canvas: FigureCanvasBase) -> RendererAgg:
    """Renderer of an Agg canvas."""
    renderer: RendererAgg = getattr(canvas, "get_renderer")()
    return renderer


def canvas_rgba(canvas: FigureCanvasBase) -> memoryview:
    """Raw RGBA8 buffer of a drawn Agg canvas."""
    buffer: memoryview = getattr(canvas, "buffer_rgba")()
    return buffer


def print_png(canvas: FigureCanvasBase, output: IO[bytes]) -> None:
    getattr(canvas, "print_png")(output)
