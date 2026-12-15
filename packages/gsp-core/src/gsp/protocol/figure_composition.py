"""Standalone immutable figure programs; no Scene transport or provider claim.

Only the detached program has a dictionary codec. A program with panel references
is incomplete until its composition binds an independently validated base Scene.
Private arithmetic helpers are controls, not a frame/session or native API.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Never, TypeGuard
from numpy.typing import NDArray

if TYPE_CHECKING:
    from .canvas_size import ResolvedCanvas
    from .scales import AxisScale

import base64
import binascii
from dataclasses import dataclass, fields, is_dataclass, replace
from enum import Enum
import json
import math
import re

import numpy as np
from gsp.scene import Scene

_SCHEMA = "gsp.figure_program.v1"
_MAX_PIXELS = 16_777_216
_MAX_WIRE = 94_371_840
_U63 = 2**63 - 1


class Markup(str, Enum):
    PLAIN = "plain"
    MATHTEXT = "mathtext"


class Font(str, Enum):
    DEJAVU_SANS_REGULAR = "dejavu-sans-regular"


class Horizontal(str, Enum):
    LEFT = "left"
    CENTER = "center"
    RIGHT = "right"


class Vertical(str, Enum):
    BASELINE = "baseline"
    CENTER = "center"


class Cap(str, Enum):
    BUTT = "butt"
    SQUARE = "square"


class Origin(str, Enum):
    UPPER = "upper"
    LOWER = "lower"


class _Value:
    __slots__ = ()

    def __post_init__(self) -> None:
        _validate(self, normalize=True)

    def __eq__(self, other: object) -> bool:
        _validate(self)
        if type(self) is not type(other):
            return NotImplemented
        _validate(other)
        return _equal(self, other)


@dataclass(frozen=True, slots=True, eq=False)
class FigureCanvasV1(_Value):
    width_ref_px: float
    height_ref_px: float
    reference_dpi: float


@dataclass(frozen=True, slots=True, eq=False)
class FigurePanelV1(_Value):
    panel_id: str
    z: float
    ordinal: int


@dataclass(frozen=True, slots=True, eq=False)
class FigureTextV1(_Value):
    id: str
    z: float
    ordinal: int
    visible: bool
    anchor: tuple[float, float]
    text: str
    markup: Markup
    font: Font
    size_pt: float
    horizontal: Horizontal
    vertical: Vertical
    rgba: tuple[float, float, float, float]


@dataclass(frozen=True, slots=True, eq=False)
class FigureLineV1(_Value):
    id: str
    z: float
    ordinal: int
    visible: bool
    start: tuple[float, float]
    end: tuple[float, float]
    width_pt: float
    cap: Cap
    rgba: tuple[float, float, float, float]


@dataclass(frozen=True, slots=True, eq=False)
class FigureImageV1(_Value):
    id: str
    z: float
    ordinal: int
    visible: bool
    x_px: int
    y_px: int
    origin: Origin
    rgba8: NDArray[np.uint8]


@dataclass(frozen=True, slots=True, eq=False)
class FigureProgramV1(_Value):
    id: str
    revision: int
    canvas: FigureCanvasV1
    background_rgba: tuple[float, float, float, float]
    items: tuple[FigurePanelV1 | FigureTextV1 | FigureLineV1 | FigureImageV1, ...]


@dataclass(frozen=True, slots=True, eq=False)
class FigureCompositionV1(_Value):
    program: FigureProgramV1
    scene: Scene | None


# Keep these aliases eager. Lazy type statements emit module-level code objects
# that the installed composition verifier expects to match live functions.
_Item = FigurePanelV1 | FigureTextV1 | FigureLineV1 | FigureImageV1
_Record = _Item | FigureCompositionV1 | FigureProgramV1 | FigureCanvasV1
_Header = tuple[str, str, float, int]
_WireImage = tuple[int, int, str]


def _exact[T](value: object, cls: type[T]) -> TypeGuard[T]:
    return type(value) is cls


def _is_record(value: object) -> TypeGuard[_Record]:
    return any(type(value) is candidate for candidate in _RECORDS)


_TAGS: tuple[tuple[str, type[_Item]], ...] = (
    ("panel", FigurePanelV1),
    ("text", FigureTextV1),
    ("line", FigureLineV1),
    ("image", FigureImageV1),
)
_RECORDS = (FigureCompositionV1, FigureProgramV1, FigureCanvasV1, *(cls for _, cls in _TAGS))


def _initialized[T](value: object, cls: type[T], stage: str) -> T:
    if not _exact(value, cls):
        raise TypeError(f"{stage}: exact {cls.__name__} required")
    try:
        assert is_dataclass(cls)
        for f in fields(cls):
            object.__getattribute__(value, f.name)
    except AttributeError:
        raise TypeError(f"{stage}: uninitialized {cls.__name__}") from None
    return value


def _real(value: object, stage: str) -> float:
    if type(value) is not int and type(value) is not float:
        raise TypeError(f"{stage}: plain binary64 real required")
    if type(value) is int and not -(2**53) <= value <= 2**53:
        raise ValueError(f"{stage}: integer exceeds exact binary64 input domain")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{stage}: binary64 overflow") from None
    if not math.isfinite(result) or (type(value) is int and int(result) != value):
        raise ValueError(f"{stage}: nonfinite or inexact binary64")
    return 0.0 if result == 0 else result


def _int(value: object, stage: str, low: int, high: int) -> int:
    if type(value) is not int:
        raise TypeError(f"{stage}: plain integer required")
    if not low <= value <= high:
        raise ValueError(f"{stage}: outside [{low}, {high}]")
    return value


def _id(value: object, stage: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{stage}: plain ID string required")
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9_.:-]{0,127}", value) is None:
        raise ValueError(f"{stage}: invalid ID {value!r}")
    return value


def _tuple[T](value: tuple[T, ...], stage: str, low: int, high: int) -> tuple[T, ...]:
    if type(value) is not tuple:
        raise TypeError(f"{stage}: exact tuple required")
    if not low <= len(value) <= high:
        raise ValueError(f"{stage}: tuple length outside [{low}, {high}]")
    return value


def _enum(value: object, cls: type[Enum], stage: str) -> None:
    if type(value) is not cls or not any(value is member for member in cls):
        raise TypeError(f"{stage}: exact {cls.__name__} member required")


def _text(value: object, stage: str) -> int:
    if type(value) is not str:
        raise TypeError(f"{stage}: plain UTF-8 string required")
    if not 1 <= len(value) <= 1024:
        raise ValueError(f"{stage}: text length outside bound")
    if any(ord(c) < 32 or 127 <= ord(c) <= 159 or ord(c) in (0x2028, 0x2029) for c in value):
        raise ValueError(f"{stage}: control/separator forbidden")
    try:
        encoded = value.encode("utf-8", "strict")
    except UnicodeEncodeError:
        raise ValueError(f"{stage}: invalid UTF-8 text") from None
    if len(encoded) > 1024:
        raise ValueError(f"{stage}: UTF-8 byte budget exceeded")
    return len(encoded)


def _numbers(
    value: tuple[object, ...], stage: str, count: int, low: float, high: float, normalize: bool
) -> tuple[float, ...]:
    original = _tuple(value, stage, count, count)
    result = tuple(_real(v, stage) for v in original)
    if any(not low <= v <= high for v in result):
        raise ValueError(f"{stage}: real tuple component outside [{low}, {high}]")
    if not normalize and any(
        type(v) is not float or (v == 0 and math.copysign(1, v) < 0) for v in original
    ):
        raise TypeError(f"{stage}: canonical stored float tuple required")
    return result


def _owned(value: NDArray[np.generic]) -> bool:
    owner: object = value
    while type(owner) is np.ndarray and owner.base is not None:
        owner = owner.base
    return type(owner) is bytes and not value.flags.writeable


def _image(value: object, stage: str, owned: bool) -> int:
    if type(value) is not np.ndarray:
        raise TypeError(f"{stage}: exact ndarray required")
    if (
        value.dtype != np.dtype(np.uint8)
        or value.dtype.metadata is not None
        or not value.dtype.isnative
    ):
        raise TypeError(f"{stage}: native uint8 without dtype metadata required")
    if value.ndim != 3 or value.shape[2] != 4:
        raise ValueError(f"{stage}: expected H,W,4")
    h, w, _ = value.shape
    if not 1 <= h <= 8192 or not 1 <= w <= 8192 or h * w > _MAX_PIXELS:
        raise ValueError(f"{stage}: image dimensions/pixel budget exceeded")
    if not value.flags.c_contiguous or not value.flags.aligned:
        raise ValueError(f"{stage}: aligned C-order input required")
    if owned and not _owned(value):
        raise ValueError(f"{stage}: immutable byte-owned storage required")
    return int(h * w)


def _header(kind: str, value: _Item) -> _Header:
    ident = value.panel_id if isinstance(value, FigurePanelV1) else value.id
    return kind, ident, value.z, value.ordinal


def _headers(program_id: str, headers: list[_Header]) -> None:
    ids, ordinals = {program_id}, []
    for kind, ident, z, ordinal in headers:
        if ident in ids:
            raise ValueError(f"program {program_id}: duplicate/root ID {ident}")
        ids.add(ident)
        ordinals.append(ordinal)
    if any(b <= a for a, b in zip(ordinals, ordinals[1:])):
        raise ValueError(f"program {program_id}: strictly increasing unique ordinals required")
    if not any(kind != "panel" for kind, *_ in headers):
        raise ValueError(f"program {program_id}: at least one non-panel item required")
    ordered = sorted(headers, key=lambda row: (row[2], row[3]))
    panel_indices = [i for i, row in enumerate(ordered) if row[0] == "panel"]
    if panel_indices and panel_indices != list(range(panel_indices[0], panel_indices[-1] + 1)):
        raise ValueError(
            f"program {program_id}: panel paint group must be contiguous, including hidden nodes"
        )


def _validate(value: object, *, normalize: bool = False) -> None:
    cls = type(value)
    if not _is_record(value):
        raise TypeError("figure record: exact approved record required")
    _initialized(value, cls, cls.__name__)
    stage = cls.__name__

    def number(
        name: str, low: float | None = None, high: float | None = None, positive: bool = False
    ) -> None:
        original = getattr(value, name)
        real = _real(original, f"{stage}.{name}")
        if (
            (positive and real <= 0)
            or (low is not None and real < low)
            or (high is not None and real > high)
        ):
            raise ValueError(f"{stage}.{name}: outside domain")
        if normalize:
            object.__setattr__(value, name, real)
        elif type(original) is not float or (original == 0 and math.copysign(1, original) < 0):
            raise TypeError(f"{stage}.{name}: canonical stored float required")

    def tuple_numbers(name: str, count: int, low: float, high: float) -> None:
        result = _numbers(getattr(value, name), f"{stage}.{name}", count, low, high, normalize)
        if normalize:
            object.__setattr__(value, name, result)

    if isinstance(value, FigureCanvasV1):
        number("width_ref_px", high=16384, positive=True)
        number("height_ref_px", high=16384, positive=True)
        number("reference_dpi", low=1, high=2400)
    elif isinstance(value, FigureCompositionV1):
        _expect(value.program, FigureProgramV1, "composition.program")
        _composition_scene(value.program, value.scene)
    elif isinstance(value, FigureProgramV1):
        _id(value.id, "program.id")
        _int(value.revision, "program.revision", 0, _U63)
        _expect(value.canvas, FigureCanvasV1, "program.canvas")
        tuple_numbers("background_rgba", 4, 0, 1)
        if value.background_rgba[3] != 1:
            raise ValueError(f"program {value.id}: background must be opaque")
        _tuple(value.items, "program.items", 1, 64)
        pixels, text_bytes, headers = 0, 0, []
        for item in value.items:
            kind = next((name for name, cls in _TAGS if type(item) is cls), None)
            if kind is None:
                raise TypeError(f"program {value.id}: unknown exact item type")
            _validate(item)
            headers.append(_header(kind, item))
            if isinstance(item, FigureImageV1):
                pixels += item.rgba8.shape[0] * item.rgba8.shape[1]
            elif isinstance(item, FigureTextV1):
                text_bytes += _text(item.text, f"text {item.id}")
        if pixels > _MAX_PIXELS or text_bytes > 8192:
            raise ValueError(f"program {value.id}: aggregate hidden image/text budget exceeded")
        _headers(value.id, headers)
    else:
        ident = "panel_id" if isinstance(value, FigurePanelV1) else "id"
        _id(getattr(value, ident), f"{stage}.{ident}")
        number("z")
        _int(value.ordinal, f"{stage}.ordinal", 0, 65535)
        if isinstance(value, FigurePanelV1):
            return
        if type(value.visible) is not bool:
            raise TypeError(f"{stage}.visible: exact bool required")
        if isinstance(value, FigureTextV1):
            tuple_numbers("anchor", 2, -16, 16)
            _text(value.text, f"text {value.id}")
            for name, enum in (
                ("markup", Markup),
                ("font", Font),
                ("horizontal", Horizontal),
                ("vertical", Vertical),
            ):
                _enum(getattr(value, name), enum, f"text {value.id}.{name}")
            number("size_pt", high=512, positive=True)
            tuple_numbers("rgba", 4, 0, 1)
        elif isinstance(value, FigureLineV1):
            tuple_numbers("start", 2, -16, 16)
            tuple_numbers("end", 2, -16, 16)
            if value.start == value.end:
                raise ValueError(f"line {value.id}: distinct endpoints required")
            number("width_pt", high=512, positive=True)
            _enum(value.cap, Cap, f"line {value.id}.cap")
            tuple_numbers("rgba", 4, 0, 1)
        else:
            _int(value.x_px, f"image {value.id}.x_px", -_MAX_PIXELS, _MAX_PIXELS)
            _int(value.y_px, f"image {value.id}.y_px", -_MAX_PIXELS, _MAX_PIXELS)
            _enum(value.origin, Origin, f"image {value.id}.origin")
            _image(value.rgba8, f"image {value.id}.rgba8", not normalize)
            if normalize:
                snapshot = np.frombuffer(value.rgba8.tobytes(order="C"), dtype=np.uint8).reshape(
                    value.rgba8.shape
                )
                object.__setattr__(value, "rgba8", snapshot)


def _expect[T](value: object, cls: type[T], stage: str) -> T:
    record = _initialized(value, cls, stage)
    _validate(record)
    return record


def _equal(a: object, b: object) -> bool:
    if type(a) is not type(b):
        return False
    if type(a) is np.ndarray and type(b) is np.ndarray:
        return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    if is_dataclass(cls := type(a)):
        return all(_equal(getattr(a, f.name), getattr(b, f.name)) for f in fields(cls))
    if type(a) is tuple and type(b) is tuple:
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    return a == b


def _matches(value: object, expected: object) -> bool:
    """Closed expected-value traversal before any legacy validation method runs."""
    if type(expected) is float:
        try:
            return _real(value, "base real") == expected
        except (TypeError, ValueError):
            return False
    if type(value) is not type(expected):
        return False
    if expected is None:
        return True
    if isinstance(expected, Enum):
        return value is expected
    if is_dataclass(cls := type(expected)):
        try:
            return all(
                _matches(object.__getattribute__(value, f.name), getattr(expected, f.name))
                for f in fields(cls)
            )
        except AttributeError:
            return False
    if type(expected) is tuple and type(value) is tuple:
        return len(value) == len(expected) and all(_matches(a, b) for a, b in zip(value, expected))
    if (
        type(expected) is str
        or type(expected) is int
        or type(expected) is float
        or type(expected) is bool
    ):
        return value == expected
    return False


def _base_array(
    value: object, shape: tuple[int, ...], dtype_kinds: tuple[str, ...], stage: str
) -> None:
    if type(value) is not np.ndarray:
        raise TypeError(f"{stage}: exact ndarray required")
    if (
        value.dtype.metadata is not None
        or not value.dtype.isnative
        or value.dtype.str not in dtype_kinds
    ):
        raise TypeError(f"{stage}: unsupported native dtype")
    if (
        value.shape != shape
        or not value.flags.c_contiguous
        or not value.flags.aligned
        or not _owned(value)
    ):
        raise ValueError(f"{stage}: immutable aligned owned C-array with required shape needed")
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{stage}: nonfinite array")


def _path(visual: object) -> None:
    from .visuals import PathVisual, CoordinateSpace, StrokeCap, StrokeJoin
    from .path_paint import PathCoverage

    value = _initialized(visual, PathVisual, "base visual")
    _id(value.id, "base path.id")
    if (
        value.coordinate_space is not CoordinateSpace.DATA
        or value.coverage is not PathCoverage.LEGACY
        or value.cap is not StrokeCap.BUTT
        or value.join is not StrokeJoin.MITER
    ):
        raise ValueError(f"base path {value.id}: unsupported path profile")
    for name in ("transform", "color_encoding", "dash", "coordinate_mapping", "infinite_line"):
        if getattr(value, name) is not None:
            raise ValueError(f"base path {value.id}.{name}: optional extension unsupported")
    if (
        type(value.paint_operations) is not tuple
        or value.paint_operations
        or type(value.paint_revision) is not int
        or value.paint_revision != 0
    ):
        raise ValueError(f"base path {value.id}: alternate paint authority unsupported")
    if _real(value.miter_limit, "base miter_limit") != 4:
        raise ValueError(f"base path {value.id}: default miter limit required")
    _tuple(value.path_lengths, "base path_lengths", 1, 2**31 - 1)
    for length in value.path_lengths:
        _int(length, "base path length", 2, 2**31 - 1)
    count, paths = sum(value.path_lengths), len(value.path_lengths)
    native_float = (np.dtype(np.float32).str, np.dtype(np.float64).str)
    _base_array(value.positions, (count, 2), native_float, "base positions")
    colors = value.colors
    allowed = (*native_float, np.dtype(np.uint8).str)
    _base_array(colors, (paths, 4), allowed, "base colors")
    assert colors is not None
    if colors.dtype != np.dtype(np.uint8) and np.any((colors < 0) | (colors > 1)):
        raise ValueError("base colors: floating RGBA outside [0,1]")
    if type(value.widths) is np.ndarray:
        _base_array(value.widths, (paths,), native_float, "base widths")
        if np.any(value.widths < 0):
            raise ValueError("base widths: negative")
    elif _real(value.widths, "base widths") < 0:
        raise ValueError("base widths: negative")


def _canonical_scale(value: object, stage: str) -> AxisScale:
    """Use independent authority, never the incoming graph's shared defaults."""
    from .scales import AxisScale

    _initialized(value, AxisScale, stage)
    expected = AxisScale()
    for field in fields(AxisScale):
        actual, trusted = object.__getattribute__(value, field.name), getattr(expected, field.name)
        if type(actual) is not type(trusted):
            raise TypeError(f"{stage}.{field.name}: exact canonical scale field type required")
        if isinstance(trusted, Enum):
            matches = actual is trusted
        else:
            matches = math.isfinite(actual) and actual == trusted
        if not matches:
            raise ValueError(f"{stage}.{field.name}: canonical linear default required")
    return expected


def _composition_scene(program: FigureProgramV1, scene: Scene | None) -> None:
    from .canvas_size import CanvasSize, CanvasSizePolicy
    from .layout import (
        ExplicitPanelLayoutV1,
        PanelPlacement,
        NormalizedRenderTargetRect,
        EXPLICIT_PANEL_LAYOUT_V1_KIND,
    )
    from .panels import Panel, View2D, VisualAttachment
    from .guides import AxisGuide, AxisDimension, AxisSide

    ordered_panels = tuple(
        i.panel_id
        for i in sorted(program.items, key=lambda i: (i.z, i.ordinal))
        if type(i) is FigurePanelV1
    )
    if scene is None:
        if ordered_panels:
            raise ValueError(f"program {program.id}: panel references require a bound Scene")
        return
    _initialized(scene, Scene, "composition.scene")
    _id(scene.id, "base scene.id")
    if scene.id != program.id:
        raise ValueError("composition: base Scene/program ID mismatch")
    for name in (
        "views3d",
        "axis_domains",
        "view2d_links",
        "polar_axis_guides",
        "figure_layers",
        "legend_guides",
        "colorbar_guides",
        "figure_title_guides",
        "panel_text_guides",
        "axes3d_guides",
        "color_scales",
        "contour_bands",
        "textures",
        "transforms",
    ):
        if type(getattr(scene, name)) is not tuple:
            raise TypeError(f"base {name}: exact tuple required")
        if getattr(scene, name):
            raise ValueError(f"base {name}: unsupported composition profile")
    bg = _numbers(scene.background_rgba, "base background", 4, 0, 1, False)
    if bg != program.background_rgba:
        raise ValueError("composition: base/program background mismatch")
    size = _initialized(scene.canvas_size, CanvasSize, "base canvas")
    if (
        size.policy is not CanvasSizePolicy.REFERENCE_PX
        or size.requested_device_scale is not None
        or size.monitor_dpi_override is not None
        or size.strict_framebuffer_size is not False
    ):
        raise ValueError("composition: default reference canvas required")
    for name, expected in (
        ("width", program.canvas.width_ref_px),
        ("height", program.canvas.height_ref_px),
        ("reference_dpi", program.canvas.reference_dpi),
    ):
        if _real(getattr(size, name), f"base canvas.{name}") != expected:
            raise ValueError(f"composition: base/program canvas {name} mismatch")
    entities = {program.id}
    panels = _tuple(scene.panels, "base panels", 1, 64)
    for panel in panels:
        _initialized(panel, Panel, "base panel")
        _id(panel.id, "base panel.id")
        if type(panel.msaa_samples) is not int or panel.msaa_samples != 1:
            raise ValueError("base panel: optional MSAA unsupported")
        if panel.id in entities:
            raise ValueError("base panel: duplicate/root ID")
        entities.add(panel.id)
    if ordered_panels != tuple(p.id for p in panels):
        raise ValueError("composition: panel paint references/order must match base panels exactly")
    layout = _initialized(scene.panel_layout, ExplicitPanelLayoutV1, "base layout")
    if (
        type(layout.kind) is not str
        or layout.kind != EXPLICIT_PANEL_LAYOUT_V1_KIND
        or type(layout.aligned_grids) is not tuple
        or layout.aligned_grids
    ):
        raise ValueError("base layout: exact ordinary explicit authority required")
    for placement in _tuple(layout.placements, "base placements", len(panels), len(panels)):
        _initialized(placement, PanelPlacement, "base placement")
        _id(placement.panel_id, "base placement.panel_id")
        _initialized(placement.allocation_rect, NormalizedRenderTargetRect, "base allocation")
        r = placement.allocation_rect
        values = tuple(
            _real(getattr(r, name), "base allocation")
            for name in ("left", "top", "width", "height")
        )
        left, top, width, height = values
        if (
            left < 0
            or top < 0
            or width <= 0
            or height <= 0
            or not left < left + width <= 1
            or not top < top + height <= 1
        ):
            raise ValueError("base allocation: collapsed or uncontained")
    replace(layout)
    views = _tuple(scene.views2d, "base views", len(panels), len(panels))
    for view in views:
        _initialized(view, View2D, "base view")
        _id(view.id, "base view.id")
        _id(view.panel_id, "base view.panel_id")
        trusted_x = _canonical_scale(view.x_scale, f"base view {view.id}.x_scale")
        trusted_y = _canonical_scale(view.y_scale, f"base view {view.id}.y_scale")
        xr = _numbers(view.x_range, "base x_range", 2, -float("inf"), float("inf"), True)
        yr = _numbers(view.y_range, "base y_range", 2, -float("inf"), float("inf"), True)
        if any(not math.isfinite(pair[1] - pair[0]) or pair[0] == pair[1] for pair in (xr, yr)):
            raise ValueError(f"base view {view.id}: nonfinite or collapsed range difference")
        expected_view = View2D(
            view.id,
            view.panel_id,
            x_range=(xr[0], xr[1]),
            y_range=(yr[0], yr[1]),
            x_scale=trusted_x,
            y_scale=trusted_y,
        )
        if not _matches(view, expected_view):
            raise ValueError(
                f"base view {view.id}: default primary linear Cartesian profile required"
            )
        if view.id in entities:
            raise ValueError("base view: duplicate/root ID")
        entities.add(view.id)
    for visual in _tuple(scene.visuals, "base visuals", 0, 2**31 - 1):
        _path(visual)
        if visual.id in entities:
            raise ValueError("base visual: duplicate/root ID")
        entities.add(visual.id)
    for attachment in _tuple(
        scene.attachments, "base attachments", len(scene.visuals), len(scene.visuals)
    ):
        _initialized(attachment, VisualAttachment, "base attachment")
        for name in ("visual_id", "panel_id", "view_id"):
            _id(getattr(attachment, name), f"base attachment.{name}")
        if type(attachment.z_order) is not int or type(attachment.visible) is not bool:
            raise TypeError("base attachment: plain z_order/visible required")
        expected_attachment = VisualAttachment(
            attachment.visual_id,
            attachment.panel_id,
            attachment.view_id,
            attachment.z_order,
            attachment.visible,
        )
        if not _matches(attachment, expected_attachment):
            raise ValueError("base attachment: default clip/interpolation with no domains required")
    for guide in _tuple(scene.axis_guides, "base axis guides", 0, 2 * len(views)):
        _initialized(guide, AxisGuide, "base axis guide")
        _id(guide.id, "base guide.id")
        _id(guide.view_id, "base guide.view_id")
        if guide.dimension is AxisDimension.X and guide.side is AxisSide.BOTTOM:
            expected_guide = AxisGuide(guide.id, guide.view_id, AxisDimension.X, AxisSide.BOTTOM)
        elif guide.dimension is AxisDimension.Y and guide.side is AxisSide.LEFT:
            expected_guide = AxisGuide(guide.id, guide.view_id, AxisDimension.Y, AxisSide.LEFT)
        else:
            raise ValueError("base guide: only default primary bottom/left guides required")
        if not _matches(guide, expected_guide):
            raise ValueError(
                f"base guide {guide.id}: nondefault/secondary/alternate tick profile unsupported"
            )
        if guide.id in entities:
            raise ValueError("base guide: duplicate/root ID")
        entities.add(guide.id)
    for item in program.items:
        if not isinstance(item, FigurePanelV1) and item.id in entities:
            raise ValueError(f"figure item {item.id}: base entity ID collision")
    replace(scene)  # Existing complete graph validation after all operands are inert.


def required_figure_capabilities(composition: FigureCompositionV1) -> tuple[str, ...]:
    _expect(composition, FigureCompositionV1, "capabilities.composition")
    program = composition.program
    result = [
        "figure.composition.v1",
        "figure.composition.empty_axes.v1"
        if composition.scene is None
        else "figure.composition.panel_stack.v1",
    ]
    text = any(type(i) is FigureTextV1 for i in program.items)
    mathtext = any(type(i) is FigureTextV1 and i.markup is Markup.MATHTEXT for i in program.items)
    if text:
        result.append("figure.composition.text.v1")
    if mathtext:
        result.append("figure.composition.mathtext.v1")
    if any(type(i) is FigureLineV1 for i in program.items):
        result.append("figure.composition.line.v1")
    if any(type(i) is FigureImageV1 for i in program.items):
        result.append("figure.composition.image.v1")
    if mathtext:
        result.append("text.markup.mathtext.v1")
    if composition.scene is not None:
        result.append("scene.paint_order_2d.v1")
    return tuple(result)


def _record(data: object, keys: Iterable[str], stage: str) -> dict[str, object]:
    if type(data) is not dict:
        raise TypeError(f"{stage}: exact dictionary required")
    expected = set(keys)
    if len(data) != len(expected):
        raise ValueError(f"{stage}: exact field count required")
    if any(type(key) is not str for key in data):
        raise TypeError(f"{stage}: plain string keys required")
    if set(data) != expected:
        raise ValueError(f"{stage}: unknown/missing fields")
    return dict(data)


def _list(value: object, stage: str, low: int, high: int) -> list[object]:
    if type(value) is not list:
        raise TypeError(f"{stage}: exact JSON list required")
    if not low <= len(value) <= high:
        raise ValueError(f"{stage}: list length outside bound")
    return value


def _wire_tuple(
    value: object, stage: str, count: int, low: float, high: float
) -> tuple[float, ...]:
    return _numbers(tuple(_list(value, stage, count, count)), stage, count, low, high, True)


def _wire_enum(value: object, cls: type[Enum], stage: str) -> Enum:
    if type(value) is not str:
        raise TypeError(f"{stage}: plain enum wire string required")
    try:
        return cls(value)
    except ValueError:
        raise ValueError(f"{stage}: unknown enum value") from None


def _wire_size(value: object) -> int:
    """Size of compact UTF-8 JSON, without copying large base64 strings again."""
    if type(value) is str:
        if value.isascii() and '"' not in value and "\\" not in value:
            return len(value) + 2
        return len(json.dumps(value, ensure_ascii=False).encode("utf-8"))
    if type(value) is list:
        return 2 + max(0, len(value) - 1) + sum(_wire_size(v) for v in value)
    if type(value) is dict:
        return (
            2
            + max(0, len(value) - 1)
            + sum(_wire_size(k) + 1 + _wire_size(v) for k, v in value.items())
        )
    return len(json.dumps(value, allow_nan=False))


def figure_program_to_dict(program: FigureProgramV1) -> dict[str, object]:
    _expect(program, FigureProgramV1, "figure_program_to_dict")
    items = []
    for value in program.items:
        kind = next(tag for tag, cls in _TAGS if type(value) is cls)
        item: dict[str, object] = {"kind": kind}
        for f in fields(value):
            v = getattr(value, f.name)
            if f.name == "rgba8":
                h, w, _ = v.shape
                v = {
                    "height": h,
                    "width": w,
                    "data": base64.b64encode(v.tobytes(order="C")).decode("ascii"),
                }
            elif type(v) is tuple:
                v = list(v)
            elif isinstance(v, Enum):
                v = v.value
            item[f.name] = v
        items.append(item)
    result: dict[str, object] = {
        "schema": _SCHEMA,
        "id": program.id,
        "revision": str(program.revision),
        "canvas": {f.name: getattr(program.canvas, f.name) for f in fields(program.canvas)},
        "background_rgba": list(program.background_rgba),
        "items": items,
    }
    if _wire_size(result) > _MAX_WIRE:
        raise ValueError("figure program: canonical wire byte budget exceeded")
    return result


def _wire_image(raw: object, stage: str) -> _WireImage:
    data = _record(raw, ("height", "width", "data"), stage)
    h = _int(data["height"], f"{stage}.height", 1, 8192)
    w = _int(data["width"], f"{stage}.width", 1, 8192)
    if h * w > _MAX_PIXELS:
        raise ValueError(f"{stage}: pixel budget exceeded")
    text = data["data"]
    if type(text) is not str:
        raise TypeError(f"{stage}.data: plain base64 string required")
    byte_count = 4 * h * w
    if len(text) != 4 * ((byte_count + 2) // 3):
        raise ValueError(f"{stage}.data: base64 length mismatch")
    padding = (-byte_count) % 3
    if (
        not text.isascii()
        or text.count("=") != padding
        or re.fullmatch(r"[A-Za-z0-9+/]*={0,2}", text) is None
    ):
        raise ValueError(f"{stage}.data: invalid standard padded base64")
    return h, w, text


def _from_fields[T: _Value](constructor: Callable[..., T], values: dict[str, object]) -> T:
    # _record checks exact field names. Each constructor validates its values in __post_init__.
    return constructor(**values)


def figure_program_from_dict(mapping: object) -> FigureProgramV1:
    data = _record(
        mapping,
        ("schema", "id", "revision", "canvas", "background_rgba", "items"),
        "figure program",
    )
    if type(data["schema"]) is not str:
        raise TypeError("figure program.schema: plain string required")
    if data["schema"] != _SCHEMA:
        raise ValueError("figure program.schema: unknown tag")
    program_id = _id(data["id"], "program.id")
    revision = data["revision"]
    if type(revision) is not str:
        raise TypeError("program.revision: canonical decimal string required")
    if re.fullmatch(r"0|[1-9][0-9]{0,18}", revision) is None:
        raise ValueError("program.revision: canonical ASCII u63 decimal required")
    revision = _int(int(revision), "program.revision", 0, _U63)
    canvas = _from_fields(
        FigureCanvasV1,
        _record(data["canvas"], (f.name for f in fields(FigureCanvasV1)), "program.canvas"),
    )
    background = _wire_tuple(data["background_rgba"], "background_rgba", 4, 0, 1)
    if background[3] != 1:
        raise ValueError("program.background_rgba: opaque background required")
    raw_items = _list(data["items"], "program.items", 1, 64)
    prepared: list[
        FigurePanelV1 | FigureTextV1 | FigureLineV1 | tuple[dict[str, object], _WireImage]
    ] = []
    headers: list[_Header] = []
    total_pixels = total_text = 0
    # Complete bounded primitive/header validation precedes any image decode/copy.
    for raw in raw_items:
        if type(raw) is not dict:
            raise TypeError("program.item: exact dictionary required")
        if not 4 <= len(raw) <= 13:
            raise ValueError("program.item: field count outside closed item bounds")
        if any(type(k) is not str for k in raw):
            raise TypeError("program.item: plain string keys required")
        kind = raw.get("kind")
        if type(kind) is not str:
            raise TypeError("program.item.kind: plain string required")
        cls = next((cls for tag, cls in _TAGS if tag == kind), None)
        if cls is None:
            raise ValueError("program.item.kind: unknown tag")
        item = _record(raw, ("kind", *(f.name for f in fields(cls))), f"item {kind}")
        del item["kind"]
        value: FigureTextV1 | FigureLineV1 | FigurePanelV1
        if cls is FigureTextV1:
            item["anchor"] = _wire_tuple(item["anchor"], "text.anchor", 2, -16, 16)
            item["rgba"] = _wire_tuple(item["rgba"], "text.rgba", 4, 0, 1)
            for name, enum in (
                ("markup", Markup),
                ("font", Font),
                ("horizontal", Horizontal),
                ("vertical", Vertical),
            ):
                item[name] = _wire_enum(item[name], enum, f"text.{name}")
            value = _from_fields(FigureTextV1, item)
            total_text += _text(value.text, f"text {value.id}")
        elif cls is FigureLineV1:
            for name in ("start", "end"):
                item[name] = _wire_tuple(item[name], f"line.{name}", 2, -16, 16)
            item["rgba"] = _wire_tuple(item["rgba"], "line.rgba", 4, 0, 1)
            item["cap"] = _wire_enum(item["cap"], Cap, "line.cap")
            value = _from_fields(FigureLineV1, item)
        elif cls is FigurePanelV1:
            value = _from_fields(FigurePanelV1, item)
        else:
            image_id = _id(item["id"], "image.id")
            item["z"] = z = _real(item["z"], "image.z")
            ordinal = _int(item["ordinal"], "image.ordinal", 0, 65535)
            if type(item["visible"]) is not bool:
                raise TypeError("image.visible: exact bool required")
            _int(item["x_px"], "image.x_px", -_MAX_PIXELS, _MAX_PIXELS)
            _int(item["y_px"], "image.y_px", -_MAX_PIXELS, _MAX_PIXELS)
            item["origin"] = _wire_enum(item["origin"], Origin, "image.origin")
            image = _wire_image(item.pop("rgba8"), f"image {item['id']}.rgba8")
            total_pixels += image[0] * image[1]
            prepared.append((item, image))
            headers.append((kind, image_id, z, ordinal))
            continue
        prepared.append(value)
        headers.append(_header(kind, value))
    if total_pixels > _MAX_PIXELS or total_text > 8192:
        raise ValueError("program: aggregate hidden image/text budget exceeded before decode")
    _headers(program_id, headers)
    if _wire_size(data) > _MAX_WIRE:
        raise ValueError("figure program: canonical wire byte budget exceeded")
    items: list[_Item] = []
    for entry in prepared:
        if isinstance(entry, tuple):
            item, (h, w, text) = entry
            try:
                decoded = base64.b64decode(text.encode("ascii"), validate=True)
            except (UnicodeEncodeError, binascii.Error):
                raise ValueError(f"image {item['id']}: invalid standard padded base64") from None
            if len(decoded) != 4 * h * w or base64.b64encode(decoded).decode("ascii") != text:
                raise ValueError(f"image {item['id']}: noncanonical base64 or decoded length")
            item["rgba8"] = np.frombuffer(decoded, dtype=np.uint8).reshape((h, w, 4))
            items.append(_from_fields(FigureImageV1, item))
        else:
            items.append(entry)
    r, g, b, a = background
    return FigureProgramV1(program_id, revision, canvas, (r, g, b, a), tuple(items))


def _figure_program_from_json(text: str) -> FigureProgramV1:
    """Private text boundary: duplicate names are detectable only before dicts exist."""
    if type(text) is not str:
        raise TypeError("figure JSON: exact string required")
    if len(text) > _MAX_WIRE:
        raise ValueError("figure JSON: input byte budget exceeded")
    try:
        encoded = text.encode("utf-8", "strict")
    except UnicodeEncodeError:
        raise ValueError("figure JSON: invalid UTF-8") from None
    if len(encoded) > _MAX_WIRE:
        raise ValueError("figure JSON: input byte budget exceeded")

    def pairs(values: list[tuple[str, object]]) -> dict[str, object]:
        result = {}
        for key, value in values:
            if key in result:
                raise ValueError(f"figure JSON: duplicate key {key!r}")
            result[key] = value
        return result

    def constant(value: str) -> Never:
        raise ValueError(f"figure JSON: nonfinite constant {value}")

    try:
        mapping = json.loads(text, object_pairs_hook=pairs, parse_constant=constant)
    except RecursionError:
        raise ValueError("figure JSON: excessive nesting") from None
    return figure_program_from_dict(mapping)


def _paint_order(program: FigureProgramV1) -> tuple[_Item, ...]:
    _expect(program, FigureProgramV1, "paint order")
    return tuple(sorted(program.items, key=lambda item: (item.z, item.ordinal)))


def _resolve_target(
    canvas: FigureCanvasV1, output_dpi: float, device_scale: float
) -> ResolvedCanvas:
    """Existing REFERENCE_PX arithmetic; never apply DPR to raster DPI twice."""
    from .canvas_size import CanvasSize

    _expect(canvas, FigureCanvasV1, "target.canvas")
    dpi = _real(output_dpi, "target.output_dpi")
    scale = _real(device_scale, "target.device_scale")
    if not 1 <= dpi <= 2400 or scale <= 0:
        raise ValueError("target: invalid DPI/device scale")
    try:
        resolved = CanvasSize.reference_px(
            canvas.width_ref_px, canvas.height_ref_px, reference_dpi=canvas.reference_dpi
        ).resolve(output_dpi=dpi, device_scale=scale)
    except (OverflowError, ZeroDivisionError):
        raise ValueError("target: resolution arithmetic overflow") from None
    w, h = resolved.framebuffer_width, resolved.framebuffer_height
    if not 1 <= w <= 16384 or not 1 <= h <= 16384 or w * h > _MAX_PIXELS:
        raise ValueError("target: physical dimensions/pixel budget exceeded")
    if resolved.host_logical_width < 1 or resolved.host_logical_height < 1:
        raise ValueError("target: collapsed logical dimensions")
    if w / resolved.host_logical_width != scale or h / resolved.host_logical_height != scale:
        raise ValueError("target: requested device scale disagrees with integer logical extents")
    if w * resolved.host_logical_height != h * resolved.host_logical_width:
        raise ValueError("target: anisotropic rounded physical/logical mapping")
    if w * canvas.height_ref_px != h * canvas.width_ref_px:
        raise ValueError("target: anisotropic rounded reference mapping")
    return resolved


def _fraction_to_physical(point: tuple[float, ...], width: int, height: int) -> tuple[float, float]:
    point = _numbers(point, "fraction point", 2, -16, 16, True)
    _int(width, "physical width", 1, 16384)
    _int(height, "physical height", 1, 16384)
    return point[0] * width, (1 - point[1]) * height


def _points_to_physical(value: float, output_dpi: float) -> float:
    p, dpi = _real(value, "points"), _real(output_dpi, "output_dpi")
    if not 0 < p <= 512 or not 1 <= dpi <= 2400:
        raise ValueError("points: invalid point length or DPI")
    result = p * dpi / 72
    if not math.isfinite(result) or result <= 0:
        raise ValueError("points: nonfinite/collapsed physical length")
    return result


def _retained_logical(physical: float, physical_per_logical: float) -> float:
    """Control retained binary32 mapping against the 1/64 physical-pixel budget."""
    physical = _real(physical, "physical coordinate")
    factor = _real(physical_per_logical, "physical/native logical factor")
    if factor <= 0:
        raise ValueError("physical/native logical factor must be positive")
    logical = physical / factor
    if not math.isfinite(logical):
        raise ValueError("retained mapping: nonfinite logical coordinate")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        retained = float(np.float32(logical))
    mapped = retained * factor
    if not math.isfinite(mapped) or abs(mapped - physical) > 1 / 64:
        raise ValueError("retained mapping: exceeds 1/64 physical pixel")
    return retained


def _image_clip(
    image: FigureImageV1, width: int, height: int
) -> tuple[tuple[int, int, int, int], tuple[int, int, int]] | None:
    """Return destination edges and (source column, source row at top, row step)."""
    _expect(image, FigureImageV1, "image arithmetic")
    _int(width, "physical width", 1, 16384)
    _int(height, "physical height", 1, 16384)
    h, w, _ = image.rgba8.shape
    left, top = image.x_px, height - image.y_px - h
    clipped_left, clipped_top = max(0, left), max(0, top)
    right, bottom = min(width, left + w), min(height, top + h)
    if clipped_left >= right or clipped_top >= bottom:
        return None
    source_row = clipped_top - top if image.origin is Origin.UPPER else h - 1 - (clipped_top - top)
    return (clipped_left, clipped_top, right, bottom), (
        clipped_left - left,
        source_row,
        1 if image.origin is Origin.UPPER else -1,
    )
