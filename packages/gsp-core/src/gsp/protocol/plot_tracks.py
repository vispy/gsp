"""Opt-in plot-track intent and pure measured candidate arithmetic.

No renderer is consulted, and a resolved candidate grants no frame publication,
query, importer or backend capability. All geometry is top-left half-open edges.
"""

from __future__ import annotations
from typing import TypeVar, Any
from collections.abc import Iterable

from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from fractions import Fraction
import math
import re

from .layout import NormalizedRenderTargetRect

PLOT_TRACK_LAYOUT_V1_KIND = "layout.panel.plot_tracks.v1"
LAYOUT_PLOT_TRACKS_CAPABILITY = "layout.plot_tracks.v1"
LAYOUT_PLOT_TRACKS_UNSUPPORTED = "GSP_LAYOUT_PLOT_TRACKS_UNSUPPORTED"
_MAX = 2**31 - 1
_U63 = 2**63 - 1


class TrackKind(str, Enum):
    FIXED_PT = "fixed_pt"
    FIXED_LOGICAL_PX = "fixed_logical_px"
    WEIGHT = "weight"


class _Value:
    __slots__ = ()

    def __post_init__(self) -> None:
        _check(self, normalize=True)

    def __eq__(self, other: object) -> bool:
        _check(self)
        if type(self) is not type(other):
            return NotImplemented
        _check(other)
        return _key(self) == _key(other)

    def __hash__(self) -> int:
        _check(self)
        return hash(_key(self))


@dataclass(frozen=True, slots=True, eq=False)
class TrackV1(_Value):
    kind: TrackKind
    value: float


@dataclass(frozen=True, slots=True, eq=False)
class TrackCellV1(_Value):
    panel_id: str
    row_start: int
    row_stop: int
    col_start: int
    col_stop: int
    source_id: str


@dataclass(frozen=True, slots=True, eq=False)
class PlotTrackLayoutV1(_Value):
    id: str
    revision: int
    region: NormalizedRenderTargetRect
    columns: tuple[TrackV1, ...]
    rows: tuple[TrackV1, ...]
    cells: tuple[TrackCellV1, ...]


@dataclass(frozen=True, slots=True, eq=False)
class TrackBoxV1(_Value):
    left: float
    top: float
    right: float
    bottom: float


@dataclass(frozen=True, slots=True, eq=False)
class TrackTargetV1(_Value):
    logical_width_px: int
    logical_height_px: int
    dpi: float | None
    framebuffer_width_px: int
    framebuffer_height_px: int
    viewport_px: TrackBoxV1


@dataclass(frozen=True, slots=True, eq=False)
class TrackViewV1(_Value):
    panel_id: str
    view_id: str
    view_revision: int
    x_range: tuple[float, float]
    y_range: tuple[float, float]


@dataclass(frozen=True, slots=True, eq=False)
class TrackTitleV1(_Value):
    guide_id: str
    region: NormalizedRenderTargetRect


@dataclass(frozen=True, slots=True, eq=False)
class TrackRequestV1(_Value):
    scene_id: str
    scene_revision: int
    generation: int
    layout: PlotTrackLayoutV1
    target: TrackTargetV1
    views: tuple[TrackViewV1, ...]
    title: TrackTitleV1 | None


@dataclass(frozen=True, slots=True, eq=False)
class TrackReserveV1(_Value):
    panel_id: str
    left_px: float
    top_px: float
    right_px: float
    bottom_px: float


@dataclass(frozen=True, slots=True, eq=False)
class TrackMeasurementsV1(_Value):
    request: TrackRequestV1
    round_index: int
    reserves: tuple[TrackReserveV1, ...]
    title_ink_px: TrackBoxV1 | None


@dataclass(frozen=True, slots=True, eq=False)
class ResolvedTrackPanelV1(_Value):
    panel_id: str
    source_id: str
    view_id: str
    plot_px: TrackBoxV1
    panel_px: TrackBoxV1
    plot_fb_px: TrackBoxV1
    panel_fb_px: TrackBoxV1
    data_to_logical: tuple[float, ...]


@dataclass(frozen=True, slots=True, eq=False)
class ResolvedTrackFrameV1(_Value):
    measurements: TrackMeasurementsV1
    panels: tuple[ResolvedTrackPanelV1, ...]
    title_px: TrackBoxV1 | None
    title_fb_px: TrackBoxV1 | None


_T = TypeVar("_T", bound=_Value)
_RECORDS = (
    TrackV1,
    TrackCellV1,
    PlotTrackLayoutV1,
    TrackBoxV1,
    TrackTargetV1,
    TrackViewV1,
    TrackTitleV1,
    TrackRequestV1,
    TrackReserveV1,
    TrackMeasurementsV1,
    ResolvedTrackPanelV1,
    ResolvedTrackFrameV1,
)


def _real(value: object, name: str) -> float:
    if type(value) is not float and type(value) is not int:
        raise TypeError(f"{name}: expected plain binary64 real")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{name}: binary64 overflow") from None
    if not math.isfinite(result) or (type(value) is int and int(result) != value):
        raise ValueError(f"{name}: nonfinite or inexact binary64")
    return 0.0 if result == 0 else result


def _int(value: object, name: str, low: int = 0, high: int = _U63) -> int:
    if type(value) is not int:
        raise TypeError(f"{name}: expected plain integer")
    if not low <= value <= high:
        raise ValueError(f"{name}: outside [{low}, {high}]")
    return value


def _id(value: object, name: str) -> None:
    if type(value) is not str:
        raise TypeError(f"{name}: expected plain ID string")
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9_.:-]{0,254}", value) is None:
        raise ValueError(f"{name}: invalid ID {value!r}")


def _tuple[T](value: tuple[T, ...], name: str, low: int, high: int) -> tuple[T, ...]:
    if type(value) is not tuple:
        raise TypeError(f"{name}: expected exact tuple")
    if not low <= len(value) <= high:
        raise ValueError(f"{name}: tuple length outside [{low}, {high}]")
    return value


def _expect(value: object, cls: type[_T], name: str) -> _T:
    if type(value) is not cls:
        raise TypeError(f"{name}: expected exact {cls.__name__}")
    _check(value)
    return value


def _region(value: object, name: str, *, copy: bool = False) -> NormalizedRenderTargetRect:
    if type(value) is not NormalizedRenderTargetRect:
        raise TypeError(f"{name}: expected exact NormalizedRenderTargetRect")
    try:
        original = tuple(
            object.__getattribute__(value, k) for k in ("left", "top", "width", "height")
        )
    except AttributeError:
        raise TypeError(f"{name}: uninitialized region") from None
    nums = tuple(_real(v, name) for v in original)
    if not copy and any(
        type(v) is not float or (v == 0 and math.copysign(1, v) < 0) for v in original
    ):
        raise TypeError(f"{name}: noncanonical stored region")
    left, top, width, height = nums
    if (
        left < 0
        or top < 0
        or width <= 0
        or height <= 0
        or not left < left + width <= 1
        or not top < top + height <= 1
    ):
        raise ValueError(f"{name}: collapsed or uncontained normalized region")
    return NormalizedRenderTargetRect(*nums) if copy else value


def _numbers(
    value: tuple[object, ...], name: str, count: int, normalize: bool
) -> tuple[float, ...]:
    values = _tuple(value, name, count, count)
    result = tuple(_real(v, name) for v in values)
    if not normalize and any(
        type(v) is not float or (v == 0 and math.copysign(1, v) < 0) for v in values
    ):
        raise TypeError(f"{name}: noncanonical stored reals")
    return result


def _check(record: object, *, normalize: bool = False) -> None:
    kind = type(record)
    if not any(kind is cls for cls in _RECORDS):
        raise TypeError("track record: exact named record required")
    try:
        assert is_dataclass(kind)
        for f in fields(kind):
            object.__getattribute__(record, f.name)
    except AttributeError as error:
        raise TypeError(f"{kind.__name__}: uninitialized field {error}") from None

    def number(
        name: str, low: float | None = None, high: float | None = None, positive: bool = False
    ) -> None:
        original = getattr(record, name)
        value = _real(original, f"{kind.__name__}.{name}")
        if (
            (positive and value <= 0)
            or (low is not None and value < low)
            or (high is not None and value > high)
        ):
            raise ValueError(f"{kind.__name__}.{name}: outside bounds")
        if normalize:
            object.__setattr__(record, name, value)
        elif type(original) is not float or (original == 0 and math.copysign(1, original) < 0):
            raise TypeError(f"{kind.__name__}.{name}: noncanonical stored real")

    def region(name: str) -> None:
        value = _region(getattr(record, name), name, copy=normalize)
        if normalize:
            object.__setattr__(record, name, value)

    def sequence(name: str, cls: type[_Value], low: int = 1, high: int = 31) -> None:
        for value in _tuple(getattr(record, name), name, low, high):
            _expect(value, cls, name)

    if type(record) is TrackV1:
        if type(record.kind) is not TrackKind or not any(record.kind is k for k in TrackKind):
            raise TypeError("TrackV1.kind: exact TrackKind required")
        number("value", positive=True)
    elif type(record) is TrackCellV1:
        _id(record.panel_id, "cell.panel_id")
        _id(record.source_id, "cell.source_id")
        for name in ("row_start", "row_stop", "col_start", "col_stop"):
            _int(getattr(record, name), name, 0, 32)
        if record.row_start >= record.row_stop or record.col_start >= record.col_stop:
            raise ValueError(f"cell {record.panel_id}: empty span")
    elif type(record) is PlotTrackLayoutV1:
        _id(record.id, "layout.id")
        _int(record.revision, "layout.revision")
        region("region")
        sequence("columns", TrackV1, 1, 32)
        sequence("rows", TrackV1, 1, 32)
        sequence("cells", TrackCellV1)
        panels: set[str] = set()
        sources: set[str] = set()
        slots: set[tuple[int, int]] = set()
        for cell in record.cells:
            if cell.panel_id in panels or cell.source_id in sources:
                raise ValueError(
                    f"layout {record.id}: duplicate panel/source {cell.panel_id}/{cell.source_id}"
                )
            if cell.panel_id == record.id:
                raise ValueError(f"layout {record.id}: panel identity collision")
            panels.add(cell.panel_id)
            sources.add(cell.source_id)
            if cell.row_stop > len(record.rows) or cell.col_stop > len(record.columns):
                raise ValueError(f"cell {cell.panel_id}: span exceeds tracks")
            occupied = {
                (r, c)
                for r in range(cell.row_start, cell.row_stop)
                for c in range(cell.col_start, cell.col_stop)
            }
            if slots & occupied:
                raise ValueError(f"cell {cell.panel_id}: occupied slot overlap")
            slots |= occupied
    elif type(record) is TrackBoxV1:
        for name in ("left", "top", "right", "bottom"):
            number(name, 0, _MAX)
        if record.left >= record.right or record.top >= record.bottom:
            raise ValueError("TrackBoxV1: collapsed box")
    elif type(record) is TrackTargetV1:
        for name in (
            "logical_width_px",
            "logical_height_px",
            "framebuffer_width_px",
            "framebuffer_height_px",
        ):
            _int(getattr(record, name), name, 1, _MAX)
        if record.dpi is not None:
            number("dpi", positive=True)
        box = _expect(record.viewport_px, TrackBoxV1, "viewport")
        if (
            not _integral_box(box)
            or box.right > record.framebuffer_width_px
            or box.bottom > record.framebuffer_height_px
        ):
            raise ValueError("viewport: integral contained framebuffer box required")
    elif type(record) is TrackViewV1:
        _id(record.panel_id, "view.panel_id")
        _id(record.view_id, "view.view_id")
        _int(record.view_revision, "view.revision")
        for name in ("x_range", "y_range"):
            pair = _numbers(getattr(record, name), name, 2, normalize)
            delta = pair[1] - pair[0]
            if not math.isfinite(delta) or delta == 0:
                raise ValueError(f"view {record.view_id}.{name}: nonfinite or zero difference")
            if normalize:
                object.__setattr__(record, name, pair)
    elif type(record) is TrackTitleV1:
        _id(record.guide_id, "title.guide_id")
        region("region")
    elif type(record) is TrackRequestV1:
        _id(record.scene_id, "request.scene_id")
        _int(record.scene_revision, "request.scene_revision")
        _int(record.generation, "request.generation")
        layout = _expect(record.layout, PlotTrackLayoutV1, "request.layout")
        _expect(record.target, TrackTargetV1, "request.target")
        sequence("views", TrackViewV1)
        if tuple(v.panel_id for v in record.views) != tuple(
            c.panel_id for c in layout.cells
        ) or len({v.view_id for v in record.views}) != len(record.views):
            raise ValueError(
                "request.views: one unique primary view per cell in cell order required"
            )
        identities = {
            record.scene_id,
            *(v.panel_id for v in record.views),
            *(v.view_id for v in record.views),
        }
        if record.title is not None:
            title = _expect(record.title, TrackTitleV1, "request.title")
            if title.guide_id in identities:
                raise ValueError(f"title {title.guide_id}: identity collision")
            identities.add(title.guide_id)
        if layout.id in identities:
            raise ValueError(f"layout {layout.id}: scene identity collision")
        if record.target.dpi is None and any(
            t.kind is TrackKind.FIXED_PT for t in (*layout.columns, *layout.rows)
        ):
            raise ValueError(f"layout {layout.id}: fixed_pt requires dpi")
    elif type(record) is TrackReserveV1:
        _id(record.panel_id, "reserve.panel_id")
        for name in ("left_px", "top_px", "right_px", "bottom_px"):
            number(name, 0, _MAX)
    elif type(record) is TrackMeasurementsV1:
        request = _expect(record.request, TrackRequestV1, "measurements.request")
        _int(record.round_index, "measurements.round_index", 1, 8)
        sequence("reserves", TrackReserveV1)
        if tuple(r.panel_id for r in record.reserves) != tuple(
            c.panel_id for c in request.layout.cells
        ):
            raise ValueError("measurements.reserves: complete cell order required")
        if (record.title_ink_px is None) != (request.title is None):
            raise ValueError("measurements.title_ink_px: present exactly with title")
        if record.title_ink_px is not None:
            ink = _expect(record.title_ink_px, TrackBoxV1, "measurements.title_ink_px")
            if not _integral_box(ink):
                raise ValueError("measurements.title_ink_px: outward integral edges required")
    elif type(record) is ResolvedTrackPanelV1:
        for name in ("panel_id", "source_id", "view_id"):
            _id(getattr(record, name), name)
        for name in ("plot_px", "panel_px", "plot_fb_px", "panel_fb_px"):
            box = _expect(getattr(record, name), TrackBoxV1, name)
            if not _integral_box(box):
                raise ValueError(f"{name}: integral edges required")
        if not _contains(record.panel_px, record.plot_px) or not _contains(
            record.panel_fb_px, record.plot_fb_px
        ):
            raise ValueError(f"panel {record.panel_id}: plot must be contained")
        matrix = _numbers(record.data_to_logical, "data_to_logical", 9, normalize)
        if (
            matrix[1] != 0
            or matrix[3] != 0
            or matrix[6:] != (0, 0, 1)
            or matrix[0] == 0
            or matrix[4] == 0
        ):
            raise ValueError("data_to_logical: affine axis matrix required")
        if normalize:
            object.__setattr__(record, "data_to_logical", matrix)
    elif type(record) is ResolvedTrackFrameV1:
        measurements = _expect(record.measurements, TrackMeasurementsV1, "frame.measurements")
        sequence("panels", ResolvedTrackPanelV1)
        for name in ("title_px", "title_fb_px"):
            value = getattr(record, name)
            if value is not None:
                _expect(value, TrackBoxV1, name)
        expected = _components(measurements.request, measurements)
        actual = (record.panels, record.title_px, record.title_fb_px)
        if _key(actual) != _key(expected):
            raise ValueError("frame: derived fields differ from recomputed candidate")


def _key(value: object) -> object:
    if any(type(value) is cls for cls in _RECORDS) and is_dataclass(value):
        return (type(value).__name__, *(_key(getattr(value, f.name)) for f in fields(value)))
    if type(value) is NormalizedRenderTargetRect:
        return (value.left, value.top, value.width, value.height)
    if type(value) is tuple:
        return tuple(_key(v) for v in value)
    return value


def _integral_box(box: TrackBoxV1) -> bool:
    return all(v.is_integer() for v in (box.left, box.top, box.right, box.bottom))


def _contains(outer: TrackBoxV1, inner: TrackBoxV1) -> bool:
    return (
        outer.left <= inner.left < inner.right <= outer.right
        and outer.top <= inner.top < inner.bottom <= outer.bottom
    )


def _overlap(a: TrackBoxV1, b: TrackBoxV1) -> bool:
    return a.left < b.right and b.left < a.right and a.top < b.bottom and b.top < a.bottom


def _sum(values: Iterable[float], stage: str) -> float:
    try:
        value = math.fsum(values)
    except (OverflowError, ValueError):
        raise ValueError(f"{stage}: binary64 sum overflow") from None
    if not math.isfinite(value):
        raise ValueError(f"{stage}: nonfinite sum")
    return value


def _axis(
    tracks: tuple[TrackV1, ...],
    origin: float,
    extent: float,
    target_extent: int,
    dpi: float | None,
    vertical: bool,
) -> tuple[int, ...]:
    start, stop = origin * target_extent, (origin + extent) * target_extent
    length = extent * target_extent
    fixed_lengths: list[float | None] = []
    weights: list[float] = []
    for track in tracks:
        if track.kind is TrackKind.WEIGHT:
            fixed_lengths.append(None)
            weights.append(track.value)
        else:
            value = track.value
            if track.kind is TrackKind.FIXED_PT:
                assert dpi is not None
                value *= dpi
                if not math.isfinite(value):
                    raise ValueError("fixed_pt: multiplication overflow")
                value /= 72
            if not math.isfinite(value) or value <= 0:
                raise ValueError("track: collapsed fixed length")
            fixed_lengths.append(value)
    fixed = _sum((v for v in fixed_lengths if v is not None), "fixed tracks")
    weight = _sum(weights, "track weights")
    if fixed > length or (weight > 0 and fixed >= length):
        raise ValueError("tracks: fixed lengths exhaust region")
    scale = (length - fixed) / weight if weight else 0.0
    if weight and (not math.isfinite(scale) or scale <= 0):
        raise ValueError("tracks: collapsed weight scale")
    lengths = [
        track.value * scale if value is None else value
        for track, value in zip(tracks, fixed_lengths)
    ]
    if any(not math.isfinite(v) or v <= 0 for v in lengths):
        raise ValueError("tracks: collapsed computed length")
    total = _sum(lengths, "track lengths")
    if vertical:
        raw = [stop - _sum(lengths[i:], "row suffix") for i in range(len(lengths))] + [stop]
        if weight or fixed == length:
            raw[0] = start
    else:
        raw = [start] + [
            start + _sum(lengths[:i], "column prefix") for i in range(1, len(lengths) + 1)
        ]
        if weight or fixed == length:
            raw[-1] = stop
    if total > length and not weight:
        raise ValueError("tracks: length exceeds region")
    if any(not math.isfinite(v) or not start <= v <= stop for v in raw) or any(
        b <= a for a, b in zip(raw, raw[1:])
    ):
        raise ValueError("tracks: collapsed or out-of-bounds boundary")
    edges = tuple(math.floor(v + 0.5) for v in raw)
    if any(b <= a for a, b in zip(edges, edges[1:])):
        raise ValueError("tracks: quantized consecutive boundary collapse")
    return edges


def _map_edge(edge: float, extent: int, first: float, last: float) -> int:
    return int(first) + (2 * int(edge) * (int(last) - int(first)) + extent) // (2 * extent)


def _map_box(box: TrackBoxV1, target: TrackTargetV1) -> TrackBoxV1:
    vp = target.viewport_px
    return TrackBoxV1(
        _map_edge(box.left, target.logical_width_px, vp.left, vp.right),
        _map_edge(box.top, target.logical_height_px, vp.top, vp.bottom),
        _map_edge(box.right, target.logical_width_px, vp.left, vp.right),
        _map_edge(box.bottom, target.logical_height_px, vp.top, vp.bottom),
    )


def _title(request: TrackRequestV1) -> tuple[TrackBoxV1 | None, TrackBoxV1 | None]:
    if request.title is None:
        return None, None
    r, t = request.title.region, request.target
    box = TrackBoxV1(
        math.floor(r.left * t.logical_width_px + 0.5),
        math.floor(r.top * t.logical_height_px + 0.5),
        math.floor((r.left + r.width) * t.logical_width_px + 0.5),
        math.floor((r.top + r.height) * t.logical_height_px + 0.5),
    )
    return box, _map_box(box, t)


def _separation(boxes: tuple[TrackBoxV1, ...], physical: tuple[TrackBoxV1, ...]) -> None:
    for i, a in enumerate(boxes):
        for j in range(i):
            b = boxes[j]
            if _overlap(a, b) or _overlap(physical[i], physical[j]):
                raise ValueError("geometry: logical or physical box collision")
            for low, high in (("left", "right"), ("top", "bottom")):
                for one, two, p, q in (
                    (a, b, physical[i], physical[j]),
                    (b, a, physical[j], physical[i]),
                ):
                    if getattr(one, high) < getattr(two, low) and not getattr(p, high) < getattr(
                        q, low
                    ):
                        raise ValueError("geometry: positive gap collapsed in framebuffer")


def _plots(
    request: TrackRequestV1,
) -> tuple[tuple[TrackBoxV1, ...], tuple[TrackBoxV1, ...], TrackBoxV1 | None, TrackBoxV1 | None]:
    layout, target = request.layout, request.target
    r = layout.region
    xs = _axis(layout.columns, r.left, r.width, target.logical_width_px, target.dpi, False)
    ys = _axis(layout.rows, r.top, r.height, target.logical_height_px, target.dpi, True)
    vp = target.viewport_px
    for edges, extent, first, last in (
        (xs, target.logical_width_px, vp.left, vp.right),
        (ys, target.logical_height_px, vp.top, vp.bottom),
    ):
        physical = [_map_edge(e, extent, first, last) for e in edges]
        if any(b <= a for a, b in zip(physical, physical[1:])):
            raise ValueError("tracks: consecutive physical boundary collapse")
    plots = tuple(
        TrackBoxV1(xs[c.col_start], ys[c.row_start], xs[c.col_stop], ys[c.row_stop])
        for c in layout.cells
    )
    mapped = tuple(_map_box(p, target) for p in plots)
    title, title_fb = _title(request)
    _separation(
        plots + ((title,) if title is not None else ()),
        mapped + ((title_fb,) if title_fb is not None else ()),
    )
    return plots, mapped, title, title_fb


def resolve_track_plots(request: TrackRequestV1) -> tuple[TrackBoxV1, ...]:
    _expect(request, TrackRequestV1, "resolve_track_plots.request")
    return _plots(request)[0]


def _half_ulp_bound(magnitude: Fraction, stage: str) -> Fraction:
    """Outward bound on one binary64 rounding over a bounded magnitude interval."""
    try:
        upper = float(magnitude)
    except OverflowError:
        raise ValueError(f"{stage}: interval arithmetic overflow") from None
    if not math.isfinite(upper):
        raise ValueError(f"{stage}: interval arithmetic overflow")
    if Fraction(upper) < magnitude:
        upper = math.nextafter(upper, math.inf)
    if not math.isfinite(upper):
        raise ValueError(f"{stage}: interval arithmetic overflow")
    # Keep half a subnormal ULP representable in the proof, too.
    return Fraction(math.ulp(upper)) / 2


def _affine_interval_proof(
    raw_a: float,
    raw_b: float,
    raw_scale: float,
    raw_offset: float,
    raw_first: float,
    raw_last: float,
    physical_extent: int,
    logical_extent: int,
    view_id: str,
) -> None:
    """Certify forward and inverse/reprojection error throughout both intervals.

    Exact rational bounds are used only for the proof, never for a transform.
    Binary64 operands have bounded bit lengths, so this is a constant-size proof,
    with no sampling or iteration proportional to the range. Stored-affine error
    versus the ideal endpoint affine function attains its maximum at an endpoint.
    Each separate multiply/add/subtract/divide contributes half an outward ULP.
    The inverse bound includes its data quantization and both reprojection steps.
    Conservative refusal means the quarter-pixel budget cannot be certified.
    """
    a, b, scale, offset, first, last = map(
        Fraction, (raw_a, raw_b, raw_scale, raw_offset, raw_first, raw_last)
    )
    stage = f"matrix {view_id}: whole-interval precision"
    abs_scale = abs(scale)
    affine_a, affine_b = scale * a + offset, scale * b + offset
    coefficient = max(abs(affine_a - first), abs(affine_b - last))
    product = _half_ulp_bound(abs_scale * max(abs(a), abs(b)), stage)
    addition = _half_ulp_bound(max(abs(affine_a), abs(affine_b)) + product, stage)
    forward_error = coefficient + product + addition

    subtraction_magnitude = max(abs(first - offset), abs(last - offset))
    subtraction = _half_ulp_bound(subtraction_magnitude, stage)
    division = _half_ulp_bound((subtraction_magnitude + subtraction) / abs_scale, stage)
    inverse_error = subtraction + abs_scale * division
    reproject_product = _half_ulp_bound(subtraction_magnitude + inverse_error, stage)
    reproject_add = _half_ulp_bound(
        max(abs(first), abs(last)) + inverse_error + reproject_product, stage
    )
    reprojection_error = inverse_error + reproject_product + reproject_add
    budget = min(Fraction(1, 4), Fraction(logical_extent, 4 * physical_extent))
    if max(forward_error, reprojection_error) > budget:
        raise ValueError(f"{stage}: ULP error bound exceeds quarter pixel")


def _matrix(plot: TrackBoxV1, view: TrackViewV1, target: TrackTargetV1) -> tuple[float, ...]:
    x0, x1 = view.x_range
    y0, y1 = view.y_range
    sx, sy = (plot.right - plot.left) / (x1 - x0), -(plot.bottom - plot.top) / (y1 - y0)
    tx, ty = plot.left - sx * x0, plot.top - sy * y1
    if any(not math.isfinite(v) for v in (sx, sy, tx, ty)) or sx == 0 or sy == 0:
        raise ValueError(f"matrix {view.view_id}: nonfinite or zero affine transform")
    vp = target.viewport_px
    _affine_interval_proof(
        x0,
        x1,
        sx,
        tx,
        plot.left,
        plot.right,
        int(vp.right - vp.left),
        target.logical_width_px,
        view.view_id,
    )
    _affine_interval_proof(
        y0,
        y1,
        sy,
        ty,
        plot.bottom,
        plot.top,
        int(vp.bottom - vp.top),
        target.logical_height_px,
        view.view_id,
    )
    for a, b, scale, offset, first, last, pixels in (
        (x0, x1, sx, tx, plot.left, plot.right, (vp.right - vp.left) / target.logical_width_px),
        (y0, y1, sy, ty, plot.bottom, plot.top, (vp.bottom - vp.top) / target.logical_height_px),
    ):
        middle = a + (b - a) / 2
        if middle == a or middle == b or not math.isfinite(middle):
            raise ValueError(f"matrix {view.view_id}: data midpoint collapse")
        for data, expected in ((a, first), (b, last), (middle, first + (last - first) / 2)):
            forward = scale * data + offset
            inverse = (expected - offset) / scale
            inverse_forward = scale * inverse + offset
            roundtrip = scale * ((forward - offset) / scale) + offset
            if any(
                not math.isfinite(v) for v in (forward, inverse, inverse_forward, roundtrip)
            ) or any(
                abs(v - expected) > 0.25 or abs(v - expected) * pixels > 0.25
                for v in (forward, inverse_forward, roundtrip)
            ):
                raise ValueError(
                    f"matrix {view.view_id}: cancellation or roundtrip exceeds quarter pixel"
                )
    return (sx, 0.0, tx, 0.0, sy, ty, 0.0, 0.0, 1.0)


def _components(
    request: TrackRequestV1, measurements: TrackMeasurementsV1
) -> tuple[tuple[ResolvedTrackPanelV1, ...], TrackBoxV1 | None, TrackBoxV1 | None]:
    if _key(request) != _key(measurements.request):
        raise ValueError("measurements: stale or different request")
    plots, mapped, title, title_fb = _plots(request)
    t = request.target
    panels = []
    for cell, view, reserve, plot, physical in zip(
        request.layout.cells, request.views, measurements.reserves, plots, mapped
    ):
        left, top, right, bottom = (
            math.ceil(getattr(reserve, k)) for k in ("left_px", "top_px", "right_px", "bottom_px")
        )
        panel = TrackBoxV1(
            plot.left - left, plot.top - top, plot.right + right, plot.bottom + bottom
        )
        if panel.right > t.logical_width_px or panel.bottom > t.logical_height_px:
            raise ValueError(f"panel {cell.panel_id}: reserves exceed full logical target")
        panel_fb = _map_box(panel, t)
        for margin, outer, inner in (
            (left, physical.left - panel_fb.left, plot.left - panel.left),
            (top, physical.top - panel_fb.top, plot.top - panel.top),
            (right, panel_fb.right - physical.right, panel.right - plot.right),
            (bottom, panel_fb.bottom - physical.bottom, panel.bottom - plot.bottom),
        ):
            if margin > 0 and (outer <= 0 or inner <= 0):
                raise ValueError(f"panel {cell.panel_id}: positive reserve lost physically")
        panels.append(
            ResolvedTrackPanelV1(
                cell.panel_id,
                cell.source_id,
                view.view_id,
                plot,
                panel,
                physical,
                panel_fb,
                _matrix(plot, view, t),
            )
        )
    logical = tuple(p.panel_px for p in panels)
    physical_boxes = tuple(p.panel_fb_px for p in panels)
    _separation(
        logical + ((title,) if title is not None else ()),
        physical_boxes + ((title_fb,) if title_fb is not None else ()),
    )
    if title is not None:
        ink = measurements.title_ink_px
        assert title_fb is not None and ink is not None
        if not _contains(title, ink) or not _contains(title_fb, _map_box(ink, t)):
            raise ValueError("title: ink exceeds logical/physical title band")
    return tuple(panels), title, title_fb


def resolve_track_frame(
    request: TrackRequestV1, measurements: TrackMeasurementsV1
) -> ResolvedTrackFrameV1:
    _expect(request, TrackRequestV1, "resolve_track_frame.request")
    _expect(measurements, TrackMeasurementsV1, "resolve_track_frame.measurements")
    return ResolvedTrackFrameV1(measurements, *_components(request, measurements))


def validate_track_frame(request: TrackRequestV1, frame: ResolvedTrackFrameV1) -> None:
    _expect(request, TrackRequestV1, "validate_track_frame.request")
    _expect(frame, ResolvedTrackFrameV1, "validate_track_frame.frame")
    if _key(request) != _key(frame.measurements.request):
        raise ValueError("frame: request differs from current request")


def _dict(data: object, names: Iterable[str], stage: str) -> dict[str, Any]:
    if type(data) is not dict:
        raise TypeError(f"{stage}: expected plain dictionary")
    expected = set(names)
    if len(data) != len(expected):
        raise ValueError(f"{stage}: exact field count required")
    if any(type(k) is not str for k in data):
        raise TypeError(f"{stage}: expected plain string keys")
    if set(data) != expected:
        raise ValueError(f"{stage}: exact fields required")
    return dict(data)


def plot_track_layout_to_dict(layout: PlotTrackLayoutV1) -> dict[str, object]:
    _expect(layout, PlotTrackLayoutV1, "layout codec")
    return {
        "kind": PLOT_TRACK_LAYOUT_V1_KIND,
        "id": layout.id,
        "revision": str(layout.revision),
        "region": {k: getattr(layout.region, k) for k in ("left", "top", "width", "height")},
        "columns": [{"kind": t.kind.value, "value": t.value} for t in layout.columns],
        "rows": [{"kind": t.kind.value, "value": t.value} for t in layout.rows],
        "cells": [{f.name: getattr(c, f.name) for f in fields(c)} for c in layout.cells],
    }


def plot_track_layout_from_dict(data: object) -> PlotTrackLayoutV1:
    data = _dict(
        data, ("kind", "id", "revision", "region", "columns", "rows", "cells"), "layout codec"
    )
    if type(data["kind"]) is not str:
        raise TypeError("layout.kind: plain string required")
    if data.pop("kind") != PLOT_TRACK_LAYOUT_V1_KIND:
        raise ValueError("layout.kind: unsupported tag")
    revision = data["revision"]
    if type(revision) is not str:
        raise TypeError("layout.revision: decimal string required")
    if re.fullmatch(r"0|[1-9][0-9]{0,18}", revision) is None:
        raise ValueError("layout.revision: canonical ASCII u63 decimal required")
    data["revision"] = _int(int(revision), "layout.revision")
    region = _dict(data["region"], ("left", "top", "width", "height"), "region")
    # Check independently before invoking the older rectangle constructor.
    data["region"] = NormalizedRenderTargetRect(
        **{k: _real(v, f"region.{k}") for k, v in region.items()}
    )
    for name in ("columns", "rows", "cells"):
        value = data[name]
        if type(value) is not list:
            raise TypeError(f"{name}: plain list required")
        if not 1 <= len(value) <= (31 if name == "cells" else 32):
            raise ValueError(f"{name}: list length exceeds bound")
        result = []
        for item in value:
            cls = TrackCellV1 if name == "cells" else TrackV1
            item = _dict(item, (f.name for f in fields(cls)), name)
            if cls is TrackV1:
                if type(item["kind"]) is not str:
                    raise TypeError(f"{name}.kind: plain string required")
                try:
                    item["kind"] = TrackKind(item["kind"])
                except ValueError:
                    raise ValueError(f"{name}.kind: unknown track kind") from None
            result.append(cls(**item))
        data[name] = tuple(result)
    return PlotTrackLayoutV1(**data)
