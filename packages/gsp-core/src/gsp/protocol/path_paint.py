"""GSP-VIS-025: explicit ordered one-paint closed rectangle operations."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from enum import Enum
import math
import re
import struct
from typing import Any, TYPE_CHECKING

import numpy as np
from .ids import validate_id

if TYPE_CHECKING:
    from gsp.scene import Scene
    from .visuals import PathVisual

PATH_SINGLE_PAINT_RECTANGLE_CAPABILITY = "pathvisual.single_paint.rectangle.v1"
PATH_SINGLE_PAINT_RECTANGLE_QUERY_CAPABILITY = "query.pathvisual.single_paint.rectangle.v1"
PATH_SINGLE_PAINT_RECTANGLE_MAX_COUNT = 65536
_MAX_ID = 2**63 - 1
_SCHEMA = "gsp.path_single_paint_rectangle.v1"
_MAX_FLOAT64_INTEGER = int(np.finfo(np.float64).max)


class PathCoverage(str, Enum):
    LEGACY = "legacy"
    SINGLE_PAINT_RECTANGLE = "single-paint-rectangle"


def _integer(value: Any, name: str, high: int = _MAX_ID) -> int:
    if type(value) is not int or not 0 <= value <= high:
        raise ValueError(f"{name} requires a plain integer in [0, {high}]")
    return value


@dataclass(frozen=True, slots=True)
class PathPaintOperation:
    first_run: int
    run_count: int
    source_id: int

    def __post_init__(self) -> None:
        _integer(self.first_run, "first_run", PATH_SINGLE_PAINT_RECTANGLE_MAX_COUNT - 1)
        if type(self.run_count) is not int or self.run_count != 1:
            raise ValueError("a rectangle paint operation owns exactly one run")
        _integer(self.source_id, "source_id")


def _real(value: Any, name: str, *, wire: bool = False) -> float:
    allowed = type(value) in (int, float) if wire else isinstance(value, (int, float))
    if not wire and isinstance(value, np.generic):
        allowed = value.dtype.kind in "iuf"
    if isinstance(value, (bool, np.bool_)) or not allowed:
        raise ValueError(f"{name} requires a finite real number")
    try:
        result = float(value)
    except (ValueError, OverflowError):
        raise ValueError(f"{name} exceeds float64 representation") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} requires a finite real number")
    return result


def _rectangles(rows: Any, count: int) -> None:
    for index in range(count):
        run = rows[5 * index : 5 * index + 5]
        points = [tuple(row) for row in run]
        if points[0] != points[4] or len(set(points[:4])) != 4:
            raise ValueError(
                "single-paint rectangles require four distinct corners and exact explicit closure"
            )
        horizontal = []
        for start, stop in zip(points[:4], points[1:]):
            same_x, same_y = start[0] == stop[0], start[1] == stop[1]
            if same_x == same_y:
                raise ValueError("single-paint rectangle steps must change exactly one axis")
            horizontal.append(same_y)
        if any(horizontal[i] == horizontal[(i + 1) % 4] for i in range(4)):
            raise ValueError("single-paint rectangle edges must alternate horizontal and vertical")


def validate_path_identity(visual: PathVisual) -> None:
    """Check declared paint authority before branching on coordinates or capabilities."""
    from .visuals import CoordinateSpace, PathVisual

    if type(visual.coverage) is not PathCoverage:
        raise TypeError("PathVisual coverage requires an exact PathCoverage member")
    if type(visual.paint_operations) is not tuple:
        raise TypeError("paint_operations requires an exact tuple")
    _integer(visual.paint_revision, "paint_revision")
    if visual.coverage is PathCoverage.LEGACY:
        if visual.paint_operations or visual.paint_revision != 0:
            raise ValueError("legacy paths require empty paint_operations and zero paint_revision")
        return
    if type(visual) is not PathVisual:
        raise TypeError(
            "single-paint rectangle coverage requires an exact PathVisual, not a subclass"
        )
    if type(visual.id) is not str:
        raise TypeError("single-paint rectangle coverage requires a plain string ID")
    if visual.coordinate_space is not CoordinateSpace.DATA:
        raise ValueError("single-paint rectangles require DATA coordinates")


def validate_path_paint(visual: PathVisual) -> None:
    """Validate opt-in intent before array ownership; never infer it from shape."""
    from .visuals import StrokeCap, StrokeJoin

    validate_path_identity(visual)
    if visual.coverage is PathCoverage.LEGACY:
        return
    count = len(visual.paint_operations)
    if not 1 <= count <= PATH_SINGLE_PAINT_RECTANGLE_MAX_COUNT:
        raise ValueError("single-paint rectangle count must be in [1, 65536]")
    ids = set()
    for ordinal, operation in enumerate(visual.paint_operations):
        if type(operation) is not PathPaintOperation:
            raise TypeError("paint_operations requires exact PathPaintOperation records")
        if operation.first_run != ordinal or operation.run_count != 1:
            raise ValueError("paint operations must own one run each in gap-free ordinal order")
        if operation.source_id in ids:
            raise ValueError("rectangle paint source IDs must be unique")
        ids.add(operation.source_id)
    if (
        type(visual.path_lengths) is not tuple
        or len(visual.path_lengths) != count
        or any(type(length) is not int or length != 5 for length in visual.path_lengths)
    ):
        raise ValueError(
            "single-paint rectangle path_lengths must be an exact tuple of five-point runs"
        )
    positions = visual.positions
    if (
        type(positions) is not np.ndarray
        or positions.shape != (5 * count, 2)
        or positions.dtype not in (np.dtype(np.float32), np.dtype(np.float64))
        or not np.all(np.isfinite(positions))
    ):
        raise ValueError(
            "single-paint rectangles require finite float32/64 positions shaped (5*N,2)"
        )
    if (
        type(visual.colors) is not np.ndarray
        or visual.colors.dtype != np.uint8
        or visual.colors.shape != (count, 4)
    ):
        raise ValueError("single-paint rectangles require direct straight uint8 RGBA per run")
    if isinstance(visual.widths, np.ndarray):
        if (
            type(visual.widths) is not np.ndarray
            or visual.widths.shape != (count,)
            or visual.widths.dtype not in (np.dtype(np.float32), np.dtype(np.float64))
            or not np.all(np.isfinite(visual.widths))
        ):
            raise ValueError("rectangle widths require an exact float32/64 array shaped (N,)")
    else:
        object.__setattr__(visual, "widths", _real(visual.widths, "rectangle width"))
    widths = np.asarray(visual.widths, dtype=np.float64)
    if np.any(np.asarray(widths) <= 0) or np.any(np.asarray(widths) > 4096):
        raise ValueError("rectangle full logical widths must be in (0,4096]")
    miter = _real(visual.miter_limit, "rectangle miter_limit")
    if (
        visual.cap is not StrokeCap.BUTT
        or visual.join is not StrokeJoin.MITER
        or miter != 4.0
        or visual.dash is not None
        or visual.color_encoding is not None
        or visual.transform is not None
        or visual.coordinate_mapping is not None
    ):
        raise ValueError(
            "single-paint rectangle requires fixed butt/miter4, linear DATA and no other style or mapping"
        )
    object.__setattr__(visual, "miter_limit", miter)
    _rectangles(positions, count)


def validate_path_rectangle_view(visual: PathVisual, view: object, attachment: Any) -> None:
    from .coord_transforms import Interpolation
    from .panels import ClipScope, View2D
    from .scales import AxisScaleKind

    validate_path_identity(visual)
    if visual.coverage is PathCoverage.LEGACY:
        return
    if (
        type(view) is not View2D
        or view.projected
        or view.x_scale.kind is not AxisScaleKind.LINEAR
        or view.y_scale.kind is not AxisScaleKind.LINEAR
        or attachment.x_domain_id is not None
        or attachment.y_domain_id is not None
        or attachment.interpolation is not Interpolation.CHORD
        or attachment.clip_scope is not ClipScope.PLOT
    ):
        raise ValueError(
            "single-paint rectangle requires primary linear Cartesian View2D, CHORD and plot clipping"
        )


def path_rectangle_to_dict(visual: PathVisual) -> dict[str, Any]:
    from .visuals import PathVisual

    if type(visual) is not PathVisual or visual.coverage is not PathCoverage.SINGLE_PAINT_RECTANGLE:
        raise ValueError("rectangle codec requires an explicitly opted-in PathVisual")
    validate_path_paint(visual)
    assert visual.colors is not None
    return dict(
        schema=_SCHEMA,
        id=visual.id,
        coverage=visual.coverage.value,
        paint_revision=str(visual.paint_revision),
        paint_operations=[
            dict(first_run=op.first_run, run_count=op.run_count, source_id=str(op.source_id))
            for op in visual.paint_operations
        ],
        positions_dtype=str(visual.positions.dtype),
        positions=visual.positions.tolist(),
        path_lengths=list(visual.path_lengths),
        colors=visual.colors.tolist(),
        widths_dtype=str(visual.widths.dtype)
        if isinstance(visual.widths, np.ndarray)
        else "scalar",
        widths=visual.widths.tolist() if isinstance(visual.widths, np.ndarray) else visual.widths,
    )


def _record(value: Any, keys: set[str]) -> dict[str, Any]:
    if type(value) is not dict or any(type(key) is not str for key in value) or set(value) != keys:
        raise ValueError("rectangle record requires exactly its versioned fields")
    return value


def _list(
    value: Any,
    name: str,
    size: int | None = None,
    maximum: int = PATH_SINGLE_PAINT_RECTANGLE_MAX_COUNT,
) -> list[Any]:
    if type(value) is not list or len(value) > maximum or (size is not None and len(value) != size):
        raise ValueError(f"{name} requires an exact bounded JSON list of the expected length")
    return value


def _decimal(value: Any) -> int:
    if type(value) is not str or re.fullmatch(r"0|[1-9][0-9]{0,18}", value) is None:
        raise ValueError("paint IDs/revision require canonical unsigned decimal strings")
    return _integer(int(value), "paint ID/revision")


def _float32(value: float) -> float:
    if abs(value) > float(np.finfo(np.float32).max):
        raise ValueError("rectangle value exceeds float32 representation")
    return float(struct.unpack("=f", struct.pack("=f", value))[0])


def path_rectangle_from_dict(data: Any) -> PathVisual:
    from .visuals import CoordinateSpace, PathVisual

    data = _record(
        data,
        {
            "schema",
            "id",
            "coverage",
            "paint_revision",
            "paint_operations",
            "positions_dtype",
            "positions",
            "path_lengths",
            "colors",
            "widths_dtype",
            "widths",
        },
    )
    if (
        type(data["schema"]) is not str
        or data["schema"] != _SCHEMA
        or type(data["coverage"]) is not str
        or data["coverage"] != PathCoverage.SINGLE_PAINT_RECTANGLE.value
    ):
        raise ValueError("unsupported single-paint rectangle schema/coverage")
    if type(data["id"]) is not str:
        raise ValueError("rectangle wire ID requires a plain string")
    validate_id(data["id"])
    lengths = _list(data["path_lengths"], "path_lengths")
    count = len(lengths)
    if not count or any(type(value) is not int or value != 5 for value in lengths):
        raise ValueError("rectangle wire requires one five-point run per paint")
    operations = []
    for ordinal, item in enumerate(_list(data["paint_operations"], "paint_operations", count)):
        item = _record(item, {"first_run", "run_count", "source_id"})
        operation = PathPaintOperation(
            item["first_run"], item["run_count"], _decimal(item["source_id"])
        )
        if operation.first_run != ordinal:
            raise ValueError("rectangle wire paint ranges must follow ordinal order")
        operations.append(operation)
    if len({op.source_id for op in operations}) != count:
        raise ValueError("rectangle wire source IDs must be unique")
    revision = _decimal(data["paint_revision"])
    dtype = data["positions_dtype"]
    if type(dtype) is not str or dtype not in ("float32", "float64"):
        raise ValueError("unsupported rectangle positions dtype")
    raw_rows = []
    for row in _list(
        data["positions"], "positions", 5 * count, 5 * PATH_SINGLE_PAINT_RECTANGLE_MAX_COUNT
    ):
        values = _list(row, "position", 2)
        for value in values:
            if type(value) not in (int, float):
                raise ValueError("coordinate requires a plain finite real number")
            if type(value) is float and not math.isfinite(value):
                raise ValueError("coordinate requires a plain finite real number")
            if type(value) is int and abs(value) > _MAX_FLOAT64_INTEGER:
                raise ValueError("coordinate exceeds float64 representation")
        raw_rows.append(values)
    # Python integer equality is exact here: coercion cannot repair an open run.
    _rectangles(raw_rows, count)
    rows = [[_real(value, "coordinate", wire=True) for value in row] for row in raw_rows]
    _rectangles(rows, count)  # Check binary64 storage before optional binary32 rounding.
    if dtype == "float32":
        rows = [[_float32(value) for value in row] for row in rows]
        _rectangles(rows, count)  # Refuse lossy geometry collapse before allocating an array.
    colors = _list(data["colors"], "colors", count)
    for row in colors:
        for value in _list(row, "color", 4):
            _integer(value, "color byte", 255)
    widths_dtype = data["widths_dtype"]
    if type(widths_dtype) is not str or widths_dtype not in ("scalar", "float32", "float64"):
        raise ValueError("unsupported rectangle widths dtype")
    widths: float | list[float]
    if widths_dtype == "scalar":
        widths = _real(data["widths"], "width", wire=True)
        values = [widths]
    else:
        values = [
            _real(value, "width", wire=True) for value in _list(data["widths"], "widths", count)
        ]
        widths = values
    if any(not 0 < value <= 4096 for value in values):
        raise ValueError("rectangle wire widths must be in (0,4096]")
    if widths_dtype == "float32":
        widths = [_float32(value) for value in values]
        if any(value <= 0 for value in widths):
            raise ValueError("rectangle positive widths disappear in float32")
    # All metadata, ranges, shapes, real scalars and float32 viability precede arrays.
    return PathVisual(
        data["id"],
        np.array(rows, dtype=dtype),
        tuple(lengths),
        np.array(colors, dtype=np.uint8),
        widths if isinstance(widths, float) else np.array(widths, dtype=widths_dtype),
        coordinate_space=CoordinateSpace.DATA,
        coverage=PathCoverage.SINGLE_PAINT_RECTANGLE,
        paint_operations=tuple(operations),
        paint_revision=revision,
    )


def path_rectangle_required_capabilities(scene: Scene, *, query: bool = False) -> tuple[str, ...]:
    from .panels import SCENE_PAINT_ORDER_2D_CAPABILITY
    from .visuals import PathVisual

    present = False
    for visual in scene.visuals:
        if isinstance(visual, PathVisual):
            validate_path_identity(visual)
            if visual.coverage is PathCoverage.SINGLE_PAINT_RECTANGLE:
                present = True
    if not present:
        return ()
    required = (PATH_SINGLE_PAINT_RECTANGLE_CAPABILITY, SCENE_PAINT_ORDER_2D_CAPABILITY)
    return required + ((PATH_SINGLE_PAINT_RECTANGLE_QUERY_CAPABILITY,) if query else ())


def negotiate_path_rectangle_capabilities(
    scene: Scene, available: Iterable[str], *, query: bool = False
) -> tuple[str, ...]:
    have = set(available)
    return tuple(
        f"path_rectangle_unsupported: backend lacks {cap}"
        for cap in path_rectangle_required_capabilities(scene, query=query)
        if cap not in have
    )


def prepare_path_rectangle_replacement(scene: Scene, visual: PathVisual) -> Scene:
    from gsp.scene import Scene
    from .visuals import PathVisual

    if (
        type(scene) is not Scene
        or type(visual) is not PathVisual
        or visual.coverage is not PathCoverage.SINGLE_PAINT_RECTANGLE
    ):
        raise TypeError("rectangle replacement requires an opted-in PathVisual and Scene")
    from gsp.scene import _require_explicit_mutation_layout

    _require_explicit_mutation_layout(scene)
    existing = next((value for value in scene.visuals if value.id == visual.id), None)
    if (
        type(existing) is not PathVisual
        or existing.coverage is not PathCoverage.SINGLE_PAINT_RECTANGLE
    ):
        raise ValueError(
            "rectangle replacement requires an existing opted-in visual of the same ID"
        )
    if visual.paint_revision <= existing.paint_revision:
        raise ValueError("rectangle replacement requires a strictly greater paint_revision")
    old = tuple(op.source_id for op in existing.paint_operations)
    new = tuple(op.source_id for op in visual.paint_operations)
    old_set, new_set = set(old), set(new)
    if tuple(value for value in old if value in new_set) != tuple(
        value for value in new if value in old_set
    ):
        raise ValueError("surviving rectangle paint source IDs must preserve relative order")
    return replace(
        scene, visuals=tuple(visual if value.id == visual.id else value for value in scene.visuals)
    )


@dataclass(frozen=True, slots=True)
class PathRectangleHit:
    """Identity of a retained rectangular paint and the selected local edge."""

    attachment_index: int
    paint_revision: int
    source_id: int
    run_index: int
    local_edge: int

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        """Recheck invariants after restoration and at nested envelope boundaries."""
        if type(self) is not PathRectangleHit:
            raise TypeError("rectangle query values require an exact PathRectangleHit")
        _integer(self.attachment_index, "attachment_index")
        _integer(self.paint_revision, "paint_revision")
        _integer(self.source_id, "source_id")
        _integer(self.run_index, "run_index", PATH_SINGLE_PAINT_RECTANGLE_MAX_COUNT - 1)
        _integer(self.local_edge, "local_edge", 3)

    @property
    def item_id(self) -> int:
        self._validate()
        return 4 * self.run_index + self.local_edge

    def to_dict(self) -> dict[str, Any]:
        """Keep all 63-bit identities exact on number-limited transports."""
        self._validate()
        return dict(
            schema="gsp.path_rectangle_hit.v1",
            attachment_index=str(self.attachment_index),
            paint_revision=str(self.paint_revision),
            source_id=str(self.source_id),
            run_index=self.run_index,
            local_edge=self.local_edge,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PathRectangleHit:
        if (
            type(data) is not dict
            or any(type(k) is not str for k in data)
            or set(data)
            != {
                "schema",
                "attachment_index",
                "paint_revision",
                "source_id",
                "run_index",
                "local_edge",
            }
            or type(data["schema"]) is not str
            or data["schema"] != "gsp.path_rectangle_hit.v1"
        ):
            raise ValueError("invalid path rectangle hit schema")
        return cls(
            _decimal(data["attachment_index"]),
            _decimal(data["paint_revision"]),
            _decimal(data["source_id"]),
            data["run_index"],
            data["local_edge"],
        )
