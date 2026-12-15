"""Detached source-sized stock marker profiles and atomic revision replacement.

Lengths are logical canvas pixels before a centered stroke. Triangles have the
closed y-up unit path (0,.5), (-.5,-.5), (.5,-.5), (0,.5), rotated counterclockwise
about the source offset by quarter_turns. A plus paints the union of two open,
butt-ended length-d strokes once. Attachment order, row order, then face/edge
order govern paint; the retained ``order`` metadata never resorts rows.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from enum import Enum
import math
import re
from typing import Any, TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from .visuals import CoordinateSpace

if TYPE_CHECKING:
    from gsp.scene import Scene


_SCHEMA = "gsp.stock_marker_batch.v1"
_MAX_COUNT = 65536
_MAX_SOURCE = 2**32 - 1
_MAX_REVISION = 2**63 - 1


class StockMarkerProfile(str, Enum):
    DISC = "disc"
    OPEN_PLUS = "open-plus"
    TRIANGLE_ROUND = "triangle-round"
    TRIANGLE_MITER = "triangle-miter"


class StockMarkerOrigin(str, Enum):
    SOURCE_OFFSET = "source-offset"


_CAPABILITIES = (
    (StockMarkerProfile.DISC, "marker.stock.disc.v1"),
    (StockMarkerProfile.OPEN_PLUS, "marker.stock.plus.v1"),
    (StockMarkerProfile.TRIANGLE_ROUND, "marker.stock.triangle.round.v1"),
    (StockMarkerProfile.TRIANGLE_MITER, "marker.stock.triangle.miter.v1"),
)


def _real(value: Any, name: str) -> float:
    if type(value) is not int and type(value) is not float:
        raise ValueError(f"{name} requires a plain binary64 real")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{name} exceeds binary64") from None
    if not math.isfinite(result) or (type(value) is int and int(result) != value):
        raise ValueError(f"{name} requires an exact finite binary64 value")
    return result


def _integer(value: Any, name: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} requires a plain integer in [{low}, {high}]")
    return value


def _id(value: Any) -> None:
    if type(value) is not str or re.fullmatch(r"[A-Za-z][A-Za-z0-9_.:-]*", value) is None:
        raise ValueError("stock marker requires a plain protocol id")


@dataclass(frozen=True, slots=True)
class StockMarkerStyleV1:
    profile: StockMarkerProfile
    quarter_turns: int = field(default=0, kw_only=True)
    origin: StockMarkerOrigin = field(default=StockMarkerOrigin.SOURCE_OFFSET, kw_only=True)
    stroke_width_px: float = field(default=0.0, kw_only=True)
    antialiased: bool = field(default=True, kw_only=True)

    def __post_init__(self) -> None:
        width = _validate_style(self, canonical=False)
        object.__setattr__(self, "stroke_width_px", 0.0 if width == 0 else width)


def _validate_style(style: Any, *, canonical: bool = True) -> float:
    if type(style) is not StockMarkerStyleV1:
        raise TypeError("style requires exact StockMarkerStyleV1")
    if type(style.profile) is not StockMarkerProfile or not any(
        style.profile is profile for profile, _ in _CAPABILITIES
    ):
        raise TypeError("profile requires an exact StockMarkerProfile member")
    if style.origin is not StockMarkerOrigin.SOURCE_OFFSET:
        raise TypeError("origin requires StockMarkerOrigin.SOURCE_OFFSET")
    turns = _integer(style.quarter_turns, "quarter_turns", 0, 3)
    if turns and (
        style.profile is StockMarkerProfile.DISC or style.profile is StockMarkerProfile.OPEN_PLUS
    ):
        raise ValueError("only triangles support quarter turns")
    if style.antialiased is not True:
        raise ValueError("stock marker antialiased must be literal True")
    width = _real(style.stroke_width_px, "stroke_width_px")
    if canonical and (
        type(style.stroke_width_px) is not float or (width == 0 and math.copysign(1, width) < 0)
    ):
        raise ValueError("stored stroke width requires canonical float64")
    if width < 0 or (style.profile is StockMarkerProfile.OPEN_PLUS and width == 0):
        raise ValueError("stock marker width must be nonnegative and positive for open-plus")
    return width


def _array(value: Any, name: str, dtype: Any, shape: tuple[int, ...], owned: bool) -> None:
    if type(value) is not np.ndarray:
        raise TypeError(f"{name} requires an exact numpy ndarray")
    if (
        value.dtype.metadata is not None
        or not value.dtype.isnative
        or value.dtype != np.dtype(dtype)
    ):
        raise TypeError(f"{name} requires native {np.dtype(dtype)} without metadata")
    if value.shape != shape:
        raise ValueError(f"{name} requires shape {shape}")
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must be finite")
    if owned:
        owner: object = value
        while type(owner) is np.ndarray and owner.base is not None:
            owner = owner.base
        if type(owner) is not bytes or value.flags.writeable or not value.flags.c_contiguous:
            raise ValueError(f"{name} requires immutable owned C-order storage")


@dataclass(frozen=True, slots=True, eq=False)
class StockMarkerBatchV1:
    id: str
    positions: npt.NDArray[np.float64]
    source_indices: npt.NDArray[np.uint32]
    nominal_sizes_px: npt.NDArray[np.float64]
    style: StockMarkerStyleV1
    source_count: int
    face_rgba8: npt.NDArray[np.uint8] | None = field(kw_only=True)
    edge_rgba8: npt.NDArray[np.uint8] | None = field(kw_only=True)
    revision: int = field(default=0, kw_only=True)
    order: float = field(default=0.0, kw_only=True)

    def __post_init__(self) -> None:
        _validate_batch(self, owned=False)
        object.__setattr__(self, "order", _real(self.order, "order"))
        for name in ("positions", "source_indices", "nominal_sizes_px", "face_rgba8", "edge_rgba8"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(
                    self,
                    name,
                    np.frombuffer(value.tobytes(order="C"), dtype=value.dtype).reshape(value.shape),
                )

    def __eq__(self, other: object) -> bool:
        if type(other) is not StockMarkerBatchV1:
            return NotImplemented
        _validate_batch(self)
        _validate_batch(other)
        for item in fields(self):
            left, right = getattr(self, item.name), getattr(other, item.name)
            if type(left) is np.ndarray:
                if (
                    type(right) is not np.ndarray
                    or left.dtype != right.dtype
                    or left.shape != right.shape
                    or not np.array_equal(left, right)
                ):
                    return False
            elif type(right) is np.ndarray or left != right:
                return False
        return True

    @property
    def coordinate_space(self) -> CoordinateSpace:
        return CoordinateSpace.DATA

    @property
    def transform(self) -> None:
        return None

    @property
    def coordinate_mapping(self) -> None:
        return None

    def to_dict(self) -> dict[str, Any]:
        _validate_batch(self)
        style = self.style
        return {
            "schema": _SCHEMA,
            "id": self.id,
            "positions": self.positions.tolist(),
            "source_indices": self.source_indices.tolist(),
            "nominal_sizes_px": self.nominal_sizes_px.tolist(),
            "style": {
                "profile": style.profile.value,
                "quarter_turns": style.quarter_turns,
                "origin": style.origin.value,
                "stroke_width_px": style.stroke_width_px,
                "antialiased": style.antialiased,
            },
            "source_count": self.source_count,
            "face_rgba8": None if self.face_rgba8 is None else self.face_rgba8.tolist(),
            "edge_rgba8": None if self.edge_rgba8 is None else self.edge_rgba8.tolist(),
            "revision": str(self.revision),
            "order": self.order,
        }

    @classmethod
    def from_dict(cls, data: Any) -> StockMarkerBatchV1:
        if cls is not StockMarkerBatchV1:
            raise TypeError("stock marker decoder requires exact class")
        data = _record(data, {"schema", *(item.name for item in fields(cls))})
        if type(data["schema"]) is not str or data["schema"] != _SCHEMA:
            raise ValueError("unsupported stock marker schema")
        _id(data["id"])
        source_count = _integer(data["source_count"], "source_count", 1, _MAX_SOURCE)
        revision = data["revision"]
        if type(revision) is not str or re.fullmatch(r"0|[1-9][0-9]{0,18}", revision) is None:
            raise ValueError("revision requires canonical ASCII uint63 decimal string")
        revision = _integer(int(revision), "revision", 0, _MAX_REVISION)
        order = _real(data["order"], "order")
        style_fields = _record(data["style"], {item.name for item in fields(StockMarkerStyleV1)})
        for name, enum in (("profile", StockMarkerProfile), ("origin", StockMarkerOrigin)):
            if type(style_fields[name]) is not str:
                raise ValueError(f"{name} requires a plain string")
            try:
                style_fields[name] = enum(style_fields[name])
            except ValueError:
                raise ValueError(f"unsupported stock marker {name}") from None
        style = StockMarkerStyleV1(**style_fields)
        positions = _list(data["positions"], "positions", 1, _MAX_COUNT)
        count = len(positions)
        # Validate all bounded JSON primitives before any ndarray conversion.
        positions = [_row(row, "positions", 2, _real) for row in positions]
        indices = _list(data["source_indices"], "source_indices", count, count)
        indices = [_integer(value, "source_index", 0, source_count - 1) for value in indices]
        if count > source_count or any(b <= a for a, b in zip(indices, indices[1:])):
            raise ValueError("source indices require increasing original ordinals")
        sizes = _list(data["nominal_sizes_px"], "nominal_sizes_px", count, count)
        sizes = [_real(value, "nominal_size") for value in sizes]
        if any(value <= 0 for value in sizes):
            raise ValueError("nominal sizes must be positive")
        colors = {}
        for name in ("face_rgba8", "edge_rgba8"):
            value = data[name]
            colors[name] = (
                None
                if value is None
                else [
                    _row(row, name, 4, lambda v, n: _integer(v, n, 0, 255))
                    for row in _list(value, name, count, count)
                ]
            )
        _channels(style, colors["face_rgba8"], colors["edge_rgba8"])
        return cls(
            data["id"],
            np.array(positions, dtype=np.float64),
            np.array(indices, dtype=np.uint32),
            np.array(sizes, dtype=np.float64),
            style,
            source_count,
            revision=revision,
            order=order,
            **{
                name: None if value is None else np.array(value, dtype=np.uint8)
                for name, value in colors.items()
            },
        )


def _channels(style: StockMarkerStyleV1, face: Any, edge: Any) -> None:
    if (face is None) != (style.profile is StockMarkerProfile.OPEN_PLUS):
        raise ValueError("face must be absent exactly for open-plus")
    if (edge is None) != (style.stroke_width_px == 0):
        raise ValueError("edge absence requires exactly zero stroke width")


def _validate_batch(visual: Any, *, owned: bool = True) -> None:
    if type(visual) is not StockMarkerBatchV1:
        raise TypeError("visual requires exact StockMarkerBatchV1")
    _id(visual.id)
    _validate_style(visual.style)
    _integer(visual.source_count, "source_count", 1, _MAX_SOURCE)
    _integer(visual.revision, "revision", 0, _MAX_REVISION)
    _real(visual.order, "order")
    if owned and type(visual.order) is not float:
        raise ValueError("stored order requires normalized float64")
    if type(visual.positions) is not np.ndarray or visual.positions.ndim != 2:
        raise TypeError("positions requires an exact float64 (N,2) ndarray")
    count = visual.positions.shape[0]
    if not 1 <= count <= _MAX_COUNT or count > visual.source_count:
        raise ValueError("stock marker count must be in [1,65536] and <= source_count")
    _array(visual.positions, "positions", np.float64, (count, 2), owned)
    _array(visual.source_indices, "source_indices", np.uint32, (count,), owned)
    _array(visual.nominal_sizes_px, "nominal_sizes_px", np.float64, (count,), owned)
    if np.any(visual.nominal_sizes_px <= 0):
        raise ValueError("nominal sizes must be positive")
    indices = visual.source_indices
    if np.any(indices[1:] <= indices[:-1]) or np.any(indices >= visual.source_count):
        raise ValueError("source indices require increasing original ordinals below source_count")
    _channels(visual.style, visual.face_rgba8, visual.edge_rgba8)
    for name in ("face_rgba8", "edge_rgba8"):
        value = getattr(visual, name)
        if value is not None:
            _array(value, name, np.uint8, (count, 4), owned)


def _record(data: Any, keys: set[str]) -> dict[str, Any]:
    if type(data) is not dict or any(type(key) is not str for key in data) or set(data) != keys:
        raise ValueError("stock marker record requires exactly the schema fields")
    return dict(data)


def _list(value: Any, name: str, low: int, high: int) -> list[Any]:
    if type(value) is not list or not low <= len(value) <= high:
        raise ValueError(f"{name} requires a bounded plain JSON list")
    return value


def _row(value: Any, name: str, size: int, check: Any) -> list[Any]:
    return [check(entry, name) for entry in _list(value, name, size, size)]


def validate_stock_marker_view(visual: StockMarkerBatchV1, view: Any, attachment: Any) -> None:
    from .scales import AxisScale, AxisScaleKind
    from .panels import ClipScope, View2D, VisualAttachment
    from .coord_transforms import Interpolation
    from .transforms import ViewKind

    _validate_batch(visual)
    if type(view) is not View2D or type(attachment) is not VisualAttachment:
        raise TypeError("stock markers require exact View2D and VisualAttachment")
    for value in (
        view.id,
        view.panel_id,
        attachment.visual_id,
        attachment.panel_id,
        attachment.view_id,
    ):
        _id(value)
    if type(attachment.z_order) is not int or type(attachment.visible) is not bool:
        raise ValueError("stock marker attachments require plain z_order and visible fields")
    if attachment.visual_id != visual.id:
        raise ValueError("stock marker attachment must name its exact visual")
    if view.kind is not ViewKind.VIEW2D_LINEAR or view.projection is not None:
        raise ValueError("stock markers require primary linear Cartesian DATA views")
    if any(
        type(scale) is not AxisScale or scale.kind is not AxisScaleKind.LINEAR
        for scale in (view.x_scale, view.y_scale)
    ):
        raise ValueError("stock markers require linear scales")
    if (
        attachment.panel_id != view.panel_id
        or attachment.view_id != view.id
        or attachment.x_domain_id is not None
        or attachment.y_domain_id is not None
        or attachment.clip_scope is not ClipScope.PLOT
        or attachment.interpolation is not Interpolation.CHORD
    ):
        raise ValueError("stock markers require matching primary view/panel, PLOT clip and CHORD")


def validate_stock_marker_scene_inputs(visuals: Any, views: Any, attachments: Any) -> None:
    """Reject foreign attachment/view records before Scene reads their fields."""
    from .panels import View2D, VisualAttachment

    stock = {}
    for visual in visuals:
        if isinstance(visual, StockMarkerBatchV1):
            _validate_batch(visual)
            stock[visual.id] = visual
    if not stock:
        return
    exact_views = {}
    for view in views:
        if type(view) is not View2D:
            raise TypeError("stock marker scenes require exact View2D records")
        _id(view.id)
        _id(view.panel_id)
        exact_views[view.id] = view
    for attachment in attachments:
        if type(attachment) is not VisualAttachment:
            raise TypeError("stock marker scenes require exact VisualAttachment records")
        _id(attachment.visual_id)
        if attachment.visual_id in stock:
            _id(attachment.panel_id)
            _id(attachment.view_id)
            assert attachment.view_id is not None
            view = exact_views.get(attachment.view_id)
            validate_stock_marker_view(stock[attachment.visual_id], view, attachment)


def _validated_scene(scene: Scene) -> Scene:
    from gsp.scene import Scene

    if type(scene) is not Scene:
        raise TypeError("stock marker operations require exact Scene")
    # Re-run relationship/attachment validation even for restored frozen objects.
    return replace(scene)


def stock_marker_required_capabilities(scene: Scene) -> tuple[str, ...]:
    scene = _validated_scene(scene)
    profiles = {
        visual.style.profile for visual in scene.visuals if type(visual) is StockMarkerBatchV1
    }
    return tuple(cap for profile, cap in _CAPABILITIES if profile in profiles) + (
        ("scene.paint_order_2d.v1",) if profiles else ()
    )


def negotiate_stock_marker_capabilities(scene: Scene, available: Any) -> tuple[str, ...]:
    needed = stock_marker_required_capabilities(scene)
    if (
        type(available) is not tuple
        and type(available) is not list
        and type(available) is not set
        and type(available) is not frozenset
    ):
        raise TypeError("available capabilities require a plain container of strings")
    if any(type(value) is not str for value in available):
        raise TypeError("capabilities require plain strings")
    return tuple(
        f"stock_marker_unsupported: backend lacks {cap}" for cap in needed if cap not in available
    )


def prepare_stock_marker_replacement(scene: Scene, visual: StockMarkerBatchV1) -> Scene:
    _validate_batch(visual)
    _validated_scene(scene)
    from gsp.scene import _require_explicit_mutation_layout

    _require_explicit_mutation_layout(scene)
    existing = next((item for item in scene.visuals if item.id == visual.id), None)
    if type(existing) is not StockMarkerBatchV1:
        raise ValueError(
            "stock marker replacement requires an existing exact stock batch of same ID"
        )
    _validate_batch(existing)
    if visual.revision <= existing.revision:
        raise ValueError("stock marker replacement requires a strictly greater revision")
    return replace(
        scene, visuals=tuple(visual if item.id == visual.id else item for item in scene.visuals)
    )
