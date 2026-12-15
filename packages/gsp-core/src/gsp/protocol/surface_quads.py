"""GSP-VIS-024: atomic opaque planar surface quads and authored boundary rings."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import KW_ONLY, dataclass, fields, replace
import math
import re
from typing import Any, TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from .ids import validate_id
from .ownership import freeze_array_fields
from .visuals import CoordinateSpace, DepthMode, FaceCulling, MeshShading, StrokeJoin

if TYPE_CHECKING:
    from gsp.scene import Scene


SURFACE_QUAD_CAPABILITY = "surfacequadvisual.opaque.planar.v1"
SURFACE_QUAD_QUERY_CAPABILITY = "query.surfacequad.v1"
SURFACE_QUAD_MAX_COUNT = 65536
SURFACE_QUAD_MAX_ID = 2**63 - 1
SURFACE_QUAD_SCHEMA = "gsp.surface_quad.v1"


def _real(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} requires a finite real number")
    try:
        result = float(value)
    except (ValueError, OverflowError):
        raise ValueError(f"{name} exceeds float64 representation") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} requires a finite real number")
    return result


def _integer(value: Any, name: str, upper: int = SURFACE_QUAD_MAX_ID) -> int:
    if type(value) is not int or not 0 <= value <= upper:
        raise ValueError(f"{name} requires a plain integer in [0, {upper}]")
    return value


def _array(value: Any, name: str, dtype: Any, shape: tuple[int, ...]) -> None:
    if type(value) is not np.ndarray or value.dtype != np.dtype(dtype):
        raise TypeError(f"{name} requires an exact {np.dtype(dtype)} numpy array")
    if value.shape != shape:
        raise ValueError(f"{name} requires shape {shape}")
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must be finite")


def validate_surface_quad_geometry(positions: npt.NDArray[np.float64]) -> None:
    """Strict float64 source validity, independent of a native rebasing tolerance."""
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        edges = np.roll(positions, -1, axis=1) - positions
        scale = np.max(np.abs(edges), axis=(1, 2))
        if np.any(~np.isfinite(edges)) or np.any(~np.isfinite(scale)) or np.any(scale <= 0):
            raise ValueError("surface quad edges require finite positive stable scale")
        edges = edges / scale[:, None, None]
        for first in range(4):
            for second in range(first + 1, 4):
                if np.any(np.all(positions[:, first] == positions[:, second], axis=1)):
                    raise ValueError("surface quad corners must be distinct")
        crosses = np.cross(edges, np.roll(edges, -1, axis=1))
        normal = crosses[:, 0]
        normal_scale = np.max(np.abs(normal), axis=1)
        if np.any(normal_scale <= 0) or not np.all(np.isfinite(normal_scale)):
            raise ValueError("surface quad has degenerate or unstable corners")
        normal = normal / normal_scale[:, None]
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        alignment = np.einsum("nkj,nj->nk", crosses, normal)
        if not np.all(np.isfinite(alignment)) or np.any(alignment <= 0):
            raise ValueError("surface quad must be cyclic, strictly convex and noncrossed")
        distance = np.abs(np.einsum("nj,nj->n", -edges[:, 3], normal))
        if not np.all(np.isfinite(distance)) or np.any(distance > 64 * np.finfo(np.float64).eps):
            raise ValueError("surface quad is nonplanar or arithmetically unstable")


@dataclass(frozen=True, slots=True, eq=False)
class SurfaceQuadVisual:
    """One revision owns each ordered face, full ring, style and source polygon ID."""

    id: str
    positions: npt.NDArray[np.float64]
    fill_rgba8: npt.NDArray[np.uint8]
    edge_rgba8: npt.NDArray[np.uint8]
    widths_px: npt.NDArray[np.float64]
    polygon_ids: tuple[int, ...]
    _: KW_ONLY
    join: StrokeJoin = StrokeJoin.MITER
    miter_limit: float = 4.0
    revision: int = 0
    order: float = 0.0

    def __post_init__(self) -> None:
        validate_id(self.id)
        if type(self.positions) is not np.ndarray or self.positions.ndim != 3:
            raise TypeError("positions requires a float64 array shaped (N, 4, 3)")
        count = self.positions.shape[0]
        if not 1 <= count <= SURFACE_QUAD_MAX_COUNT:
            raise ValueError("surface quad count must be in [1, 65536]")
        _array(self.positions, "positions", np.float64, (count, 4, 3))
        _array(self.fill_rgba8, "fill_rgba8", np.uint8, (count, 4))
        _array(self.edge_rgba8, "edge_rgba8", np.uint8, (count, 4))
        _array(self.widths_px, "widths_px", np.float64, (count,))
        if np.any(self.fill_rgba8[:, 3] != 255):
            raise ValueError("surface quad fills must be opaque")
        if np.any((self.edge_rgba8[:, 3] != 0) & (self.edge_rgba8[:, 3] != 255)):
            raise ValueError("surface quad edge alpha must be zero or 255")
        if np.any(self.widths_px < 0):
            raise ValueError("surface quad widths must be nonnegative logical pixels")
        if type(self.polygon_ids) not in (tuple, list) or len(self.polygon_ids) != count:
            raise ValueError("polygon_ids requires one source ordinal per quad")
        ids = tuple(_integer(value, "polygon_id") for value in self.polygon_ids)
        if len(set(ids)) != count:
            raise ValueError("polygon_ids must be unique")
        object.__setattr__(self, "polygon_ids", ids)
        if type(self.join) is not StrokeJoin:
            raise TypeError("surface quad join requires a StrokeJoin member")
        miter = _real(self.miter_limit, "miter_limit")
        if not 1 <= miter <= 64:
            raise ValueError("miter_limit must be in [1, 64] half-widths")
        object.__setattr__(self, "miter_limit", miter)
        object.__setattr__(self, "order", _real(self.order, "order"))
        _integer(self.revision, "revision")
        validate_surface_quad_geometry(self.positions)
        freeze_array_fields(self)

    def __eq__(self, other: object) -> bool:
        if type(other) is not SurfaceQuadVisual:
            return NotImplemented
        for field in fields(self):
            left, right = getattr(self, field.name), getattr(other, field.name)
            if isinstance(left, np.ndarray):
                if not np.array_equal(left, right):
                    return False
            elif left != right:
                return False
        return True

    @property
    def coordinate_space(self) -> CoordinateSpace:
        return CoordinateSpace.DATA

    @property
    def transform(self) -> None:
        return None

    @property
    def shading(self) -> MeshShading:
        return MeshShading.UNLIT_RGBA

    @property
    def face_culling(self) -> FaceCulling:
        return FaceCulling.NONE

    @property
    def depth_test(self) -> DepthMode:
        return DepthMode.ENABLED

    @property
    def depth_write(self) -> DepthMode:
        return DepthMode.ENABLED

    def to_dict(self) -> dict[str, Any]:
        """Strict debug JSON; decimal ID/revision strings survive browser transport."""
        return dict(
            schema=SURFACE_QUAD_SCHEMA,
            id=self.id,
            positions=self.positions.tolist(),
            fill_rgba8=self.fill_rgba8.tolist(),
            edge_rgba8=self.edge_rgba8.tolist(),
            widths_px=self.widths_px.tolist(),
            polygon_ids=[str(value) for value in self.polygon_ids],
            join=self.join.value,
            miter_limit=self.miter_limit,
            revision=str(self.revision),
            order=self.order,
        )

    @classmethod
    def from_dict(cls, data: Any) -> SurfaceQuadVisual:
        names = {field.name for field in fields(cls)} | {"schema"}
        if type(data) is not dict or set(data) != names:
            raise ValueError("surface quad record requires exactly its versioned fields")
        if type(data["schema"]) is not str or data["schema"] != SURFACE_QUAD_SCHEMA:
            raise ValueError("unsupported surface quad schema")
        positions = _sequence(data["positions"], "positions", SURFACE_QUAD_MAX_COUNT)
        count = len(positions)
        if not count:
            raise ValueError("surface quad count must be positive")
        for quad in positions:
            for point in _sequence(quad, "quad", 4, exact=4):
                for value in _sequence(point, "point", 3, exact=3):
                    _real(value, "position")
        colors = {}
        for name in ("fill_rgba8", "edge_rgba8"):
            colors[name] = _sequence(data[name], name, count, exact=count)
            for row in colors[name]:
                for value in _sequence(row, name, 4, exact=4):
                    _integer(value, name, 255)
        widths = _sequence(data["widths_px"], "widths_px", count, exact=count)
        for value in widths:
            _real(value, "width")
        ids = _sequence(data["polygon_ids"], "polygon_ids", count, exact=count)
        if type(data["join"]) is not str:
            raise ValueError("surface quad join must be a plain string")
        return cls(
            data["id"],
            np.array(positions, dtype=np.float64),
            np.array(colors["fill_rgba8"], dtype=np.uint8),
            np.array(colors["edge_rgba8"], dtype=np.uint8),
            np.array(widths, dtype=np.float64),
            tuple(_decimal(value) for value in ids),
            join=StrokeJoin(data["join"]),
            miter_limit=data["miter_limit"],
            revision=_decimal(data["revision"]),
            order=data["order"],
        )


def _sequence(
    value: Any, name: str, maximum: int, *, exact: int | None = None
) -> tuple[Any, ...] | list[Any]:
    if (
        (type(value) is not tuple and type(value) is not list)
        or len(value) > maximum
        or (exact is not None and len(value) != exact)
    ):
        raise ValueError(f"{name} requires a bounded sequence of the expected shape")
    return value


def _decimal(value: Any) -> int:
    if type(value) is not str or re.fullmatch(r"0|[1-9][0-9]{0,18}", value) is None:
        raise ValueError("surface quad IDs/revisions require canonical decimal strings")
    return _integer(int(value), "ID/revision")


def surface_quad_required_capabilities(scene: Scene) -> tuple[str, ...]:
    return (
        (SURFACE_QUAD_CAPABILITY,)
        if any(isinstance(v, SurfaceQuadVisual) for v in scene.visuals)
        else ()
    )


def negotiate_surface_quad_capabilities(
    scene: Scene, advertised: Iterable[str], *, query: bool = False
) -> tuple[str, ...]:
    needed = surface_quad_required_capabilities(scene)
    have = set(advertised)
    missing = tuple(
        f"surface_quad_unsupported: backend lacks {cap}" for cap in needed if cap not in have
    )
    if needed and query:
        missing += (f"surface_quad_query_unsupported: {SURFACE_QUAD_QUERY_CAPABILITY} is disabled",)
    return missing


def prepare_surface_quad_replacement(scene: Scene, visual: SurfaceQuadVisual) -> Scene:
    """Validate complete geometry/style/provenance replacement before backend writes."""
    from gsp.retained import same_value
    from gsp.scene import Scene

    if type(scene) is not Scene or type(visual) is not SurfaceQuadVisual:
        raise TypeError("surface quad replacement requires a Scene and SurfaceQuadVisual")
    from gsp.scene import _require_explicit_mutation_layout

    _require_explicit_mutation_layout(scene)
    existing = next((value for value in scene.visuals if value.id == visual.id), None)
    if type(existing) is not SurfaceQuadVisual:
        raise ValueError("surface quad replacement requires an existing matching visual ID")
    unchanged = all(
        same_value(getattr(existing, field.name), getattr(visual, field.name))
        for field in fields(visual)
        if field.name != "revision"
    )
    if visual.revision < existing.revision or (
        not unchanged and visual.revision <= existing.revision
    ):
        raise ValueError("changed surface quad content requires a strictly newer revision")
    if unchanged and visual.revision == existing.revision:
        return scene
    return replace(
        scene, visuals=tuple(visual if value.id == visual.id else value for value in scene.visuals)
    )
