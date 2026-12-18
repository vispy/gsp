"""First-slice protocol visual models."""

from __future__ import annotations

from gsp.zoom_scale import ZoomScale

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, cast

import numpy as np
import numpy.typing as npt

from .dashes import StrokeDash, validate_optional_stroke_dash
from .color import (
    ScalarColorDomain,
    ScalarColorEncoding,
    ScalarColorSlot,
    validate_scalar_encoding_shape,
    validate_scalar_validity,
)
from .ids import validate_id
from .infinite_lines import InfiniteLineSpec
from .marker_symbol import MarkerSymbol
from .mixed_coordinates import CoordinateMapping2D, validate_mixed_visual
from .ownership import freeze_array_fields
from .path_paint import PathCoverage, PathPaintOperation, validate_path_paint
from .text_box import TextArrow, TextBox, validate_text_decoration
from .text_markup import TextMarkup, markup_field
from .transforms import VisualTransformBinding


class CoordinateSpace(str, Enum):
    """Coordinate space for first-slice visual placement."""

    NDC = "ndc"
    DATA = "data"
    # GSP-SCENE-023: plot-rectangle fraction of the attached View2D ((0, 0) bottom-left,
    # (1, 1) top-right); fixed relative to the plot under navigation and resize.
    # 2D TextVisual only.
    AXES = "axes"


class ImageInterpolation(str, Enum):
    """Image sampling mode."""

    NEAREST = "nearest"
    LINEAR = "linear"
    # GSP-VIS-021: Agg-style Hanning resampling of the RGBA image (Matplotlib 'hanning'
    # at the rgba stage); advertised as imagevisual.interpolation.hanning.v1.
    HANNING = "hanning"


class ImageOrigin(str, Enum):
    """Array row origin for image display."""

    UPPER = "upper"
    LOWER = "lower"


class ImageColormap(str, Enum):
    """Conservative v1 scalar-image colormap vocabulary."""

    GRAY = "gray"


class MarkerShape(str, Enum):
    """Conservative v1 marker shape vocabulary."""

    DISC = "disc"
    SQUARE = "square"
    TRIANGLE = "triangle"
    DIAMOND = "diamond"
    THIN_DIAMOND = "thin_diamond"
    CROSS = "cross"


class StrokeCap(str, Enum):
    """Conservative v1 screen-stroked segment cap vocabulary."""

    BUTT = "butt"
    ROUND = "round"
    SQUARE = "square"


class StrokeJoin(str, Enum):
    """Conservative v1 screen-stroked path join vocabulary."""

    MITER = "miter"
    ROUND = "round"
    BEVEL = "bevel"


class VectorAnchor(str, Enum):
    """Placement of a vector anchor relative to its resolved endpoints."""

    TAIL = "tail"
    CENTER = "center"
    HEAD = "head"


class VectorCap(str, Enum):
    """Visual-wide vector endpoint cap vocabulary."""

    NONE = "none"
    BUTT = "butt"
    ROUND = "round"
    TRIANGLE_IN = "triangle_in"
    TRIANGLE_OUT = "triangle_out"
    SQUARE = "square"


class PrimitiveTopology(str, Enum):
    """Bounded generic geometry topology vocabulary."""

    POINT_LIST = "point_list"
    LINE_LIST = "line_list"
    LINE_STRIP = "line_strip"
    TRIANGLE_LIST = "triangle_list"
    TRIANGLE_STRIP = "triangle_strip"


class FontRole(str, Enum):
    """Generic backend-resolved text font role."""

    DEFAULT = "default"
    SANS = "sans"
    SERIF = "serif"
    MONOSPACE = "monospace"


class TextAnchorX(str, Enum):
    """Horizontal text layout-box anchor."""

    LEFT = "left"
    CENTER = "center"
    RIGHT = "right"


class TextAnchorY(str, Enum):
    """Vertical text layout-box anchor."""

    BASELINE = "baseline"
    TOP = "top"
    CENTER = "center"
    BOTTOM = "bottom"


class MeshColorMode(str, Enum):
    """Association between mesh colors and geometry."""

    UNIFORM = "uniform"
    FACE = "face"
    VERTEX = "vertex"


class MeshNormalMode(str, Enum):
    """Association between optional mesh normals and geometry."""

    NONE = "none"
    FACE = "face"
    VERTEX = "vertex"


class MeshNormalGeneration(str, Enum):
    """Explicit deterministic mesh normal generation policies."""

    NONE = "none"
    FACE_FLAT = "face_flat"


class SphereShading(str, Enum):
    """Versioned opt-in sphere material semantics; legacy preserves v1 rendering."""

    LEGACY = "legacy"
    UNLIT_RGBA = "unlit_rgba"
    LAMBERT = "lambert"


class MeshShading(str, Enum):
    """Mesh shading semantics."""

    UNLIT_RGBA = "unlit_rgba"
    FLAT_LAMBERT = "flat_lambert"
    TEXTURE2D_UNLIT = "texture2d_unlit"


class MeshUVMode(str, Enum):
    """Association between mesh UVs and geometry."""

    NONE = "none"
    VERTEX = "vertex"


class TextureFilter(str, Enum):
    """Texture sampling filter owned by a textured mesh field slot."""

    NEAREST = "nearest"
    LINEAR = "linear"


class FaceCulling(str, Enum):
    """Conservative mesh face culling policy."""

    NONE = "none"
    BACK = "back"
    FRONT = "front"


class DepthMode(str, Enum):
    """Conservative mesh depth test/write policy."""

    AUTO = "auto"
    DISABLED = "disabled"
    ENABLED = "enabled"


class OpacityPolicy(str, Enum):
    """Mesh opacity policy."""

    ORDINARY_ALPHA = "ordinary_alpha"


FloatArray = npt.NDArray[np.float32] | npt.NDArray[np.float64]
ColorArray = npt.NDArray[np.uint8] | npt.NDArray[np.float32] | npt.NDArray[np.float64]
ImageArray = npt.NDArray[np.uint8] | npt.NDArray[np.float32] | npt.NDArray[np.float64]
IndexArray = npt.NDArray[np.integer]
MarkerShapeTuple = tuple[MarkerShape, ...]
TextAnchorXTuple = tuple[TextAnchorX, ...]
TextAnchorYTuple = tuple[TextAnchorY, ...]

MESH_MATERIAL_UNLIT_RGBA_CAPABILITY = "meshvisual.material.unlit_rgba.v1"
MESH_MATERIAL_FLAT_LAMBERT_CAPABILITY = "meshvisual.material.flat_lambert.v1"
TEXTURE2D_RGBA8_CAPABILITY = "texture2d.rgba8.v1"
MESH_UV_VERTEX2D_CAPABILITY = "meshvisual.uv.vertex2d.v1"
MESH_MATERIAL_TEXTURE2D_UNLIT_CAPABILITY = "meshvisual.material.texture2d_unlit.v1"
MESH_TEXTURE_FILTER_LINEAR_CAPABILITY = "meshvisual.texture_filter.linear.v1"
PIXEL_VISUAL_CAPABILITY = "pixelvisual.v1"
PIXEL_VISUAL_POSITIONS3D_DATA_VIEW3D_CAPABILITY = "pixelvisual.positions3d.data.view3d.v1"
PIXEL_VISUAL_EXACT_LOGICAL_SIZE_CAPABILITY = "pixelvisual.exact_logical_size.v1"
SPHERE_VISUAL_CAPABILITY = "spherevisual.v1"
SPHERE_VISUAL_SHADING_UNLIT_RGBA_CAPABILITY = "spherevisual.shading.unlit_rgba.v1"
SPHERE_VISUAL_SHADING_LAMBERT_CAPABILITY = "spherevisual.shading.lambert.v1"
SPHERE_VISUAL_ANALYTIC_SURFACE_DEPTH_CAPABILITY = "spherevisual.analytic_surface_depth.v1"
VECTOR_VISUAL_STRAIGHT_CAPABILITY = "vectorvisual.straight.v1"
VECTOR_VISUAL_POSITIONS3D_DATA_VIEW3D_CAPABILITY = "vectorvisual.positions3d.data.view3d.v1"
VECTOR_VISUAL_TRIANGLE_HEAD_CAPABILITY = "vectorvisual.triangle_head.v1"
PRIMITIVE_VISUAL_CAPABILITY = "primitivevisual.v1"
PRIMITIVE_VISUAL_INDEXED_CAPABILITY = "primitivevisual.indexed.v1"
PRIMITIVE_VISUAL_SCALAR_COLOR_CAPABILITY = "primitivevisual.scalar_color.v1"
PRIMITIVE_VISUAL_PIXEL_OFFSET_CAPABILITY = "primitivevisual.pixel_offset.v1"
PRIMITIVE_VISUAL_POINT_LIST_CAPABILITY = "primitivevisual.point_list"
PRIMITIVE_VISUAL_LINE_LIST_CAPABILITY = "primitivevisual.line_list"
PRIMITIVE_VISUAL_LINE_STRIP_CAPABILITY = "primitivevisual.line_strip"
PRIMITIVE_VISUAL_TRIANGLE_LIST_CAPABILITY = "primitivevisual.triangle_list"
PRIMITIVE_VISUAL_TRIANGLE_STRIP_CAPABILITY = "primitivevisual.triangle_strip"
TEXT_VISUAL_BILLBOARD3D_CAPABILITY = "textvisual.billboard3d.v1"
TEXT_VISUAL_BILLBOARD3D_DEPTH_OCCLUSION_CAPABILITY = "textvisual.billboard3d.depth_occlusion.v1"
TEXT_VISUAL_PIXEL_OFFSET_CAPABILITY = "textvisual.pixel_offset.v1"
SEGMENT_VISUAL_PIXEL_OFFSET_CAPABILITY = "segmentvisual.pixel_offset.v1"
IMAGE_VISUAL_HANNING_CAPABILITY = "imagevisual.interpolation.hanning.v1"
PRIMITIVE_VISUAL_TOPOLOGY_CAPABILITIES: Mapping[PrimitiveTopology, str] = {
    PrimitiveTopology.POINT_LIST: PRIMITIVE_VISUAL_POINT_LIST_CAPABILITY,
    PrimitiveTopology.LINE_LIST: PRIMITIVE_VISUAL_LINE_LIST_CAPABILITY,
    PrimitiveTopology.LINE_STRIP: PRIMITIVE_VISUAL_LINE_STRIP_CAPABILITY,
    PrimitiveTopology.TRIANGLE_LIST: PRIMITIVE_VISUAL_TRIANGLE_LIST_CAPABILITY,
    PrimitiveTopology.TRIANGLE_STRIP: PRIMITIVE_VISUAL_TRIANGLE_STRIP_CAPABILITY,
}
MESH_NORMALS_FACE3D_CAPABILITY = "meshvisual.normals.face3d.v1"
MESH_NORMAL_GENERATION_FACE_FLAT_CAPABILITY = "meshvisual.normal_generation.face_flat.v1"


def _validate_source_indices(indices: npt.NDArray[np.int64] | None, count: int) -> None:
    if indices is None:
        return
    if (
        np.ma.isMaskedArray(indices)
        or not isinstance(indices, np.ndarray)
        or indices.dtype != np.int64
    ):
        raise TypeError("source_indices must be an int64 array")
    if indices.shape != (count,) or np.any(indices < 0):
        raise ValueError("source_indices must contain one nonnegative index per position")


@dataclass(frozen=True, slots=True)
class PointVisual:
    """Semantic point visual model for the protocol reference slice.

    ``sizes`` are rendered screen-pixel diameters, not backend marker-area units.
    """

    id: str
    positions: FloatArray
    colors: ColorArray | None = None
    sizes: FloatArray | float = 1.0
    coordinate_space: CoordinateSpace = CoordinateSpace.NDC
    color_encoding: ScalarColorEncoding | None = None
    transform: VisualTransformBinding | None = None
    zoom_scale: ZoomScale = field(default_factory=ZoomScale, kw_only=True)

    # Additive accumulates source RGB weighted by alpha over the destination.
    blend: Literal["source_over", "additive"] = field(default="source_over", kw_only=True)

    # Original artist row of each submitted item. Omit for an identity mapping.
    source_indices: npt.NDArray[np.int64] | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.zoom_scale, ZoomScale):
            raise TypeError("zoom_scale must be ZoomScale")
        validate_id(self.id)
        _validate_visual_transform(self.transform)
        if self.positions.ndim != 2 or self.positions.shape[1] not in (2, 3):
            raise ValueError("positions must have shape (N, 2) or (N, 3)")
        if self.positions.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError("positions must be float32 or float64")
        if not np.all(np.isfinite(self.positions)):
            raise ValueError("positions must be finite")
        if self.blend not in ("source_over", "additive"):
            raise ValueError("point blend must be 'source_over' or 'additive'")
        point_count = self.positions.shape[0]
        _validate_source_indices(self.source_indices, point_count)

        if isinstance(self.sizes, np.ndarray):
            if self.sizes.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
                raise TypeError("sizes must be float32 or float64")
            if self.sizes.ndim > 1:
                raise ValueError("sizes must be scalar or shape (N,)")
            if self.sizes.shape[0] != point_count:
                raise ValueError("sizes length must match positions")
            if not np.all(np.isfinite(self.sizes)):
                raise ValueError("sizes must be finite")
            if np.any(self.sizes < 0):
                raise ValueError("sizes must be non-negative")
        else:
            if not np.isfinite(self.sizes):
                raise ValueError("sizes must be finite")
            if self.sizes < 0:
                raise ValueError("sizes must be non-negative")

        _validate_color_or_scalar_encoding(
            self.colors,
            self.color_encoding,
            color_shape=(point_count, 4),
            scalar_shape=(point_count,),
            slot=ScalarColorSlot.COLOR,
            domain=ScalarColorDomain.ITEM,
            field_name="colors",
        )
        freeze_array_fields(self)


@dataclass(frozen=True, slots=True)
class PixelVisual:
    """Screen-aligned square pixels with logical-pixel widths."""

    id: str
    positions: FloatArray
    colors: ColorArray
    pixel_size_px: FloatArray | float = 1.0
    coordinate_space: CoordinateSpace = CoordinateSpace.DATA
    transform: VisualTransformBinding | None = None

    def __post_init__(self) -> None:
        validate_id(self.id)
        _validate_visual_transform(self.transform)
        item_count = _validate_positions(self.positions)
        _validate_rgba_values(self.colors, item_count, field_name="colors")
        _validate_positive_values(self.pixel_size_px, item_count, field_name="pixel_size_px")
        freeze_array_fields(self)

    def pixel_size_values(self) -> npt.NDArray[np.float32]:
        """Return one logical-pixel width per item."""
        if isinstance(self.pixel_size_px, np.ndarray):
            return np.ascontiguousarray(
                np.asarray(self.pixel_size_px, dtype=np.float32).reshape(-1)
            )
        return np.full(
            (self.positions.shape[0],),
            float(self.pixel_size_px),
            dtype=np.float32,
        )


@dataclass(frozen=True, slots=True)
class SphereVisual:
    """Analytic DATA-space spheres with radii expressed in data units."""

    id: str
    positions: FloatArray
    radii: FloatArray | float
    colors: ColorArray
    coordinate_space: CoordinateSpace = CoordinateSpace.DATA
    shading: SphereShading = SphereShading.LEGACY

    def __post_init__(self) -> None:
        if not isinstance(self.shading, SphereShading):
            raise TypeError("shading must be a SphereShading")
        validate_id(self.id)
        item_count = _validate_positions(self.positions)
        if self.positions.shape[1] != 3:
            raise ValueError("SphereVisual positions must have shape (N, 3)")
        if self.coordinate_space is not CoordinateSpace.DATA:
            raise ValueError("SphereVisual requires CoordinateSpace.DATA")
        _validate_positive_values(self.radii, item_count, field_name="radii")
        _validate_rgba_values(self.colors, item_count, field_name="colors")
        freeze_array_fields(self)

    def radius_values(self) -> npt.NDArray[np.float32]:
        """Return one DATA-space radius per sphere."""
        if isinstance(self.radii, np.ndarray):
            return np.ascontiguousarray(np.asarray(self.radii, dtype=np.float32).reshape(-1))
        return np.full((self.positions.shape[0],), float(self.radii), dtype=np.float32)


@dataclass(frozen=True, slots=True)
class VectorVisual:
    """Straight semantic vectors with DATA- or NDC-space displacements."""

    id: str
    positions: FloatArray
    vectors: FloatArray
    colors: ColorArray
    widths_px: FloatArray | float = 1.0
    scale: float = 1.0
    anchor: VectorAnchor = VectorAnchor.TAIL
    start_cap: VectorCap = VectorCap.BUTT
    end_cap: VectorCap = VectorCap.TRIANGLE_OUT
    coordinate_space: CoordinateSpace = CoordinateSpace.DATA
    transform: VisualTransformBinding | None = None

    def __post_init__(self) -> None:
        validate_id(self.id)
        _validate_visual_transform(self.transform)
        item_count = _validate_positions(self.positions)
        if self.vectors.shape != self.positions.shape:
            raise ValueError("vectors must have the same shape as positions")
        if self.vectors.dtype not in (
            np.dtype(np.float32),
            np.dtype(np.float64),
        ):
            raise TypeError("vectors must be float32 or float64")
        if not np.all(np.isfinite(self.vectors)):
            raise ValueError("vectors must be finite")
        if np.any(np.linalg.norm(self.vectors, axis=1) == 0):
            raise ValueError("vectors must be nonzero per item")
        _validate_rgba_values(self.colors, item_count, field_name="colors")
        _validate_positive_values(self.widths_px, item_count, field_name="widths_px")
        if not np.isfinite(self.scale):
            raise ValueError("scale must be finite")
        if self.scale <= 0:
            raise ValueError("scale must be strictly positive")
        if not isinstance(self.anchor, VectorAnchor):
            raise TypeError("anchor must be a VectorAnchor")
        if not isinstance(self.start_cap, VectorCap):
            raise TypeError("start_cap must be a VectorCap")
        if not isinstance(self.end_cap, VectorCap):
            raise TypeError("end_cap must be a VectorCap")
        freeze_array_fields(self)

    def width_values(self) -> npt.NDArray[np.float32]:
        """Return one logical-pixel stroke width per vector item."""
        if isinstance(self.widths_px, np.ndarray):
            return np.ascontiguousarray(np.asarray(self.widths_px, dtype=np.float32).reshape(-1))
        return np.full((self.positions.shape[0],), float(self.widths_px), dtype=np.float32)

    def endpoint_values(
        self,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Resolve semantic tail/head endpoints before backend lowering."""
        anchors = np.asarray(self.positions, dtype=np.float64)
        displacements = np.asarray(self.vectors, dtype=np.float64) * float(self.scale)
        if self.anchor is VectorAnchor.TAIL:
            tails = anchors
            heads = anchors + displacements
        elif self.anchor is VectorAnchor.CENTER:
            tails = anchors - 0.5 * displacements
            heads = anchors + 0.5 * displacements
        else:
            tails = anchors - displacements
            heads = anchors
        return (
            np.ascontiguousarray(tails),
            np.ascontiguousarray(heads),
        )


@dataclass(frozen=True, slots=True)
class PrimitiveVisual:
    """Bounded point, line, or triangle geometry without backend draw state.

    A 2D triangle list or strip may replace direct colors with a scalar
    encoding. Each public vertex has a value before optional indexing.

    ``offsets_px`` places each vertex at its resolved DATA anchor plus a display-plane
    logical-pixel offset (+x right, +y up) that does not scale with navigation
    (``primitivevisual.pixel_offset.v1``). Version 1 takes an unindexed 2D triangle list
    with one anchor and one direct color per triangle; triangles paint in source order.
    """

    id: str
    topology: PrimitiveTopology
    positions: FloatArray
    colors: ColorArray | None = None
    indices: IndexArray | None = None
    coordinate_space: CoordinateSpace = CoordinateSpace.DATA
    transform: VisualTransformBinding | None = None
    color_encoding: ScalarColorEncoding | None = None
    coordinate_mapping: CoordinateMapping2D | None = None
    offsets_px: FloatArray | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        validate_id(self.id)
        _validate_visual_transform(self.transform)
        vertex_count = _validate_positions(self.positions)
        if self.color_encoding is None:
            if self.colors is None:
                raise ValueError("PrimitiveVisual requires colors or color_encoding")
            _validate_rgba_values(self.colors, vertex_count, field_name="colors")
        else:
            if self.colors is not None:
                raise ValueError("colors and color_encoding are mutually exclusive")
            if not isinstance(self.color_encoding, ScalarColorEncoding):
                raise TypeError("color_encoding must be a ScalarColorEncoding")
            if self.color_encoding.domain is not ScalarColorDomain.VERTEX:
                raise ValueError("primitive scalar encoding domain must be vertex")
            validate_scalar_encoding_shape(
                self.color_encoding,
                slot=ScalarColorSlot.COLOR,
                shape=(vertex_count,),
                domain=ScalarColorDomain.VERTEX,
            )
            if self.positions.shape[1] != 2 or self.topology not in (
                PrimitiveTopology.TRIANGLE_LIST,
                PrimitiveTopology.TRIANGLE_STRIP,
            ):
                raise ValueError("primitivevisual.scalar_color.v1 requires 2D triangles")
        if not isinstance(self.topology, PrimitiveTopology):
            raise TypeError(
                "primitivevisual_invalid_topology: topology must be a PrimitiveTopology"
            )
        element_count = vertex_count
        if self.indices is not None:
            if self.indices.ndim != 1:
                raise ValueError("primitivevisual_invalid_indices_shape: indices must be flat")
            if np.issubdtype(self.indices.dtype, np.floating) and not np.all(
                np.isfinite(self.indices)
            ):
                raise ValueError("primitivevisual_nonfinite_index: indices must be finite")
            if not np.issubdtype(self.indices.dtype, np.integer) or np.issubdtype(
                self.indices.dtype, np.bool_
            ):
                raise TypeError("primitivevisual_noninteger_index: indices must have integer dtype")
            if np.any(self.indices < 0):
                raise ValueError("primitivevisual_negative_index: indices must be non-negative")
            if np.any(self.indices >= vertex_count):
                raise ValueError(
                    "primitivevisual_index_out_of_range: indices must reference positions"
                )
            element_count = int(self.indices.shape[0])
        self._validate_cardinality(element_count)
        if self.color_encoding is not None and self.color_encoding.source_cell_ids is not None:
            if (
                self.topology is not PrimitiveTopology.TRIANGLE_LIST
                or len(self.color_encoding.source_cell_ids) != element_count // 3
            ):
                raise ValueError("one source cell ID is required per triangle-list triangle")
        validate_mixed_visual(self)
        if self.offsets_px is not None:
            _validate_primitive_offsets(self, self.offsets_px)
        freeze_array_fields(self)

    def _validate_cardinality(self, count: int) -> None:
        valid = {
            PrimitiveTopology.POINT_LIST: count >= 1,
            PrimitiveTopology.LINE_LIST: count >= 2 and count % 2 == 0,
            PrimitiveTopology.LINE_STRIP: count >= 2,
            PrimitiveTopology.TRIANGLE_LIST: count >= 3 and count % 3 == 0,
            PrimitiveTopology.TRIANGLE_STRIP: count >= 3,
        }[self.topology]
        if not valid:
            raise ValueError(
                "primitivevisual_invalid_cardinality: "
                f"{self.topology.value} received {count} vertices after indexing"
            )

    def index_values(self) -> npt.NDArray[np.uint32] | None:
        """Return contiguous public vertex indices for backend lowering."""
        if self.indices is None:
            return None
        return np.ascontiguousarray(self.indices, dtype=np.uint32)

    def resolved_vertex_indices(self) -> npt.NDArray[np.intp]:
        """Return the effective public vertex order after optional indexing."""
        if self.indices is None:
            return np.arange(self.positions.shape[0], dtype=np.intp)
        return np.ascontiguousarray(self.indices, dtype=np.intp)


@dataclass(frozen=True, slots=True)
class MarkerVisual:
    """Semantic shaped marker visual model.

    ``sizes`` are rendered screen-pixel diameters. ``angle`` values are radians.
    """

    id: str
    positions: FloatArray
    shape: MarkerShape | MarkerShapeTuple | MarkerSymbol
    fill_colors: ColorArray | None = None
    sizes: FloatArray | float = 1.0
    angle: FloatArray | float = 0.0
    stroke_color: ColorArray = field(
        default_factory=lambda: np.array([0, 0, 0, 255], dtype=np.uint8)
    )
    stroke_width: float = 0.0
    coordinate_space: CoordinateSpace = CoordinateSpace.NDC
    fill_color_encoding: ScalarColorEncoding | None = None
    transform: VisualTransformBinding | None = None
    zoom_scale: ZoomScale = field(default_factory=ZoomScale, kw_only=True)

    # Original artist row of each submitted item. Omit for an identity mapping.
    source_indices: npt.NDArray[np.int64] | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.zoom_scale, ZoomScale):
            raise TypeError("zoom_scale must be ZoomScale")
        validate_id(self.id)
        _validate_visual_transform(self.transform)
        point_count = _validate_positions(self.positions)
        _validate_source_indices(self.source_indices, point_count)
        if isinstance(self.shape, MarkerSymbol):
            if (
                self.coordinate_space is not CoordinateSpace.DATA
                or self.positions.shape[1] != 2
                or self.transform is not None
                or self.fill_color_encoding is not None
            ):
                raise ValueError("symbol markers require 2D DATA anchors and direct colors")
        else:
            _validate_shapes(self.shape, point_count)
        _validate_sizes(self.sizes, point_count)
        _validate_angles(self.angle, point_count)
        _validate_color_or_scalar_encoding(
            self.fill_colors,
            self.fill_color_encoding,
            color_shape=(point_count, 4),
            scalar_shape=(point_count,),
            slot=ScalarColorSlot.FILL,
            domain=ScalarColorDomain.ITEM,
            field_name="fill_colors",
        )
        _validate_rgba_array(self.stroke_color, shape=(4,), field_name="stroke_color")
        if not np.isfinite(self.stroke_width):
            raise ValueError("stroke_width must be finite")
        if self.stroke_width < 0:
            raise ValueError("stroke_width must be non-negative")
        freeze_array_fields(self)

    @property
    def symbol(self) -> MarkerSymbol | None:
        """The shared vector shape, if present."""
        return self.shape if isinstance(self.shape, MarkerSymbol) else None

    def shape_values(self) -> MarkerShapeTuple:
        """Return one shape per marker."""
        if isinstance(self.shape, MarkerSymbol):
            raise ValueError("symbol markers have no built-in shape values")
        if isinstance(self.shape, MarkerShape):
            return (self.shape,) * int(self.positions.shape[0])
        return self.shape

    def angle_values(self) -> npt.NDArray[np.float32]:
        """Return one angle in radians per marker."""
        if isinstance(self.angle, np.ndarray):
            return np.ascontiguousarray(np.asarray(self.angle, dtype=np.float32).reshape(-1))
        return np.full((self.positions.shape[0],), float(self.angle), dtype=np.float32)


@dataclass(frozen=True, slots=True)
class SegmentVisual:
    """Semantic independent line segment visual model.

    ``widths`` are rendered screen-pixel stroke widths. ``cap`` applies to both ends.

    ``start_offsets_px`` and ``end_offsets_px`` (both or neither) make every segment a
    data-anchored screen-space stroke: its ends are the resolved anchor plus a display-plane
    logical-pixel offset (+x right, +y up) that does not scale with navigation
    (``segmentvisual.pixel_offset.v1``). Version 1 takes one 2D anchor per stroke, so start
    and end positions must be equal, and butt or square caps.
    """

    id: str
    start_positions: FloatArray
    end_positions: FloatArray
    colors: ColorArray
    widths: FloatArray | float
    cap: StrokeCap = StrokeCap.BUTT
    coordinate_space: CoordinateSpace = CoordinateSpace.NDC
    transform: VisualTransformBinding | None = None
    start_offsets_px: FloatArray | None = field(default=None, kw_only=True)
    end_offsets_px: FloatArray | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        validate_id(self.id)
        _validate_visual_transform(self.transform)
        segment_count = _validate_positions(self.start_positions)
        if _validate_positions(self.end_positions) != segment_count:
            raise ValueError("end_positions length must match start_positions")
        if self.end_positions.shape[1] != self.start_positions.shape[1]:
            raise ValueError("end_positions dimensionality must match start_positions")
        _validate_rgba_array(self.colors, shape=(segment_count, 4), field_name="colors")
        _validate_sizes(self.widths, segment_count, field_name="widths")
        if self.start_offsets_px is not None or self.end_offsets_px is not None:
            _validate_segment_offsets(self)
        freeze_array_fields(self)

    def offset_values(self) -> npt.NDArray[np.float64] | None:
        """Return ``(N, 2, 2)`` start/end pixel offsets, or ``None`` for an ordinary segment."""
        if self.start_offsets_px is None or self.end_offsets_px is None:
            return None
        return np.stack([self.start_offsets_px, self.end_offsets_px], axis=1).astype(np.float64)

    def width_values(self) -> npt.NDArray[np.float32]:
        """Return one pixel stroke width per segment."""
        if isinstance(self.widths, np.ndarray):
            return np.ascontiguousarray(np.asarray(self.widths, dtype=np.float32).reshape(-1))
        return np.full((self.start_positions.shape[0],), float(self.widths), dtype=np.float32)


@dataclass(frozen=True, slots=True)
class PathVisual:
    """Semantic open polyline/subpath visual model.

    ``path_lengths`` partitions ordered vertices into open subpaths. ``widths`` are
    rendered screen-pixel stroke widths and are scalar or per subpath. ``colors``
    may be ``None`` only when ``color_encoding`` maps one scalar per subpath through
    a color scale (slot ``color``, domain ``item``). ``dash`` (GSP-VIS-022) dashes
    every subpath with one logical-pixel pattern restarted at each subpath start;
    ``cap`` then applies to both ends of every dash and ``join`` inside dashes.
    ``None`` is solid.
    """

    id: str
    positions: FloatArray
    path_lengths: tuple[int, ...]
    colors: ColorArray | None
    widths: FloatArray | float
    cap: StrokeCap = StrokeCap.BUTT
    join: StrokeJoin = StrokeJoin.MITER
    miter_limit: float = 4.0
    coordinate_space: CoordinateSpace = CoordinateSpace.NDC
    transform: VisualTransformBinding | None = None
    color_encoding: ScalarColorEncoding | None = None
    dash: StrokeDash | None = None
    coordinate_mapping: CoordinateMapping2D | None = None
    coverage: PathCoverage = field(default=PathCoverage.LEGACY, kw_only=True)
    paint_operations: tuple[PathPaintOperation, ...] = field(default=(), kw_only=True)
    paint_revision: int = field(default=0, kw_only=True)
    # Matplotlib AxLine: positions hold the source-view segment (see infinite_lines.py).
    infinite_line: InfiniteLineSpec | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        validate_id(self.id)
        validate_path_paint(self)
        _validate_visual_transform(self.transform)
        validate_optional_stroke_dash("PathVisual dash", self.dash)
        point_count = _validate_positions(self.positions)
        if not self.path_lengths:
            raise ValueError("path_lengths must not be empty")
        if any(length < 2 for length in self.path_lengths):
            raise ValueError("path_lengths entries must be at least 2")
        if sum(self.path_lengths) != point_count:
            raise ValueError("path_lengths sum must match positions length")
        path_count = len(self.path_lengths)
        if self.color_encoding is None:
            if self.colors is None:
                raise ValueError("colors is required when color_encoding is omitted")
            _validate_rgba_array(self.colors, shape=(path_count, 4), field_name="colors")
        else:
            if self.colors is not None:
                raise ValueError("colors and color_encoding are mutually exclusive")
            validate_scalar_encoding_shape(
                self.color_encoding,
                slot=ScalarColorSlot.COLOR,
                shape=(path_count,),
                domain=ScalarColorDomain.ITEM,
            )
        _validate_sizes(self.widths, path_count, field_name="widths")
        if not np.isfinite(self.miter_limit):
            raise ValueError("miter_limit must be finite")
        if self.miter_limit < 0:
            raise ValueError("miter_limit must be non-negative")
        validate_mixed_visual(self)
        if self.infinite_line is not None:
            if type(self.infinite_line) is not InfiniteLineSpec:
                raise TypeError("infinite_line must be an InfiniteLineSpec")
            if self.path_lengths != (2,) or self.coordinate_space is not CoordinateSpace.DATA:
                raise ValueError("an infinite line is one two-point DATA path")
            if (
                self.coordinate_mapping is not None
                or self.color_encoding is not None
                or self.transform is not None
                or self.paint_operations
            ):
                raise ValueError(
                    "an infinite line has no coordinate mapping, color encoding, transform or "
                    "paint operations"
                )
            if not np.all(np.isfinite(np.asarray(self.positions, dtype=np.float64))):
                raise ValueError("infinite line witness positions must be finite")
        freeze_array_fields(self)

    def width_values(self) -> npt.NDArray[np.float32]:
        """Return one pixel stroke width per subpath."""
        if self.coverage is PathCoverage.SINGLE_PAINT_RECTANGLE:
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                values = (
                    np.ascontiguousarray(self.widths, dtype=np.float32)
                    if isinstance(self.widths, np.ndarray)
                    else np.full((len(self.path_lengths),), self.widths, dtype=np.float32)
                )
            if not np.all(np.isfinite(values)) or np.any(values <= 0):
                raise ValueError(
                    "single-paint rectangles lose positive widths at float32 conversion"
                )
            return values
        if isinstance(self.widths, np.ndarray):
            return np.ascontiguousarray(np.asarray(self.widths, dtype=np.float32).reshape(-1))
        return np.full((len(self.path_lengths),), float(self.widths), dtype=np.float32)


@dataclass(frozen=True, slots=True)
class MeshVisual:
    """Semantic inline indexed triangular mesh visual model."""

    id: str
    positions: FloatArray
    faces: IndexArray
    coordinate_space: CoordinateSpace
    color: ColorArray | None = None
    color_mode: MeshColorMode | None = None
    face_color_encoding: ScalarColorEncoding | None = None
    normal_mode: MeshNormalMode | None = None
    normals: FloatArray | None = None
    normal_generation: MeshNormalGeneration = MeshNormalGeneration.NONE
    shading: MeshShading = MeshShading.UNLIT_RGBA
    texture2d_id: str | None = None
    uv_mode: MeshUVMode = MeshUVMode.NONE
    uvs: FloatArray | None = None
    face_culling: FaceCulling = FaceCulling.NONE
    depth_test: DepthMode = DepthMode.AUTO
    depth_write: DepthMode = DepthMode.AUTO
    order: float = 0.0
    opacity_policy: OpacityPolicy = OpacityPolicy.ORDINARY_ALPHA
    transform: VisualTransformBinding | None = None
    texture_filter: TextureFilter = TextureFilter.NEAREST

    def __post_init__(self) -> None:
        validate_id(self.id)
        _validate_visual_transform(self.transform)
        vertex_count = _validate_positions(self.positions)
        if vertex_count < 3:
            raise ValueError("positions must contain at least three vertices")
        face_count = _validate_faces(self.faces, vertex_count)
        _validate_mesh_degenerate_faces(self.positions, self.faces)
        if not isinstance(self.coordinate_space, CoordinateSpace):
            raise TypeError("coordinate_space must be a CoordinateSpace")

        if self.face_color_encoding is None:
            if self.color is None:
                raise ValueError("color is required when face_color_encoding is omitted")
            mode = _resolve_mesh_color_mode(self.color, self.color_mode, vertex_count, face_count)
            _validate_mesh_color(self.color, mode, vertex_count, face_count)
        else:
            if self.color is not None:
                raise ValueError("color and face_color_encoding are mutually exclusive")
            if self.color_mode is not None:
                raise ValueError("color_mode requires color")
            validate_scalar_encoding_shape(
                self.face_color_encoding,
                slot=ScalarColorSlot.FACE_COLOR,
                shape=(face_count,),
                domain=ScalarColorDomain.FACE,
            )

        if not isinstance(self.normal_generation, MeshNormalGeneration):
            raise TypeError("normal_generation must be a MeshNormalGeneration")
        resolved_normal_mode = _resolve_mesh_normal_mode(
            self.normals,
            self.normal_mode,
            vertex_count,
            face_count,
            self.normal_generation,
        )
        if self.normal_generation is not MeshNormalGeneration.NONE and self.normals is not None:
            raise ValueError(
                "normal_source_conflict: normal_generation requires normals to be omitted"
            )
        if (
            self.normal_generation is MeshNormalGeneration.FACE_FLAT
            and self.positions.shape[1] != 3
        ):
            raise ValueError("face_flat normal generation requires 3D positions")
        if self.normals is not None:
            _validate_mesh_normals(self.normals, resolved_normal_mode, vertex_count, face_count)

        if not isinstance(self.shading, MeshShading):
            raise TypeError("shading must be a MeshShading")
        if self.canonical_shading() is MeshShading.FLAT_LAMBERT:
            _validate_mesh_flat_lambert_intrinsic(
                positions=self.positions,
                coordinate_space=self.coordinate_space,
                normals=self.normals,
                normal_mode=self.normal_mode,
                normal_generation=self.normal_generation,
                resolved_normal_mode=resolved_normal_mode,
            )
        _validate_mesh_texture2d_fields(
            shading=self.canonical_shading(),
            texture2d_id=self.texture2d_id,
            uv_mode=self.uv_mode,
            uvs=self.uvs,
            vertex_count=vertex_count,
            normal_mode=resolved_normal_mode,
            normal_generation=self.normal_generation,
            face_color_encoding_present=self.face_color_encoding is not None,
            texture_filter=self.texture_filter,
        )
        if not isinstance(self.face_culling, FaceCulling):
            raise TypeError("face_culling must be a FaceCulling")
        if not isinstance(self.depth_test, DepthMode):
            raise TypeError("depth_test must be a DepthMode")
        if not isinstance(self.depth_write, DepthMode):
            raise TypeError("depth_write must be a DepthMode")
        if not isinstance(self.opacity_policy, OpacityPolicy):
            raise TypeError("opacity_policy must be an OpacityPolicy")
        if isinstance(self.order, bool) or not np.isfinite(self.order):
            raise ValueError("order must be finite")
        freeze_array_fields(self)

    def resolved_color_mode(self) -> MeshColorMode:
        """Return the explicit or inferred color association mode."""
        if self.face_color_encoding is not None:
            return MeshColorMode.FACE
        if self.color is None:
            raise ValueError("color is required to resolve mesh color mode")
        return _resolve_mesh_color_mode(
            self.color, self.color_mode, self.positions.shape[0], self.faces.shape[0]
        )

    def resolved_normal_mode(self) -> MeshNormalMode:
        """Return the explicit or inferred normal association mode."""
        return _resolve_mesh_normal_mode(
            self.normals,
            self.normal_mode,
            self.positions.shape[0],
            self.faces.shape[0],
            self.normal_generation,
        )

    def canonical_shading(self) -> MeshShading:
        """Return the GSP 0.2 shading selector."""
        return self.shading

    def normalized_face_normals(self) -> FloatArray:
        """Return explicit or generated S039 DATA-space face normals."""
        if self.canonical_shading() is not MeshShading.FLAT_LAMBERT:
            raise ValueError("normalized_face_normals requires flat_lambert shading")
        if self.normals is not None:
            return _normalize_mesh_normal_array(self.normals, "face normals")
        return _generate_flat_face_normals(self.positions, self.faces)


@dataclass(frozen=True, slots=True)
class ImageVisual:
    """Semantic image visual model for the protocol reference slice."""

    id: str
    image: ImageArray
    extent: tuple[float, float, float, float]
    coordinate_space: CoordinateSpace = CoordinateSpace.NDC
    interpolation: ImageInterpolation = ImageInterpolation.NEAREST
    origin: ImageOrigin = ImageOrigin.UPPER
    colormap: ImageColormap | None = None
    clim: tuple[float, float] | None = None
    color_scale_id: str | None = None
    valid: npt.NDArray[np.bool_] | None = None
    invalid_reasons: npt.NDArray[np.uint8] | None = None

    def __post_init__(self) -> None:
        validate_id(self.id)
        validate_scalar_validity(self.image, self.valid, self.invalid_reasons)
        if self.valid is not None and (self.image.ndim != 2 or self.color_scale_id is None):
            raise ValueError("image validity requires a linked scalar image")
        if self.image.ndim not in (2, 3):
            raise ValueError("image must have shape (H, W), (H, W, 3), or (H, W, 4)")
        if self.image.ndim == 3 and self.image.shape[2] not in (3, 4):
            raise ValueError("image channel dimension must be 3 or 4")
        if self.image.shape[0] <= 0 or self.image.shape[1] <= 0:
            raise ValueError("image dimensions must be positive")
        if len(self.extent) != 4 or not all(np.isfinite(value) for value in self.extent):
            raise ValueError("extent must contain four finite values")
        if self.extent[0] == self.extent[1] or self.extent[2] == self.extent[3]:
            raise ValueError("extent width and height must be non-zero")
        if self.image.ndim != 2 and (
            self.colormap is not None or self.clim is not None or self.color_scale_id is not None
        ):
            raise ValueError("colormap, clim, and color_scale_id apply to scalar images only")
        if self.color_scale_id is not None:
            validate_id(self.color_scale_id)
        if self.clim is not None:
            vmin, vmax = self.clim
            if not np.isfinite(vmin) or not np.isfinite(vmax):
                raise ValueError("clim values must be finite")
            if vmin >= vmax:
                raise ValueError("clim minimum must be less than maximum")
        if self.image.dtype == np.dtype(np.uint8):
            freeze_array_fields(self)
            return
        if self.image.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError("image must be uint8, float32, or float64")
        if not np.all(np.isfinite(self.image)):
            raise ValueError("floating point image values must be finite")
        if self.image.ndim == 3 and np.any((self.image < 0.0) | (self.image > 1.0)):
            raise ValueError("floating point RGB/RGBA image values must be in [0, 1]")
        freeze_array_fields(self)


@dataclass(frozen=True, slots=True)
class TextVisual:
    """Semantic user-authored text label visual model.

    ``font_size_px`` values are logical screen pixels. ``rotation_rad`` values are
    display-plane radians around the resolved anchor. Three-dimensional DATA
    positions are screen-facing billboard anchors when attached to a View3D.
    ``offset_px`` optionally shifts each resolved 2D anchor by a display-plane
    logical-pixel offset (+x right, +y up) that is not rotated with the text and
    does not scale with navigation (``textvisual.pixel_offset.v1``).
    ``box`` surrounds all items together and ``arrow`` points from them to their shared
    anchor; both are painted below the glyphs (see :mod:`gsp.protocol.text_box`).
    """

    id: str
    texts: Sequence[str]
    positions: FloatArray
    coordinate_space: CoordinateSpace
    rgba: ColorArray = field(default_factory=lambda: np.array([0, 0, 0, 255], dtype=np.uint8))
    font_size_px: FloatArray | float = 13.0
    font_role: FontRole = FontRole.DEFAULT
    anchor_x: TextAnchorX | TextAnchorXTuple = TextAnchorX.LEFT
    anchor_y: TextAnchorY | TextAnchorYTuple = TextAnchorY.BASELINE
    rotation_rad: FloatArray | float = 0.0
    z_order: int = 0
    transform: VisualTransformBinding | None = None
    offset_px: FloatArray | None = None
    # PLAN-MATH-1 M4 (GSP-SCENE-056): how every item string is read; PLAIN draws it literally.
    markup: TextMarkup = TextMarkup.PLAIN
    box: TextBox | None = field(default=None, kw_only=True)
    arrow: TextArrow | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        validate_id(self.id)
        _validate_visual_transform(self.transform)
        text_count = _validate_texts(self.texts)
        object.__setattr__(self, "markup", markup_field(self.markup, None, field_name="markup"))
        for text in self.texts:
            markup_field(self.markup, text, field_name="TextVisual text")
        if self.offset_px is not None:
            _validate_text_offsets(self.offset_px, text_count, self.positions)
        if _validate_positions(self.positions) != text_count:
            raise ValueError("positions length must match texts")
        if not isinstance(self.coordinate_space, CoordinateSpace):
            raise TypeError("coordinate_space must be a CoordinateSpace")
        _validate_rgba_values(self.rgba, text_count, field_name="rgba")
        _validate_positive_values(self.font_size_px, text_count, field_name="font_size_px")
        if not isinstance(self.font_role, FontRole):
            raise TypeError("font_role must be a FontRole")
        _validate_enum_values(self.anchor_x, TextAnchorX, text_count, field_name="anchor_x")
        _validate_enum_values(self.anchor_y, TextAnchorY, text_count, field_name="anchor_y")
        _validate_angles(self.rotation_rad, text_count, field_name="rotation_rad")
        validate_text_decoration(self)
        if isinstance(self.z_order, bool) or not isinstance(self.z_order, int):
            raise TypeError("z_order must be an integer")
        freeze_array_fields(self)

    def rgba_values(self) -> ColorArray:
        """Return one RGBA value per text item."""
        if self.rgba.shape == (4,):
            return cast(
                ColorArray,
                np.ascontiguousarray(np.repeat(self.rgba[np.newaxis, :], len(self.texts), axis=0)),
            )
        return cast(ColorArray, np.ascontiguousarray(self.rgba))

    def font_size_values(self) -> npt.NDArray[np.float32]:
        """Return one font size in logical pixels per text item."""
        if isinstance(self.font_size_px, np.ndarray):
            return np.ascontiguousarray(np.asarray(self.font_size_px, dtype=np.float32).reshape(-1))
        return np.full((len(self.texts),), float(self.font_size_px), dtype=np.float32)

    def anchor_x_values(self) -> TextAnchorXTuple:
        """Return one horizontal anchor per text item."""
        if isinstance(self.anchor_x, TextAnchorX):
            return (self.anchor_x,) * len(self.texts)
        return self.anchor_x

    def anchor_y_values(self) -> TextAnchorYTuple:
        """Return one vertical anchor per text item."""
        if isinstance(self.anchor_y, TextAnchorY):
            return (self.anchor_y,) * len(self.texts)
        return self.anchor_y

    def rotation_values(self) -> npt.NDArray[np.float32]:
        """Return one rotation in radians per text item."""
        if isinstance(self.rotation_rad, np.ndarray):
            return np.ascontiguousarray(np.asarray(self.rotation_rad, dtype=np.float32).reshape(-1))
        return np.full((len(self.texts),), float(self.rotation_rad), dtype=np.float32)

    def offset_values(self) -> npt.NDArray[np.float32]:
        """Return one display-plane logical-pixel offset (+x right, +y up) per text item."""
        if self.offset_px is None:
            return np.zeros((len(self.texts), 2), dtype=np.float32)
        return np.ascontiguousarray(np.asarray(self.offset_px, dtype=np.float32))


def _validate_text_offsets(offsets: object, text_count: int, positions: object) -> None:
    if not isinstance(offsets, np.ndarray):
        raise TypeError("offset_px must be a numpy array")
    if offsets.shape != (text_count, 2):
        raise ValueError("offset_px must have shape (N, 2) matching texts")
    if offsets.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("offset_px must be float32 or float64")
    if not np.all(np.isfinite(offsets)):
        raise ValueError("offset_px must be finite")
    if isinstance(positions, np.ndarray) and positions.ndim == 2 and positions.shape[1] == 3:
        raise ValueError("offset_px is only defined for 2D text positions")


def _validate_segment_offsets(visual: SegmentVisual) -> None:
    """Check the data-anchored screen-space stroke profile of ``SegmentVisual``."""
    start, end = visual.start_offsets_px, visual.end_offsets_px
    if start is None or end is None:
        raise ValueError("start_offsets_px and end_offsets_px must be given together")
    count = visual.start_positions.shape[0]
    for name, offsets in (("start_offsets_px", start), ("end_offsets_px", end)):
        if not isinstance(offsets, np.ndarray):
            raise TypeError(f"{name} must be a numpy array")
        if offsets.shape != (count, 2):
            raise ValueError(f"{name} must have shape (N, 2) matching start_positions")
        if offsets.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError(f"{name} must be float32 or float64")
        if not np.all(np.isfinite(offsets)):
            raise ValueError(f"{name} must be finite")
    if visual.start_positions.shape[1] != 2:
        raise ValueError("segment pixel offsets are only defined for 2D positions")
    if not np.array_equal(visual.start_positions, visual.end_positions):
        raise ValueError("segment pixel offsets require equal start and end positions")
    if np.any(np.all(start == end, axis=1)):
        raise ValueError("segment pixel offsets must give every stroke a nonzero length")
    if visual.cap not in (StrokeCap.BUTT, StrokeCap.SQUARE):
        raise ValueError("segment pixel offsets require butt or square caps")


def _validate_primitive_offsets(visual: PrimitiveVisual, offsets: object) -> None:
    """Check the data-anchored screen-space triangle profile of ``PrimitiveVisual``."""
    if not isinstance(offsets, np.ndarray):
        raise TypeError("offsets_px must be a numpy array")
    if offsets.shape != (visual.positions.shape[0], 2):
        raise ValueError("offsets_px must have shape (N, 2) matching positions")
    if offsets.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("offsets_px must be float32 or float64")
    if not np.all(np.isfinite(offsets)):
        raise ValueError("offsets_px must be finite")
    if visual.topology is not PrimitiveTopology.TRIANGLE_LIST or visual.indices is not None:
        raise ValueError("primitive pixel offsets require an unindexed triangle list")
    if visual.positions.shape[1] != 2 or visual.coordinate_space is not CoordinateSpace.DATA:
        raise ValueError("primitive pixel offsets require 2D DATA positions")
    if visual.transform is not None or visual.coordinate_mapping is not None:
        raise ValueError("primitive pixel offsets do not support transforms or mixed coordinates")
    if visual.colors is None:
        raise ValueError("primitive pixel offsets require direct colors")
    anchors = visual.positions.reshape(-1, 3, 2)
    if np.any(anchors != anchors[:, :1]):
        raise ValueError("primitive pixel offsets require one anchor per triangle")
    if visual.colors.ndim == 2:
        colors = visual.colors.reshape(-1, 3, 4)
        if np.any(colors != colors[:, :1]):
            raise ValueError("primitive pixel offsets require one color per triangle")


def _validate_positions(positions: FloatArray) -> int:
    if positions.ndim != 2 or positions.shape[1] not in (2, 3):
        raise ValueError("positions must have shape (N, 2) or (N, 3)")
    if positions.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("positions must be float32 or float64")
    if not np.all(np.isfinite(positions)):
        raise ValueError("positions must be finite")
    return int(positions.shape[0])


def _validate_visual_transform(transform: VisualTransformBinding | None) -> None:
    if transform is not None and not isinstance(transform, VisualTransformBinding):
        raise TypeError("transform must be a VisualTransformBinding")


def _validate_faces(faces: IndexArray, vertex_count: int) -> int:
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("faces must have shape (M, 3)")
    if faces.shape[0] < 1:
        raise ValueError("faces must contain at least one triangle")
    if not np.issubdtype(faces.dtype, np.integer):
        raise TypeError("faces must have integer dtype")
    if np.any(faces < 0) or np.any(faces >= vertex_count):
        raise ValueError("faces indices must reference positions")
    return int(faces.shape[0])


def _validate_mesh_degenerate_faces(positions: FloatArray, faces: IndexArray) -> None:
    triangles = positions[faces]
    if positions.shape[1] == 2:
        edges_a = triangles[:, 1, :] - triangles[:, 0, :]
        edges_b = triangles[:, 2, :] - triangles[:, 0, :]
        area2 = edges_a[:, 0] * edges_b[:, 1] - edges_a[:, 1] * edges_b[:, 0]
        if np.any(area2 == 0):
            raise ValueError("faces must not contain degenerate triangles")
        return
    edges_a = triangles[:, 1, :] - triangles[:, 0, :]
    edges_b = triangles[:, 2, :] - triangles[:, 0, :]
    area2 = np.linalg.norm(np.cross(edges_a, edges_b), axis=1)
    if np.any(area2 == 0):
        raise ValueError("faces must not contain degenerate triangles")


def _resolve_mesh_color_mode(
    color: ColorArray,
    color_mode: MeshColorMode | None,
    vertex_count: int,
    face_count: int,
) -> MeshColorMode:
    if color_mode is not None and not isinstance(color_mode, MeshColorMode):
        raise TypeError("color_mode must be a MeshColorMode")
    if color_mode is not None:
        return color_mode
    if color.shape == (4,):
        return MeshColorMode.UNIFORM
    if color.shape == (face_count, 4) and color.shape != (vertex_count, 4):
        return MeshColorMode.FACE
    if color.shape == (vertex_count, 4) and color.shape != (face_count, 4):
        return MeshColorMode.VERTEX
    if color.shape == (face_count, 4) and color.shape == (vertex_count, 4):
        raise ValueError("color_mode is ambiguous and must be explicit")
    raise ValueError("color shape must match a mesh color mode")


def _validate_mesh_color(
    color: ColorArray, mode: MeshColorMode, vertex_count: int, face_count: int
) -> None:
    if mode is MeshColorMode.UNIFORM:
        _validate_rgba_array(color, shape=(4,), field_name="color")
    elif mode is MeshColorMode.FACE:
        _validate_rgba_array(color, shape=(face_count, 4), field_name="color")
    elif mode is MeshColorMode.VERTEX:
        _validate_rgba_array(color, shape=(vertex_count, 4), field_name="color")
    else:
        raise TypeError("color_mode must be a MeshColorMode")


def _resolve_mesh_normal_mode(
    normals: FloatArray | None,
    normal_mode: MeshNormalMode | None,
    vertex_count: int,
    face_count: int,
    normal_generation: MeshNormalGeneration = MeshNormalGeneration.NONE,
) -> MeshNormalMode:
    if normal_mode is not None and not isinstance(normal_mode, MeshNormalMode):
        raise TypeError("normal_mode must be a MeshNormalMode")
    if not isinstance(normal_generation, MeshNormalGeneration):
        raise TypeError("normal_generation must be a MeshNormalGeneration")
    if normals is None:
        if normal_generation is MeshNormalGeneration.FACE_FLAT:
            if normal_mode in (None, MeshNormalMode.FACE):
                return MeshNormalMode.FACE
            raise ValueError("normal_mode must be face for face_flat normal generation")
        if normal_mode not in (None, MeshNormalMode.NONE):
            raise ValueError("normal_mode requires normals")
        return MeshNormalMode.NONE
    if normal_mode is not None:
        if normal_mode is MeshNormalMode.NONE:
            raise ValueError("normal_mode none requires normals to be omitted")
        return normal_mode
    if normals.shape == (face_count, 3) and normals.shape != (vertex_count, 3):
        return MeshNormalMode.FACE
    if normals.shape == (vertex_count, 3) and normals.shape != (face_count, 3):
        return MeshNormalMode.VERTEX
    if normals.shape == (face_count, 3) and normals.shape == (vertex_count, 3):
        raise ValueError("normal_mode is ambiguous and must be explicit")
    raise ValueError("normals shape must match a mesh normal mode")


def _validate_mesh_normals(
    normals: FloatArray, mode: MeshNormalMode, vertex_count: int, face_count: int
) -> None:
    if normals.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("normals must be float32 or float64")
    if mode is MeshNormalMode.FACE:
        expected_shape = (face_count, 3)
    elif mode is MeshNormalMode.VERTEX:
        expected_shape = (vertex_count, 3)
    else:
        raise ValueError("normal_mode none requires normals to be omitted")
    if normals.shape != expected_shape:
        raise ValueError(f"normals must have shape {expected_shape}")
    if not np.all(np.isfinite(normals)):
        raise ValueError("normals must be finite")
    if np.any(np.linalg.norm(normals, axis=1) == 0):
        raise ValueError("normals must be nonzero")


def _validate_mesh_flat_lambert_intrinsic(
    *,
    positions: FloatArray,
    coordinate_space: CoordinateSpace,
    normals: FloatArray | None,
    normal_mode: MeshNormalMode | None,
    normal_generation: MeshNormalGeneration,
    resolved_normal_mode: MeshNormalMode,
) -> None:
    if positions.shape[1] != 3 or coordinate_space is not CoordinateSpace.DATA:
        raise ValueError(
            "flat_lambert_requires_data3d_positions: flat_lambert requires "
            "MeshVisual.positions with shape (N,3) in CoordinateSpace.DATA"
        )
    if normal_mode is not MeshNormalMode.FACE:
        raise ValueError(
            'flat_lambert_requires_face_normals: flat_lambert requires normal_mode="face"'
        )
    if resolved_normal_mode is not MeshNormalMode.FACE:
        raise ValueError("flat_lambert_requires_face_normals")
    if normals is None:
        if normal_generation is not MeshNormalGeneration.FACE_FLAT:
            raise ValueError(
                "flat_lambert_requires_face_normals: flat_lambert requires "
                "face normals or deterministic face_flat normal generation"
            )
        return
    if normal_generation is not MeshNormalGeneration.NONE:
        raise ValueError(
            "normal_source_conflict: specify either explicit face normals or "
            "face_flat normal generation, not both"
        )


def _validate_mesh_texture2d_fields(
    *,
    shading: MeshShading,
    texture2d_id: str | None,
    uv_mode: MeshUVMode,
    uvs: FloatArray | None,
    vertex_count: int,
    normal_mode: MeshNormalMode,
    normal_generation: MeshNormalGeneration,
    face_color_encoding_present: bool,
    texture_filter: TextureFilter,
) -> None:
    if not isinstance(uv_mode, MeshUVMode):
        raise TypeError("uv_mode must be a MeshUVMode")
    if not isinstance(texture_filter, TextureFilter):
        raise TypeError("texture_filter must be a TextureFilter")
    if shading is not MeshShading.TEXTURE2D_UNLIT:
        if texture_filter is not TextureFilter.NEAREST:
            raise ValueError(
                "meshvisual_texture_filter_inapplicable: linear filtering requires "
                'shading="texture2d_unlit"'
            )
        if texture2d_id is not None:
            validate_id(texture2d_id)
            raise ValueError(
                "meshvisual_texture_lighting_conflict: texture2d_id requires "
                'shading="texture2d_unlit"'
            )
        if uv_mode is not MeshUVMode.NONE or uvs is not None:
            raise ValueError(
                'meshvisual_uv_topology_unsupported: UV fields require shading="texture2d_unlit"'
            )
        return

    if texture2d_id is None:
        raise ValueError("meshvisual_texture_required: texture2d_id is required")
    validate_id(texture2d_id)
    if uv_mode is not MeshUVMode.VERTEX or uvs is None:
        raise ValueError(
            'meshvisual_uv_required: texture2d_unlit requires uv_mode="vertex" and uvs'
        )
    if normal_mode is not MeshNormalMode.NONE or normal_generation is not MeshNormalGeneration.NONE:
        raise ValueError(
            "meshvisual_texture_lighting_conflict: texture2d_unlit does not accept "
            "normal or lighting material fields"
        )
    if face_color_encoding_present:
        raise ValueError(
            "meshvisual_texture_lighting_conflict: texture2d_unlit requires explicit "
            "MeshVisual.color base color"
        )
    _validate_mesh_uvs(uvs, vertex_count)


def _validate_mesh_uvs(uvs: FloatArray, vertex_count: int) -> None:
    if uvs.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("meshvisual_uv_shape_mismatch: uvs must be float32 or float64")
    if uvs.shape != (vertex_count, 2):
        raise ValueError(f"meshvisual_uv_shape_mismatch: uvs must have shape ({vertex_count}, 2)")
    if not np.all(np.isfinite(uvs)):
        raise ValueError("meshvisual_uv_nonfinite: uvs must be finite")


def _normalize_mesh_normal_array(normals: FloatArray, field_name: str) -> FloatArray:
    lengths = np.linalg.norm(normals, axis=1)
    if not np.all(np.isfinite(lengths)):
        raise ValueError(f"{field_name} lengths must be finite")
    if np.any(lengths == 0.0):
        raise ValueError(f"{field_name} must be nonzero")
    normalized = normals / lengths[:, np.newaxis]
    return cast(FloatArray, np.ascontiguousarray(normalized, dtype=normals.dtype))


def _generate_flat_face_normals(positions: FloatArray, faces: IndexArray) -> FloatArray:
    if positions.shape[1] != 3:
        raise ValueError("face_flat normal generation requires 3D positions")
    triangles = positions[faces]
    edge_a = triangles[:, 1, :] - triangles[:, 0, :]
    edge_b = triangles[:, 2, :] - triangles[:, 0, :]
    raw = np.cross(edge_a, edge_b)
    if not np.all(np.isfinite(raw)):
        raise ValueError("face_normal_generation_degenerate: generated normals must be finite")
    lengths = np.linalg.norm(raw, axis=1)
    if not np.all(np.isfinite(lengths)) or np.any(lengths == 0.0):
        raise ValueError(
            "face_normal_generation_degenerate: cannot generate a face normal "
            "for a degenerate or non-finite triangle"
        )
    normalized = raw / lengths[:, np.newaxis]
    return cast(FloatArray, np.ascontiguousarray(normalized, dtype=positions.dtype))


def validate_mesh_visual_flat_lambert(visual: MeshVisual, *, view3d: object | None) -> None:
    """Validate one mesh/view pair against the accepted S039 Lambert boundary."""
    from .view3d import View3D

    if not isinstance(visual, MeshVisual):
        raise TypeError("visual must be a MeshVisual")
    if visual.canonical_shading() is not MeshShading.FLAT_LAMBERT:
        raise ValueError("validate_mesh_visual_flat_lambert requires flat_lambert shading")
    if not isinstance(view3d, View3D):
        raise ValueError("flat_lambert_requires_view3d: flat_lambert requires a View3D")
    visual.normalized_face_normals()


def validate_mesh_visual_texture2d_unlit(
    visual: MeshVisual, *, texture_resources: Mapping[str, object]
) -> None:
    """Validate one mesh against the accepted S050 Texture2D boundary."""
    from .resources import Texture2D

    if not isinstance(visual, MeshVisual):
        raise TypeError("visual must be a MeshVisual")
    if visual.canonical_shading() is not MeshShading.TEXTURE2D_UNLIT:
        raise ValueError("validate_mesh_visual_texture2d_unlit requires texture2d_unlit shading")
    if visual.texture2d_id is None:
        raise ValueError("meshvisual_texture_required: texture2d_id is required")
    texture = texture_resources.get(visual.texture2d_id)
    if texture is None:
        raise ValueError(f"texture2d_unknown_id: unknown Texture2D id {visual.texture2d_id!r}")
    if not isinstance(texture, Texture2D):
        raise TypeError("texture2d_invalid_resource: expected Texture2D")


def _validate_shapes(shape: MarkerShape | MarkerShapeTuple, count: int) -> None:
    if isinstance(shape, MarkerShape):
        return
    if not shape:
        raise ValueError("shape tuple must not be empty")
    if len(shape) != count:
        raise ValueError("shape length must match positions")
    if any(not isinstance(value, MarkerShape) for value in shape):
        raise TypeError("shape entries must be MarkerShape values")


def _validate_sizes(sizes: FloatArray | float, count: int, *, field_name: str = "sizes") -> None:
    if isinstance(sizes, np.ndarray):
        if sizes.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError(f"{field_name} must be float32 or float64")
        if sizes.ndim != 1:
            raise ValueError(f"{field_name} must be scalar or shape (N,)")
        if sizes.shape[0] != count:
            raise ValueError(f"{field_name} length must match positions")
        if not np.all(np.isfinite(sizes)):
            raise ValueError(f"{field_name} must be finite")
        if np.any(sizes < 0):
            raise ValueError(f"{field_name} must be non-negative")
        return
    if not np.isfinite(sizes):
        raise ValueError(f"{field_name} must be finite")
    if sizes < 0:
        raise ValueError(f"{field_name} must be non-negative")


def _validate_angles(angle: FloatArray | float, count: int, *, field_name: str = "angle") -> None:
    if isinstance(angle, np.ndarray):
        if angle.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError(f"{field_name} must be float32 or float64")
        if angle.ndim != 1:
            raise ValueError(f"{field_name} must be scalar or shape (N,)")
        if angle.shape[0] != count:
            raise ValueError(f"{field_name} length must match positions")
        if not np.all(np.isfinite(angle)):
            raise ValueError(f"{field_name} must be finite")
        return
    if not np.isfinite(angle):
        raise ValueError(f"{field_name} must be finite")


def _validate_texts(texts: Sequence[str]) -> int:
    if isinstance(texts, str) or not isinstance(texts, Sequence):
        raise TypeError("texts must be a sequence of strings")
    for text in texts:
        if not isinstance(text, str):
            raise TypeError("texts entries must be strings")
        try:
            text.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError("texts entries must be UTF-8 serializable") from exc
        for char in text:
            if char == "\n":
                continue
            if ord(char) < 32 or ord(char) == 127:
                raise ValueError("texts entries must not contain control characters")
    return len(texts)


def _validate_positive_values(values: FloatArray | float, count: int, *, field_name: str) -> None:
    _validate_sizes(values, count, field_name=field_name)
    if isinstance(values, np.ndarray):
        if np.any(values <= 0):
            raise ValueError(f"{field_name} must be positive")
        return
    if values <= 0:
        raise ValueError(f"{field_name} must be positive")


def _validate_rgba_values(colors: ColorArray, count: int, *, field_name: str) -> None:
    if colors.shape == (4,):
        _validate_rgba_array(colors, shape=(4,), field_name=field_name)
        return
    _validate_rgba_array(colors, shape=(count, 4), field_name=field_name)


def _validate_color_or_scalar_encoding(
    colors: ColorArray | None,
    encoding: ScalarColorEncoding | None,
    *,
    color_shape: tuple[int, ...],
    scalar_shape: tuple[int, ...],
    slot: ScalarColorSlot,
    domain: ScalarColorDomain,
    field_name: str,
) -> None:
    if encoding is None:
        if colors is None:
            raise ValueError(f"{field_name} is required when scalar encoding is omitted")
        if (
            field_name == "colors"
            and len(color_shape) == 2
            and colors.ndim == 2
            and colors.shape[1] == color_shape[1]
            and colors.shape[0] != color_shape[0]
        ):
            raise ValueError("colors length must match positions")
        _validate_rgba_array(colors, shape=color_shape, field_name=field_name)
        return
    if colors is not None:
        raise ValueError(f"{field_name} and scalar encoding are mutually exclusive")
    validate_scalar_encoding_shape(encoding, slot=slot, shape=scalar_shape, domain=domain)


def _validate_enum_values(
    values: object, enum_type: type[Enum], count: int, *, field_name: str
) -> None:
    if isinstance(values, enum_type):
        return
    if not isinstance(values, tuple):
        raise TypeError(f"{field_name} must be a {enum_type.__name__} or tuple")
    if len(values) != count:
        raise ValueError(f"{field_name} length must match texts")
    if any(not isinstance(value, enum_type) for value in values):
        raise TypeError(f"{field_name} entries must be {enum_type.__name__} values")


def _validate_rgba_array(colors: ColorArray, *, shape: tuple[int, ...], field_name: str) -> None:
    if colors.shape != shape:
        raise ValueError(f"{field_name} must have shape {shape}")
    if colors.dtype == np.dtype(np.uint8):
        return
    if colors.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError(f"{field_name} must be rgba8, float32, or float64")
    if not np.all(np.isfinite(colors)):
        raise ValueError(f"floating point {field_name} must be finite")
    if np.any((colors < 0.0) | (colors > 1.0)):
        raise ValueError(f"floating point {field_name} must be in [0, 1]")
