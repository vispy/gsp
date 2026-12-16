"""Backend-independent flat guide cells and data-coordinate reference mapping."""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from .color import (
    BoundaryNormalize,
    ColorbarAxisTransform,
    ColorbarBodyKind,
    ColorbarGuide,
    ColorbarSpacing,
    ColorbarExtend,
    ColorbarEndShape,
    GuideEnds,
    GuideEndLength,
    ColorScale,
    ContourBands,
    TransformedNormalize,
)
from .color_mapping import (
    inverse_normalize,
    map_scalar_values,
    palette_lut,
    transformed_coordinates,
)
from .ownership import freeze_array_fields
from .query import COLORBAR_QUERY_V2_KIND, COLORBAR_QUERY_V2_CAPABILITY, QueryRequest, QueryResult

if TYPE_CHECKING:
    from gsp.scene import Scene

__all__ = [
    "ColorGuidePlan",
    "ColorGuideQueryV2",
    "COLORBAR_QUERY_V2_KIND",
    "COLORBAR_QUERY_V2_CAPABILITY",
    "guide_fraction",
    "guide_value",
    "guide_plan",
    "guide_hit",
    "guide_query_result",
    "resolved_guide_ends",
]


@dataclass(frozen=True, slots=True)
class ColorGuidePlan:
    """Immutable canonical fractions; inversion is applied once by the consumer."""

    edges: npt.NDArray[np.float64]
    colors: npt.NDArray[np.uint8]
    ticks: npt.NDArray[np.float64]
    positions: npt.NDArray[np.float64]
    labels: tuple[str, ...]
    markup: npt.NDArray[np.uint8]
    minor_positions: npt.NDArray[np.float64]
    low_fraction: float = 0
    high_fraction: float = 0
    low_color: tuple[int, int, int, int] = (0, 0, 0, 255)
    high_color: tuple[int, int, int, int] = (255, 255, 255, 255)
    rectangular: bool = False
    inverted: bool = False
    minor_ticks: npt.NDArray[np.float64] = field(
        default_factory=lambda: np.empty(0, dtype=np.float64)
    )
    minor_labels: tuple[str, ...] = ()
    minor_markup: npt.NDArray[np.uint8] = field(default_factory=lambda: np.empty(0, dtype=np.uint8))

    def __post_init__(self) -> None:
        freeze_array_fields(self)


@dataclass(frozen=True, slots=True)
class ColorGuideQueryV2:
    guide_id: str
    color_scale_id: str
    palette_id: str
    scene_revision: int
    region: str
    coordinate: float | None
    interval_index: int | None
    band_id: str | None
    displayed_rgba: tuple[float, float, float, float]
    provenance: str = "semantic"

    def __post_init__(self) -> None:
        from .ids import validate_id

        for value in (self.guide_id, self.color_scale_id):
            validate_id(value)
        if not isinstance(self.palette_id, str) or not self.palette_id:
            raise ValueError("guide query requires palette identity")
        if type(self.scene_revision) is not int or self.scene_revision < 0:
            raise ValueError("guide query requires a nonnegative scene revision")
        if self.region not in ("body", "low", "high") or self.provenance != "semantic":
            raise ValueError("invalid guide query region or provenance")
        if self.coordinate is not None and not np.isfinite(self.coordinate):
            raise ValueError("guide coordinate must be finite")
        if self.region != "body" and (
            self.coordinate is not None or self.interval_index is not None
        ):
            raise ValueError("extension query cannot invent a body coordinate or interval")
        if self.region == "body" and (
            self.coordinate is None
            or type(self.interval_index) is not int
            or self.interval_index < 0
        ):
            raise ValueError("body query requires coordinate and interval")
        if self.band_id is not None:
            validate_id(self.band_id)
        if (
            not isinstance(self.displayed_rgba, tuple)
            or len(self.displayed_rgba) != 4
            or any(not np.isfinite(c) or not 0 <= c <= 1 for c in self.displayed_rgba)
        ):
            raise ValueError("invalid guide query RGBA")

    def to_dict(self) -> dict[str, object]:
        from dataclasses import asdict

        data = asdict(self)
        data["displayed_rgba"] = list(self.displayed_rgba)
        return {"kind": COLORBAR_QUERY_V2_KIND, **data}

    @classmethod
    def from_dict(cls, payload: object) -> ColorGuideQueryV2:
        from dataclasses import fields

        names = {field.name for field in fields(cls)}
        if (
            not isinstance(payload, dict)
            or set(payload) != names | {"kind"}
            or payload["kind"] != COLORBAR_QUERY_V2_KIND
        ):
            raise ValueError("unsupported guide query fields or kind")
        data = {name: payload[name] for name in names}
        if not isinstance(data["displayed_rgba"], list):
            raise TypeError("serialized guide color must be a list")
        data["displayed_rgba"] = tuple(data["displayed_rgba"])
        return cls(**data)


def _body_edges(
    scale: ColorScale, guide: ColorbarGuide, bands: ContourBands | None
) -> npt.NDArray[np.float64]:
    if guide.color_scale_id != scale.id:
        raise ValueError("guide and scale identities differ")
    kind = guide.body.kind
    if kind is ColorbarBodyKind.BANDS:
        if bands is None or bands.id != guide.body.bands_id:
            raise ValueError("guide requires its exact contour bands resource")
        return np.asarray(bands.edges, dtype=np.float64)
    if bands is not None:
        raise ValueError("bands supplied for a non-contour guide")
    if kind is ColorbarBodyKind.BINS:
        if not isinstance(scale.normalize, BoundaryNormalize):
            raise ValueError("bin guide requires BoundaryNormalize")
        return np.asarray(scale.normalize.edges, dtype=np.float64)
    if isinstance(scale.normalize, BoundaryNormalize):
        raise ValueError("boundary normalization requires an explicit bin or band guide body")
    return inverse_normalize(scale, np.linspace(0, 1, len(palette_lut(scale)) + 1))


def _axis_norm(scale: ColorScale) -> TransformedNormalize:
    """Linear and log scales already have dedicated, equivalent axis transforms."""
    if not isinstance(scale.normalize, TransformedNormalize):
        raise ValueError("a normalization axis requires a power, symlog or two-slope scale")
    return scale.normalize


def guide_fraction(
    scale: ColorScale,
    guide: ColorbarGuide,
    values: npt.ArrayLike,
    *,
    bands: ContourBands | None = None,
    apply_inversion: bool = True,
) -> npt.NDArray[np.float64]:
    """Map body data positions; ticks outside the body are explicit errors."""
    edges = _body_edges(scale, guide, bands)
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values < edges[0]) or np.any(values > edges[-1]):
        raise ValueError("guide coordinates must be finite and inside the body")
    if guide.axis_transform is ColorbarAxisTransform.LOG:
        if edges[0] <= 0:
            raise ValueError("log guide requires positive body bounds")
        transformed, points = np.log10(edges), np.log10(values)
    elif guide.axis_transform is ColorbarAxisTransform.NORM:
        norm = _axis_norm(scale)
        transformed = transformed_coordinates(norm, edges)
        points = transformed_coordinates(norm, values)
    else:
        transformed, points = edges, values
    if not np.isfinite(transformed).all() or np.any(np.diff(transformed) <= 0):
        raise ValueError("guide transform collapses adjacent boundaries")
    if (
        guide.body.kind is not ColorbarBodyKind.CONTINUOUS
        and guide.spacing is ColorbarSpacing.UNIFORM
    ):
        result = np.interp(points, transformed, np.linspace(0, 1, len(edges)))
    else:
        result = (points - transformed[0]) / (transformed[-1] - transformed[0])
    return 1 - result if guide.inverted and apply_inversion else np.asarray(result)


def guide_plan(
    scale: ColorScale, guide: ColorbarGuide, *, bands: ContourBands | None = None
) -> ColorGuidePlan:
    """Resolve flat body cells and deterministic major labels without a backend."""
    body_edges = _body_edges(scale, guide, bands)
    if guide.body.kind is ColorbarBodyKind.BINS:
        assert isinstance(scale.normalize, BoundaryNormalize)
        colors = palette_lut(scale)[scale.normalize.indices]
    elif guide.body.kind is ColorbarBodyKind.BANDS:
        assert bands is not None
        colors = np.rint(map_scalar_values(bands.representatives, scale) * 255).astype(np.uint8)
    else:
        colors = palette_lut(scale)
    if guide.ticks:
        ticks = np.asarray(guide.ticks, dtype=np.float64)
    elif not guide.auto_ticks:
        ticks = np.empty(0, dtype=np.float64)
    elif guide.body.kind is ColorbarBodyKind.CONTINUOUS:
        if guide.axis_transform is ColorbarAxisTransform.LOG:
            if body_edges[0] <= 0:
                raise ValueError("log guide requires positive body bounds")
            ticks = np.geomspace(body_edges[0], body_edges[-1], 5)
        elif guide.axis_transform is ColorbarAxisTransform.NORM:
            ticks = inverse_normalize(scale, np.linspace(0, 1, 5))
        else:
            ticks = np.linspace(body_edges[0], body_edges[-1], 5)
    else:
        ticks = body_edges[
            np.unique(np.linspace(0, len(body_edges) - 1, min(11, len(body_edges))).astype(np.intp))
        ]
    labels = (
        guide.tick_labels
        if guide.tick_labels is not None
        else tuple(format(float(value), ".6g") for value in ticks)
    )
    if len(labels) != len(ticks):
        raise ValueError("explicit tick labels require matching resolved ticks")
    from .text_markup import TextMarkup

    modes = guide.tick_label_markups
    if modes is not None and len(modes) != len(ticks):
        raise ValueError("explicit tick markup requires matching resolved ticks")
    major_markup = (
        np.asarray([0 if mode is TextMarkup.PLAIN else 1 for mode in modes], dtype=np.uint8)
        if modes is not None
        else np.zeros(len(ticks), dtype=np.uint8)
    )
    minor_ticks = np.asarray(guide.minor_ticks, dtype=np.float64)
    minor_modes = guide.minor_tick_label_markups
    minor_markup = (
        np.asarray([0 if mode is TextMarkup.PLAIN else 1 for mode in minor_modes], dtype=np.uint8)
        if minor_modes is not None
        else np.zeros(len(minor_ticks), dtype=np.uint8)
    )
    lut = palette_lut(scale)
    ends = (
        guide.ends
        if guide.ends.length_policy is GuideEndLength.FIXED
        else resolved_guide_ends(scale, guide, bands=bands)
    )
    low_color = scale.extremes.under if scale.extremes.under is not None else lut[0]
    high_color = scale.extremes.over if scale.extremes.over is not None else lut[-1]
    if scale.normalize.clip:
        low_color = (
            lut[int(scale.normalize.indices[0])]
            if isinstance(scale.normalize, BoundaryNormalize)
            else lut[0]
        )
        high_color = lut[-1]
    if bands is not None:
        for side, enabled in (
            ("low", guide.ends.side in (ColorbarExtend.MIN, ColorbarExtend.BOTH)),
            ("high", guide.ends.side in (ColorbarExtend.MAX, ColorbarExtend.BOTH)),
        ):
            end = getattr(bands, side)
            if enabled and end is None:
                raise ValueError("drawn contour ends require their original representatives")
            if end is not None:
                color = np.rint(map_scalar_values([end.representative], scale)[0] * 255).astype(
                    np.uint8
                )
                if side == "low":
                    low_color = color
                else:
                    high_color = color
    return ColorGuidePlan(
        edges=guide_fraction(scale, guide, body_edges, bands=bands, apply_inversion=False),
        colors=colors,
        ticks=ticks,
        positions=guide_fraction(scale, guide, ticks, bands=bands, apply_inversion=False),
        labels=labels,
        markup=major_markup,
        minor_positions=guide_fraction(
            scale, guide, minor_ticks, bands=bands, apply_inversion=False
        ),
        minor_ticks=minor_ticks,
        minor_labels=guide.minor_tick_labels
        if guide.minor_tick_labels is not None
        else tuple("" for _ in minor_ticks),
        minor_markup=minor_markup,
        low_color=(int(low_color[0]), int(low_color[1]), int(low_color[2]), int(low_color[3])),
        high_color=(int(high_color[0]), int(high_color[1]), int(high_color[2]), int(high_color[3])),
        inverted=guide.inverted,
        low_fraction=ends.low_fraction
        if guide.ends.side in (ColorbarExtend.MIN, ColorbarExtend.BOTH)
        else 0,
        high_fraction=ends.high_fraction
        if guide.ends.side in (ColorbarExtend.MAX, ColorbarExtend.BOTH)
        else 0,
        rectangular=guide.ends.shape is ColorbarEndShape.RECTANGLE,
    )


def guide_value(
    scale: ColorScale,
    guide: ColorbarGuide,
    fractions: npt.ArrayLike,
    *,
    bands: ContourBands | None = None,
    apply_inversion: bool = True,
) -> npt.NDArray[np.float64]:
    """Invert body positions only, preserving the guide's independent transform."""
    edges = _body_edges(scale, guide, bands)
    t = np.asarray(fractions, dtype=np.float64)
    if not np.isfinite(t).all() or np.any(t < 0) or np.any(t > 1):
        raise ValueError("body fractions must lie inside [0,1]")
    if guide.inverted and apply_inversion:
        t = 1 - t
    # Validate exactly the same transformed boundaries as the forward path.
    guide_fraction(scale, guide, edges, bands=bands, apply_inversion=False)
    if guide.axis_transform is ColorbarAxisTransform.NORM:
        return inverse_normalize(scale, t)
    transformed = np.log10(edges) if guide.axis_transform is ColorbarAxisTransform.LOG else edges
    if (
        guide.body.kind is not ColorbarBodyKind.CONTINUOUS
        and guide.spacing is ColorbarSpacing.UNIFORM
    ):
        result = np.interp(t, np.linspace(0, 1, len(edges)), transformed)
    else:
        result = transformed[0] + t * (transformed[-1] - transformed[0])
    if guide.axis_transform is ColorbarAxisTransform.LOG:
        with np.errstate(over="ignore", invalid="ignore"):
            result = np.power(10.0, result)
    result = np.where(t == 0, edges[0], np.where(t == 1, edges[-1], result))
    if not np.isfinite(result).all():
        raise ValueError("guide inverse is not representable in binary64")
    return np.asarray(result)


def resolved_guide_ends(
    scale: ColorScale, guide: ColorbarGuide, *, bands: ContourBands | None = None
) -> GuideEnds:
    """Resolve source 'auto' lengths from first/last interval coordinates."""
    edges = _body_edges(scale, guide, bands)
    policy = guide.ends.length_policy
    if policy is GuideEndLength.AUTO_UNIFORM:
        fractions = np.linspace(0, 1, len(edges))
    elif policy is GuideEndLength.AUTO_DATA:
        fractions = (edges - edges[0]) / (edges[-1] - edges[0])
    else:
        fractions = guide_fraction(scale, guide, edges, bands=bands, apply_inversion=False)
    return GuideEnds(
        guide.ends.side,
        guide.ends.shape,
        float(fractions[1] - fractions[0]),
        float(fractions[-1] - fractions[-2]),
        GuideEndLength.AUTO_GUIDE if policy is GuideEndLength.FIXED else policy,
    )


def guide_hit(
    scale: ColorScale,
    guide: ColorbarGuide,
    fraction: float,
    *,
    bands: ContourBands | None = None,
    scene_revision: int = 0,
) -> ColorGuideQueryV2 | None:
    """Inspect an address along the guide centreline, including drawn ends.

    Lateral triangle containment and panel-coordinate picking belong to adapters.
    The input is physical distance relative to the body (0=start, 1=end).
    """
    from .color_mapping import palette_id

    if not np.isfinite(fraction):
        raise ValueError("guide hit fraction must be finite")
    plan = guide_plan(scale, guide, bands=bands)
    t = 1 - fraction if guide.inverted else fraction
    if t < 0:
        if not plan.low_fraction or t < -plan.low_fraction:
            return None
        region, color, index, coordinate = "low", plan.low_color, None, None
    elif t > 1:
        if not plan.high_fraction or t > 1 + plan.high_fraction:
            return None
        region, color, index, coordinate = "high", plan.high_color, None, None
    else:
        index = min(
            len(plan.colors) - 1, max(0, int(np.searchsorted(plan.edges, t, side="right")) - 1)
        )
        region, color, coordinate = (
            "body",
            plan.colors[index],
            float(guide_value(scale, guide, t, bands=bands, apply_inversion=False)),
        )
    return ColorGuideQueryV2(
        guide.id,
        scale.id,
        palette_id(scale),
        scene_revision,
        region,
        coordinate,
        index,
        guide.body.bands_id,
        (
            float(color[0]) / 255,
            float(color[1]) / 255,
            float(color[2]) / 255,
            float(color[3]) / 255,
        ),
    )


def guide_query_result(
    scene: Scene,
    request: QueryRequest,
    *,
    body_rects: Mapping[str, tuple[float, float, float, float]],
    scene_revision: int = 0,
) -> QueryResult:
    """Query measured panel-local guide bodies after adapter snapshot validation.

    Rectangles are top-left logical-pixel (x,y,width,height), excluding ends.
    Scene order is paint order, so the final containing guide is frontmost.
    This helper does not establish freshness of an adapter's measured rectangles.
    """
    from .query import (
        QueryResult,
        QueryStatus,
        QueryScope,
        QueryCoordinateSpace,
        QueryHitPolicy,
        QueryHit,
        QueryContributionKind,
        QueryPayload,
    )

    coordinate = request.coordinate
    if not isinstance(coordinate, (tuple, list, np.ndarray)):
        return QueryResult(
            request.id,
            QueryStatus.INVALID,
            False,
            (0.0, 0.0),
            diagnostic="colorbar query requires a finite panel point",
        )

    def result(
        status: QueryStatus, diagnostic: str | None = None, *, hits: tuple[QueryHit, ...] = ()
    ) -> QueryResult:
        return QueryResult(
            request.id,
            status,
            status is QueryStatus.HIT,
            coordinate,
            diagnostic=diagnostic,
            layout_snapshot_id=request.layout_snapshot_id,
            view_snapshot_id=request.view_snapshot_id,
            hits=hits,
        )

    if len(coordinate) != 2 or not all(
        isinstance(v, (int, float, np.integer, np.floating))
        and not isinstance(v, (bool, np.bool_))
        and np.isfinite(v)
        for v in coordinate
    ):
        return result(QueryStatus.INVALID, "colorbar query requires a finite panel point")
    if request.panel_id not in {panel.id for panel in scene.panels}:
        return result(QueryStatus.INVALID, "colorbar query references an unknown panel")
    if not isinstance(body_rects, Mapping):
        return result(QueryStatus.UNSUPPORTED, "colorbar query requires measured body rectangles")
    if (
        request.scope is not QueryScope.GUIDES
        or request.coordinate_space is not QueryCoordinateSpace.PANEL
        or request.hit_policy is not QueryHitPolicy.FRONTMOST
    ):
        return result(
            QueryStatus.UNSUPPORTED,
            "colorbar queries require GUIDES scope, PANEL coordinates and FRONTMOST policy",
        )
    if any(payload not in tuple(QueryPayload) for payload in request.requested_payload):
        return result(QueryStatus.UNSUPPORTED, "unsupported colorbar query standard payload")
    if any(kind != COLORBAR_QUERY_V2_KIND for kind in request.requested_extension_payload_kinds):
        return result(QueryStatus.UNSUPPORTED, "unsupported colorbar query extension kind")
    if type(scene_revision) is not int or scene_revision < 0:
        return result(QueryStatus.INVALID, "colorbar query requires a nonnegative scene revision")
    scales = {scale.id: scale for scale in scene.color_scales}
    bands = {band.id: band for band in scene.contour_bands}
    guides = [guide for guide in scene.colorbar_guides if guide.panel_id == request.panel_id]
    for guide in guides:
        rect = body_rects.get(guide.id)
        if (
            not isinstance(rect, (tuple, list))
            or len(rect) != 4
            or not all(
                isinstance(v, (int, float, np.integer, np.floating)) and np.isfinite(v)
                for v in rect
            )
            or rect[2] <= 0
            or rect[3] <= 0
        ):
            return result(
                QueryStatus.UNSUPPORTED, "colorbar query requires measured positive body rectangles"
            )
    for guide in reversed(guides):
        if guide.color_scale_id not in scales:
            return result(QueryStatus.UNSUPPORTED, "colorbar query cannot resolve its scale")
        resource = bands.get(guide.body.bands_id) if guide.body.bands_id is not None else None
        try:
            plan = guide_plan(scales[guide.color_scale_id], guide, bands=resource)
        except (ValueError, TypeError) as error:
            return result(QueryStatus.UNSUPPORTED, str(error))
        x, y, width, height = body_rects[guide.id]
        if guide.orientation.value == "horizontal":
            fraction = (coordinate[0] - x) / width
            cross = (coordinate[1] - y) / height
        else:
            fraction = 1 - (coordinate[1] - y) / height
            cross = (coordinate[0] - x) / width
        if not 0 <= cross <= 1:
            continue
        canonical = 1 - fraction if guide.inverted else fraction
        end_length = (
            plan.low_fraction if canonical < 0 else plan.high_fraction if canonical > 1 else None
        )
        if end_length is not None:
            distance = -canonical if canonical < 0 else canonical - 1
            if not end_length or distance > end_length:
                continue
            if not plan.rectangular and abs(cross - 0.5) > 0.5 * (1 - distance / end_length):
                continue
        payload = guide_hit(
            scales[guide.color_scale_id],
            guide,
            float(fraction),
            bands=resource,
            scene_revision=scene_revision,
        )
        if payload is None:
            continue
        hit = QueryHit(
            QueryContributionKind.GUIDE,
            item_id=payload.interval_index
            if QueryPayload.IDENTITY in request.requested_payload
            else None,
            visual_coordinate=(float(fraction), float(cross))
            if QueryPayload.COORDINATE in request.requested_payload
            else None,
            displayed_rgba=payload.displayed_rgba
            if QueryPayload.COLOR in request.requested_payload
            else None,
            value=payload.coordinate if QueryPayload.VALUE in request.requested_payload else None,
            extension_payload_kind=COLORBAR_QUERY_V2_KIND,
            extension_payload=payload,
        )
        return result(QueryStatus.HIT, hits=(hit,))
    return result(QueryStatus.MISS)
