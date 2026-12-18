"""Pure preflight and invalidation records for complete immutable color replacement.

Backends allocate candidates, recheck freshness, publish once, and own rollback and
teardown. This module never touches a renderer or publishes a scene.
"""

from __future__ import annotations
from typing import Protocol
from collections.abc import Mapping
from .protocol import QueryRequest, QueryResult
from .protocol.color import ScalarColorEncoding
from .scene import SceneVisual

from collections.abc import Collection
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
import hashlib
import struct

import numpy as np

from .scene import Scene, _require_explicit_mutation_layout
from .retained import same_value
from .protocol import (
    COLOR_PLAN_CAPABILITY,
    COLORBAR_TITLE_DIRECTION_CAPABILITY,
    ColorbarTitleDirection,
    ImageVisual,
    MarkerVisual,
    MeshVisual,
    PathVisual,
    PathCoverage,
    PointVisual,
    PrimitiveVisual,
    PrimitiveTopology,
)
from .protocol.color import MAX_LISTED_PALETTE_ROWS
from .protocol.color_mapping import (
    encoding_requires_color_plan,
    guide_plan,
    guide_requires_color_plan,
    image_requires_color_plan,
    palette_lut,
    requires_color_plan,
)
from .protocol.text_markup import scene_markup_items, TEXT_MARKUP_MATHTEXT_CAPABILITY

COLOR_SCENE_UPDATE_CAPABILITY = "scene.update.color_plan.v1"


class _Hash(Protocol):
    def update(self, data: bytes, /) -> None: ...


class _Identified(Protocol):
    @property
    def id(self) -> str: ...


def _scalar_encoding(visual: SceneVisual) -> ScalarColorEncoding | None:
    for name in ("color_encoding", "fill_color_encoding", "face_color_encoding"):
        encoding: ScalarColorEncoding | None = getattr(visual, name, None)
        if encoding is not None:
            return encoding
    return None


def _scale_id(visual: SceneVisual) -> str | None:
    return (
        visual.color_scale_id
        if isinstance(visual, ImageVisual)
        else (None if (encoding := _scalar_encoding(visual)) is None else encoding.color_scale_id)
    )


def _hash_value(digest: _Hash, value: object) -> None:
    def chunk(tag: bytes, payload: bytes) -> None:
        digest.update(tag + b":" + len(payload).to_bytes(8, "big") + payload)

    if value is None:
        chunk(b"none", b"")
    elif isinstance(value, Enum):
        chunk(
            b"enum",
            (
                type(value).__module__ + "." + type(value).__qualname__ + ":" + str(value.value)
            ).encode(),
        )
    elif isinstance(value, (bool, np.bool_)):
        chunk(b"bool", bytes([bool(value)]))
    elif isinstance(value, (int, np.integer)):
        chunk(b"int", str(int(value)).encode())
    elif isinstance(value, (float, np.floating)):
        chunk(b"float", struct.pack("!d", float(value)))
    elif isinstance(value, str):
        chunk(b"str", value.encode())
    elif isinstance(value, np.ndarray):
        chunk(b"dtype", value.dtype.str.encode())
        _hash_value(digest, value.shape)
        chunk(b"array", value.tobytes(order="C"))
    elif is_dataclass(value) and not isinstance(value, type):
        chunk(b"record", (type(value).__module__ + "." + type(value).__qualname__).encode())
        for field in fields(value):
            if (
                isinstance(value, PathVisual)
                and value.coverage is PathCoverage.LEGACY
                and field.name in ("coverage", "paint_operations", "paint_revision")
            ):
                continue
            # The identity zoom rule preserves existing scene digests exactly.
            if isinstance(value, (PointVisual, MarkerVisual)) and field.name == "zoom_scale":
                from .zoom_scale import ZoomScale

                if value.zoom_scale == ZoomScale():
                    continue
            # Legacy points always used source-over. Only opt-in blends change identity.
            if (
                isinstance(value, PointVisual)
                and field.name == "blend"
                and value.blend == "source_over"
            ):
                continue
            if field.name == "source_indices" and getattr(value, field.name) is None:
                continue
            # Absent additive mixed mapping retains the legacy scene digest.
            if field.name == "coordinate_mapping" and getattr(value, field.name) is None:
                continue
            # Likewise an absent infinite line (Matplotlib AxLine slice).
            if field.name == "infinite_line" and getattr(value, field.name) is None:
                continue
            if not field.name.startswith("_"):
                chunk(b"field", field.name.encode())
                _hash_value(digest, getattr(value, field.name))
    elif isinstance(value, (tuple, list)):
        chunk(b"sequence", len(value).to_bytes(8, "big"))
        for item in value:
            _hash_value(digest, item)
    elif isinstance(value, dict):
        chunk(b"mapping", len(value).to_bytes(8, "big"))
        for key in sorted(value):
            _hash_value(digest, key)
            _hash_value(digest, value[key])
    else:
        raise TypeError(f"unsupported semantic fingerprint value {type(value).__name__}")


def color_scene_fingerprint(scene: Scene) -> str:
    """Fingerprint every semantic scene field, including new color arrays/metadata."""
    if not isinstance(scene, Scene):
        raise TypeError("fingerprint requires a Scene")
    from .scene import _scene_layout_kind

    if _scene_layout_kind(scene) == "tracks":
        from dataclasses import replace
        from .scene import _validate_plot_track_scene

        _validate_plot_track_scene(scene)
        replace(scene)
    digest = hashlib.sha256()
    _hash_value(digest, scene)
    return "scene-color:sha256:" + digest.hexdigest()


def _validate_color_graph(scene: Scene) -> None:
    scales = {scale.id: scale for scale in scene.color_scales}
    bands = {band.id: band for band in scene.contour_bands}
    if len(scales) != len(scene.color_scales):
        raise ValueError("duplicate color scale identity")
    guides = {guide.id: guide for guide in scene.colorbar_guides}
    if len(guides) != len(scene.colorbar_guides):
        raise ValueError("duplicate colorbar guide identity")
    for visual in scene.visuals:
        identity = _scale_id(visual)
        if identity is not None and identity not in scales:
            raise ValueError("unknown scalar visual color scale")
    for guide in scene.colorbar_guides:
        if guide.color_scale_id not in scales:
            raise ValueError("unknown guide color scale")
        for identity in guide.linked_visual_ids:
            linked = next((v for v in scene.visuals if v.id == identity), None)
            if linked is None or _scale_id(linked) != guide.color_scale_id:
                raise ValueError("guide and linked scalar visual must share scale identity")
        guide_plan(
            scales[guide.color_scale_id],
            guide,
            bands=bands.get(guide.body.bands_id) if guide.body.bands_id is not None else None,
        )


def required_color_capabilities(scene: Scene) -> tuple[str, ...]:
    """Rendering requirements only; rendering never implies query/update support."""
    needed = []
    if (
        scene.contour_bands
        or any(requires_color_plan(scale) for scale in scene.color_scales)
        or any(guide_requires_color_plan(guide) for guide in scene.colorbar_guides)
        or any(
            image_requires_color_plan(v)
            if isinstance(v, ImageVisual)
            else encoding_requires_color_plan(_scalar_encoding(v))
            for v in scene.visuals
        )
    ):
        needed.append(COLOR_PLAN_CAPABILITY)
    if any(
        guide.title_direction is ColorbarTitleDirection.REVERSE for guide in scene.colorbar_guides
    ):
        needed.append(COLORBAR_TITLE_DIRECTION_CAPABILITY)
    if any(scene_markup_items(scene)):
        needed.append(TEXT_MARKUP_MATHTEXT_CAPABILITY)
    return tuple(needed)


def validate_color_capabilities(
    scene: Scene,
    *,
    supported: Collection[str],
    max_palette_rows: int = MAX_LISTED_PALETTE_ROWS,
    max_labeled_ticks: int | None = None,
    max_unlabeled_minor_ticks: int | None = None,
) -> None:
    """Fail closed on unknown readers or declared backend limits before allocation."""
    _validate_color_graph(scene)
    missing = set(required_color_capabilities(scene)) - set(supported)
    if missing:
        raise ValueError("unsupported color capabilities: " + ", ".join(sorted(missing)))
    if type(max_palette_rows) is not int or not 1 <= max_palette_rows <= MAX_LISTED_PALETTE_ROWS:
        raise ValueError("invalid palette limit")
    for limit in (max_labeled_ticks, max_unlabeled_minor_ticks):
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError("invalid tick limit")
    if any(len(palette_lut(scale)) > max_palette_rows for scale in scene.color_scales):
        raise ValueError("palette exceeds declared backend limit")
    scales = {scale.id: scale for scale in scene.color_scales}
    bands = {b.id: b for b in scene.contour_bands}
    for guide in scene.colorbar_guides:
        plan = guide_plan(
            scales[guide.color_scale_id],
            guide,
            bands=bands.get(guide.body.bands_id) if guide.body.bands_id is not None else None,
        )
        labeled = len(plan.ticks) + sum(bool(label) for label in plan.minor_labels)
        unlabeled = sum(not label for label in plan.minor_labels)
        if max_labeled_ticks is not None and labeled > max_labeled_ticks:
            raise ValueError("labeled ticks exceed declared backend limit")
        if max_unlabeled_minor_ticks is not None and unlabeled > max_unlabeled_minor_ticks:
            raise ValueError("minor ticks exceed declared backend limit")


@dataclass(frozen=True, slots=True)
class ColorSceneUpdate:
    scene: Scene
    base_revision: int
    revision: int
    base_fingerprint: str
    scene_fingerprint: str
    affected_scale_ids: tuple[str, ...]
    affected_visual_ids: tuple[str, ...]
    affected_guide_ids: tuple[str, ...]
    invalidate_layout: bool
    invalidate_queries: bool
    invalidate_capture: bool
    required_capabilities: tuple[str, ...]


def prepare_color_scene_update(
    old: Scene, proposed: Scene, *, expected_revision: int, current_revision: int
) -> ColorSceneUpdate:
    """Preflight one complete color transaction without changing published state."""
    if (
        type(current_revision) is not int
        or current_revision < 0
        or type(expected_revision) is not int
        or expected_revision != current_revision
    ):
        raise ValueError("color update has a stale or invalid expected_revision")
    if not isinstance(old, Scene) or not isinstance(proposed, Scene):
        raise TypeError("color update requires Scene snapshots")
    from .zoom_scale import has_zoom_scale

    if has_zoom_scale(old) or has_zoom_scale(proposed):
        raise ValueError("zoom-scaled color replacements require a fresh scene render")
    _require_explicit_mutation_layout(old)
    _require_explicit_mutation_layout(proposed)
    _validate_color_graph(old)
    _validate_color_graph(proposed)
    for field in fields(old):
        if field.name not in (
            "color_scales",
            "contour_bands",
            "colorbar_guides",
            "visuals",
        ) and not same_value(getattr(old, field.name), getattr(proposed, field.name)):
            raise ValueError(f"color update cannot change {field.name}")
    if [(v.id, type(v)) for v in old.visuals] != [(v.id, type(v)) for v in proposed.visuals]:
        raise ValueError("color update cannot change visual identity/order/family")
    changed_visuals = set()
    for before, after in zip(old.visuals, proposed.visuals):
        if same_value(before, after):
            continue
        if isinstance(before, ImageVisual) and isinstance(after, ImageVisual):
            if (
                before.color_scale_id is None
                or after.color_scale_id is None
                or before.image.ndim != 2
                or after.image.ndim != 2
            ):
                raise ValueError("color update requires linked scalar images")
            allowed = {"image", "color_scale_id", "valid", "invalid_reasons"}
        elif isinstance(before, PrimitiveVisual) and isinstance(after, PrimitiveVisual):
            if (
                before.topology is not PrimitiveTopology.TRIANGLE_LIST
                or after.topology is not PrimitiveTopology.TRIANGLE_LIST
                or before.positions.shape[1] != 2
                or after.positions.shape[1] != 2
            ):
                raise ValueError("color geometry updates require flat 2D triangle lists")
            allowed = {"positions", "indices", "color_encoding"}
        elif isinstance(before, (PointVisual, PathVisual)):
            allowed = {"color_encoding"}
        elif isinstance(before, MarkerVisual):
            allowed = {"fill_color_encoding"}
        elif isinstance(before, MeshVisual):
            allowed = {"face_color_encoding"}
        else:
            raise ValueError("color update cannot change this visual family")
        if not isinstance(before, ImageVisual) and (
            _scalar_encoding(before) is None or _scalar_encoding(after) is None
        ):
            raise ValueError("color update must retain scalar source encoding")
        for field in fields(before):
            if field.name not in allowed and not same_value(
                getattr(before, field.name), getattr(after, field.name)
            ):
                raise ValueError(f"color update cannot change visual {field.name}")
        changed_visuals.add(after.id)

    def changed(before: Collection[_Identified], after: Collection[_Identified]) -> set[str]:
        a = {x.id: x for x in before}
        b = {x.id: x for x in after}
        return {
            key
            for key in a.keys() | b.keys()
            if key not in a or key not in b or not same_value(a[key], b[key])
        }

    scales = changed(old.color_scales, proposed.color_scales)
    bands = changed(old.contour_bands, proposed.contour_bands)
    guides = changed(old.colorbar_guides, proposed.colorbar_guides)
    for visual in (*old.visuals, *proposed.visuals):
        encoding = _scalar_encoding(visual)
        if _scale_id(visual) in scales or (encoding is not None and encoding.bands_id in bands):
            changed_visuals.add(visual.id)
    for guide in (*old.colorbar_guides, *proposed.colorbar_guides):
        if (
            guide.color_scale_id in scales
            or guide.body.bands_id in bands
            or set(guide.linked_visual_ids) & changed_visuals
        ):
            guides.add(guide.id)
    base = color_scene_fingerprint(old)
    fingerprint = color_scene_fingerprint(proposed)
    revision = current_revision + (base != fingerprint)
    return ColorSceneUpdate(
        old if base == fingerprint else proposed,
        current_revision,
        revision,
        base,
        fingerprint,
        tuple(sorted(scales)),
        tuple(sorted(changed_visuals)),
        tuple(sorted(guides)),
        bool(guides),
        base != fingerprint,
        base != fingerprint,
        (COLOR_SCENE_UPDATE_CAPABILITY, *required_color_capabilities(proposed)),
    )


def validate_color_scene_update(
    update: ColorSceneUpdate, current: Scene, *, current_revision: int
) -> None:
    """Recheck a prepared candidate immediately before the backend publishes it."""
    if not isinstance(update, ColorSceneUpdate):
        raise TypeError("color update must be a prepared ColorSceneUpdate")
    if (
        type(current_revision) is not int
        or current_revision != update.base_revision
        or color_scene_fingerprint(current) != update.base_fingerprint
    ):
        raise ValueError("prepared color update is stale")
    if color_scene_fingerprint(update.scene) != update.scene_fingerprint:
        raise ValueError("prepared color update fingerprint is invalid")
    expected = prepare_color_scene_update(
        current, update.scene, expected_revision=current_revision, current_revision=current_revision
    )
    if not same_value(expected, update):
        raise ValueError("prepared color update invalidation plan is invalid")


def measured_guide_query(
    scene: Scene,
    request: QueryRequest,
    *,
    body_rects: Mapping[str, tuple[float, float, float, float]],
    scene_revision: int,
) -> QueryResult:
    """Tie guide queries to one revision and the measured panel-local geometry."""
    from dataclasses import replace
    import hashlib
    from .protocol import QueryResult, QueryStatus
    from .protocol.color_guides import guide_query_result

    identity = (scene.id, scene_revision, request.panel_id, sorted(body_rects.items()))
    snapshot = "color-layout:" + hashlib.sha256(repr(identity).encode()).hexdigest()
    if request.layout_snapshot_id not in (None, snapshot):
        return QueryResult(
            request.id,
            QueryStatus.STALE,
            False,
            request.coordinate,
            diagnostic="colorbar layout or scene revision changed",
            layout_snapshot_id=snapshot,
        )
    return guide_query_result(
        scene,
        replace(request, layout_snapshot_id=snapshot),
        body_rects=body_rects,
        scene_revision=scene_revision,
    )
