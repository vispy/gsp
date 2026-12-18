"""Bounded value transactions for ordinary retained 2D scenes (no frame producer)."""

from dataclasses import fields, is_dataclass, replace
from typing import Any

import numpy as np

from .scene import SceneVisual, Scene, _require_explicit_mutation_layout
from .protocol import (
    ImageVisual,
    MarkerVisual,
    PointVisual,
    PathVisual,
    PathCoverage,
    PrimitiveVisual,
    TextVisual,
    StockMarkerBatchV1,
)
from .updates import prepare_visual_replacements

RETAINED_2D_CAPABILITY = "scene.update.retained_2d.v1"


class RetainedStructureError(ValueError):
    """The edit changes scene structure and was rejected before native mutation.

    A producer that owns the session may attempt a fresh render of the proposed
    scene. The new scene must independently pass the host's normal validation.
    """


def same_value(a: Any, b: Any) -> bool:
    """Compare immutable protocol values, including array payloads, by value."""
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return bool(a.dtype == b.dtype and np.array_equal(a, b))
    if is_dataclass(a) and not isinstance(a, type):
        return all(same_value(getattr(a, f.name), getattr(b, f.name)) for f in fields(a))
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(same_value(x, y) for x, y in zip(a, b))
    return bool(a == b)


def require_retained_2d(scene: Scene) -> None:
    if not isinstance(scene, Scene):
        raise TypeError("retained 2D operations require a Scene")
    _require_explicit_mutation_layout(scene)
    if scene.figure_layers or scene.views3d or not scene.views2d:
        raise ValueError("retained 2D profile requires ordinary 2D views without figure layers")
    from .protocol.stock_markers import _validate_batch

    for visual in scene.visuals:
        if isinstance(visual, StockMarkerBatchV1):
            _validate_batch(visual)
    if any(
        not any(
            type(v) is cls
            for cls in (
                PointVisual,
                ImageVisual,
                PathVisual,
                PrimitiveVisual,
                MarkerVisual,
                TextVisual,
                StockMarkerBatchV1,
            )
        )
        for v in scene.visuals
    ):
        raise ValueError(
            "retained 2D profile supports point/image/path/primitive/marker/text/stock visuals only"
        )


def _require_same_outline(old: MarkerVisual, new: MarkerVisual) -> None:
    """Keep the outline and source rows of a vector symbol batch; its paint may change."""
    before, after = old.symbol, new.symbol
    if (
        before is None
        or after is None
        or (before.kind, before.vertices, before.codes) != (after.kind, after.vertices, after.codes)
    ):
        raise RetainedStructureError("retained marker update cannot change the symbol outline")
    if not same_value(old.source_indices, new.source_indices):
        raise RetainedStructureError("retained marker update cannot change source_indices")


def _ranges_only(old: Scene, proposed: Scene) -> bool:
    """Recognize a camera-only copy of an already checked retained scene.

    No equality-based shortcuts for payloads. An independently supplied layout,
    visual tuple or other field must go through full structural preflight.
    """
    if type(old) is not Scene or type(proposed) is not Scene:
        return False
    if (
        any(
            getattr(old, f.name) is not getattr(proposed, f.name)
            for f in fields(old)
            if f.name not in ("views2d", "background_rgba")
        )
        or old.background_rgba != proposed.background_rgba
        or len(old.views2d) != len(proposed.views2d)
    ):
        return False
    return all(
        same_value(replace(a, x_range=b.x_range, y_range=b.y_range), b)
        for a, b in zip(old.views2d, proposed.views2d)
    )


def prepare_retained_2d_update(old: Scene, proposed: Scene) -> Scene:
    """Validate the entire transaction and reuse unchanged immutable visual values.

    Panel/layout/guide/topology changes require a new scene. This profile retains
    point counts, path partitions/style, primitive vertex counts/topology/indices,
    marker counts/shapes/stroke style, image dimensions and storage kinds. Vector
    marker symbols retain only their count, outline and source rows. Text visuals are retained unchanged. View ranges may change.
    """
    require_retained_2d(old)
    require_retained_2d(proposed)
    from .zoom_scale import has_zoom_scale

    if (has_zoom_scale(old) or has_zoom_scale(proposed)) and (
        len(old.visuals) != len(proposed.visuals)
        or any(a is not b for a, b in zip(old.visuals, proposed.visuals))
    ):
        raise ValueError("zoom-scaled retained updates require unchanged visual objects")
    for f in fields(old):
        if f.name not in ("visuals", "views2d") and not same_value(
            getattr(old, f.name), getattr(proposed, f.name)
        ):
            error = (
                RetainedStructureError
                if f.name
                in (
                    "attachments",
                    "panel_text_guides",
                    "legend_guides",
                    "figure_title_guides",
                )
                else ValueError
            )
            raise error(f"retained 2D update cannot change {f.name}; recreate the figure")
    if len(old.views2d) != len(proposed.views2d):
        raise ValueError("retained 2D update cannot change view topology")
    for before, after in zip(old.views2d, proposed.views2d):
        if not same_value(replace(before, x_range=after.x_range, y_range=after.y_range), after):
            raise ValueError("retained 2D update can change only view ranges")
    if [(v.id, type(v)) for v in old.visuals] != [(v.id, type(v)) for v in proposed.visuals]:
        raise RetainedStructureError("retained 2D update cannot change visual topology")
    for old_visual, new_visual in zip(old.visuals, proposed.visuals):
        if type(old_visual) is StockMarkerBatchV1 and not same_value(old_visual, new_visual):
            raise ValueError("stock markers require prepare_stock_marker_replacement")
    for before_visual, after_visual in zip(old.visuals, proposed.visuals, strict=True):
        if isinstance(before_visual, PointVisual) and isinstance(after_visual, PointVisual):
            if before_visual.blend != after_visual.blend:
                raise RetainedStructureError("retained point update cannot change blend mode")
            if not same_value(before_visual.source_indices, after_visual.source_indices):
                raise RetainedStructureError("retained point update cannot change source_indices")
            if before_visual.positions.shape[0] != after_visual.positions.shape[0]:
                raise RetainedStructureError("update_point cannot change point count or dimension")
    # Compare each payload once. A changed position array used to be compared
    # both when detecting the edit and when collecting reusable fields.
    replacements: list[SceneVisual] = []
    for before_visual, after_visual in zip(old.visuals, proposed.visuals, strict=True):
        if before_visual is after_visual:
            continue
        attributes = fields(after_visual)
        reused = {
            field.name: getattr(before_visual, field.name)
            for field in attributes
            if same_value(getattr(before_visual, field.name), getattr(after_visual, field.name))
        }
        if len(reused) != len(attributes):
            replacements.append(replace(after_visual, **reused))
    if any(isinstance(v, TextVisual) for v in replacements):
        raise RetainedStructureError(
            "retained 2D update cannot change text visuals; recreate the figure"
        )
    paths = {v.id: v for v in replacements if isinstance(v, PathVisual)}
    previous = {v.id: v for v in old.visuals}
    for path in paths.values():
        prior_path = previous[path.id]
        assert isinstance(prior_path, PathVisual)
        if (
            prior_path.coverage is PathCoverage.SINGLE_PAINT_RECTANGLE
            or path.coverage is PathCoverage.SINGLE_PAINT_RECTANGLE
        ):
            raise ValueError("single-paint rectangles require prepare_path_rectangle_replacement")
        if prior_path.positions.shape != path.positions.shape:
            raise RetainedStructureError(
                "retained path update cannot change vertex count or dimension"
            )
        for field in fields(path):
            if field.name not in ("positions", "colors", "widths") and not same_value(
                getattr(prior_path, field.name), getattr(path, field.name)
            ):
                raise ValueError(f"retained path update cannot change {field.name}")
        if np.isscalar(prior_path.widths) != np.isscalar(path.widths):
            raise ValueError("retained path update cannot change width storage kind")
    primitives = {v.id: v for v in replacements if isinstance(v, PrimitiveVisual)}
    for primitive in primitives.values():
        prior_primitive = previous[primitive.id]
        assert isinstance(prior_primitive, PrimitiveVisual)
        if prior_primitive.positions.shape != primitive.positions.shape:
            raise ValueError("retained primitive update cannot change vertex count or dimension")
        for field in fields(primitive):
            if field.name not in ("positions", "colors") and not same_value(
                getattr(prior_primitive, field.name), getattr(primitive, field.name)
            ):
                raise ValueError(f"retained primitive update cannot change {field.name}")
        if np.asarray(prior_primitive.colors).shape != np.asarray(primitive.colors).shape:
            raise ValueError("retained primitive update cannot change color storage kind")
    markers = {v.id: v for v in replacements if isinstance(v, MarkerVisual)}
    for marker in markers.values():
        prior_marker = previous[marker.id]
        assert isinstance(prior_marker, MarkerVisual)
        if prior_marker.positions.shape != marker.positions.shape:
            raise RetainedStructureError(
                "retained marker update cannot change marker count or dimension"
            )
        if marker.symbol is not None or prior_marker.symbol is not None:
            _require_same_outline(prior_marker, marker)
            continue
        if prior_marker.fill_color_encoding is not None or marker.fill_color_encoding is not None:
            raise ValueError("retained marker update requires direct fill colors")
        if not same_value(prior_marker.source_indices, marker.source_indices):
            raise RetainedStructureError("retained marker update cannot change source_indices")
        for field in fields(marker):
            if field.name not in ("positions", "fill_colors", "sizes", "angle") and not same_value(
                getattr(prior_marker, field.name), getattr(marker, field.name)
            ):
                raise ValueError(f"retained marker update cannot change {field.name}")
        if np.isscalar(prior_marker.sizes) != np.isscalar(marker.sizes):
            raise ValueError("retained marker update cannot change size storage kind")
    # Coordinated frame producers keep their original point/image-only contract.
    values = prepare_visual_replacements(
        old,
        tuple(v for v in replacements if isinstance(v, (PointVisual, ImageVisual))),
    )
    direct: dict[str, SceneVisual] = {**paths, **primitives, **markers}
    visuals = tuple(direct.get(v.id, v) for v in values) if direct else values
    return replace(proposed, visuals=visuals)
