"""Validation for the bounded retained point-update extension.

This local session extension is deliberately smaller than a command server:
it replaces values on an existing point visual without changing scene topology.
"""

from dataclasses import replace

import numpy as np

from .scene import Scene, SceneVisual, _require_explicit_mutation_layout
from .protocol import FigureImageLayer, PointVisual, ImageVisual, VisualTransformBinding
from .protocol.figure_layers import validate_figure_layer_size

POINT_UPDATE_CAPABILITY = "scene.update.points.v1"
FIGURE_LAYERS_CAPABILITY = "scene.figure_image_layers.v1"


def prepare_figure_layer_update(
    scene: Scene,
    layers: tuple[FigureImageLayer, ...],
    *,
    expected_revision: int,
    current_revision: int,
    width: int,
    height: int,
) -> Scene:
    """Preflight a complete, same-target layer replacement with no side effects."""
    _require_explicit_mutation_layout(scene)
    if type(expected_revision) is not int or expected_revision != current_revision:
        raise ValueError("figure layer update has a stale or invalid expected_revision")
    if not scene.figure_layers:
        raise ValueError("scene has no retained figure layers")
    if not isinstance(layers, tuple) or any(not isinstance(x, FigureImageLayer) for x in layers):
        raise TypeError("layers must be a tuple of FigureImageLayer values")
    if [(x.id, x.phase, x.order) for x in layers] != [
        (x.id, x.phase, x.order) for x in scene.figure_layers
    ]:
        raise ValueError("figure layer update cannot change layer topology or order")
    validate_figure_layer_size(layers, width, height)
    return replace(scene, figure_layers=layers)


def _same_transform(a: VisualTransformBinding | None, b: VisualTransformBinding | None) -> bool:
    if a is b:
        return True
    if a is None or b is None or a.ref != b.ref:
        return False
    if a.inline is None or b.inline is None:
        return a.inline is b.inline
    return a.inline.kind is b.inline.kind and np.array_equal(a.inline.matrix, b.inline.matrix)


def prepare_point_update(scene: Scene, visual: PointVisual) -> Scene:
    """Validate a value replacement completely before touching a renderer."""
    _require_explicit_mutation_layout(scene)
    if not isinstance(visual, PointVisual):
        raise TypeError("update_point requires a PointVisual")
    existing = next((item for item in scene.visuals if item.id == visual.id), None)
    if not isinstance(existing, PointVisual):
        raise ValueError(f"unknown retained point visual {visual.id!r}")
    if existing.zoom_scale.zoom_scale or visual.zoom_scale.zoom_scale:
        raise ValueError("zoom-scaled point replacements require a fresh scene render")
    attachment = scene.attachment_for_visual(visual.id)
    if not attachment.visible:
        raise ValueError("update_point does not support hidden attachments")
    if existing.blend != visual.blend:
        raise ValueError("update_point cannot change blend mode")
    if existing.positions.shape != visual.positions.shape:
        raise ValueError("update_point cannot change point count or dimension")
    if existing.coordinate_space is not visual.coordinate_space:
        raise ValueError("update_point cannot change coordinate space")
    if not _same_transform(existing.transform, visual.transform):
        raise ValueError("update_point cannot change transform binding")
    a, b = existing.color_encoding, visual.color_encoding
    from .protocol.color import ColorMapRef, ExtremeColors, LinearNormalize
    from .protocol.color_mapping import encoding_requires_color_plan

    scales = {scale.id: scale for scale in scene.color_scales}
    for encoding in (a, b):
        if encoding is None:
            continue
        scale = scales.get(encoding.color_scale_id)
        # A value-only update never replaces the scale. With the stock endpoint
        # colors, a finite named linear scale has the same lookup in either clip
        # mode. Keep the original clip mode for semantic inspection.
        if encoding_requires_color_plan(encoding) or (
            scale is not None
            and (
                not isinstance(scale.colormap, ColorMapRef)
                or not isinstance(scale.normalize, LinearNormalize)
                or scale.extremes != ExtremeColors()
            )
        ):
            raise ValueError(
                "color-plan values require a complete color scene update; legacy point/frame updates are unsupported"
            )
    if (a is None) != (b is None) or (
        a is not None
        and b is not None
        and (
            a.slot is not b.slot or a.domain is not b.domain or a.color_scale_id != b.color_scale_id
        )
    ):
        raise ValueError("update_point cannot change scalar color binding")
    return replace(
        scene, visuals=tuple(visual if item.id == visual.id else item for item in scene.visuals)
    )


def prepare_visual_replacements(
    scene: Scene, replacements: tuple[PointVisual | ImageVisual, ...]
) -> tuple[SceneVisual, ...]:
    """Validate one bounded batch without changing any source or backend state.

    This profile retains point count/dimension and RGBA8 image shape. Other
    structural changes require a full render. Unchanged visuals must be omitted.
    """
    _require_explicit_mutation_layout(scene)
    if type(replacements) is not tuple:
        raise TypeError("frame visuals must be a tuple")
    old = {visual.id: visual for visual in scene.visuals}
    new: dict[str, PointVisual | ImageVisual] = {}
    for visual in replacements:
        if type(visual) not in (PointVisual, ImageVisual):
            raise TypeError("frame replacements require exact PointVisual or ImageVisual types")
        if visual.id in new:
            raise ValueError("duplicate visual replacement")
        existing = old.get(visual.id)
        if existing is None or type(existing) is not type(visual):
            raise ValueError("replacement requires an existing visual of the same type")
        if visual is existing:
            raise ValueError("unchanged visual must be omitted from replacements")
        if not scene.attachment_for_visual(visual.id).visible:
            raise ValueError("frame replacements require a visible attachment")
        if isinstance(visual, PointVisual):
            assert isinstance(existing, PointVisual)
            prepare_point_update(scene, visual)
            if (existing.colors is None) != (visual.colors is None):
                raise ValueError(
                    "point update cannot change color storage kind; render a new scene"
                )
            if np.isscalar(existing.sizes) != np.isscalar(visual.sizes):
                raise ValueError("point update cannot change size storage kind; render a new scene")
        else:
            assert isinstance(existing, ImageVisual)
            for image in (existing.image, visual.image):
                if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 4:
                    raise ValueError("frame image updates require uint8 RGBA; render a new scene")
            if existing.image.shape != visual.image.shape:
                raise ValueError("image update cannot change shape; render a new scene")
            if any(
                getattr(existing, field) != getattr(visual, field)
                for field in (
                    "coordinate_space",
                    "interpolation",
                    "origin",
                    "colormap",
                    "clim",
                    "color_scale_id",
                )
            ):
                raise ValueError(
                    "image update cannot change sampling or color binding; render a new scene"
                )
        new[visual.id] = visual
    if not new:
        return scene.visuals
    return tuple(new.get(visual.id, visual) for visual in scene.visuals)
