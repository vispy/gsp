"""Bounded value transactions for ordinary retained 2D scenes (no frame producer)."""

from dataclasses import fields, is_dataclass, replace
from typing import Any

import numpy as np

from .scene import Scene
from .protocol import ImageVisual, PointVisual
from .updates import prepare_visual_replacements

RETAINED_2D_CAPABILITY = "scene.update.retained_2d.v1"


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
    if scene.figure_layers or scene.views3d or not scene.views2d:
        raise ValueError("retained 2D profile requires ordinary 2D views without figure layers")
    if any(type(v) not in (PointVisual, ImageVisual) for v in scene.visuals):
        raise ValueError("retained 2D profile supports point/image visuals only")


def prepare_retained_2d_update(old: Scene, proposed: Scene) -> Scene:
    """Validate the entire transaction and reuse unchanged immutable visual values.

    Panel/layout/guide/topology changes require a new scene. This profile retains
    point counts, image dimensions and storage kinds. View ranges may change.
    """
    require_retained_2d(old)
    require_retained_2d(proposed)
    for f in fields(old):
        if f.name not in ("visuals", "views2d") and not same_value(
            getattr(old, f.name), getattr(proposed, f.name)
        ):
            raise ValueError(f"retained 2D update cannot change {f.name}; recreate the figure")
    if len(old.views2d) != len(proposed.views2d):
        raise ValueError("retained 2D update cannot change view topology")
    for before, after in zip(old.views2d, proposed.views2d):
        if not same_value(replace(before, x_range=after.x_range, y_range=after.y_range), after):
            raise ValueError("retained 2D update can change only view ranges")
    if [(v.id, type(v)) for v in old.visuals] != [(v.id, type(v)) for v in proposed.visuals]:
        raise ValueError("retained 2D update cannot change visual topology")
    replacements = tuple(
        replace(
            b,
            **{
                f.name: getattr(a, f.name)
                for f in fields(a)
                if same_value(getattr(a, f.name), getattr(b, f.name))
            },
        )
        for a, b in zip(old.visuals, proposed.visuals)
        if not same_value(a, b)
    )
    visuals = prepare_visual_replacements(old, replacements)  # type: ignore[arg-type]
    return replace(proposed, visuals=visuals)
