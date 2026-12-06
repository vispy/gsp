"""Numerical reference for opt-in sphere Lambert arithmetic on protocol RGB."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from .view3d import View3D


def sphere_lambert_rgba(
    colors: npt.ArrayLike, normals: npt.ArrayLike, view: View3D
) -> npt.NDArray[np.float64]:
    """Shade normalized RGBA with finite, nonzero outward DATA-space normals.

    Uint8 protocol colors are normalized before arithmetic. Normals need not be
    unit length. The light is fixed in DATA coordinates and alpha is unchanged.
    """
    color: npt.NDArray[Any] = np.asarray(colors)
    rgba = color.astype(np.float64) / (255.0 if color.dtype == np.uint8 else 1.0)
    normal = np.asarray(normals, dtype=np.float64)
    if rgba.shape[-1:] != (4,) or not np.isfinite(rgba).all():
        raise ValueError("colors must be finite RGBA")
    if np.any((rgba < 0.0) | (rgba > 1.0)):
        raise ValueError("colors must be normalized RGBA or uint8")
    if normal.shape[-1:] != (3,) or not np.isfinite(normal).all():
        raise ValueError("normals must be finite DATA-space vectors")
    # Scaling before normalization also handles very large finite vectors.
    scale = np.max(np.abs(normal), axis=-1, keepdims=True)
    if np.any(scale == 0.0):
        raise ValueError("normals must be nonzero")
    normal = normal / scale
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    factor = np.full(normal.shape[:-1], view.ambient_light_intensity, dtype=np.float64)
    if view.directional_light is not None:
        light = np.asarray(view.directional_light.direction_to_light, dtype=np.float64)
        light /= np.max(np.abs(light))
        light /= np.linalg.norm(light)
        factor += view.directional_light.intensity * np.maximum(0.0, normal @ light)
    factor = np.clip(factor, 0.0, 1.0)
    result = np.empty(np.broadcast_shapes(rgba.shape[:-1], factor.shape) + (4,))
    result[..., :3] = np.clip(rgba[..., :3] * factor[..., None], 0.0, 1.0)
    result[..., 3] = rgba[..., 3]
    return result
