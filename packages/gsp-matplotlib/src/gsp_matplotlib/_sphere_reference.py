"""Legacy circles and opt-in ray/sphere stamps with center painter ordering."""

from __future__ import annotations

from typing import Any
import math

import matplotlib.axes
from matplotlib.backend_bases import RendererBase
from matplotlib.collections import PathCollection
from matplotlib.image import AxesImage
from matplotlib.path import Path
from matplotlib.transforms import Affine2D, IdentityTransform
import numpy as np
import numpy.typing as npt

from gsp.protocol import View3D, PerspectiveProjection3D
from gsp.protocol.view3d import unproject_view3d_plot_ndc_point
from gsp.protocol.sphere_shading import sphere_lambert_rgba


class SphereReferenceCollection(PathCollection):
    """Keep collection identity/centres while drawing one shaded disk per sphere.

    Stamps belong to this collection, so its painter order, visibility and lifetime
    cover the complete reference. They are never added as independent axes artists.
    """

    def __init__(
        self,
        axes: matplotlib.axes.Axes,
        offsets: npt.NDArray[Any],
        areas: npt.NDArray[Any] | float,
        colors: npt.NDArray[Any],
        diameter_fractions: npt.NDArray[Any],
        view: View3D,
        *,
        centers: npt.NDArray[Any] | None = None,
        radii: npt.NDArray[Any] | None = None,
    ) -> None:
        super().__init__(
            [Path.unit_circle().transformed(Affine2D().scale(0.5))],
            sizes=areas,
            offsets=offsets,
            offset_transform=axes.transAxes,
            facecolors=colors,
            edgecolors="none",
            linewidths=0.0,
        )
        self.set_transform(IdentityTransform())
        self._stamps: list[AxesImage] = []
        basis = view.camera.basis()
        light = view.directional_light
        direction = (
            np.asarray(light.direction_to_light, dtype=float) if light is not None else np.zeros(3)
        )
        if light is not None:
            direction /= np.linalg.norm(direction)
        # World-space direction represented in the current camera frame.
        screen_light = np.array(
            [
                np.dot(direction, basis.right),
                np.dot(direction, basis.true_up),
                -np.dot(direction, basis.forward),
            ]
        )
        intensity = light.intensity if light is not None else 0.0
        aspect = float(axes.bbox.width / axes.bbox.height)
        for index, ((x, y), fraction, color) in enumerate(
            zip(offsets, diameter_fractions, colors, strict=True)
        ):
            diameter = abs(float(fraction))
            if not math.isfinite(diameter) or diameter <= 0.0:
                continue
            size = min(256, max(32, math.ceil(diameter * axes.bbox.width) + 2))
            grid = np.linspace(-1.0, 1.0, size)
            nx, ny = np.meshgrid(grid, grid)
            radius2 = nx * nx + ny * ny
            nz = np.sqrt(np.maximum(0.0, 1.0 - radius2))
            diffuse = np.maximum(
                0.0, nx * screen_light[0] + ny * screen_light[1] + nz * screen_light[2]
            )
            factor = np.clip(view.ambient_light_intensity + intensity * diffuse, 0.0, 1.0)
            rgba = np.empty((size, size, 4), dtype=float)
            rgba[:, :, :3] = color[:3] * factor[:, :, None]
            # A one-pixel coverage transition avoids a jagged circular outline.
            coverage = np.clip((1.0 - np.sqrt(radius2)) * (size - 1) / 2.0 + 0.5, 0.0, 1.0)
            rgba[:, :, 3] = color[3] * coverage
            rx, ry = diameter / 2.0, diameter * aspect / 2.0
            stamp = AxesImage(
                axes,
                origin="lower",
                interpolation="bilinear",
                extent=(x - rx, x + rx, y - ry, y + ry),
                transform=axes.transAxes,
            )
            if centers is not None and radii is not None:
                rgba, extent = sphere_ray_stamp(
                    centers[index], float(radii[index]), color, view, aspect, size
                )
                stamp.set_extent(extent)
            stamp.set_data(rgba)
            stamp.set_clip_path(axes.patch)
            self._stamps.append(stamp)

    def draw(self, renderer: RendererBase) -> None:
        if self.get_visible():
            for stamp in self._stamps:
                stamp.set_alpha(self.get_alpha())
                stamp.draw(renderer)
        self.stale = False


def sphere_ray_stamp(
    center: npt.ArrayLike,
    radius: float,
    color: npt.ArrayLike,
    view: View3D,
    aspect: float,
    size: int,
) -> tuple[npt.NDArray[np.float64], tuple[float, float, float, float]]:
    """Intersect canonical camera rays with one sphere, without a shared depth buffer."""
    center = np.asarray(center, dtype=np.float64)
    basis = view.camera.basis()
    relative = center - np.asarray(view.camera.eye)
    cx, cy, cz = (
        float(relative @ np.asarray(axis)) for axis in (basis.right, basis.true_up, basis.forward)
    )
    projection = view.projection
    if isinstance(projection, PerspectiveProjection3D):
        if cz <= radius:
            raise NotImplementedError("sphere Lambert reference requires sphere ahead of camera")
        aspect = projection.aspect_ratio if projection.aspect_ratio is not None else aspect
        ty = math.tan(math.radians(projection.fov_y_degrees) / 2.0)

        def bounds(value: float, scale: float) -> tuple[float, float]:
            root = radius * math.sqrt(value * value + cz * cz - radius * radius)
            denom = (cz * cz - radius * radius) * scale
            return ((value * cz - root) / denom, (value * cz + root) / denom)

        xmin, xmax = bounds(cx, ty * aspect)
        ymin, ymax = bounds(cy, ty)
    else:
        x0, x1 = projection.xlim
        y0, y1 = projection.ylim
        xmin, xmax = (-1 + 2 * (cx + sign * radius - x0) / (x1 - x0) for sign in (-1, 1))
        ymin, ymax = (-1 + 2 * (cy + sign * radius - y0) / (y1 - y0) for sign in (-1, 1))
    nx, ny = np.meshgrid(np.linspace(xmin, xmax, size), np.linspace(ymin, ymax, size))

    def plane(depth: float) -> npt.NDArray[np.float64]:
        origin = np.asarray(
            unproject_view3d_plot_ndc_point(view, (0.0, 0.0, depth), aspect_ratio=aspect)
        )
        dx = (
            np.asarray(
                unproject_view3d_plot_ndc_point(view, (1.0, 0.0, depth), aspect_ratio=aspect)
            )
            - origin
        )
        dy = (
            np.asarray(
                unproject_view3d_plot_ndc_point(view, (0.0, 1.0, depth), aspect_ratio=aspect)
            )
            - origin
        )
        return np.asarray(origin + nx[..., None] * dx + ny[..., None] * dy, dtype=np.float64)

    origin = plane(-1.0)
    direction = plane(1.0) - origin
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    offset = origin - center
    b = np.sum(offset * direction, axis=-1)
    discriminant = b * b - (np.sum(offset * offset, axis=-1) - radius * radius)
    distance = -b - np.sqrt(np.maximum(discriminant, 0.0))
    hit = (discriminant >= 0.0) & (distance >= 0.0)
    normal = (offset + distance[..., None] * direction) / radius
    normal[~hit] = -np.asarray(basis.forward)
    rgba = sphere_lambert_rgba(color, normal, view)
    rgba[..., 3] *= hit
    return rgba, ((xmin + 1) / 2, (xmax + 1) / 2, (ymin + 1) / 2, (ymax + 1) / 2)
