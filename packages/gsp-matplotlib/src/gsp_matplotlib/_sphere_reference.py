"""Lambert-shaded disk reference; projected silhouette and depth remain adaptations."""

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

from gsp.protocol import View3D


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
        for (x, y), fraction, color in zip(offsets, diameter_fractions, colors, strict=True):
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
            stamp.set_data(rgba)
            stamp.set_clip_path(axes.patch)
            self._stamps.append(stamp)

    def draw(self, renderer: RendererBase) -> None:
        if self.get_visible():
            for stamp in self._stamps:
                stamp.set_alpha(self.get_alpha())
                stamp.draw(renderer)
        self.stale = False
