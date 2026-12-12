"""ARCH-XFORM-1 X4 in the Matplotlib reference adapter: projected (polar) View2D panels.

The reference draws a projected view on an ordinary Cartesian Matplotlib axes, not on a
``projection="polar"`` axes, so that none of Matplotlib's automatic polar decorations
(grid, spine, theta and r tick labels, round background patch) appear without a scene
record asking for them. Polar guide records are a later stage.

- DATA positions keep their producer values. Every DATA artist of the panel carries
  ``ProjectionTransform + axes.transData``, which runs the core float64 registry math
  (``view_project``), so retained point updates and offsets stay in DATA units.
- ``CHORD`` attachments transform vertices only. ``DATA`` attachments (paths and segments)
  are subdivided in scaled ``(theta, f_r(r))`` space before projection, so edges follow the
  transform, like Matplotlib's ``Path._interpolation_steps`` on polar axes.
- The axes limits are the tight projected box (the native fit, not Matplotlib's square
  sector padding) with equal aspect, placed by ``aspect_anchor``.
- DATA artists are clipped to the drawn region (angle range, hole and spine), as
  Matplotlib clips to the polar axes patch.
- DATA images are resampled through the exact float64 inverse at the figure's pixel
  resolution: an output pixel shows the texel under ``view_unproject`` of its centre, and
  pixels whose inverse falls outside the image extent stay transparent.
- Live navigation and retained image updates on projected panels are refused by name in v1.
  Item queries (``_polar_query``, ARCH-POLAR-1 P6) hit the drawn geometry and report the exact
  ``(theta, r)`` read-out of the hit pixel; the polar guide is ``_polar_guides``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import matplotlib.patches
import matplotlib.path
import matplotlib.transforms
import numpy as np
from gsp.protocol import (
    ColorScale,
    CoordinateSpace,
    CoordTransformDiagnosticCode,
    ImageInterpolation,
    ImageOrigin,
    ImageVisual,
    Interpolation,
    MeshVisual,
    PolarAxisGuide,
    PrimitiveVisual,
    VectorVisual,
    View2D,
    ViewKind,
    polar_guide_for_view,
    projected_box,
    view_project,
    view_unproject,
)

_PLAN_ATTR = "_gsp_xform_plan"
_FIELD = CoordTransformDiagnosticCode.PROJECTED_FIELD_UNSUPPORTED.value
_INTERP = CoordTransformDiagnosticCode.INTERPOLATION_NOT_SUPPORTED.value
DATA_STEP_RADIANS = math.pi / 720.0
"""Largest angle step of a DATA-interpolated edge (0.25 degree)."""
_MAX_DATA_STEPS = 1 << 16
_MAX_IMAGE_SIDE = 4096
_CHORD_ONLY_FAMILIES = (MeshVisual, PrimitiveVisual, VectorVisual)


def projected_view(view: Any) -> bool:
    return isinstance(view, View2D) and view.kind is ViewKind.VIEW2D_PROJECTED


def refuse_unrealized_xform(scene: Any, *, consumed_layout: bool) -> None:
    """Refuse, by name, the projected-view fields the reference does not draw."""
    projected = {view.id for view in scene.views2d if projected_view(view)}
    if not projected:
        return
    if consumed_layout:
        raise ValueError(
            f"{_FIELD}: projected views need adapter-resolved layout, not a consumed layout "
            "snapshot"
        )
    if scene.figure_layers:
        raise ValueError(f"{_FIELD}: figure layers on a scene with projected views")
    visuals = {visual.id: visual for visual in scene.visuals}
    for attachment in scene.attachments:
        if attachment.view_id not in projected:
            continue
        visual = visuals[attachment.visual_id]
        if attachment.interpolation is Interpolation.DATA and isinstance(
            visual, _CHORD_ONLY_FAMILIES
        ):
            raise ValueError(
                f"{_INTERP}: DATA interpolation of {type(visual).__name__} {visual.id!r} on "
                "a projected view (the reference follows the projection only for paths and "
                "segments)"
            )
        if (
            isinstance(visual, ImageVisual)
            and visual.coordinate_space is CoordinateSpace.DATA
            and visual.interpolation is ImageInterpolation.HANNING
        ):
            raise ValueError(f"{_FIELD}: hanning image {visual.id!r} on a projected view")


@dataclass
class XformPlan:
    """Projection lowering of one View2D panel."""

    view: View2D
    data_visual_ids: frozenset[str]
    # ARCH-POLAR-1 P6: the view's PolarAxisGuide (None draws no decorations).
    polar_guide: PolarAxisGuide | None = None

    def transform(self, visual_id: str) -> ProjectionTransform:
        return ProjectionTransform(self.view, data=visual_id in self.data_visual_ids)


def plan_xform(scene: Any, view: View2D | None) -> XformPlan | None:
    """The projection plan of one panel view, or None for Cartesian views."""
    if not projected_view(view):
        return None
    assert view is not None
    return XformPlan(
        view=view,
        data_visual_ids=frozenset(
            item.visual_id
            for item in scene.attachments
            if item.view_id == view.id and item.interpolation is Interpolation.DATA
        ),
        polar_guide=polar_guide_for_view(scene, view.id),
    )


def install_xform(axes: Any, plan: XformPlan | None) -> None:
    setattr(axes, _PLAN_ATTR, plan)


def xform_plan(axes: Any) -> XformPlan | None:
    return getattr(axes, _PLAN_ATTR, None)


class ProjectionTransform(matplotlib.transforms.Transform):
    """DATA ``(theta, r)`` to the rotated projected plane, by the core float64 math."""

    input_dims = 2
    output_dims = 2
    is_separable = False
    has_inverse = True

    def __init__(self, view: View2D, *, data: bool = False) -> None:
        super().__init__()
        self._view = view
        self._data = data

    def transform_non_affine(self, values: Any) -> np.ndarray:
        array = np.asarray(values, dtype=np.float64)
        out = view_project(self._view, array.reshape(-1, 2))
        return out.reshape(array.shape)

    def transform_path_non_affine(self, path: matplotlib.path.Path) -> matplotlib.path.Path:
        if not self._data or len(np.asarray(path.vertices)) < 2:
            return matplotlib.path.Path(self.transform_non_affine(path.vertices), path.codes)
        vertices, codes = _data_interpolated(self._view, path)
        return matplotlib.path.Path(self.transform_non_affine(vertices), codes)

    def inverted(self) -> matplotlib.transforms.Transform:
        return _InverseProjectionTransform(self._view)


class _InverseProjectionTransform(matplotlib.transforms.Transform):
    input_dims = 2
    output_dims = 2
    is_separable = False
    has_inverse = True

    def __init__(self, view: View2D) -> None:
        super().__init__()
        self._view = view

    def transform_non_affine(self, values: Any) -> np.ndarray:
        array = np.asarray(values, dtype=np.float64)
        return view_unproject(self._view, array.reshape(-1, 2)).reshape(array.shape)

    def inverted(self) -> matplotlib.transforms.Transform:
        return ProjectionTransform(self._view)


def _data_interpolated(
    view: View2D, path: matplotlib.path.Path
) -> tuple[np.ndarray, np.ndarray | None]:
    """Subdivide straight DATA edges in scaled ``(theta, f_r(r))`` space."""
    Path = matplotlib.path.Path
    vertices = np.asarray(path.vertices, dtype=np.float64)
    codes = None if path.codes is None else np.asarray(path.codes)
    if codes is not None and np.any((codes == Path.CURVE3) | (codes == Path.CURVE4)):
        return vertices, codes
    scaled = vertices.copy()
    scaled[:, 1] = view.y_scale.forward(vertices[:, 1])
    out_v: list[np.ndarray] = [scaled[:1]]
    out_c: list[np.ndarray] = [np.array([Path.MOVETO if codes is None else codes[0]])]
    for i in range(1, len(scaled)):
        code = Path.LINETO if codes is None else codes[i]
        a, b = scaled[i - 1], scaled[i]
        steps = 1
        if code == Path.LINETO and np.isfinite(a).all() and np.isfinite(b).all():
            steps = int(
                min(_MAX_DATA_STEPS, max(1, math.ceil(abs(b[0] - a[0]) / DATA_STEP_RADIANS)))
            )
        if steps == 1:
            out_v.append(b[None, :])
            out_c.append(np.array([code]))
            continue
        t = np.arange(1, steps + 1, dtype=np.float64)[:, None] / steps
        out_v.append(a + (b - a) * t)
        out_c.append(np.full(steps, Path.LINETO))
    new_scaled = np.concatenate(out_v)
    data = new_scaled.copy()
    data[:, 1] = view.y_scale.inverse(new_scaled[:, 1])
    return data, np.concatenate(out_c).astype(Path.code_type)


def configure_projected_axes(axes: Any, view: View2D) -> None:
    """Tight projected box limits, no Cartesian decorations and no live navigation (v1)."""
    x0, x1, y0, y1 = projected_box(view)
    axes.set_xlim(x0, x1)
    axes.set_ylim(y0, y1)
    axes.set_aspect("auto")
    axes.set_axis_off()
    axes.set_navigate(False)


def region_patch(axes: Any, view: View2D) -> matplotlib.patches.Wedge:
    """The drawn region (angle range, hole, spine) as a clip patch in the projected plane."""
    projection = view.projection
    assert projection is not None
    offset = projection.params["theta_offset"]
    direction = projection.params["theta_direction"]
    t0, t1 = view.x_range
    scaled = view.y_scale.forward(np.array(view.y_range, dtype=np.float64))
    origin = projection.params.get("r_origin")
    rho0 = float(view.y_scale.forward(min(view.y_range) if origin is None else origin))
    inner = max(0.0, float(np.min(scaled)) - rho0)
    outer = float(np.max(scaled)) - rho0
    if t1 - t0 >= 2.0 * math.pi * (1.0 - 1e-12):
        theta1, theta2 = 0.0, 360.0
    else:
        a, b = sorted((offset + direction * t0, offset + direction * t1))
        theta1, theta2 = math.degrees(a), math.degrees(b)
    return matplotlib.patches.Wedge(
        (0.0, 0.0),
        outer,
        theta1,
        theta2,
        width=(outer - inner) if inner > 0.0 else None,
        transform=axes.transData,
    )


def apply_projected_clip(axes: Any, visual: Any, rendered: object) -> None:
    """Clip a DATA visual's artists to the drawn region of the panel's projected view."""
    plan = xform_plan(axes)
    if plan is None or getattr(visual, "coordinate_space", None) is not CoordinateSpace.DATA:
        return
    artists = rendered if isinstance(rendered, tuple) else (rendered,)
    for artist in artists:
        if hasattr(artist, "set_clip_path"):
            artist.set_clip_on(True)
            artist.set_clip_path(region_patch(axes, plan.view))


def render_projected_image(
    axes: Any,
    visual: ImageVisual,
    plan: XformPlan,
    *,
    color_scales: Mapping[str, ColorScale] | None,
    mapped: np.ndarray | None,
) -> Any:
    """Resample a DATA image through the float64 inverse onto the projected box."""
    view = plan.view
    x0, x1, y0, y1 = projected_box(view)
    ratio = (y1 - y0) / (x1 - x0)
    width_px, height_px = axes.figure.bbox.width, axes.figure.bbox.height
    nx = int(min(_MAX_IMAGE_SIDE, max(2, math.ceil(min(width_px, height_px / ratio)))))
    ny = int(min(_MAX_IMAGE_SIDE, max(2, math.ceil(nx * ratio))))
    px = x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx
    py = y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny
    gx, gy = np.meshgrid(px, py)
    data = view_unproject(view, np.column_stack([gx.ravel(), gy.ravel()]))
    source = mapped if mapped is not None else visual.image
    sampled, inside = sample_image(
        source,
        visual.extent,
        data,
        origin=visual.origin,
        linear=visual.interpolation is ImageInterpolation.LINEAR,
    )
    shape = (ny, nx) + source.shape[2:]
    sampled = sampled.reshape(shape)
    inside = inside.reshape(ny, nx)
    kwargs: dict[str, Any] = {}
    if source.ndim == 2:
        out: Any = np.ma.masked_array(sampled, mask=~inside)
        kwargs["cmap"] = visual.colormap.value if visual.colormap is not None else "gray"
        if visual.clim is not None:
            kwargs["vmin"], kwargs["vmax"] = visual.clim
        else:
            values = np.asarray(source, dtype=np.float64)
            kwargs["vmin"], kwargs["vmax"] = float(values.min()), float(values.max())
    else:
        rgba = np.asarray(sampled, dtype=np.float64)
        if source.dtype == np.uint8:
            rgba = rgba / 255.0
        if rgba.shape[-1] == 3:
            rgba = np.concatenate([rgba, np.ones(rgba.shape[:-1] + (1,))], axis=-1)
        rgba[~inside, 3] = 0.0
        out = rgba
    image = axes.imshow(
        out,
        extent=(x0, x1, y0, y1),
        origin="lower",
        interpolation="nearest",
        aspect="auto",
        **kwargs,
    )
    image.set_gid(visual.id)
    return image


def sample_image(
    image: np.ndarray,
    extent: tuple[float, float, float, float],
    data: np.ndarray,
    *,
    origin: ImageOrigin,
    linear: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Texel values under DATA points, and whether each point lies inside the extent."""
    height, width = image.shape[:2]
    left, right, bottom, top = extent
    fx = (data[:, 0] - left) / (right - left)
    fy = (data[:, 1] - bottom) / (top - bottom)
    if origin is ImageOrigin.UPPER:
        fy = 1.0 - fy
    inside = (fx >= 0.0) & (fx < 1.0) & (fy >= 0.0) & (fy < 1.0)
    inside &= np.isfinite(fx) & np.isfinite(fy)
    u = np.where(inside, fx, 0.0) * width
    v = np.where(inside, fy, 0.0) * height
    if not linear:
        cols = np.clip(np.floor(u).astype(np.int64), 0, width - 1)
        rows = np.clip(np.floor(v).astype(np.int64), 0, height - 1)
        return image[rows, cols], inside
    u, v = u - 0.5, v - 0.5
    c0 = np.clip(np.floor(u).astype(np.int64), 0, width - 1)
    r0 = np.clip(np.floor(v).astype(np.int64), 0, height - 1)
    c1, r1 = np.minimum(c0 + 1, width - 1), np.minimum(r0 + 1, height - 1)
    wu = np.clip(u - c0, 0.0, 1.0)
    wv = np.clip(v - r0, 0.0, 1.0)
    src = np.asarray(image, dtype=np.float64)
    if src.ndim == 3:
        wu, wv = wu[:, None], wv[:, None]
    top_row = src[r0, c0] * (1 - wu) + src[r0, c1] * wu
    bottom_row = src[r1, c0] * (1 - wu) + src[r1, c1] * wu
    return top_row * (1 - wv) + bottom_row * wv, inside


def refuse_projected_image_update(scene: Any, panel_id: str, visual_id: str) -> None:
    if projected_view(scene.primary_view_for_panel(panel_id)):
        raise ValueError(f"{_FIELD}: retained image update of {visual_id!r} on a projected view")


__all__ = [
    "DATA_STEP_RADIANS",
    "ProjectionTransform",
    "XformPlan",
    "apply_projected_clip",
    "configure_projected_axes",
    "install_xform",
    "plan_xform",
    "projected_view",
    "refuse_projected_image_update",
    "refuse_unrealized_xform",
    "region_patch",
    "render_projected_image",
    "sample_image",
    "xform_plan",
]
