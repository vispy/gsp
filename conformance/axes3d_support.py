"""Shared ARCH-3D-1 stage-3D-5 fixtures: data-box cameras and Axes3DGuide scenes.

``PROTOTYPE_EXPECTED`` is copied verbatim from ``_EXPECTED`` in
``docs-campaign/t-axes3d/axes3d_far_panes_v1_reference.py`` (sha256 ``d3b95b49…5060ce``),
which records the selection logged by the Datoviz desktop prototype ``x-axes3d-proto``.
``prototype_view3d`` rebuilds that prototype camera as a GSP View3D with a DataBox3D, so the
same table checks the GSP port through the box-world camera.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from gsp.protocol import (
    Axes3DGuide,
    Axis3DSpec,
    Camera3D,
    CoordinateSpace,
    DataBox3D,
    OrthographicProjection3D,
    PerspectiveProjection3D,
    PixelVisual,
    View3D,
)

from conformance.p038_support import single_panel_scene

PROTOTYPE_LIMITS = ((-3.0, 3.0), (-2.0, 2.0), (-1.0, 1.5))
PROTOTYPE_HALF = (1.0, 1.0, 0.7)  # prototype box half extents in scene units
PROTOTYPE_W, PROTOTYPE_H, PROTOTYPE_DIST, PROTOTYPE_FOV = 1000, 750, 5.2, 0.62

# (az, el): {axis: (far_side, tick_edge, label_rotation_deg)}, from shots/*_amended_log.txt.
PROTOTYPE_EXPECTED: dict[str, dict[tuple[float, float], dict[str, Any]]] = {
    "persp": {
        (-60, 28): {"x": (0, (0, 0), -21.9), "y": (1, (1, 0), 55.3), "z": (0, (0, 0), 98.6)},
        (-50, -30): {"x": (0, (1, 0), 14.9), "y": (1, (0, 0), -20.1), "z": (1, (0, 0), 80.9)},
        (-30, 80): {"x": (0, (1, 1), -57.6), "y": (1, (1, 0), 30.6), "z": (0, (0, 0), -43.3)},
        (30, 3): {"x": (0, (1, 0), 27.5), "y": (0, (1, 0), -7.8), "z": (0, (1, 0), 90.8)},
        (30, -3): {"x": (0, (0, 0), 5.9), "y": (0, (0, 0), -2.2), "z": (1, (1, 0), 89.2)},
        (89.5, 25): {"x": (0, (1, 0), 0.3), "y": (0, (0, 1), -57.6), "z": (0, (1, 0), 94.3)},
        (90.5, 25): {"x": (1, (1, 0), -0.3), "y": (0, (0, 0), -73.5), "z": (0, (1, 1), 96.5)},
        # Not in the logs: computed with the prototype's rule. The lower X candidate runs
        # along the Z tick edge on screen, so the edge rejection picks the other one.
        (150, 25): {"x": (1, (0, 1), None), "y": (0, (0, 0), None), "z": (0, (1, 1), None)},
    },
    "ortho": {
        (-60, 28): {"x": (0, (0, 0), -15.2), "y": (1, (1, 0), 39.1), "z": (0, (0, 0), 90.0)},
        (140, 25): {"x": (1, (1, 0), -26.7), "y": (0, (0, 0), 19.5), "z": (0, (1, 1), 90.0)},
    },
}


def orbit_view3d(
    *,
    azimuth_deg: float,
    elevation_deg: float,
    limits: tuple[tuple[float, float], ...],
    box_aspect: tuple[float, float, float] = (1.0, 1.0, 1.0),
    distance: float = 5.2,
    perspective: bool = True,
    fov_y_degrees: float = math.degrees(PROTOTYPE_FOV),
    ortho_half_height: float = 1.2,
    aspect_ratio: float | None = None,
    target_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    up: tuple[float, float, float] = (0.0, 0.0, 1.0),
    view_id: str = "view:axes3d",
    panel_id: str = "panel:main",
) -> View3D:
    """A z-up orbit camera in box-world units around the box centre (plus a target pan)."""
    box = DataBox3D(limits=limits, box_aspect=box_aspect)  # type: ignore[arg-type]
    centre = tuple(0.5 * a + t for a, t in zip(box_aspect, target_offset))
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    direction = (math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))
    eye = tuple(c + distance * d for c, d in zip(centre, direction))
    projection: OrthographicProjection3D | PerspectiveProjection3D
    near_far = (0.05, distance + 4.0 * max(box_aspect))
    if perspective:
        projection = PerspectiveProjection3D(
            fov_y_degrees=fov_y_degrees, near_far=near_far, aspect_ratio=aspect_ratio
        )
    else:
        half_w = ortho_half_height * (aspect_ratio or PROTOTYPE_W / PROTOTYPE_H)
        projection = OrthographicProjection3D(
            xlim=(-half_w, half_w), ylim=(-ortho_half_height, ortho_half_height), near_far=near_far
        )
    return View3D(
        id=view_id,
        panel_id=panel_id,
        camera=Camera3D(eye=eye, target=centre, up=up),  # type: ignore[arg-type]
        projection=projection,
        data_box=box,
    )


def prototype_view3d(azimuth_deg: float, elevation_deg: float, *, ortho: bool) -> View3D:
    """The prototype camera of the reference self-test as a GSP View3D with a DataBox3D.

    The prototype maps DATA into a centred box of half extents ``PROTOTYPE_HALF`` with a Y-up
    scene; the GSP box spans ``[0, 2 * half]`` with z up. Both differ by a translation and a
    proper rotation, so projections and the selection are identical.
    """
    return orbit_view3d(
        azimuth_deg=azimuth_deg,
        elevation_deg=elevation_deg,
        limits=PROTOTYPE_LIMITS,
        box_aspect=tuple(2.0 * h for h in PROTOTYPE_HALF),  # type: ignore[arg-type]
        distance=PROTOTYPE_DIST,
        perspective=not ortho,
        aspect_ratio=PROTOTYPE_W / PROTOTYPE_H,
        ortho_half_height=1.0,
    )


def box_marker_positions(
    limits: tuple[tuple[float, float], ...], *, dtype: Any = np.float64
) -> np.ndarray:
    """The 8 box corners and the 6 face centres, in DATA units."""
    (x0, x1), (y0, y1), (z0, z1) = limits
    corners = [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
    mx, my, mz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
    faces = [(x0, my, mz), (x1, my, mz), (mx, y0, mz), (mx, y1, mz), (mx, my, z0), (mx, my, z1)]
    return np.asarray(corners + faces, dtype=dtype)


def axes3d_scene(
    view: View3D,
    *,
    guide: Axes3DGuide | None = None,
    with_guide: bool = True,
    positions: np.ndarray | None = None,
    point_size_px: float = 9.0,
    rgba: tuple[float, float, float, float] = (0.85, 0.1, 0.1, 1.0),
    labels: tuple[str, str, str] = ("x", "y", "z"),
    **scene_fields: Any,
):
    """One View3D panel with markers in DATA units and (by default) an Axes3DGuide."""
    assert view.data_box is not None
    limits = view.data_box.limits
    if positions is None:
        positions = box_marker_positions(limits)
    # PixelVisual: both adapters project positions3d through the View3D (and its box).
    visuals = (
        PixelVisual(
            id="visual:markers",
            positions=positions,
            colors=np.tile(np.asarray(rgba, dtype=np.float32), (positions.shape[0], 1)),
            pixel_size_px=float(point_size_px),
            coordinate_space=CoordinateSpace.DATA,
        ),
    )
    if guide is None and with_guide:
        guide = Axes3DGuide(
            id="guide:axes3d",
            view_id=view.id,
            limits=limits,
            axes=tuple(Axis3DSpec(label_text=label) for label in labels),  # type: ignore[arg-type]
        )
    return single_panel_scene(
        id=scene_fields.pop("id", "scene:axes3d"),
        view3d=view,
        visuals=visuals,
        axes3d_guides=(guide,) if guide is not None else (),
        **scene_fields,
    )
