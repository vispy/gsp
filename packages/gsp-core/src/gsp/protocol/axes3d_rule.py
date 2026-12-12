"""Reference rule ``axes3d_far_panes_v1`` for Axes3DGuide (ARCH-3D-1, GSP-SCENE-052).

Ported from ``docs-campaign/t-axes3d/axes3d_far_panes_v1_reference.py`` (271 lines, sha256
``d3b95b49a9373179fa2febc6c6c3c241d180098142b6b81d28a45815d85060ce``, prototype amendments
A-D). Two deliberate differences, both from the native Datoviz rule (``03af5832c``):

- ``FarSideRule.EYE_SLAB`` (default): with a perspective camera whose DATA-space eye lies
  outside the slab ``lo <= x_i <= hi`` of an axis, the far side is the box face away from the
  eye (audit F3). Inside the slab and in orthographic projection, forward depth decides. With
  a centred target this equals forward depth, so the reference's logged views are unchanged.
  ``FarSideRule.FORWARD_DEPTH`` keeps the draft rule for comparison.
- Forward-depth ties select ``lo`` within a relative ``1e-9`` (native), not exactly.

A box corner at or behind the eye plane fails the selection in either projection, as the draft
code and the native rule do (the ADR prose names only perspective cameras).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from enum import Enum
import math
from typing import Any

from .axes3d import Axis3DSpec
from .data_box3d import Float2, Float3
from .guides import TickSpecKind
from .ticks import ResolvedTicks, resolve_ticks
from .view3d import PerspectiveProjection3D, View3D, project_view3d_data_point

AXES = ("x", "y", "z")

LABEL_FOLD_LO_DEG = -75.0  # label angle folded into (-75, 105]: near-vertical text reads upward
PX_PER_TICK = 45.0  # auto tick target: one tick per 45 px of projected tick edge
TICK_TARGET_MIN, TICK_TARGET_MAX = 2, 6
MIN_LABEL_EDGE_PX = 40.0  # hide tick labels on a shorter projected tick edge
COLLINEAR_MIN_Z_PX = 100.0  # X/Y edge rejection applies only to a Z edge at least this long
COLLINEAR_MAX_DEG = 30.0
FAR_SIDE_RELATIVE_TIE = 1.0e-9
REFERENCE_SOURCE_SHA256 = "d3b95b49a9373179fa2febc6c6c3c241d180098142b6b81d28a45815d85060ce"


class FarSideRule(str, Enum):
    """How the far side of each axis is chosen."""

    EYE_SLAB = "eye-slab"  # native amendment F3 (default)
    FORWARD_DEPTH = "forward-depth"  # the ADR draft


@dataclass(frozen=True, slots=True)
class Axes3DAxisSelection:
    """View-dependent values of one axis (ADR "Derived view-dependent values")."""

    far_side: int  # 0 = lo, 1 = hi
    tick_edge: tuple[int, int]  # sides of the other two axes, in x, y, z order
    outward_px: Float2
    label_rotation_deg: float
    edge_length_px: float
    tick_target: int
    labels_hidden: bool


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(p * q for p, q in zip(a, b))


def _sub(a: Sequence[float], b: Sequence[float]) -> tuple[float, ...]:
    return tuple(p - q for p, q in zip(a, b))


def fold_label_angle(deg: float) -> float:
    """Fold a counter-clockwise screen angle into (LABEL_FOLD_LO_DEG, LABEL_FOLD_LO_DEG + 180]."""
    while deg > LABEL_FOLD_LO_DEG + 180.0:
        deg -= 180.0
    while deg <= LABEL_FOLD_LO_DEG:
        deg += 180.0
    return deg


def resolve_axes3d_selection(
    view: Any,
    limits: Sequence[Float2],
    viewport_px: Float2,
    project: Callable[[Any, Float3], Sequence[float]],
    *,
    perspective: bool = False,
    far_side_rule: FarSideRule = FarSideRule.EYE_SLAB,
) -> dict[str, Axes3DAxisSelection] | None:
    """Selection for axes3d_far_panes_v1. ``limits[i] = (lo, hi)``, lo < hi.

    ``view.camera.eye`` and ``view.camera.basis().forward`` are the DATA-space eye and the
    DATA-space forward covector; ``project(view, point)`` maps a DATA point to NDC3. Returns
    None if a box corner is at or behind the eye plane (``axes3d_box_behind_camera``).
    """
    w, h = viewport_px
    eye, forward = view.camera.eye, view.camera.basis().forward

    def depth(p: Sequence[float]) -> float:
        return _dot(_sub(p, eye), forward)

    def px(p: Float3) -> Float2:
        n = project(view, p)
        return ((n[0] + 1.0) * 0.5 * w, (1.0 - n[1]) * 0.5 * h)

    def point(sides: Sequence[int | None]) -> Float3:
        x, y, z = (
            0.5 * (limits[i][0] + limits[i][1]) if s is None else limits[i][s]
            for i, s in enumerate(sides)
        )
        return (x, y, z)

    corners = [point((i, j, k)) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    if any(depth(c) <= 0.0 for c in corners):
        return None

    centre = px(point((None, None, None)))
    far: dict[str, int] = {}
    for i, a in enumerate(AXES):
        if perspective and far_side_rule is FarSideRule.EYE_SLAB:
            if eye[i] > limits[i][1]:
                far[a] = 0
                continue
            if eye[i] < limits[i][0]:
                far[a] = 1
                continue
        lo: list[int | None] = [None] * 3
        hi: list[int | None] = [None] * 3
        lo[i], hi[i] = 0, 1
        d_lo, d_hi = depth(point(lo)), depth(point(hi))
        far[a] = 1 if d_hi - d_lo > FAR_SIDE_RELATIVE_TIE * max(abs(d_lo), abs(d_hi)) else 0

    out: dict[str, dict[str, Any]] = {}
    # Z first: the X/Y choice rejects edges that run along the Z tick edge.
    for i, a in ((2, "z"), (0, "x"), (1, "y")):
        b, c = [j for j in range(3) if j != i]
        cands: list[dict[str, Any]] = []
        for sb, sc in ((far[AXES[b]], 1 - far[AXES[c]]), (1 - far[AXES[b]], far[AXES[c]])):
            s0: list[int | None] = [None] * 3
            s0[b], s0[c] = sb, sc
            s_lo, s_hi = list(s0), list(s0)
            s_lo[i], s_hi[i] = 0, 1
            p0, p1 = px(point(s_lo)), px(point(s_hi))
            mid = ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2)
            score = -mid[0] if a == "z" else mid[1]  # z: leftmost; x, y: lowest on screen
            cands.append({"score": score, "edge": (sb, sc), "sides": s0, "mid": mid, "p": (p0, p1)})
        if a != "z":
            z = out["z"]
            z0, z1 = z["_p"]
            zlen = math.hypot(z1[0] - z0[0], z1[1] - z0[1])
            if zlen >= COLLINEAR_MIN_Z_PX:
                zd = ((z1[0] - z0[0]) / zlen, (z1[1] - z0[1]) / zlen)
                for cand in cands:
                    # Shares a box corner with the Z tick edge: same side on the other
                    # horizontal axis, which both edges hold fixed.
                    k = 1 - i
                    shares = cand["sides"][k] == z["_sides"][k]
                    p0, p1 = cand["p"]
                    n = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                    cos = abs(((p1[0] - p0[0]) * zd[0] + (p1[1] - p0[1]) * zd[1]) / max(n, 1e-9))
                    if shares and cos > math.cos(math.radians(COLLINEAR_MAX_DEG)):
                        cand["score"] -= 1e6  # rejected unless both candidates are
        best = cands[0] if cands[0]["score"] >= cands[1]["score"] else cands[1]  # tie: first
        mid, (p0, p1) = best["mid"], best["p"]
        ox, oy = mid[0] - centre[0], mid[1] - centre[1]
        n = math.hypot(ox, oy)
        outward = (ox / n, oy / n) if n >= 1e-3 else ((-1.0, 0.0) if a == "z" else (0.0, 1.0))
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        length = math.hypot(dx, dy)
        rot = 0.0 if length < 1.0 else fold_label_angle(math.degrees(math.atan2(-dy, dx)))
        target = int(min(max(length / PX_PER_TICK, TICK_TARGET_MIN), TICK_TARGET_MAX))
        out[a] = {
            "far_side": far[a],
            "tick_edge": best["edge"],
            "outward_px": outward,
            "label_rotation_deg": rot,
            "edge_length_px": length,
            "tick_target": target,
            "labels_hidden": length < MIN_LABEL_EDGE_PX,
            "_p": (p0, p1),
            "_sides": best["sides"],
        }
    return {
        a: Axes3DAxisSelection(
            far_side=out[a]["far_side"],
            tick_edge=out[a]["tick_edge"],
            outward_px=out[a]["outward_px"],
            label_rotation_deg=out[a]["label_rotation_deg"],
            edge_length_px=out[a]["edge_length_px"],
            tick_target=out[a]["tick_target"],
            labels_hidden=out[a]["labels_hidden"],
        )
        for a in AXES
    }


@dataclass(frozen=True, slots=True)
class _DataBasis:
    forward: Float3


@dataclass(frozen=True, slots=True)
class _DataCamera:
    eye: Float3
    forward: Float3

    def basis(self) -> _DataBasis:
        return _DataBasis(self.forward)


@dataclass(frozen=True, slots=True)
class _DataView:
    camera: _DataCamera
    view: View3D
    aspect_ratio: float | None


def resolve_view3d_axes3d_selection(
    view: View3D,
    limits: Sequence[Float2],
    viewport_px: Float2,
    *,
    far_side_rule: FarSideRule = FarSideRule.EYE_SLAB,
) -> dict[str, Axes3DAxisSelection] | None:
    """Run the rule for a GSP View3D, through its data box when it has one.

    ``viewport_px`` is the plot rectangle in pixels; a perspective projection without an
    authored aspect takes ``width / height``. The DATA-space eye and forward covector come from
    the box-world camera, so forward-depth comparisons equal those in box-world.
    """
    if not isinstance(view, View3D):
        raise TypeError("view must be a View3D")
    width, height = (float(viewport_px[0]), float(viewport_px[1]))
    if not (width > 0.0 and height > 0.0 and math.isfinite(width) and math.isfinite(height)):
        raise ValueError("viewport_px must be finite and positive")
    basis = view.camera.basis()
    eye: Float3 = view.camera.eye
    forward: Float3 = basis.forward
    if view.data_box is not None:
        eye = view.data_box.world_to_data(eye)
        forward = view.data_box.world_covector_to_data(forward)
    perspective = isinstance(view.projection, PerspectiveProjection3D)
    aspect = None
    if perspective:
        assert isinstance(view.projection, PerspectiveProjection3D)
        aspect = view.projection.aspect_ratio or width / height
    data_view = _DataView(camera=_DataCamera(eye, forward), view=view, aspect_ratio=aspect)

    def project(v: _DataView, p: Float3) -> Float3:
        return project_view3d_data_point(v.view, p, aspect_ratio=v.aspect_ratio)

    return resolve_axes3d_selection(
        data_view,
        limits,
        (width, height),
        project,
        perspective=perspective,
        far_side_rule=far_side_rule,
    )


def resolve_axes3d_axis_ticks(axis: Axis3DSpec, limits: Float2, tick_target: int) -> ResolvedTicks:
    """Ticks of one axis: auto specs take the view-dependent ``tick_target``."""
    spec = axis.tick_spec
    if spec.kind is TickSpecKind.AUTO_LINEAR_NICE_V0:
        spec = replace(spec, target_count=int(tick_target))
    ticks = resolve_ticks(spec, (limits[0], limits[1]))
    if spec.explicit_labels is None and (
        len(set(ticks.labels)) < len(ticks.labels)
        or (spec.kind is TickSpecKind.AUTO_LINEAR_NICE_V0 and _one_digit_labels_collide(ticks))
    ):
        ticks = replace(ticks, labels=distinct_tick_labels(ticks.values))
    return ticks


def _one_digit_labels_collide(ticks: ResolvedTicks) -> bool:
    """Whether one-significant-digit exponent labels would repeat (e.g. 15000 and 20000).

    Generated auto labels used to print values with ``abs(order) >= 3`` as ``1e+04``.
    Where two ticks then shared a label, the 3D guide switched to the unshifted digits of
    `distinct_tick_labels`. The shared formatter now keeps every step digit, so it no longer
    repeats labels. This test keeps the 3D guide labels exactly as they were.
    """
    labels = [
        f"{value:.0e}"
        if value != 0 and abs(math.floor(math.log10(abs(value)))) >= 3
        else repr(value)
        for value in ticks.values
    ]
    return len(set(labels)) < len(labels)


def distinct_tick_labels(values: Sequence[float]) -> tuple[str, ...]:
    """Labels with the fewest significant digits (at least 6) that tell every tick apart.

    The shared formatter uses 6 significant digits, so ticks of a large-offset axis (for
    example 1000000 and 1000002) would all read ``1e+06``. A 3D guide shows the unshifted
    values instead (C1), so generated labels gain the digits needed to be distinct and to
    read back as their tick (1000.00025, not 1000.0003). User-given labels are never changed.
    """
    for digits in range(6, 18):
        labels = tuple(f"{float(v):.{digits}g}" for v in values)
        exact = all(
            abs(float(label) - float(v)) <= 1e-9 * max(1.0, abs(float(v)))
            for label, v in zip(labels, values)
        )
        if exact and len(set(labels)) == len(labels):
            return labels
    return tuple(repr(float(v)) for v in values)


def tick_label_anchor(outward: Float2) -> Float2:
    """Text anchor (0..1, y down) of a tick label: the box side or corner facing the edge."""
    m = max(abs(outward[0]), abs(outward[1]))
    return (0.5 - 0.5 * outward[0] / m, 0.5 - 0.5 * outward[1] / m)


def counter_rotate_offset(offset_px: Float2, angle_deg: float) -> Float2:
    """Pre-rotate a screen offset for a backend that rotates offsets with the glyphs."""
    t = math.radians(angle_deg)
    c, s = math.cos(t), math.sin(t)
    return (c * offset_px[0] - s * offset_px[1], s * offset_px[0] + c * offset_px[1])


def axis_label_distance(
    outward: Float2,
    rotation_deg: float,
    label_w: float,
    label_h: float,
    tick_label_w: float,
    tick_label_h: float,
    tick_length: float,
    tick_gap: float,
    label_gap: float,
) -> float:
    """Distance in px from the tick-edge midpoint to the centre of the axis label."""
    ox, oy = outward
    ext = tick_label_w * abs(ox) + tick_label_h * abs(oy)
    t = math.radians(rotation_deg)
    tx, ty = math.cos(t), -math.sin(t)
    half = 0.5 * (label_w * abs(tx * ox + ty * oy) + label_h * abs(-ty * ox + tx * oy))
    return tick_length + tick_gap + ext + label_gap + half


def cull_tick_labels(boxes: Sequence[tuple[float, float, float, float]]) -> list[int]:
    """Greedy stateless cull. boxes: (x0, y0, x1, y1) in placement order. Returns kept indices."""
    kept: list[int] = []
    placed: list[tuple[float, float, float, float]] = []
    for k, (x0, y0, x1, y1) in enumerate(boxes):
        if any(x0 < q[2] and q[0] < x1 and y0 < q[3] and q[1] < y1 for q in placed):
            continue
        placed.append((x0, y0, x1, y1))
        kept.append(k)
    return kept
