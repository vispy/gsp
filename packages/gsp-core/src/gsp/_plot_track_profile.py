"""Closed admission for fixed and scalable plot tracks in offscreen sessions."""

from __future__ import annotations
from typing import Protocol, Any
import numpy.typing as npt
from gsp.protocol import CapabilitySnapshot, ResolvedTrackFrameV1

import math
import re
from copy import deepcopy
from dataclasses import fields, is_dataclass, replace
from enum import Enum
from threading import get_ident

import numpy as np
from gsp.color_updates import color_scene_fingerprint
from gsp.protocol import (
    AxisConverter,
    AxisDimension,
    AxisGuide,
    AxisGuideStyle,
    AxisSide,
    CanvasSize,
    CanvasSizePolicy,
    ClipScope,
    CoordinateSpace,
    FigureTitleGuide,
    FigureTitleGuideStyle,
    FontRole,
    GuideQueryPolicy,
    Interpolation,
    LogicalPixelRect,
    RenderTarget,
    ResolvedLayoutSnapshot,
    ResolvedPanelLayout,
    TextAnchorX,
    TextAnchorY,
    TextMarkup,
    TextVisual,
    TickSpec,
    TickSpecKind,
    TrackBoxV1,
    TrackRequestV1,
    TrackReserveV1,
    VisualAttachment,
    resolve_track_plots,
    validate_track_frame,
)
from gsp.protocol.axis_converters import ConverterStep
from gsp.protocol.plot_tracks import PlotTrackLayoutV1, TrackTargetV1
from gsp.scene import (
    Scene,
    _validate_plot_track_scene,
    replace_plot_track_layout,
    require_plot_track_support,
    track_request_for_scene,
)

# A private allocation budget, not a provider capability or a semantic panel limit.
_MAX_PIXELS = 4_194_304
_MAX_DIMENSION = 4096
_ERROR = "GSP_LAYOUT_PLOT_TRACKS_UNSUPPORTED"


def _require(ok: object, stage: str) -> None:
    if not ok:
        raise ValueError(f"{_ERROR}: {stage}")


def _initialized(value: object, cls: type[object]) -> None:
    _require(type(value) is cls, f"requires exact {cls.__name__}")
    try:
        assert is_dataclass(cls)
        for f in fields(cls):
            object.__getattribute__(value, f.name)
    except AttributeError:
        raise ValueError(f"{_ERROR}: uninitialized {cls.__name__}") from None


def _identifier(value: object) -> None:
    _require(
        type(value) is str and re.fullmatch(r"[A-Za-z][A-Za-z0-9_.:-]{0,254}", value) is not None,
        "invalid identity",
    )


def _plain(value: object) -> bool:
    return (
        type(value) is str
        and 0 < len(value) <= 120
        and value.isascii()
        and value.isprintable()
        and bool(value.strip())
        and "$" not in value
    )


def _matches(value: object, expected: object) -> bool:
    """Closed expected-value traversal, never input equality/conversion hooks."""
    if type(value) is not type(expected):
        return False
    if expected is None:
        return True
    if isinstance(expected, Enum):
        return value is expected
    if is_dataclass(expected):
        try:
            return all(
                _matches(object.__getattribute__(value, f.name), getattr(expected, f.name))
                for f in fields(expected)
            )
        except AttributeError:
            return False
    if type(expected) is tuple and type(value) is tuple:
        return len(value) == len(expected) and all(_matches(a, b) for a, b in zip(value, expected))
    if (
        type(expected) is str
        or type(expected) is float
        or type(expected) is int
        or type(expected) is bool
    ):
        return value == expected
    return False


def _array(
    value: np.ndarray[Any, Any] | None, dtype: npt.DTypeLike, shape: tuple[int, ...]
) -> None:
    if type(value) is not np.ndarray:
        raise ValueError(f"{_ERROR}: requires exact label arrays")
    _require(
        value.dtype.metadata is None
        and value.dtype.isnative
        and value.dtype == np.dtype(dtype)
        and value.shape == shape
        and value.flags.c_contiguous
        and not value.flags.writeable,
        "invalid label dtype/shape/ownership",
    )
    owner: object = value
    while type(owner) is np.ndarray and owner.base is not None:
        owner = owner.base
    _require(
        type(owner) is bytes and np.isfinite(value).all(), "label must own immutable finite bytes"
    )


def _label(value: object) -> None:
    _initialized(value, TextVisual)
    assert isinstance(value, TextVisual)
    _identifier(value.id)
    _require(
        type(value.texts) is tuple and len(value.texts) == 1 and _plain(value.texts[0]),
        "one plain label per plot",
    )
    _require(
        value.markup is TextMarkup.PLAIN
        and value.coordinate_space is CoordinateSpace.AXES
        and value.anchor_x is TextAnchorX.CENTER
        and value.anchor_y is TextAnchorY.BASELINE
        and value.font_role is FontRole.DEFAULT
        and value.transform is None
        and type(value.rotation_rad) is float
        and value.rotation_rad == 0
        and type(value.font_size_px) is float
        and 1 <= value.font_size_px <= 256
        and type(value.z_order) is int,
        "unsupported label style",
    )
    _array(value.positions, np.float64, (1, 2))
    _array(value.rgba, np.uint8, (4,))
    _array(value.offset_px, np.float64, (1, 2))
    assert value.offset_px is not None
    _require(
        np.array_equal(value.positions, [[0.5, 0.5]])
        and value.rgba[3] == 255
        and value.offset_px[0, 0] == 0
        and abs(value.offset_px[0, 1]) <= value.font_size_px,
        "label must be centered with supported offset",
    )


def _guide(value: AxisGuide) -> None:
    _initialized(value, AxisGuide)
    _identifier(value.id)
    _identifier(value.view_id)
    _initialized(value.style, AxisGuideStyle)
    _require(type(value.side) is AxisSide, "invalid spine side")
    color, width = value.style.spine_rgba, value.style.spine_width_px
    _require(
        type(color) is tuple
        and len(color) == 4
        and all(type(v) is float and math.isfinite(v) and 0 <= v <= 1 for v in color)
        and color[3] == 1
        and type(width) is float
        and 0 < width <= 32,
        "direct opaque spine paint required",
    )
    opposite = value.side is AxisSide.TOP or value.side is AxisSide.RIGHT
    horizontal = value.side is AxisSide.TOP or value.side is AxisSide.BOTTOM
    expected = AxisGuide(
        value.id,
        value.view_id,
        AxisDimension.X if horizontal else AxisDimension.Y,
        value.side,
        tick_spec=TickSpec(TickSpecKind.NONE, target_count=None),
        style=AxisGuideStyle(spine_width_px=width, spine_rgba=color),
        tick_marks_visible=False,
        tick_labels_visible=False,
        converter=AxisConverter((ConverterStep.affine(1.0),)) if opposite else None,
    )
    _require(_matches(value, expected), "only four stock visible spine guides may paint")


def _preflight(
    scene: Scene, request: TrackRequestV1, bands: tuple[TrackReserveV1, ...]
) -> tuple[tuple[TextVisual, ...], tuple[tuple[AxisGuide, ...], ...], str]:
    _initialized(scene, Scene)
    _initialized(request, TrackRequestV1)
    resolve_track_plots(request)  # Recursive restored-state validation before field operations.
    _require(
        type(bands) is tuple and len(bands) == len(request.views),
        "complete reserve tuple required",
    )
    for reserve in bands:
        _initialized(reserve, TrackReserveV1)
        hash(reserve)  # Core frozen-value hashing recursively revalidates canonical storage.
    _require(
        tuple(r.panel_id for r in bands) == tuple(v.panel_id for v in request.views),
        "reserve identity/order differs from request",
    )
    for name in ("visuals", "attachments", "axis_guides", "figure_title_guides"):
        _require(type(getattr(scene, name)) is tuple, f"exact {name} tuple required")
    _require(
        len(scene.visuals) == len(scene.attachments) == len(request.views)
        and len(scene.axis_guides) == 4 * len(request.views)
        and len(scene.figure_title_guides) == 1,
        "unexpected bounded visual/guide count",
    )
    for attachment in scene.attachments:
        _initialized(attachment, VisualAttachment)
        for value in (attachment.visual_id, attachment.panel_id, attachment.view_id):
            _identifier(value)
        _require(
            type(attachment.z_order) is int
            and attachment.visible is True
            and attachment.clip_scope is ClipScope.PLOT
            and attachment.interpolation is Interpolation.CHORD
            and attachment.x_domain_id is None
            and attachment.y_domain_id is None,
            "unsupported label attachment",
        )
    for label in scene.visuals:
        _label(label)
    for guide in scene.axis_guides:
        _guide(guide)
    _require(len(scene.figure_title_guides) == 1, "one stock figure title required")
    title = scene.figure_title_guides[0]
    _initialized(title, FigureTitleGuide)
    _identifier(title.id)
    _initialized(title.style, FigureTitleGuideStyle)
    style = title.style
    _require(
        _plain(title.text)
        and title.markup is TextMarkup.PLAIN
        and title.query_policy is GuideQueryPolicy.NON_QUERYABLE
        and type(style.bold) is bool,
        "unsupported title role/body",
    )
    _require(
        style.font_size_px is None
        or (type(style.font_size_px) is float and 1 <= style.font_size_px <= 256),
        "unsupported title size",
    )
    _require(
        style.color_rgba is None
        or (
            type(style.color_rgba) is tuple
            and len(style.color_rgba) == 4
            and all(type(v) is float and math.isfinite(v) and 0 <= v <= 1 for v in style.color_rgba)
            and style.color_rgba[3] == 1
        ),
        "unsupported title paint",
    )
    for name in (
        "panel_text_guides",
        "axes3d_guides",
        "color_scales",
        "contour_bands",
        "textures",
        "transforms",
    ):
        value = getattr(scene, name)
        _require(type(value) is tuple and len(value) == 0, "unsupported decoration")
    _require(
        type(scene.background_rgba) is tuple
        and len(scene.background_rgba) == 4
        and all(type(v) is float for v in scene.background_rgba)
        and scene.background_rgba == (1.0,) * 4,
        "unsupported figure background",
    )
    # Core recursively validates exact request fields and restored scene relationships.
    current = track_request_for_scene(
        scene,
        request.target,
        scene_revision=request.scene_revision,
        generation=request.generation,
        view_revisions=tuple((v.view_id, v.view_revision) for v in request.views),
    )
    _require(current == request, "stale or different scene request")
    target = request.target
    w, h = target.logical_width_px, target.logical_height_px
    _require(
        w <= _MAX_DIMENSION and h <= _MAX_DIMENSION and w * h <= _MAX_PIXELS,
        "private pixel budget exceeded",
    )
    _require(
        target.dpi is not None and math.isfinite(w / target.dpi) and math.isfinite(h / target.dpi),
        "finite effective DPI required",
    )
    _require(
        target.viewport_px == TrackBoxV1(0, 0, w, h)
        and target.framebuffer_width_px == w
        and target.framebuffer_height_px == h,
        "only full untranslated isotropic viewport at device scale one is qualified",
    )
    size = scene.canvas_size
    _initialized(size, CanvasSize)
    assert size is not None
    for dimension in (size.width, size.height, size.reference_dpi):
        _require(
            (type(dimension) is int or type(dimension) is float)
            and math.isfinite(dimension)
            and dimension > 0,
            "plain finite canvas scalar required",
        )
    _require(
        size.requested_device_scale is None
        or (type(size.requested_device_scale) is float and size.requested_device_scale == 1.0),
        "unsupported requested device scale",
    )
    _require(type(size.strict_framebuffer_size) is bool, "invalid canvas strictness")
    _require(
        size is not None
        and size.policy is CanvasSizePolicy.REFERENCE_PX
        and (size.requested_device_scale is None or size.requested_device_scale == 1.0)
        and size.monitor_dpi_override is None
        and size.width == w
        and size.height == h
        and size.reference_dpi == target.dpi,
        "fixed reference canvas and request DPI must agree",
    )
    _require(
        title.rect.left == 0 and title.rect.top == 0 and title.rect.width == 1,
        "full-width top title band required",
    )
    _require(
        not (
            scene.panel_text_guides
            or scene.axes3d_guides
            or scene.color_scales
            or scene.contour_bands
            or scene.textures
            or scene.transforms
        )
        and scene.background_rgba == (1.0,) * 4,
        "unsupported decoration/background",
    )
    _require(
        len(scene.visuals) == len(scene.attachments) == len(request.views)
        and len(scene.axis_guides) == 4 * len(request.views),
        "unexpected visual/guide count",
    )
    labels, guides = [], []
    for view in request.views:
        from .protocol import View2D

        primary = scene.view(view.view_id)
        assert isinstance(primary, View2D)
        _require(primary.plot_background_rgba is None, "custom axes face")
        found = scene.visuals_for_panel(view.panel_id)
        _require(len(found) == 1, "one visible label per plot required")
        label = found[0]
        attachment = scene.attachment_for_visual(label.id)
        _require(
            attachment.view_id == view.view_id
            and attachment.visible
            and attachment.clip_scope is ClipScope.PLOT,
            "label attachment ownership/clip",
        )
        sides = tuple(g for g in scene.axis_guides if g.view_id == view.view_id)
        _require(
            len(sides) == 4 and len({g.side for g in sides}) == 4,
            "missing or duplicate stock spines",
        )
        assert isinstance(label, TextVisual)
        labels.append(label)
        guides.append(sides)
    return tuple(labels), tuple(guides), color_scene_fingerprint(scene)


def request_for(scene: Scene, generation: int) -> tuple[TrackRequestV1, tuple[TrackReserveV1, ...]]:
    _validate_plot_track_scene(scene)
    size = scene.canvas_size
    _initialized(size, CanvasSize)
    assert size is not None
    assert isinstance(scene.panel_layout, PlotTrackLayoutV1)
    if type(size.width) is not int or type(size.height) is not int:
        raise TypeError("logical target dimensions must be plain integers")
    target = TrackTargetV1(
        size.width,
        size.height,
        size.reference_dpi,
        size.width,
        size.height,
        TrackBoxV1(0, 0, size.width, size.height),
    )
    req = track_request_for_scene(
        scene,
        target,
        scene_revision=generation,
        generation=generation,
        view_revisions=tuple(
            (primary.id, generation)
            for cell in scene.panel_layout.cells
            if (primary := scene.primary_view_for_panel(cell.panel_id)) is not None
        ),
    )
    labels, groups, digest = _preflight(
        scene, req, tuple(TrackReserveV1(v.panel_id, 0, 0, 0, 0) for v in req.views)
    )
    bands = []
    for view, guides in zip(req.views, groups, strict=True):
        widths = {
            g.side: math.ceil(g.style.spine_width_px + 1)
            for g in guides
            if g.style.spine_width_px is not None
        }
        bands.append(
            TrackReserveV1(
                view.panel_id,
                widths[AxisSide.LEFT],
                widths[AxisSide.TOP],
                widths[AxisSide.RIGHT],
                widths[AxisSide.BOTTOM],
            )
        )
    return req, tuple(bands)


class _Session(Protocol):
    @property
    def _host_owner(self) -> int: ...
    @property
    def capabilities(self) -> CapabilitySnapshot: ...


def preflight(
    session: _Session, scene: Scene, prior: tuple[Scene, *tuple[object, ...]] | None, revision: int
) -> tuple[Scene, str]:
    _require(
        get_ident() == session._host_owner and not getattr(session, "_track_active", False),
        "owner or reentrancy",
    )
    req, bands = request_for(scene, revision + 1)
    require_plot_track_support(scene, session.capabilities)
    if prior is not None:
        old = prior[0]
        _require(type(old.panel_layout) is PlotTrackLayoutV1, "incompatible replacement")
        assert isinstance(old.panel_layout, PlotTrackLayoutV1) and isinstance(
            scene.panel_layout, PlotTrackLayoutV1
        )
        if old.panel_layout != scene.panel_layout:
            replace_plot_track_layout(
                old, scene.panel_layout, expected_revision=old.panel_layout.revision
            )
    digest = color_scene_fingerprint(scene)
    cloned = deepcopy(scene)
    snapshot = replace(cloned, visuals=tuple(replace(v) for v in cloned.visuals))
    _require(
        color_scene_fingerprint(snapshot) == digest
        and request_for(snapshot, revision + 1) == (req, bands),
        "inconsistent scene ownership",
    )
    return snapshot, digest


def _pixel_rect(box: TrackBoxV1) -> LogicalPixelRect:
    return LogicalPixelRect(box.left, box.top, box.right - box.left, box.bottom - box.top)


def consumed_snapshot(frame: ResolvedTrackFrameV1) -> ResolvedLayoutSnapshot:
    """Call only after the backend has verified the entire measured, drawn frame."""
    request = frame.measurements.request
    validate_track_frame(request, frame)
    target = request.target
    w, h, dpi = target.logical_width_px, target.logical_height_px, target.dpi
    panels = tuple(
        ResolvedPanelLayout(
            p.panel_id,
            _pixel_rect(p.panel_px),
            _pixel_rect(p.plot_px),
            p.view_id,
            p.data_to_logical,
        )
        for p in frame.panels
    )
    snapshot = ResolvedLayoutSnapshot(
        f"tracks:{request.generation}", RenderTarget(w, h, dpi=dpi), panels
    )
    return snapshot
