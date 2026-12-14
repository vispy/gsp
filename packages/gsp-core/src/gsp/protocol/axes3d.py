"""ARCH-3D-1 stage 3D-5 (GSP-SCENE-050..052): the Axes3DGuide record.

The record follows ``ADR-XXXX-axes3d-guide-v1`` as amended by ARCH-3D-1: one guide per View3D,
DATA limits equal to the view's ``DataBox3D`` limits when both are set, z vertical only and
non-queryable. View-dependent values (far panes, tick edges, label placement) are not fields;
``gsp.protocol.axes3d_rule`` derives them from the camera.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum
import math
from numbers import Real
from typing import Any

from .data_box3d import DATA_BOX3D_CAPABILITY, DataBox3DDiagnosticCode, Limits3, coerce_limits3
from .guides import GuideQueryPolicy, TickSpec, TickSpecKind
from .ids import validate_id
from .text_markup import TextMarkup, coerce_text_markup, markup_field
from .view3d import View3D

RGBA = tuple[float, float, float, float]

AXES3D_GUIDE_CAPABILITY = "guide.axes3d.v1"
# Pass order of ARCH-3D-1 section D: panes and grids before data without depth, data with
# depth (translucent data order-independent, declared), axis lines, ticks and text after all
# data. Advertised by a backend only when it realizes that order.
VIEW3D_DEPTH_ORDER_CAPABILITY = "view3d.depth_order.v1"
AXES3D_GUIDE_SCHEMA = "gsp.axes3d_guide.v1"
AXES3D_RULE_ID = "axes3d_far_panes_v1"


class Axes3DDiagnosticCode(str, Enum):
    """Diagnostic codes of the ADR plus the ARCH-3D-1 and stage-3D-5 additions."""

    AXES3D_NOT_SUPPORTED = "axes3d_not_supported"
    AXES3D_REQUIRES_VIEW3D = "axes3d_requires_view3d"
    AXES3D_DUPLICATE_FOR_VIEW = "axes3d_duplicate_for_view"
    AXES3D_LIMITS_INVALID = "axes3d_limits_invalid"
    AXES3D_VERTICAL_AXIS_UNSUPPORTED = "axes3d_vertical_axis_unsupported"
    AXES3D_TICK_SPEC_INVALID = "axes3d_tick_spec_invalid"
    AXES3D_BOX_BEHIND_CAMERA = "axes3d_box_behind_camera"
    AXES3D_QUERY_UNSUPPORTED = "axes3d_query_unsupported"
    AXES3D_ADAPTED = "axes3d_adapted"
    # ARCH-3D-1 section E.
    AXES3D_LIMITS_MISMATCH = "axes3d_limits_mismatch"
    # Stage 3D-5: style and record-shape failures, which the ADR leaves unnamed.
    AXES3D_STYLE_INVALID = "axes3d_style_invalid"
    AXES3D_RECORD_INVALID = "axes3d_record_invalid"


class Axes3DError(ValueError):
    """An Axes3DGuide validation failure carrying its diagnostic code."""

    def __init__(self, code: Axes3DDiagnosticCode, message: str) -> None:
        super().__init__(f"{code.value}: {message}")
        self.code = code


class Axes3DVerticalAxis(str, Enum):
    """Vertical DATA axis of the guide. Only z in v1."""

    Z = "z"


# TickSpec kinds an Axes3DGuide accepts in v1: linear auto ticks (with the view-dependent
# target) and explicit ticks. Log, symlog, minor and backend-adapted ticks are out of v1.
AXES3D_TICK_KINDS = (TickSpecKind.AUTO_LINEAR_NICE_V0, TickSpecKind.EXPLICIT)


@dataclass(frozen=True, slots=True)
class Axis3DSpec:
    """One axis of an Axes3DGuide, in x, y, z order.

    ``tick_spec.target_count`` is not used: auto ticks take the view-dependent
    ``tick_target`` of the rule (one tick per 45 px of tick edge, 2 to 6).
    """

    label_text: str | None = None
    tick_spec: TickSpec = field(default_factory=TickSpec)
    axis_visible: bool = True
    grid_visible: bool = True
    pane_visible: bool = True
    pane_color: RGBA | None = None
    # PLAN-MATH-1 M4 (GSP-SCENE-056): markup of ``label_text``; tick labels stay plain.
    # Serialized only when not PLAIN, so default payloads are unchanged.
    label_markup: TextMarkup = TextMarkup.PLAIN

    def __post_init__(self) -> None:
        if self.label_text is not None and not isinstance(self.label_text, str):
            raise _record("label_text must be a string or None")
        object.__setattr__(
            self,
            "label_markup",
            markup_field(self.label_markup, self.label_text, field_name="Axis3DSpec label_text"),
        )
        for name in ("axis_visible", "grid_visible", "pane_visible"):
            if not isinstance(getattr(self, name), bool):
                raise _record(f"{name} must be a bool")
        if not isinstance(self.tick_spec, TickSpec):
            raise Axes3DError(
                Axes3DDiagnosticCode.AXES3D_TICK_SPEC_INVALID, "tick_spec must be a TickSpec"
            )
        _validate_axes3d_tick_spec(self.tick_spec)
        if self.pane_color is not None:
            object.__setattr__(self, "pane_color", _coerce_rgba("pane_color", self.pane_color))


@dataclass(frozen=True, slots=True)
class Axes3DGuideStyle:
    """Logical-pixel style hints; None means the backend default."""

    tick_length_px: float | None = None
    tick_width_px: float | None = None
    tick_label_font_size_px: float | None = None
    tick_label_padding_px: float | None = None
    axis_label_font_size_px: float | None = None
    axis_label_padding_px: float | None = None
    grid_width_px: float | None = None
    grid_color: RGBA | None = None
    axis_line_color: RGBA | None = None

    def __post_init__(self) -> None:
        for name in AXES3D_STYLE_LENGTH_FIELDS:
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, Real):
                raise _style(f"{name} must be a number or None")
            number = float(value)
            if not math.isfinite(number) or number < 0.0:
                raise _style(f"{name} must be finite and non-negative")
            object.__setattr__(self, name, number)
        for name in ("grid_color", "axis_line_color"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _coerce_rgba(name, value, style=True))


AXES3D_STYLE_LENGTH_FIELDS = (
    "tick_length_px",
    "tick_width_px",
    "tick_label_font_size_px",
    "tick_label_padding_px",
    "axis_label_font_size_px",
    "axis_label_padding_px",
    "grid_width_px",
)


def _default_axes() -> tuple[Axis3DSpec, Axis3DSpec, Axis3DSpec]:
    return (Axis3DSpec(), Axis3DSpec(), Axis3DSpec())


@dataclass(frozen=True, slots=True)
class Axes3DGuide:
    """A 3D axes guide (box panes, grids, axis lines, ticks and labels) on one View3D."""

    id: str
    view_id: str
    limits: Limits3
    vertical_axis: Axes3DVerticalAxis = Axes3DVerticalAxis.Z
    axes: tuple[Axis3DSpec, Axis3DSpec, Axis3DSpec] = field(default_factory=_default_axes)
    style: Axes3DGuideStyle = field(default_factory=Axes3DGuideStyle)
    query_policy: GuideQueryPolicy = GuideQueryPolicy.NON_QUERYABLE

    def __post_init__(self) -> None:
        validate_id(self.id)
        validate_id(self.view_id)
        object.__setattr__(self, "limits", coerce_limits3("limits", self.limits, _limits))
        try:
            vertical = Axes3DVerticalAxis(self.vertical_axis)
        except ValueError:
            raise Axes3DError(
                Axes3DDiagnosticCode.AXES3D_VERTICAL_AXIS_UNSUPPORTED,
                f"vertical_axis {self.vertical_axis!r} is not supported; v1 accepts 'z'",
            ) from None
        object.__setattr__(self, "vertical_axis", vertical)
        axes = tuple(self.axes)
        if len(axes) != 3 or not all(isinstance(axis, Axis3DSpec) for axis in axes):
            raise _record("axes must contain three Axis3DSpec values in x, y, z order")
        object.__setattr__(self, "axes", axes)
        if not isinstance(self.style, Axes3DGuideStyle):
            raise _style("style must be an Axes3DGuideStyle")
        try:
            policy = GuideQueryPolicy(self.query_policy)
        except ValueError:
            raise _record(f"unknown query_policy {self.query_policy!r}") from None
        if policy is not GuideQueryPolicy.NON_QUERYABLE:
            raise Axes3DError(
                Axes3DDiagnosticCode.AXES3D_QUERY_UNSUPPORTED,
                "Axes3DGuide is non-queryable in v1",
            )
        object.__setattr__(self, "query_policy", policy)

    def to_dict(self) -> dict[str, Any]:
        """Strict JSON-ready form; floats round-trip exactly through ``json``."""
        return {
            "schema": AXES3D_GUIDE_SCHEMA,
            "id": self.id,
            "view_id": self.view_id,
            "limits": [[lo, hi] for lo, hi in self.limits],
            "vertical_axis": self.vertical_axis.value,
            "axes": [_axis_to_dict(axis) for axis in self.axes],
            "style": _style_to_dict(self.style),
            "query_policy": self.query_policy.value,
        }

    @classmethod
    def from_dict(cls, payload: object) -> Axes3DGuide:
        """Parse the strict JSON form, refusing unknown keys and mistyped values."""
        data = _expect_object("Axes3DGuide", payload, _GUIDE_KEYS)
        if data["schema"] != AXES3D_GUIDE_SCHEMA:
            raise _record(f"Axes3DGuide schema must be {AXES3D_GUIDE_SCHEMA!r}")
        axes = data["axes"]
        if not isinstance(axes, list) or len(axes) != 3:
            raise _record("axes must be a list of three axis objects")
        return cls(
            id=_expect_str("id", data["id"]),
            view_id=_expect_str("view_id", data["view_id"]),
            limits=data["limits"],
            vertical_axis=data["vertical_axis"],
            axes=(_axis_from_dict(axes[0]), _axis_from_dict(axes[1]), _axis_from_dict(axes[2])),
            style=_style_from_dict(data["style"]),
            query_policy=data["query_policy"],
        )


def validate_scene_axes3d_guides(
    guides: Iterable[Axes3DGuide],
    *,
    views3d: Iterable[View3D],
    other_view_ids: Iterable[str],
    entity_ids: Iterable[str],
) -> tuple[Axes3DGuide, ...]:
    """Scene-level checks: View3D target, one guide per view, limits equal to the data box."""
    items = tuple(guides)
    if any(not isinstance(guide, Axes3DGuide) for guide in items):
        raise TypeError("Scene.axes3d_guides must contain only Axes3DGuide values")
    by_view = {view.id: view for view in views3d}
    others = set(other_view_ids)
    taken = set(entity_ids) | set(by_view) | others
    ids = [guide.id for guide in items]
    if len(set(ids)) != len(ids):
        raise _record("Axes3DGuide ids must be unique")
    seen_views: set[str] = set()
    for guide in items:
        if guide.id in taken:
            raise _record(f"Axes3DGuide id {guide.id!r} collides with a scene entity")
        view = by_view.get(guide.view_id)
        if view is None:
            raise Axes3DError(
                Axes3DDiagnosticCode.AXES3D_REQUIRES_VIEW3D,
                f"Axes3DGuide {guide.id!r} view_id {guide.view_id!r} is not a View3D",
            )
        if guide.view_id in seen_views:
            raise Axes3DError(
                Axes3DDiagnosticCode.AXES3D_DUPLICATE_FOR_VIEW,
                f"a second Axes3DGuide targets View3D {guide.view_id!r}",
            )
        seen_views.add(guide.view_id)
        if view.data_box is not None and view.data_box.limits != guide.limits:
            raise Axes3DError(
                Axes3DDiagnosticCode.AXES3D_LIMITS_MISMATCH,
                f"Axes3DGuide {guide.id!r} limits differ from View3D {view.id!r} data_box limits",
            )
    return items


def axes3d_required_capabilities(
    views3d: Iterable[View3D], guides: Iterable[Axes3DGuide]
) -> tuple[str, ...]:
    """Capability ids an adapter must advertise to realize these views and guides."""
    needed = set()
    if any(view.data_box is not None for view in views3d):
        needed.add(DATA_BOX3D_CAPABILITY)
    if tuple(guides):
        needed.add(AXES3D_GUIDE_CAPABILITY)
    return tuple(sorted(needed))


def negotiate_axes3d_capabilities(
    views3d: Iterable[View3D], guides: Iterable[Axes3DGuide], advertised: Iterable[str]
) -> tuple[str, ...]:
    """Diagnostics for every required stage-3D-5 capability the adapter lacks (F7).

    An empty result means the adapter may realize the scene's data boxes and guides. A
    non-empty result must refuse by name; it never permits a fallback drawing.
    """
    missing = set(axes3d_required_capabilities(views3d, guides)) - set(advertised)
    diagnostics = []
    if DATA_BOX3D_CAPABILITY in missing:
        diagnostics.append(
            f"{DataBox3DDiagnosticCode.DATA_BOX_NOT_SUPPORTED.value}: "
            f"backend lacks {DATA_BOX3D_CAPABILITY}"
        )
    if AXES3D_GUIDE_CAPABILITY in missing:
        diagnostics.append(
            f"{Axes3DDiagnosticCode.AXES3D_NOT_SUPPORTED.value}: "
            f"backend lacks {AXES3D_GUIDE_CAPABILITY}"
        )
    return tuple(diagnostics)


# ---------------------------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------------------------


def _validate_axes3d_tick_spec(spec: TickSpec) -> None:
    if spec.kind not in AXES3D_TICK_KINDS:
        raise Axes3DError(
            Axes3DDiagnosticCode.AXES3D_TICK_SPEC_INVALID,
            f"{spec.kind.value} ticks are not accepted; v1 takes auto-linear-nice-v0 or explicit",
        )
    if spec.minor is not None or spec.minor_visible:
        raise Axes3DError(
            Axes3DDiagnosticCode.AXES3D_TICK_SPEC_INVALID, "minor ticks are outside v1"
        )
    if spec.label_format is not None:
        raise Axes3DError(
            Axes3DDiagnosticCode.AXES3D_TICK_SPEC_INVALID, "label_format is outside v1"
        )
    if spec.kind is TickSpecKind.EXPLICIT:
        if not all(math.isfinite(float(value)) for value in spec.explicit_values):
            raise Axes3DError(
                Axes3DDiagnosticCode.AXES3D_TICK_SPEC_INVALID,
                "explicit tick values must be finite",
            )
        if spec.explicit_labels is not None and not all(
            isinstance(label, str) for label in spec.explicit_labels
        ):
            raise Axes3DError(
                Axes3DDiagnosticCode.AXES3D_TICK_SPEC_INVALID, "explicit labels must be strings"
            )
    elif spec.explicit_values or spec.explicit_labels is not None:
        raise Axes3DError(
            Axes3DDiagnosticCode.AXES3D_TICK_SPEC_INVALID,
            "auto ticks take no explicit values or labels",
        )


def _coerce_rgba(name: str, value: object, *, style: bool = False) -> RGBA:
    error = _style if style else _record
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise error(f"{name} must be four numbers in [0, 1]")
    items = list(value)
    if len(items) != 4 or any(isinstance(v, bool) or not isinstance(v, Real) for v in items):
        raise error(f"{name} must be four numbers in [0, 1]")
    rgba = tuple(float(v) for v in items)
    if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in rgba):
        raise error(f"{name} must be four finite numbers in [0, 1]")
    return (rgba[0], rgba[1], rgba[2], rgba[3])


def _record(message: str) -> Axes3DError:
    return Axes3DError(Axes3DDiagnosticCode.AXES3D_RECORD_INVALID, message)


def _style(message: str) -> Axes3DError:
    return Axes3DError(Axes3DDiagnosticCode.AXES3D_STYLE_INVALID, message)


def _limits(message: str) -> Axes3DError:
    return Axes3DError(Axes3DDiagnosticCode.AXES3D_LIMITS_INVALID, message)


# ---------------------------------------------------------------------------------------------
# Strict serialization
# ---------------------------------------------------------------------------------------------

_GUIDE_KEYS = frozenset(
    {"schema", "id", "view_id", "limits", "vertical_axis", "axes", "style", "query_policy"}
)
_AXIS_KEYS = frozenset(
    {"label_text", "tick_spec", "axis_visible", "grid_visible", "pane_visible", "pane_color"}
)
_AXIS_OPTIONAL_KEYS = frozenset({"label_markup"})
_TICK_KEYS = frozenset({"kind", "explicit_values", "explicit_labels", "target_count"})
_STYLE_KEYS = frozenset((*AXES3D_STYLE_LENGTH_FIELDS, "grid_color", "axis_line_color"))


def _axis_to_dict(axis: Axis3DSpec) -> dict[str, Any]:
    spec = axis.tick_spec
    out: dict[str, Any] = {
        "label_text": axis.label_text,
        "tick_spec": {
            "kind": spec.kind.value,
            "explicit_values": [float(value) for value in spec.explicit_values],
            "explicit_labels": None if spec.explicit_labels is None else list(spec.explicit_labels),
            "target_count": spec.target_count,
        },
        "axis_visible": axis.axis_visible,
        "grid_visible": axis.grid_visible,
        "pane_visible": axis.pane_visible,
        "pane_color": None if axis.pane_color is None else list(axis.pane_color),
    }
    if axis.label_markup is not TextMarkup.PLAIN:
        out["label_markup"] = axis.label_markup.value
    return out


def _axis_from_dict(payload: object) -> Axis3DSpec:
    data = _expect_object("Axis3DSpec", payload, _AXIS_KEYS, optional=_AXIS_OPTIONAL_KEYS)
    tick = _expect_object("TickSpec", data["tick_spec"], _TICK_KEYS)
    try:
        kind = TickSpecKind(tick["kind"])
    except ValueError:
        raise Axes3DError(
            Axes3DDiagnosticCode.AXES3D_TICK_SPEC_INVALID, f"unknown tick kind {tick['kind']!r}"
        ) from None
    values = tick["explicit_values"]
    if not isinstance(values, list) or any(
        isinstance(v, bool) or not isinstance(v, Real) for v in values
    ):
        raise _record("explicit_values must be a list of numbers")
    labels = tick["explicit_labels"]
    if labels is not None and (
        not isinstance(labels, list) or not all(isinstance(v, str) for v in labels)
    ):
        raise _record("explicit_labels must be a list of strings or null")
    target = tick["target_count"]
    if target is not None and (isinstance(target, bool) or not isinstance(target, int)):
        raise _record("target_count must be an integer or null")
    try:
        spec = TickSpec(
            kind=kind,
            explicit_values=tuple(float(v) for v in values),
            explicit_labels=None if labels is None else tuple(labels),
            target_count=target,
        )
    except ValueError as error:
        raise Axes3DError(Axes3DDiagnosticCode.AXES3D_TICK_SPEC_INVALID, str(error)) from None
    label = data["label_text"]
    if label is not None and not isinstance(label, str):
        raise _record("label_text must be a string or null")
    return Axis3DSpec(
        label_text=label,
        tick_spec=spec,
        axis_visible=data["axis_visible"],
        grid_visible=data["grid_visible"],
        pane_visible=data["pane_visible"],
        pane_color=data["pane_color"],
        label_markup=coerce_text_markup(
            data.get("label_markup", TextMarkup.PLAIN.value), field_name="label_markup"
        ),
    )


def _style_to_dict(style: Axes3DGuideStyle) -> dict[str, Any]:
    out: dict[str, Any] = {name: getattr(style, name) for name in AXES3D_STYLE_LENGTH_FIELDS}
    for name in ("grid_color", "axis_line_color"):
        value = getattr(style, name)
        out[name] = None if value is None else list(value)
    return out


def _style_from_dict(payload: object) -> Axes3DGuideStyle:
    data = _expect_object("Axes3DGuideStyle", payload, _STYLE_KEYS)
    return Axes3DGuideStyle(**data)


def _expect_object(
    name: str, payload: object, keys: frozenset[str], *, optional: frozenset[str] = frozenset()
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise _record(f"{name} payload must be an object")
    if not keys <= set(payload) <= keys | optional:
        unknown = sorted(set(payload) - keys - optional)
        missing = sorted(keys - set(payload))
        raise _record(f"{name} payload keys differ: unknown {unknown}, missing {missing}")
    return payload


def _expect_str(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise _record(f"{name} must be a string")
    return value
