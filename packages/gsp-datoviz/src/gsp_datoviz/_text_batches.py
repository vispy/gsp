"""Batch painter-adjacent 2D text labels into shared native Datoviz text objects.

Private helper. Every native ``DvzText`` takes one of a scene's 128 text slots and two
of its 256 visual slots, so one ``DvzText`` per label fails at about 128 labels per
scene (gallery ``color/named_colors`` has 148). One ``DvzText`` can instead carry many
labels through ``dvz_text_set_items``; ``dvz_text_set_string`` is itself a one-item
``dvz_text_set_items``. Each item keeps its own string, position, glyph-frame offset,
box anchor, size, RGBA and angle.

A batch shares one native object, so labels only share it when every object-level
state the native prepare path reads is equal: panel, placement mode, scene anchor,
placement flags (panel clip), depth test, renderer, font role and native size. The
size is part of the key because the native atlas bucket, the AUTO renderer backend and
the multi-line advance follow the object (or largest item) size; equal sizes are the
only ones guaranteed to draw exactly as one object per label.

Order is the source order. A batch only grows while the renderer's most recently
registered visual is the batch's last member, so no visual of another family or state
can sit between two labels of one batch. A visual whose items change size continues
in the next batch, which keeps its items in order.

Appends never upload. ``seal()`` or ``flush()`` uploads each changed batch with one
``dvz_text_set_items`` call. The renderer's native scene owns every ``DvzText``; this
module destroys one only when removing labels empties its batch, and never after the
renderer is closed.
"""

from __future__ import annotations

import ctypes
import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from gsp.protocol import TextAnchorX, TextAnchorY, TextVisual
from gsp.protocol.visuals import CoordinateSpace

from ._font_roles import text_font
from ._state import DatovizV04Unavailable, DatovizV04Unsupported
from .native_api import _is_null_handle, _require_datoviz_success, current_attach_domains
from .text import (
    _assign_rgba8,
    _ndc_text_screen_position,
    _set_text_placement,
    _text_anchor_value,
    _text_anchor_x_value,
    _text_anchor_y_value,
    _text_placement,
    _text_renderer_value,
)

if TYPE_CHECKING:
    from .protocol_renderer import DatovizV04ProtocolRenderer

NATIVE_TEXT_BATCHES_ENV = "GSP_DATOVIZ_NATIVE_TEXT_BATCHES"
_RENDERER_ATTRIBUTE = "_gsp_native_text_batches"
_ITEM_FIELDS = (
    "struct_size",
    "string",
    "position",
    "offset",
    "anchor",
    "size_px",
    "color",
    "angle",
)
_REQUIRED_FUNCTIONS = (
    "dvz_text",
    "dvz_text_style",
    "dvz_text_set_style",
    "dvz_text_set_placement",
    "dvz_text_set_items",
)


def native_text_batches_ready(dvz: Any) -> bool:
    """Whether the runtime can carry several labels in one retained text object."""
    if dvz is None:
        return False
    if not all(callable(getattr(dvz, name, None)) for name in _REQUIRED_FUNCTIONS):
        return False
    item_type = getattr(dvz, "DvzTextItem", None)
    if item_type is None or getattr(dvz, "DvzColor", None) is None:
        return False
    fields = getattr(item_type, "_fields_", None)
    if fields is None:
        return all(hasattr(item_type, name) for name in _ITEM_FIELDS)
    names = {entry[0] for entry in fields}
    return all(name in names for name in _ITEM_FIELDS)


def native_text_batches_enabled(dvz: Any) -> bool:
    """Capability gate plus a private kill switch for per-string A/B qualification."""
    return os.environ.get(NATIVE_TEXT_BATCHES_ENV) != "0" and native_text_batches_ready(dvz)


class TextBatchRebuildRequired(DatovizV04Unsupported):
    """A label change needs different object-level native state: render the scene again."""


@dataclass(frozen=True)
class NativeTextObjectState:
    """Object-level state of one native ``DvzText`` other than its size."""

    panel_id: str
    panel_key: int
    mode: int
    scene_anchor: int
    flags: int = 0
    depth_test: bool = False
    renderer: int = 0
    font_role: str = "default"
    # ARCH-AXES-2 (native AX2-01): DATA text bound to twin domains never shares an object
    # with text on other domains.
    domain_x: int = 0
    domain_y: int = 0
    # AXES scopes share native flags but retain distinct attachment semantics.
    panel_clip: bool = False


@dataclass(frozen=True)
class TextItem:
    """One label: native item values, already in native units."""

    string: str
    position: tuple[float, float, float]
    offset: tuple[float, float] = (0.0, 0.0)
    anchor: tuple[float, float] = (0.0, 0.0)
    size_px: float = 0.0
    rgba: tuple[int, int, int, int] = (0, 0, 0, 255)
    angle: float = 0.0


@dataclass(frozen=True)
class TextBatchKey:
    state: NativeTextObjectState
    size_px: float


@dataclass(frozen=True)
class TextBatchSegment:
    """A contiguous run of one visual's items inside one native text object."""

    batch_serial: int
    handle: Any
    start: int
    count: int


@dataclass(frozen=True)
class TextBatchMember:
    """Where one logical TextVisual lives; computed from the current order."""

    visual_id: str
    segments: tuple[TextBatchSegment, ...]

    @property
    def handles(self) -> tuple[Any, ...]:
        """Distinct native text handles in item order (the renderer.visuals value)."""
        return tuple(segment.handle for segment in self.segments)

    @property
    def item_count(self) -> int:
        return sum(segment.count for segment in self.segments)


@dataclass
class TextBatchStats:
    created: int = 0
    finalized: int = 0
    items_uploaded: int = 0
    destroyed: int = 0
    cleared: int = 0


@dataclass
class _Slice:
    visual_id: str
    items: list[TextItem]


@dataclass
class _Batch:
    serial: int
    key: TextBatchKey
    handle: Any
    slices: list[_Slice] = field(default_factory=list)
    dirty: bool = True

    def item_count(self) -> int:
        return sum(len(s.items) for s in self.slices)


def _native_handle_key(handle: Any) -> int:
    try:
        value = ctypes.cast(handle, ctypes.c_void_p).value
    except (TypeError, ctypes.ArgumentError):
        value = None
    return int(value) if value is not None else id(handle)


def _segment_keys(
    state: NativeTextObjectState, items: Sequence[TextItem]
) -> list[tuple[TextBatchKey, list[TextItem]]]:
    runs: list[tuple[TextBatchKey, list[TextItem]]] = []
    for item in items:
        key = TextBatchKey(state, float(np.float32(item.size_px)))
        if runs and runs[-1][0] == key:
            runs[-1][1].append(item)
        else:
            runs.append((key, [item]))
    return runs


class NativeTextBatcher:
    """Shared native text objects for the labels of one renderer's scene."""

    def __init__(
        self, dvz: Any, *, renderer: Any = None, closed: Callable[[], bool] | None = None
    ) -> None:
        self.dvz = dvz
        self._renderer = renderer
        self.stats = TextBatchStats()
        self._closed = closed if closed is not None else (lambda: False)
        self._invalid = False
        self._serial = 0
        self._batches: list[_Batch] = []
        self._members: dict[str, list[_Batch]] = {}
        self._open: _Batch | None = None
        self._tail_visual_id: str | None = None

    # -- construction ------------------------------------------------------------------

    def append(
        self,
        visual_id: str,
        panel: Any,
        state: NativeTextObjectState,
        items: Sequence[TextItem],
        *,
        predecessor_id: str | None,
    ) -> TextBatchMember:
        """Add one visual's labels after ``predecessor_id``, the last registered visual.

        The open batch grows only when ``predecessor_id`` is the last visual appended to
        it and the key matches; otherwise it is sealed (uploaded once) first.
        """
        self._require_live()
        if visual_id in self._members:
            raise ValueError(f"text visual {visual_id!r} is already batched")
        open_batch = self._open
        if open_batch is not None and predecessor_id != self._tail_visual_id:
            self.seal()
        batches: list[_Batch] = []
        try:
            for key, run in _segment_keys(state, items):
                batch = self._open
                if batch is None or batch.key != key:
                    self.seal()
                    batch = self._create_batch(panel, key)
                    self._open = batch
                batch.slices.append(_Slice(visual_id, list(run)))
                batch.dirty = True
                batches.append(batch)
        except BaseException:
            # Leave no partial visual behind; batches it alone opened are destroyed.
            self._open = None
            self._tail_visual_id = None
            self._drop_slices(visual_id, batches)
            raise
        self._members[visual_id] = batches
        # An empty visual draws nothing, so it does not break adjacency.
        self._tail_visual_id = visual_id if self._open is not None else None
        return self.member(visual_id)

    def seal(self) -> None:
        """Barrier: finish the open batch; the next label starts a new native object."""
        self._require_live()
        batch, self._open, self._tail_visual_id = self._open, None, None
        if batch is not None and batch.dirty:
            self._finalize(batch)

    def flush(self) -> int:
        """Upload every changed batch once; return the number of uploads (0 when clean)."""
        if self._invalid or self._closed():
            return 0
        count = 0
        for batch in self._batches:
            if batch.dirty:
                self._finalize(batch)
                count += 1
        return count

    # -- lifecycle ---------------------------------------------------------------------

    def replace_items(
        self, visual_id: str, state: NativeTextObjectState, items: Sequence[TextItem]
    ) -> TextBatchMember:
        """Replace one visual's labels in place; only its batches are re-uploaded.

        The new labels must keep the visual's batch structure (same key sequence),
        otherwise nothing changes and ``TextBatchRebuildRequired`` asks for a render.
        """
        self._require_live()
        batches = self._require_member(visual_id)
        runs = _segment_keys(state, items)
        if [key for key, _ in runs] != [batch.key for batch in batches]:
            raise TextBatchRebuildRequired(
                f"text visual {visual_id!r} changes native text object state; render again"
            )
        for batch, (_, run) in zip(batches, runs, strict=True):
            for slice_ in batch.slices:
                if slice_.visual_id == visual_id:
                    slice_.items = list(run)
            batch.dirty = True
        return self.member(visual_id)

    def remove(self, visual_id: str) -> None:
        """Drop one visual's labels; other visuals keep theirs and their order.

        A batch left without labels is destroyed exactly once.
        """
        self._require_live()
        batches = self._require_member(visual_id)
        del self._members[visual_id]
        if self._tail_visual_id == visual_id:
            # Later labels must not join a batch across the removed visual's place.
            self._open = None
            self._tail_visual_id = None
        self._drop_slices(visual_id, batches)

    def invalidate(self) -> None:
        """The native scene is gone: forget handles without any native call."""
        self._invalid = True
        self._open = None
        self._tail_visual_id = None
        self._batches.clear()
        self._members.clear()

    # -- identity ----------------------------------------------------------------------

    def member(self, visual_id: str) -> TextBatchMember:
        batches = self._require_member(visual_id)
        segments = []
        for batch in batches:
            start = 0
            for slice_ in batch.slices:
                if slice_.visual_id == visual_id:
                    segments.append(
                        TextBatchSegment(batch.serial, batch.handle, start, len(slice_.items))
                    )
                    break
                start += len(slice_.items)
        return TextBatchMember(visual_id, tuple(segments))

    def item_owner(self, handle: Any, index: int) -> tuple[str, int]:
        """Map a native item index back to (visual id, index within that visual)."""
        batch = self._batch_for_handle(handle)
        start = 0
        for slice_ in batch.slices:
            if index < start + len(slice_.items):
                visual_id = slice_.visual_id
                local = index - start
                for earlier in self._members[visual_id]:
                    if earlier is batch:
                        break
                    local += sum(len(s.items) for s in earlier.slices if s.visual_id == visual_id)
                return visual_id, local
            start += len(slice_.items)
        raise IndexError(f"native text item {index} is out of range")

    def batch_items(self, handle: Any) -> tuple[TextItem, ...]:
        """Items in native upload order for one shared text object."""
        batch = self._batch_for_handle(handle)
        return tuple(item for slice_ in batch.slices for item in slice_.items)

    @property
    def batch_count(self) -> int:
        return len(self._batches)

    @property
    def visual_ids(self) -> tuple[str, ...]:
        return tuple(self._members)

    # -- native ------------------------------------------------------------------------

    def _create_batch(self, panel: Any, key: TextBatchKey) -> _Batch:
        dvz = self.dvz
        state = key.state
        text = dvz.dvz_text(panel, 0)
        if _is_null_handle(text):
            raise DatovizV04Unsupported("Datoviz text object allocation failed")
        style = dvz.dvz_text_style()
        font = text_font(self._renderer, state.font_role)
        if font is not None:
            style.font = font
        style.size_px = key.size_px
        style.renderer = state.renderer
        # An all-zero item colour falls back to the style colour, so keep it transparent.
        _assign_rgba8(style.color, np.zeros(4, dtype=np.uint8))
        _require_datoviz_success(
            dvz.dvz_text_set_style(text, style), "Datoviz text style configuration failed"
        )
        placement = _text_placement(dvz)
        placement.mode = state.mode
        placement.anchor = state.scene_anchor
        # Without an object text anchor, a (0, 0) item anchor stays top-left.
        placement.has_text_anchor = False
        placement.depth_test = state.depth_test
        placement.flags |= state.flags
        if (state.domain_x, state.domain_y) != (0, 0):
            if not (hasattr(placement, "domain_x") and hasattr(placement, "domain_y")):
                raise DatovizV04Unavailable(
                    "GSP_VIEW2D_MULTI_AXIS_NOT_SUPPORTED: DvzTextPlacement has no "
                    "domain_x/domain_y (native AX2-01)"
                )
            placement.domain_x, placement.domain_y = state.domain_x, state.domain_y
        _set_text_placement(dvz, text, placement)
        self._serial += 1
        batch = _Batch(self._serial, key, text)
        self._batches.append(batch)
        self.stats.created += 1
        return batch

    def _finalize(self, batch: _Batch) -> None:
        dvz = self.dvz
        items = [item for slice_ in batch.slices for item in slice_.items]
        count = len(items)
        native = (dvz.DvzTextItem * count)()
        item_size = ctypes.sizeof(dvz.DvzTextItem)
        # ctypes keeps each bytes object alive on the array; Datoviz copies the strings.
        for index, item in enumerate(items):
            target = native[index]
            target.struct_size = item_size
            target.flags = 0
            target.string = item.string.encode("utf-8")
            target.position[0] = item.position[0]
            target.position[1] = item.position[1]
            target.position[2] = item.position[2]
            target.offset[0] = item.offset[0]
            target.offset[1] = item.offset[1]
            target.anchor[0] = item.anchor[0]
            target.anchor[1] = item.anchor[1]
            target.size_px = item.size_px
            target.color = dvz.DvzColor(*item.rgba)
            target.angle = item.angle
        _require_datoviz_success(
            dvz.dvz_text_set_items(batch.handle, native, count),
            "Datoviz text item configuration failed",
        )
        batch.dirty = False
        self.stats.finalized += 1
        self.stats.items_uploaded += count

    def _drop_slices(self, visual_id: str, batches: list[_Batch]) -> None:
        for batch in batches:
            batch.slices = [s for s in batch.slices if s.visual_id != visual_id]
            batch.dirty = True
            if not batch.slices:
                self._destroy(batch)

    def _destroy(self, batch: _Batch) -> None:
        self._batches.remove(batch)
        if self._open is batch:
            self._open = None
            self._tail_visual_id = None
        destroy = getattr(self.dvz, "dvz_text_destroy", None)
        if callable(destroy):
            destroy(batch.handle)
            self.stats.destroyed += 1
        else:
            _require_datoviz_success(
                self.dvz.dvz_text_set_items(batch.handle, None, 0),
                "Datoviz text item clear failed",
            )
            self.stats.cleared += 1
        batch.handle = None

    # -- guards ------------------------------------------------------------------------

    def _require_live(self) -> None:
        if self._invalid or self._closed():
            raise RuntimeError("native text batches are invalid after the renderer closed")

    def _require_member(self, visual_id: str) -> list[_Batch]:
        batches = self._members.get(visual_id)
        if batches is None:
            raise KeyError(f"text visual {visual_id!r} is not batched")
        return batches

    def _batch_for_handle(self, handle: Any) -> _Batch:
        for batch in self._batches:
            if batch.handle is handle:
                return batch
        raise KeyError("native text handle is not a live batch")


# -- renderer integration (called from the central lowering hook) --------------------------


def text_batches_for(renderer: DatovizV04ProtocolRenderer) -> NativeTextBatcher:
    """The renderer's batcher, created on first use; it dies with the renderer."""
    batcher = getattr(renderer, _RENDERER_ATTRIBUTE, None)
    if batcher is None:
        batcher = NativeTextBatcher(
            renderer.dvz,
            renderer=renderer,
            closed=lambda: bool(getattr(renderer, "_closed", False)),
        )
        setattr(renderer, _RENDERER_ATTRIBUTE, batcher)
    return batcher


def flush_native_text_batches(renderer: Any) -> int:
    """Upload pending batches before a frame; a no-op when none are pending."""
    batcher = getattr(renderer, _RENDERER_ATTRIBUTE, None)
    return 0 if batcher is None else batcher.flush()


def text_object_state(
    renderer: DatovizV04ProtocolRenderer,
    visual: TextVisual,
    placement_space: CoordinateSpace,
    mode: int,
) -> NativeTextObjectState:
    dvz = renderer.dvz
    flags = 0
    if placement_space is CoordinateSpace.DATA and visual.id in renderer.panel_clip_visual_ids:
        # GSP-SCENE-026: DATA anchor, glyphs clipped to the panel, not the plot.
        flags = int(dvz.DVZ_TEXT_PLACEMENT_FLAGS_NO_PLOT_CLIP)
    domain_x, domain_y = current_attach_domains()
    if (domain_x, domain_y) != (0, 0) and placement_space is not CoordinateSpace.DATA:
        raise DatovizV04Unsupported(
            "GSP_VIEW2D_DOMAIN_INVALID: a twin domain binding needs a DATA attachment"
        )
    return NativeTextObjectState(
        domain_x=domain_x,
        domain_y=domain_y,
        panel_clip=visual.id in renderer.panel_clip_visual_ids,
        panel_id=str(renderer.panel_id),
        panel_key=_native_handle_key(renderer.panel),
        mode=int(mode),
        scene_anchor=int(_text_anchor_value(dvz, placement_space)),
        flags=flags,
        depth_test=False,
        renderer=int(_text_renderer_value(dvz)),
        font_role=str(visual.font_role.value),
    )


def text_items(
    renderer: DatovizV04ProtocolRenderer,
    visual: TextVisual,
    positions: npt.NDArray[np.float64] | npt.NDArray[np.float32],
    colors: npt.NDArray[np.uint8],
    sizes: npt.NDArray[np.float32],
    rotations: npt.NDArray[np.float32],
    anchor_x: Iterable[TextAnchorX],
    anchor_y: Iterable[TextAnchorY],
    offsets: npt.NDArray[np.float32],
    placement_space: CoordinateSpace,
) -> list[TextItem]:
    """Per-label item values, identical to the one-object-per-label placement."""
    items = []
    for index, (text_value, ax, ay) in enumerate(
        zip(visual.texts, anchor_x, anchor_y, strict=True)
    ):
        if placement_space is CoordinateSpace.NDC:
            x, y = _ndc_text_screen_position(
                positions[index], renderer.width, renderer.height, renderer.panel_bounds
            )
        else:
            # DATA: data coordinates; AXES: plot-rectangle fractions, y up
            # (DVZ_SCENE_ANCHOR_PLOT, GSP-SCENE-023).
            x, y = float(positions[index, 0]), float(positions[index, 1])
        items.append(
            TextItem(
                string=str(text_value),
                position=(float(x), float(y), 0.0),
                offset=(float(offsets[index, 0]), float(offsets[index, 1])),
                anchor=(_text_anchor_x_value(ax), _text_anchor_y_value(ay)),
                size_px=float(sizes[index]),
                rgba=(
                    int(colors[index, 0]),
                    int(colors[index, 1]),
                    int(colors[index, 2]),
                    int(colors[index, 3]),
                ),
                angle=float(rotations[index]),
            )
        )
    return items


def add_text_visual_items(
    renderer: DatovizV04ProtocolRenderer,
    visual: TextVisual,
    positions: npt.NDArray[np.float64] | npt.NDArray[np.float32],
    colors: npt.NDArray[np.uint8],
    sizes: npt.NDArray[np.float32],
    rotations: npt.NDArray[np.float32],
    anchor_x: Iterable[TextAnchorX],
    anchor_y: Iterable[TextAnchorY],
    offsets: npt.NDArray[np.float32],
    placement_space: CoordinateSpace,
    mode: int,
) -> tuple[Any, ...]:
    """Lower one 2D TextVisual into shared native text objects (central hook entry)."""
    batcher = text_batches_for(renderer)
    predecessor = next(reversed(renderer.visuals), None)
    member = batcher.append(
        visual.id,
        renderer.panel,
        text_object_state(renderer, visual, placement_space, mode),
        text_items(
            renderer,
            visual,
            positions,
            colors,
            sizes,
            rotations,
            anchor_x,
            anchor_y,
            offsets,
            placement_space,
        ),
        predecessor_id=predecessor,
    )
    renderer.visuals[visual.id] = member.handles
    return member.handles
