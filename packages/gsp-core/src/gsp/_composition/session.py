"""Private owner-thread, whole-program offscreen composition trials only."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import ClassVar, Literal, Self
from types import ModuleType, FunctionType, CodeType
from gsp.protocol.canvas_size import ResolvedCanvas
import json
import locale
import math
from os import getpid
from dataclasses import dataclass, replace

from secrets import token_hex
from threading import current_thread

import numpy as np
from numpy.typing import NDArray
from gsp.protocol import figure_composition as fc


from .evidence import REGULAR_SHA, digest, require, sha
from .observations import verify, Proof
from .authority import Dispatch


type _Role = Literal["reference", "native"]


def _profile(c: fc.FigureCompositionV1) -> tuple[str, ...]:
    required = fc.required_figure_capabilities(c)
    p = c.program
    require(
        c.scene is None
        and 1 <= len(p.items) <= 16
        and any(o.visible for o in p.items if not isinstance(o, fc.FigurePanelV1)),
        "detached visible content and node budget",
    )
    kinds = {type(o) for o in p.items}
    require(
        len(kinds) == 1 and (kinds == {fc.FigureTextV1} or kinds == {fc.FigureImageV1}),
        "homogeneous text or image content required",
    )
    text_bytes = pixels = 0
    for o in p.items:
        if type(o) is fc.FigureImageV1:
            pixels += math.prod(o.rgba8.shape[:2])
        else:
            assert isinstance(o, fc.FigureTextV1)
            require(o.size_pt >= 1.0, "reference font minimum size")
            require(
                o.markup is fc.Markup.PLAIN
                and o.rgba[3] == 1.0
                and all(32 <= ord(ch) <= 126 or ch == "−" for ch in o.text),
                "only opaque plain ASCII and minus glyphs",
            )
            require(not o.visible or bool(o.text.strip()), "visible text requires ink")
            text_bytes += len(o.text.encode("utf8"))
    require(text_bytes <= 1024 and pixels <= 4_000_000, "combined image or text limit")
    return required


def _copy(c: fc.FigureCompositionV1) -> fc.FigureCompositionV1:
    p = c.program
    items = []
    for o in p.items:
        if type(o) is fc.FigureImageV1:
            o = replace(o, rgba8=o.rgba8.copy(order="C"))
        else:
            o = replace(o)
        items.append(o)
    return fc.FigureCompositionV1(replace(p, canvas=replace(p.canvas), items=tuple(items)), None)


def _plan(c: fc.FigureCompositionV1, target: ResolvedCanvas) -> list[dict[str, object]]:
    w, h = target.framebuffer_width, target.framebuffer_height
    result = []
    for index, o in enumerate(fc._paint_order(c.program)):
        assert isinstance(o, (fc.FigureImageV1, fc.FigureTextV1))
        im = type(o) is fc.FigureImageV1
        box = fc._image_clip(o, w, h) if type(o) is fc.FigureImageV1 else None
        outcome = "hidden" if not o.visible else "empty-clip" if im and box is None else "painted"
        row: dict[str, object] = dict(id=o.id, index=index, ordinal=o.ordinal, outcome=outcome)
        if box and o.visible:
            assert isinstance(o, fc.FigureImageV1)
            (left, t, r, b), (x, y, step) = box
            crop = o.rgba8[y::step, x : x + r - left][: b - t]
            require(crop.shape == (b - t, r - left, 4), "invalid clipping")
            row.update(
                visible_edges=[left, t, r, b],
                visible_sha256=sha(np.ascontiguousarray(crop)),
            )
        result.append(row)
    require(any(x["outcome"] == "painted" for x in result), "no observable paint")
    return result


@dataclass(frozen=True, slots=True)
class _Published:
    owner: str
    generation: int
    snapshot: fc.FigureCompositionV1
    semantic: str
    target: ResolvedCanvas
    evidence: bytes
    png: bytes
    signature: str


_EXTENSIONS = frozenset(
    (
        "figure.composition.v1",
        "figure.composition.empty_axes.v1",
        "figure.composition.text.v1",
        "figure.composition.image.v1",
    )
)


class _Bindings:
    """Hold only pre-source provider identities. No graphics resources."""

    __slots__ = ("module", "dispatch", "calls")

    def __init__(self, module: ModuleType, role: _Role) -> None:
        self.module = module
        self.dispatch = Dispatch(module)
        names: tuple[str, ...] = (
            "ready",
            "can_render",
            "render_candidate",
            "decode",
            "regular_path",
        )
        if role == "reference":
            names += ("reference_bytes",)
        self.calls: tuple[tuple[str, FunctionType, CodeType], ...] = tuple(
            (name, getattr(module, name), getattr(module, name).__code__) for name in names
        )

    def verify(self) -> None:
        self.dispatch.verify()
        require(
            all(
                vars(self.module).get(k) is fn and fn.__code__ is code for k, fn, code in self.calls
            ),
            "changed provider functions",
        )


class _Session:
    backend_name: ClassVar[str]
    __slots__ = (
        "_bindings",
        "_bound",
        "_busy",
        "_closed",
        "_failed",
        "_identity",
        "_owner",
        "_pid",
        "_reads",
        "_record",
        "_role",
        "_source_bound",
        "_thread",
    )

    def __init__(self, role: _Role, bindings: _Bindings) -> None:
        self._bindings = bindings
        require(
            type(role) is str and role in ("reference", "native"),
            "unsupported private provider",
        )
        self._role = role
        self._pid = getpid()
        self._thread = current_thread()
        self._owner = token_hex(16)
        self._identity = (self._owner, self._role, self._thread, self._pid)
        self._bound = bindings
        self._record: _Published | None = None
        self._source_bound = False
        self._closed = self._busy = self._failed = False
        self._reads = 0

    def _guard(self) -> None:
        require(
            (self._owner, self._role, self._thread, self._pid) == self._identity
            and self._thread is current_thread()
            and self._pid == getpid()
            and type(self._bindings) is _Bindings
            and self._bindings is self._bound
            and not self._closed
            and not self._busy
            and not self._failed,
            "wrong thread or process, quarantined, closed or reentrant",
        )
        self._bindings.verify()
        record = self._record
        if record:
            require(self._bindings.module.ready() is True, "provider changed after publication")
            _profile(record.snapshot)
            require(
                record.owner == self._owner
                and digest(record.snapshot) == record.semantic
                and digest(
                    (
                        record.generation,
                        record.owner,
                        record.semantic,
                        record.target,
                        record.evidence,
                        record.png,
                    )
                )
                == record.signature,
                "changed committed evidence",
            )

    def render_composition(
        self,
        composition: fc.FigureCompositionV1,
        *,
        expected_revision: int | None,
        output_dpi: float,
        device_scale: float,
    ) -> bytes:
        require(not self._source_bound, "managed canvas owns this publication")
        record = self._stage(composition, expected_revision, output_dpi, device_scale)
        self._guard()
        self._record = record
        return record.png

    @property
    def diagnostics(self) -> tuple[()]:
        self._guard()
        return ()

    @property
    def supported_extensions(self) -> frozenset[str]:
        self._guard()
        return _EXTENSIONS if self._bindings.module.ready() is True else frozenset()

    def _stage(
        self,
        composition: fc.FigureCompositionV1,
        expected_revision: int | None,
        output_dpi: float,
        device_scale: float,
        *,
        check_source: Callable[[], None] | None = None,
    ) -> _Published:
        """Return a checked detached record. The owner performs the final atomic swap."""
        self._guard()
        require(
            self._source_bound == (check_source is not None),
            "cannot mix managed and direct sessions",
        )
        self._busy = True
        prior = self._record

        def poison() -> None:
            self._failed = True

        try:
            caps = _profile(composition)
            p = composition.program
            if prior is None:
                require(
                    expected_revision is None and p.revision == 0,
                    "first expectation must be None at revision zero",
                )
            else:
                q = prior.snapshot.program
                require(
                    type(expected_revision) is int
                    and expected_revision == q.revision
                    and p.id == q.id
                    and p.revision > q.revision,
                    "stale revision or identity",
                )
            target = fc._resolve_target(p.canvas, output_dpi, device_scale)
            require(device_scale == 1, "unit scale only")
            for node in p.items:
                if type(node) is fc.FigureTextV1:
                    physical = fc._points_to_physical(node.size_pt, target.output_dpi)
                    require(fc._retained_logical(physical, 1) > 0, "retained text collapsed")
                    for coordinate in fc._fraction_to_physical(
                        node.anchor, target.framebuffer_width, target.framebuffer_height
                    ):
                        mapped = fc._retained_logical(coordinate, 1)
                        require(
                            coordinate == 0 or mapped != 0,
                            "retained anchor collapsed",
                        )
            generation = 0 if prior is None else prior.generation + 1
            backend = self._bindings.module
            require(
                backend.ready() is True and set(caps) <= _EXTENSIONS,
                "unsupported figure provider or profile",
            )
            require(
                sha(backend.regular_path().read_bytes()) == REGULAR_SHA, "untrusted regular face"
            )
            env = (
                self._owner,
                self._role,
                locale.setlocale(locale.LC_CTYPE),
                str(backend.regular_path()),
            )
            semantic = digest(composition)
            target_key = digest(target)
            items = _plan(composition, target)
            retained = (
                0
                if prior is None
                else len(prior.png)
                + len(prior.evidence)
                + sum(
                    x.rgba8.nbytes
                    for x in prior.snapshot.program.items
                    if type(x) is fc.FigureImageV1
                )
            )
            input_count = sum(
                math.prod(x.rgba8.shape[:2]) for x in p.items if type(x) is fc.FigureImageV1
            )
            source_budget = input_count * (3 * 4 * 8 + 32 + 16 + 4)
            publication_budget = (
                4 * 80_000_000
                + retained
                + input_count * 32
                + target.framebuffer_width * target.framebuffer_height * 12
            )
            require(
                source_budget + publication_budget < 2 * 1024**3,
                "private retained and publication memory ceiling",
            )
            require(
                backend.can_render(composition, target) is True,
                "unavailable private renderer",
            )
            owned = _copy(composition)

            def check() -> None:
                require(
                    self._pid == getpid()
                    and current_thread() is self._thread
                    and type(self._bindings) is _Bindings
                    and self._bindings is self._bound,
                    "changed renderer binding or owner",
                )
                self._bindings.verify()
                require(
                    self._busy
                    and not self._failed
                    and not self._closed
                    and self._record is prior
                    and current_thread() is self._thread
                    and self._pid == getpid(),
                    "changed transaction",
                )
                require(
                    (
                        self._owner,
                        self._role,
                        locale.setlocale(locale.LC_CTYPE),
                        str(backend.regular_path()),
                    )
                    == env,
                    "changed environment",
                )
                self._bindings.verify()
                if check_source is not None:
                    check_source()
                if prior:
                    require(
                        digest(prior.snapshot) == prior.semantic
                        and digest(
                            (
                                prior.generation,
                                prior.owner,
                                prior.semantic,
                                prior.target,
                                prior.evidence,
                                prior.png,
                            )
                        )
                        == prior.signature,
                        "prior record changed",
                    )
                for c in composition, owned:
                    require(
                        _profile(c) == caps
                        and digest(c) == semantic
                        and digest(target)
                        == target_key
                        == digest(fc._resolve_target(c.program.canvas, output_dpi, device_scale)),
                        "source or target changed",
                    )

            check()
            png: bytes
            observations: Proof
            png, observations = backend.render_candidate(owned, target, check=check, poison=poison)
            check()
            require(type(png) is bytes and 0 < len(png) <= 80_000_000, "invalid PNG storage")
            pixels: NDArray[np.uint8] = backend.decode(png, target)
            require(
                type(pixels) is np.ndarray
                and pixels.dtype == np.uint8
                and pixels.shape == (target.framebuffer_height, target.framebuffer_width, 4)
                and pixels.flags.c_contiguous
                and np.all(pixels[:, :, 3] == 255),
                "invalid readback",
            )
            require(
                type(observations) is dict and type(observations["items"]) is list,
                "missing observations",
            )
            observed: Mapping[str, object]
            for claimed, observed in zip(items, observations["items"], strict=True):
                require(
                    type(observed) is dict
                    and all(digest(observed[k]) == digest(v) for k, v in claimed.items()),
                    "unpaired observations",
                )
            verify(owned, target, self._role, png, observations, pixels)
            self._bindings.verify()
            report: dict[str, object] = dict(
                source_memory_bound=source_budget,
                publication_bound=publication_budget,
                prior_retained_bytes=retained,
                actual_size=[target.framebuffer_width, target.framebuffer_height],
                reference_size=[p.canvas.width_ref_px, p.canvas.height_ref_px],
                background=list(p.background_rgba),
                stage=self._role,
                schema="figure-private-observation-1",
                session=self._owner,
                generation=generation,
                program_id=p.id,
                revision=p.revision,
                semantic=semantic,
                capabilities=caps,
                locale=env[2],
                font=sha(backend.regular_path().read_bytes()),
                target=target_key,
                output_dpi=output_dpi,
                device_scale=device_scale,
                paint=items,
                observed=observations,
                png=sha(png),
            )
            if type(p.items[0]) is fc.FigureImageV1:
                from .blend import observe

                report["pixel_composition"] = observe(
                    owned,
                    target,
                    self._role,
                    pixels,
                    backend.reference_bytes if self._role == "reference" else None,
                )
            # Seal the serialized representation so an independent reader can
            # verify it without assuming which containers were originally tuples.
            report["witness"] = sha(
                json.dumps(report, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
            )
            evidence = json.dumps(report, sort_keys=True, allow_nan=False).encode()
            signature = digest((generation, self._owner, semantic, target, evidence, png))
            record = _Published(
                self._owner,
                generation,
                owned,
                semantic,
                target,
                evidence,
                png,
                signature,
            )
            check()
            return record
        finally:
            self._busy = False

    def __enter__(self) -> Self:
        self._guard()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _observation(self) -> bytes:
        self._guard()
        require(self._record is not None, "no committed figure")
        assert self._record is not None
        return self._record.evidence

    def capture(self) -> bytes:
        self._guard()
        require(self._record is not None, "no committed figure")
        assert self._record is not None
        self._reads += 1
        return self._record.png

    def close(self) -> None:
        require(
            current_thread() is self._thread and self._pid == getpid() and not self._busy,
            "wrong thread or process, or reentrant closure",
        )
        self._closed = True
        self._record = None
