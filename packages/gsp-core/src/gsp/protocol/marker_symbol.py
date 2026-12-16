"""One reusable, normalized vector symbol for a batch of screen-sized markers."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real


@dataclass(frozen=True, slots=True)
class MarkerSymbol:
    """Geometry in nominal diameters relative to the data anchor, positive Y up.

    Polygons and stars close implicitly. Open polygons close only their fill.
    Polylines and independent spoke pairs only paint the stroke.
    Paths carry move, line, quadratic, cubic and close codes (1, 2, 3, 4, 79)
    with one vertex per code. Rotation applies to both paint and geometry.
    """

    kind: str
    vertices: tuple[tuple[float, float], ...] = ()
    codes: tuple[int, ...] = ()
    join: str = "round"
    cap: str = "butt"
    split: str = "none"
    alternate_rgba: tuple[int, int, int, int] | None = None
    edge_matches_face: bool = False

    def __post_init__(self) -> None:
        if self.kind not in (
            "polygon",
            "open_polygon",
            "star",
            "spokes",
            "polyline",
            "disc",
            "path",
        ):
            raise ValueError("invalid marker symbol kind")
        if self.join not in ("miter", "round", "bevel") or self.cap not in (
            "butt",
            "projecting",
            "round",
        ):
            raise ValueError("invalid marker join or cap")
        if type(self.edge_matches_face) is not bool:
            raise TypeError("edge_matches_face must be boolean")
        if self.split not in ("left", "right", "top", "bottom", "none"):
            raise ValueError("invalid marker split")
        if self.split != "none" and self.kind != "disc":
            raise ValueError("only a disc can have a split fill")
        color = self.alternate_rgba
        if (self.split == "none") != (color is None):
            raise ValueError("a split fill requires exactly one alternate color")
        if color is not None and (
            type(color) is not tuple
            or len(color) != 4
            or any(type(c) is not int or not 0 <= c <= 255 for c in color)
        ):
            raise ValueError("alternate_rgba must be a tuple of four bytes")
        if type(self.vertices) is not tuple or type(self.codes) is not tuple:
            raise TypeError("symbol vertices and codes must be tuples")
        n = len(self.vertices)
        if n > (65536 if self.kind == "path" else 16):
            raise ValueError("too many marker vertices")
        for vertex in self.vertices:
            if (
                type(vertex) is not tuple
                or len(vertex) != 2
                or any(
                    isinstance(c, bool)
                    or not isinstance(c, Real)
                    or not math.isfinite(c)
                    or (self.kind != "path" and abs(c) > 1.0)
                    for c in vertex
                )
            ):
                raise ValueError("expected finite normalized marker vertices")
        if self.kind == "path":
            self._validate_path()
            return
        if self.codes:
            raise ValueError("only a path can have codes")
        if self.kind == "disc":
            if n:
                raise ValueError("a disc has no vertices")
            return
        closed = self.kind in ("star", "polygon")
        if n < (3 if closed or self.kind == "open_polygon" else 2) or (
            self.kind == "spokes" and n % 2
        ):
            raise ValueError("invalid marker vertex count")
        step = 2 if self.kind == "spokes" else 1
        if any(
            self.vertices[i] == self.vertices[(i + 1) % n]
            for i in range(0, n if closed else n - 1, step)
        ):
            raise ValueError("degenerate marker segment")

    def _validate_path(self) -> None:
        codes = self.codes
        if not codes or len(codes) != len(self.vertices) or any(type(c) is not int for c in codes):
            raise ValueError("a path requires one integer code per vertex")
        active = False
        drawn = False
        i = 0
        while i < len(codes):
            code = codes[i]
            i += 1
            if code == 1:
                if active and not drawn:
                    raise ValueError("empty marker contour")
                active, drawn = True, False
            elif not active:
                raise ValueError("a marker contour must start with a move")
            elif code == 79 and drawn:
                active = False
            elif code in (2, 3, 4):
                extra = code - 2
                if codes[i : i + extra] != (code,) * extra:
                    raise ValueError("incomplete marker curve")
                i += extra
                drawn = True
            else:
                raise ValueError("invalid marker path code")
        if not drawn:
            raise ValueError("empty marker contour")
