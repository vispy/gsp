"""Offscreen whole-figure sessions, separate from ordinary Scene sessions."""

from gsp._composition.session import _Bindings, _Session
from . import _composition_reference as _renderer

_BINDINGS = _Bindings(_renderer, "reference")


class MatplotlibFigureCompositionSession(_Session):
    """Render one detached homogeneous image or plain-text program at a time."""

    __slots__ = ()

    backend_name = "matplotlib"

    def __init__(self) -> None:
        super().__init__("reference", _BINDINGS)
