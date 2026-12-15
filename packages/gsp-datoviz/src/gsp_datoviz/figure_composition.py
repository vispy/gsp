"""Offscreen whole-figure sessions, separate from ordinary Scene sessions."""

from gsp._composition.session import _Bindings, _Session
from . import _composition_native as _renderer

_BINDINGS = _Bindings(_renderer, "native")


class DatovizFigureCompositionSession(_Session):
    """Render one detached homogeneous image or plain-text program at a time."""

    __slots__ = ()

    backend_name = "datoviz"

    def __init__(self) -> None:
        _Session.__init__(self, "native", _BINDINGS)
