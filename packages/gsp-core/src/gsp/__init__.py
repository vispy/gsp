"""Backend-independent Graphics Server Protocol."""

from . import protocol
from .backends import (
    BackendCapabilityError,
    BackendCompatibilityError,
    BackendDescriptor,
    BackendError,
    BackendInfo,
    BackendSelectionRequired,
    BackendUnavailable,
    DuplicateBackendError,
    PointUpdateSession,
    FigureLayerSession,
    FrameUpdateSession,
    MeshPickSession,
    discover_backends,
    open_session,
)
from .scene import Scene
from .frames import (
    FramePreparer,
    FrameReason,
    FrameRequest,
    FrameUpdate,
    FrameReceipt,
    FrameSubscription,
)

__version__ = "0.2.0a1"

__all__ = [
    "__version__",
    "BackendCapabilityError",
    "BackendCompatibilityError",
    "BackendDescriptor",
    "BackendError",
    "BackendInfo",
    "BackendSelectionRequired",
    "BackendUnavailable",
    "DuplicateBackendError",
    "PointUpdateSession",
    "FigureLayerSession",
    "FrameUpdateSession",
    "FramePreparer",
    "FrameReason",
    "FrameRequest",
    "FrameUpdate",
    "FrameReceipt",
    "FrameSubscription",
    "MeshPickSession",
    "Scene",
    "discover_backends",
    "open_session",
    "protocol",
]
