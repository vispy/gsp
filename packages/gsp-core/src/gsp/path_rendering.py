"""Opt-in local path representation preferences and provider-independent reports.

These values do not change the wire protocol or the semantic meaning of ``PathVisual``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Protocol, runtime_checkable

PATH_RENDERING_MODES = ("stroked", "auto", "envelope")


@dataclass(frozen=True, slots=True)
class PathRenderingOptions:
    """Session-wide path policy, evaluated separately for each ``PathVisual``.

    ``auto`` and ``envelope`` apply only to eligible paths with at least
    ``min_samples`` vertices and ``min_samples_per_pixel`` vertices per pixel of
    panel width. Both thresholds are conservative advisory heuristics, not
    calibrated timing predictions.
    """

    mode: str = "stroked"
    min_samples: int = 100_000
    min_samples_per_pixel: float = 100.0

    def __post_init__(self) -> None:
        if not isinstance(self.mode, str):
            raise TypeError("path rendering mode must be a string")
        if self.mode not in PATH_RENDERING_MODES:
            raise ValueError(f"path rendering mode must be one of {PATH_RENDERING_MODES!r}")
        if type(self.min_samples) is not int:
            raise TypeError("min_samples must be an int")
        if self.min_samples < 1:
            raise ValueError("min_samples must be positive")
        density = self.min_samples_per_pixel
        if isinstance(density, bool) or not isinstance(density, (int, float)):
            raise TypeError("min_samples_per_pixel must be a real number")
        if not isfinite(density) or density <= 0:
            raise ValueError("min_samples_per_pixel must be finite and positive")


@dataclass(frozen=True, slots=True)
class PathRenderingReport:
    """Facts about one rendered ``PathVisual``.

    ``policy`` is the session mode. ``requested_mode`` is what the adapter chose to
    request for this visual: ``stroked`` for sparse or ineligible paths.
    ``effective_mode`` is what the backend drew, or ``None`` until it has drawn the
    current values. ``panel_width_px`` is the width used for the density decision at
    publication; ``width_basis`` names the approximation.
    """

    scene_id: str
    visual_id: str
    panel_id: str
    policy: str
    requested_mode: str
    effective_mode: str | None
    eligible: bool
    reason: str
    sample_count: int
    panel_width_px: float
    samples_per_pixel: float
    dense: bool
    supported_modes: tuple[str, ...]
    width_basis: str = "panel_allocation"


@runtime_checkable
class PathRenderingSession(Protocol):
    """Optional owner-thread inspection of per-path representation decisions."""

    def path_rendering_reports(
        self, *, scene_id: str | None = None
    ) -> tuple[PathRenderingReport, ...]: ...
