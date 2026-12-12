"""Resolve the Datoviz module that behaviour probes run on.

A few capability probes build and destroy a small native scene to check runtime behaviour
(log anchors, AXES-2 twin text, polar transforms and guides, formula measurement). They must
run on the Datoviz runtime itself, never through a facade that records calls: a recording
facade (the scene-call export) would capture the throwaway scene, or refuse a probe call the
probe then swallows. Such a facade's class declares ``PROBE_RUNTIME_ATTRIBUTE`` and the
instance holds the runtime it wraps. Any other object, including the ``datoviz`` module and
test stand-ins that answer every attribute, is its own runtime.
"""

from __future__ import annotations

from typing import Any

PROBE_RUNTIME_ATTRIBUTE = "gsp_probe_runtime"


def probe_runtime(dvz: Any) -> Any:
    """Return the runtime ``dvz`` wraps for behaviour probes, or ``dvz`` itself."""
    # Look the attribute up on the class so module and mock ``__getattr__`` never answer it.
    if not hasattr(type(dvz), PROBE_RUNTIME_ATTRIBUTE):
        return dvz
    runtime = getattr(dvz, PROBE_RUNTIME_ATTRIBUTE, None)
    return dvz if runtime is None else runtime
