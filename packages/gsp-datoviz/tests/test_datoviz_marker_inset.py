"""An old marker style alone cannot qualify opaque inset disc coverage."""

import ctypes
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gsp_datoviz.capabilities import gsp_capability_snapshot_from_datoviz


def _runtime():
    return SimpleNamespace(
        dvz_marker_style=lambda: SimpleNamespace(stroke_width_px=0, aspect=0, edge_color=None),
        dvz_marker_set_style=Mock(),
        DVZ_MARKER_SHAPE_DISC=0,
        dvz_marker_opaque_inset_supported=Mock(
            argtypes=[ctypes.c_int], restype=ctypes.c_bool, return_value=True
        ),
    )


def _advertises(dvz):
    snap = gsp_capability_snapshot_from_datoviz(None, dvz=dvz)
    return "markervisual.disc.opaque_inset.v1" in snap.extensions


@pytest.mark.parametrize("available", [True, False])
def test_disc_support_comes_from_loaded_library(available):
    dvz = _runtime()
    probe = dvz.dvz_marker_opaque_inset_supported
    probe.return_value = available
    assert _advertises(dvz) is available
    probe.assert_called_once_with(0)
    dvz.dvz_marker_set_style.assert_not_called()


@pytest.mark.parametrize("missing", list(vars(_runtime())))
def test_legacy_marker_runtime_does_not_advertise_inset(missing):
    dvz = _runtime()
    delattr(dvz, missing)
    assert not _advertises(dvz)


@pytest.mark.parametrize("field,value", [("argtypes", []), ("restype", ctypes.c_int)])
def test_wrong_marker_probe_signature_is_never_called(field, value):
    dvz = _runtime()
    probe = dvz.dvz_marker_opaque_inset_supported
    setattr(probe, field, value)
    assert not _advertises(dvz)
    probe.assert_not_called()
