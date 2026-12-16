from types import SimpleNamespace
import numpy as np
from gsp.protocol import MarkerShape
from gsp_datoviz.native_api import _marker_shapes


def test_repeated_markers_probe_native_capability_once_per_batch():
    calls = []
    native = SimpleNamespace(
        DVZ_MARKER_SHAPE_THIN_DIAMOND=21,
        DVZ_MARKER_SHAPE_DISC=0,
        dvz_symbol_builtin_supported=lambda value: calls.append(value) or True,
    )
    shape = MarkerShape.THIN_DIAMOND
    values = _marker_shapes(native, shape, 1000000)
    assert values.dtype == np.uint32 and values.shape == (1000000,) and np.all(values == 21)
    assert calls == [21]
    mixed = _marker_shapes(native, (shape, MarkerShape.DISC, shape), 3)
    np.testing.assert_array_equal(mixed, [21, 0, 21])
    assert calls == [21, 21]
