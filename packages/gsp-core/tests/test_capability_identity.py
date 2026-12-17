"""Generated capability identifiers follow GSP-CAP-001."""

from dataclasses import replace

import pytest

from gsp.protocol.capabilities import CapabilitySnapshot, TransportKind


def snapshot(**kwargs):
    return CapabilitySnapshot("demo", ("0.2",), (TransportKind.INPROC,), **kwargs)


@pytest.mark.parametrize(
    "change",
    [
        {"max_buffer_bytes": 2048},
        {"max_tiles_per_request": 3},
        {"max_mosaic_pixels": 1024},
        {"supports_tiled_image_sources": True},
        {"transform_placements": ("client",)},
        {"navigation_placements": ("server",)},
        {"cache_modes": ("memory",)},
        {"deterministic": True},
    ],
)
def test_auto_identity_changes_on_copy(change):
    original = snapshot()
    other = replace(original, **change)
    assert original.snapshot_id != other.snapshot_id
    assert other.snapshot_id == snapshot(**change).snapshot_id


def test_mapping_order_and_nested_capabilities():
    a = snapshot(metadata={"x": {"b": 2, "a": 1}})
    b = snapshot(metadata={"x": {"a": 1, "b": 2}})
    assert a.snapshot_id == b.snapshot_id
    child = replace(a.query_layout_capability, reports_layout_snapshot_id=True)
    assert replace(a, query_layout_capability=child).snapshot_id != a.snapshot_id


def test_server_assigned_identity():
    assert snapshot(snapshot_id="vendor:abc").snapshot_id == "vendor:abc"
