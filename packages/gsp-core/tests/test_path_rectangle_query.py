"""Lossless operation identity and strict rectangle query envelopes."""

from dataclasses import replace
import json
import numpy as np
import pytest
from gsp.protocol import PathRectangleHit, QueryResult, QueryStatus


def result():
    value = PathRectangleHit(0, 2**53 + 1, 2**63 - 1, 65535, 3)
    return QueryResult(
        "request",
        QueryStatus.HIT,
        True,
        (10.0, 20.0),
        visual_family="path",
        visual_id="v",
        item_id=value.item_id,
        value=value,
        data_coordinate=(-1.0, 2.0),
        layout_snapshot_id="layout",
        view_snapshot_id="frame",
    )


def test_rectangle_hit_retains_source_identifiers_and_copies_hit_sequence():
    r = result()
    assert r.item_id == 262143
    assert r.hits[0].value == r.value
    wire = json.loads(json.dumps(r.value.to_dict()))
    assert wire == dict(
        schema="gsp.path_rectangle_hit.v1",
        attachment_index="0",
        paint_revision="9007199254740993",
        source_id="9223372036854775807",
        run_index=65535,
        local_edge=3,
    )
    assert PathRectangleHit.from_dict(wire) == r.value
    supplied = list(r.hits)
    r2 = replace(r, hits=supplied)
    supplied.clear()
    assert r2 == r
    with pytest.raises(TypeError):

        class Derived(PathRectangleHit):
            pass

        Derived(0, 0, 0, 0, 0)


@pytest.mark.parametrize(
    "changes",
    [dict(source_id=n) for n in (False, -1, 1.0, 2**63, np.int64(1))]
    + [
        dict(attachment_index=2**63),
        dict(paint_revision=-1),
        dict(run_index=65536),
        dict(local_edge=4),
    ],
)
def test_bad_identity(changes):
    with pytest.raises(ValueError):
        replace(result().value, **changes)


@pytest.mark.parametrize(
    "changes",
    [
        dict(attachment_index=n)
        for n in (0, -1.0, False, "", " 0", "+1", "01", "１", str(2**63), "1\n")
    ]
    + [
        dict(schema="gsp.path_rectangle_hit.v2"),
        dict(run_index=1.0),
        dict(local_edge=True),
        dict(extra=1),
    ],
)
def test_bad_wire(changes):
    with pytest.raises(ValueError):
        PathRectangleHit.from_dict(result().value.to_dict() | changes)


@pytest.mark.parametrize(
    "changes",
    [
        dict(item_id=True),
        dict(item_id=262143.0),
        dict(status="hit"),
        dict(status=QueryStatus.MISS, hit=False),
        dict(hit=1),
        dict(visual_family=np.str_("path")),
        dict(visual_id="other"),
        dict(layout_snapshot_id=None),
        dict(view_snapshot_id=None),
        dict(panel_coordinate=[10.0, 20.0]),
        dict(data_coordinate=(1.0, 2.0)),
        dict(data_coordinate=(-1, 2)),
        dict(data_coordinate=(-1.0, float("nan"))),
        dict(texel=(0, 0)),
        dict(visual_coordinate=(1.0, 2.0)),
        dict(displayed_rgba=(0.0, 0.0, 0.0, 0.0)),
        dict(value=PathRectangleHit(1, 1, 1, 65535, 3)),
    ],
)
def test_bad_envelope(changes):
    with pytest.raises((TypeError, ValueError)):
        replace(result(), **changes)


def test_nested_metadata_cannot_bypass_top_level_validation():
    r = result()
    h = r.hits[0]
    with pytest.raises(ValueError):
        replace(r, hits=(h, h))
    with pytest.raises(ValueError):
        replace(r, value="other")
    with pytest.raises(ValueError):
        replace(r, hits=(replace(h, value=None),))
    with pytest.raises(ValueError):
        replace(h, contribution_kind="data")
    with pytest.raises(ValueError):
        replace(h, data_coordinate=[-1.0, 2.0])
    # Ordinary scalar queries can still report paths.
    ordinary = replace(h, value=None, data_coordinate=None)
    assert replace(r, hits=(ordinary,), value=None).visual_family == "path"


@pytest.mark.parametrize(
    "value", [[], {}, np.str_("mutable"), type("StringSubclass", (str,), {})("custom")]
)
def test_rectangle_hit_rejects_nonplain_diagnostic(value):
    with pytest.raises(ValueError):
        replace(result(), diagnostic=value)
    assert replace(result(), diagnostic="note").diagnostic == "note"


@pytest.mark.parametrize(
    "name", ["visual_id", "request_id", "layout_snapshot_id", "view_snapshot_id"]
)
def test_rectangle_hit_rejects_trailing_linefeed(name):
    current = result()
    with pytest.raises(ValueError):
        replace(current, **{name: getattr(current, name) + "\n"})
    if name == "visual_id":
        with pytest.raises(ValueError):
            replace(current.hits[0], visual_id="v\n")


@pytest.mark.parametrize(
    "state", [[0, -1, True, 65536, 3], [0, 0, 0, 65536, 3], [0, 0, False, 0, 3], [0, 0, 0, 0, 4]]
)
def test_rectangle_hit_revalidates_restored_value(state):
    value = object.__new__(PathRectangleHit)
    value.__setstate__(state)
    with pytest.raises(ValueError):
        value.to_dict()
    with pytest.raises(ValueError):
        _ = value.item_id
    with pytest.raises(ValueError):
        replace(result().hits[0], value=value, item_id=4 * state[-2] + state[-1])
    with pytest.raises(ValueError):
        replace(result(), value=value, item_id=4 * state[-2] + state[-1])
