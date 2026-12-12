"""GSP-SCENE-060: the optional panel MSAA render hint (contract C-ALPHA)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from gsp.protocol import (
    PANEL_MSAA_ADAPTATION,
    PANEL_MSAA_CAPABILITY,
    PANEL_MSAA_SAMPLE_COUNTS,
    CapabilitySnapshot,
    ExplicitPanelLayoutV1,
    NormalizedRenderTargetRect,
    Panel,
    PanelPlacement,
    TransportKind,
)
from gsp.scene import Scene

SCHEMA = Path(__file__).resolve().parents[3] / "specs/schemas/panel.schema.json"


def test_absent_hint_is_one_sample_and_keeps_the_record_identity():
    assert Panel("panel:main").msaa_samples == 1
    assert Panel("panel:main") == Panel("panel:main", msaa_samples=1)
    assert hash(Panel("panel:main")) == hash(Panel("panel:main", msaa_samples=1))
    # The default is left out, so existing serialized panels are unchanged.
    assert Panel("panel:main").to_dict() == {"id": "panel:main"}
    assert Panel.from_dict({"id": "panel:main"}) == Panel("panel:main")


@pytest.mark.parametrize("samples", PANEL_MSAA_SAMPLE_COUNTS)
def test_round_trip(samples):
    panel = Panel("panel:main", msaa_samples=samples)
    data = json.loads(json.dumps(panel.to_dict()))
    assert Panel.from_dict(data) == panel
    assert ("msaa_samples" in data) is (samples != 1)


@pytest.mark.parametrize("samples", [0, 2, 3, 8, 16, -4])
def test_only_one_or_four_samples(samples):
    with pytest.raises(ValueError, match="msaa_samples must be one of"):
        Panel("panel:main", msaa_samples=samples)
    with pytest.raises(ValueError, match="msaa_samples must be one of"):
        Panel.from_dict({"id": "panel:main", "msaa_samples": samples})


@pytest.mark.parametrize("samples", [True, 4.0, "4", None])
def test_sample_count_must_be_an_integer(samples):
    with pytest.raises(TypeError, match="msaa_samples must be an integer"):
        Panel("panel:main", msaa_samples=samples)


def test_from_dict_is_closed():
    with pytest.raises(ValueError, match="unknown Panel fields"):
        Panel.from_dict({"id": "panel:main", "msaa": 4})
    with pytest.raises(ValueError, match="requires an id"):
        Panel.from_dict({"msaa_samples": 4})
    with pytest.raises(TypeError, match="mapping"):
        Panel.from_dict(["panel:main"])


def test_schema_matches_the_record():
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["id"]
    assert set(schema["properties"]) == {"id", "msaa_samples"}
    assert tuple(schema["properties"]["msaa_samples"]["enum"]) == PANEL_MSAA_SAMPLE_COUNTS
    assert schema["properties"]["msaa_samples"]["default"] == 1


def test_scene_accepts_hinted_panels():
    panels = (Panel("panel:a", msaa_samples=4), Panel("panel:b"))
    scene = Scene(
        "scene:msaa",
        panels,
        ExplicitPanelLayoutV1(
            (
                PanelPlacement("panel:a", NormalizedRenderTargetRect(0.0, 0.0, 0.5, 1.0)),
                PanelPlacement("panel:b", NormalizedRenderTargetRect(0.5, 0.0, 0.5, 1.0)),
            )
        ),
    )
    assert [panel.msaa_samples for panel in scene.panels] == [4, 1]


def test_capability_and_adaptation_ids():
    assert PANEL_MSAA_CAPABILITY == "panel.msaa.v1"
    assert PANEL_MSAA_ADAPTATION == "panel_msaa_single_sample"
    common = dict(
        server_name="test",
        protocol_versions=("0.2",),
        transports=(TransportKind.INPROC,),
    )
    with_cap = CapabilitySnapshot(**common, extensions=(PANEL_MSAA_CAPABILITY,))
    without = CapabilitySnapshot(**common)
    assert with_cap.supports_extension(PANEL_MSAA_CAPABILITY)
    assert not without.supports_extension(PANEL_MSAA_CAPABILITY)
    # The capability is part of the snapshot identity.
    assert with_cap.snapshot_id != without.snapshot_id
