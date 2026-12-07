import json
import os
from pathlib import Path
import subprocess
import sys


def test_matplotlib_frame_coherence_probe_and_evidence_preservation(tmp_path):
    tool = Path(__file__).resolve().parents[1] / "check_bridge_feasibility.py"
    output = tmp_path / "proof"
    command = [sys.executable, str(tool), "--backend", "matplotlib", "--output-dir", str(output)]
    env = dict(os.environ, MPLBACKEND="Agg", GSP_DATOVIZ_SOURCE="none")
    subprocess.run(command, env=env, check=True, capture_output=True, text=True, timeout=60)
    original = (output / "report.json").read_bytes()
    report = json.loads(original)
    assert report["status"] == "pass"
    assert len(report["checks"]) == 6
    assert report["checks"][-1]["size"] == [500, 375]
    assert report["post_frame_callback_lag"] == 1
    assert report["failed_preparation_suppressed_draw"]
    assert report["retained_source_data_unchanged"]
    assert report["retained_same_shape_layer_identity"]
    assert len(list(output.glob("*.png"))) == 4
    rerun = subprocess.run(command, env=env, capture_output=True, text=True, timeout=60)
    assert rerun.returncode != 0
    assert "preserve previous evidence" in rerun.stderr
    assert (output / "report.json").read_bytes() == original
