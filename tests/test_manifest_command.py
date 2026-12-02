from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

from grare.cli import manifest
from grare.relabeling.manifest import validate_manifest_coverage


def test_manifest_command_help() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "grare.cli.manifest", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Build a fresh manifest.jsonl" in result.stdout
    assert "--input-root" in result.stdout


def test_manifest_cli_indexes_a_synthetic_archive(tmp_path, monkeypatch, capsys):
    relative = "scene_0001/kinect/0003.npz"
    archive = tmp_path / relative
    archive.parent.mkdir(parents=True)
    np.savez(archive, base_scores=[0.8, 0.3], mu_min=[0.2, 0.6])
    monkeypatch.setattr(sys, "argv", ["grare-manifest", "--input-root", str(tmp_path), "--num-workers", "1"])
    assert manifest.main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["stage"] == "manifest"
    record = json.loads((tmp_path / "manifest.jsonl").read_text())
    assert (record["relative_path"], record["num_grasps"], record["success_count"]) == (relative, 2, 1)
    assert result["summary"] == json.loads((tmp_path / "manifest.summary.json").read_text())
    assert result["summary"]["num_archives"] == 1
    assert validate_manifest_coverage({archive: record}, [archive], success_mu_thresh=0.4) == (True, [])


@pytest.mark.parametrize(("field", "message"), [
    ("archive_size", "stale manifest size"),
    ("archive_mtime_ns", "stale manifest mtime"),
    ("success_mu_thresh", "manifest success_mu_thresh mismatch"),
])
def test_manifest_rejects_stale_metadata(tmp_path, field, message):
    path = tmp_path / "frame.npz"
    np.savez(path, base_scores=[0.5])
    stat = path.stat()
    record = {"archive_size": stat.st_size, "archive_mtime_ns": stat.st_mtime_ns, "success_mu_thresh": 0.4}
    record[field] += 1
    valid, problems = validate_manifest_coverage({path: record}, [path], success_mu_thresh=0.4)
    assert not valid
    assert len(problems) == 1
    assert message in problems[0] and str(path) in problems[0]
