import sys
from unittest.mock import Mock

from grare.cli import feature, smoke


def test_smoke_trains_reloads_and_reranks(tmp_path, capsys):
    smoke._run(tmp_path)
    assert (tmp_path / "smoke.pt").is_file()
    assert "candidates=8, checkpoint_reload=ok, rerank=ok" in capsys.readouterr().out


def test_feature_dry_run_plans_both_splits(tmp_path, monkeypatch, capsys):
    for name in ("GRARE_DUMP_ROOT", "GRARE_DATA_ROOT", "GRASPNET_ROOT", "GRARE_SAM_CKPT", "GRARE_POINT_MAE_CKPT"):
        monkeypatch.setenv(name, str(tmp_path / name))
    monkeypatch.setattr(sys, "argv", ["grare-feature", "--detector", "economicgrasp", "--camera", "kinect", "--dry-run"])
    run = Mock(side_effect=AssertionError("dry-run launched a process"))
    monkeypatch.setattr(feature.subprocess, "run", run)
    assert feature.main() == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 6
    for offset, split in ((0, "train"), (3, "test")):
        labels, objects, pooled = lines[offset:offset + 3]
        root = tmp_path / "GRARE_DATA_ROOT" / "relabeled" / "economicgrasp" / "kinect"
        assert f"--input-root {tmp_path}/GRARE_DUMP_ROOT/economicgrasp/{split}" in labels
        assert "--stage labels" in labels and f"--output-root {root}/local_cloud/{split}" in labels
        assert "--stage object" in objects and f"--object-cloud-root {root}/object_cloud/{split}" in objects
        assert "grare.cli.precompute_object" in pooled and f"--output-root {root}/object_pooled/{split}" in pooled
    run.assert_not_called()
