from argparse import Namespace
from unittest.mock import Mock

import numpy as np
import pytest

from grare.cli import evaluate
from grare.evaluation import checkpointed as ckpt


def test_valid_npy_checks_header_payload_and_shape(tmp_path):
    path = tmp_path / "shard.npy"
    shape = (2, 3)
    assert not ckpt.valid_npy(path, shape)
    for contents in (b"", b"corrupt"):
        path.write_bytes(contents)
        assert not ckpt.valid_npy(path, shape)
    with path.open("wb") as stream:
        np.savez(stream, values=np.zeros(shape))
    assert not ckpt.valid_npy(path, shape)
    np.save(path, np.zeros(shape, dtype=np.float32))
    assert ckpt.valid_npy(path, shape)
    assert not ckpt.valid_npy(path, (3, 2))
    with path.open("r+b") as stream:
        stream.truncate(path.stat().st_size - 1)
    assert not ckpt.valid_npy(path, shape)


def test_scene_assembly_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(ckpt, "TOTAL_ANN", 3)
    monkeypatch.setattr(ckpt, "SCENE_SHAPE", (3, *ckpt.ANN_SHAPE))
    scene = 100
    expected = np.stack([np.full(ckpt.ANN_SHAPE, ann, np.float32) for ann in range(3)])
    for ann in (2, 0):
        ckpt.atomic_save_npy(ckpt.ann_path(tmp_path, scene, ann), expected[ann])
    assert not ckpt.scene_is_complete(tmp_path, scene)
    assert not ckpt.assemble_scene(tmp_path, scene)
    path = ckpt.scene_path(tmp_path, scene)
    assert not path.exists()

    ckpt.atomic_save_npy(ckpt.ann_path(tmp_path, scene, 1), expected[1])
    assert ckpt.scene_is_complete(tmp_path, scene)
    assert ckpt.assemble_scene(tmp_path, scene)
    np.testing.assert_array_equal(np.load(path), expected)
    ckpt.ann_path(tmp_path, scene, 0).unlink()
    assert ckpt.scene_is_complete(tmp_path, scene)
    path.write_bytes(b"corrupt")
    assert not ckpt.scene_is_complete(tmp_path, scene)


@pytest.mark.parametrize("launch_fails", [False, True])
def test_scene_worker_log_is_closed_in_parent(tmp_path, monkeypatch, launch_fails):
    monkeypatch.setattr(evaluate, "TEST_SCENES", (100,))
    monkeypatch.setattr(evaluate, "TOTAL_ANN", 1)
    monkeypatch.setattr(evaluate, "SCENE_SHAPE", (1, *ckpt.ANN_SHAPE))
    args = Namespace(
        checkpoint_dir=tmp_path, force=False, proc=1, dataset_root=tmp_path,
        dump_folder=tmp_path, camera="kinect", split="test",
        save_raw=tmp_path / "raw.npy", save_summary=tmp_path / "summary.json",
        scene_timeout_sec=60, max_retries=0,
    )
    logs = []

    def launch(command, *, stdout, stderr):
        assert not stdout.closed
        assert stderr == evaluate.subprocess.STDOUT
        logs.append(stdout)
        if launch_fails:
            raise OSError("launch failed")
        ckpt.atomic_save_npy(ckpt.scene_path(tmp_path, 100), np.zeros(evaluate.SCENE_SHAPE))
        return Mock(poll=Mock(return_value=0))

    def wait_for_child(_seconds):
        assert logs[0].closed

    monkeypatch.setattr(evaluate.subprocess, "Popen", launch)
    monkeypatch.setattr(evaluate.time, "sleep", wait_for_child)
    if launch_fails:
        with pytest.raises(OSError, match="launch failed"):
            evaluate._evaluate_checkpointed(args)
    else:
        result = evaluate._evaluate_checkpointed(args)
        assert result.shape == (1, *evaluate.SCENE_SHAPE)
    assert len(logs) == 1 and logs[0].closed
