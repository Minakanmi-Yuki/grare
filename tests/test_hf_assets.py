from __future__ import annotations

from argparse import Namespace
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import tarfile
from unittest.mock import Mock, call

import numpy as np
import pytest

from grare.cli import fetch
from grare.relabeling.manifest import build_archive_manifest
from scripts import publish_hf_assets as publish


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def test_dump_tar_preserves_the_dump_root_layout(tmp_path: Path) -> None:
    dump_root = tmp_path / "dumps"
    frame = dump_root / "graspnet_baseline" / "train" / "scene_0000" / "realsense" / "0000.npy"
    frame.parent.mkdir(parents=True)
    frame.write_bytes(b"frame")

    entry = publish._dump_entry_index(
        {"dump_sets": {}},
        detector="graspnet_baseline",
        camera="realsense",
        dump_root=dump_root,
    )
    assert entry["frame_counts"] == {"train": 1, "test": 0}

    shard = tmp_path / "dumps.tar"
    publish._create_tar(
        source_paths=publish._dump_scene_paths([frame.parents[1]], "realsense"),
        data_root=dump_root,
        destination=shard,
    )
    with tarfile.open(shard) as archive:
        assert archive.getnames() == ["graspnet_baseline/train/scene_0000/realsense/0000.npy"]


def test_fetch_dumps_extracts_and_verifies_a_complete_split(tmp_path: Path, monkeypatch) -> None:
    source_root = tmp_path / "source"
    frame = source_root / "graspnet_baseline" / "train" / "scene_0000" / "realsense" / "0000.npy"
    frame.parent.mkdir(parents=True)
    frame.write_bytes(b"frame")
    shard = tmp_path / "scene.tar"
    with tarfile.open(shard, mode="w") as archive:
        archive.add(frame, arcname=str(frame.relative_to(source_root)))

    remote_path = "shards/v1/graspnet_baseline/realsense/dumps/train/scenes-0000-0000.tar"
    index = {
        "dump_sets": {
            "graspnet_baseline/realsense": {
                "complete": True,
                "frame_counts": {"train": 1, "test": 0},
                "shards": [
                    {
                        "stage": "dumps",
                        "split": "train",
                        "path": remote_path,
                        "size": shard.stat().st_size,
                        "sha256": _sha256(shard),
                    }
                ],
            }
        }
    }
    monkeypatch.setattr(fetch, "_load_index", lambda **_: index)
    monkeypatch.setattr(fetch, "_hf_hub_download", lambda **_: shard)
    output_root = tmp_path / "output"
    args = Namespace(
        output_root=str(output_root),
        split="train",
        detector="graspnet_baseline",
        camera="realsense",
        repo_id="example/dataset",
        dry_run=False,
        overwrite=False,
        no_verify=False,
    )

    assert fetch._fetch_dumps(args) == 0
    assert (
        output_root / "graspnet_baseline" / "train" / "scene_0000" / "realsense" / "0000.npy"
    ).read_bytes() == b"frame"


def test_checkpoint_selection_resolves_the_matching_config(monkeypatch) -> None:
    loaded: list[Path] = []

    def fake_load(path: str | Path, _overrides: list[str]) -> dict:
        loaded.append(Path(path))
        return {"name": "gn_realsense"}

    monkeypatch.setattr(fetch, "load_config", fake_load)
    config, path = fetch._checkpoint_config(
        Namespace(config=None, detector="graspnet_baseline", camera="realsense")
    )

    assert config["name"] == "gn_realsense"
    assert path.name == "gn_realsense.yaml"
    assert loaded == [path]


@pytest.mark.parametrize("kind", ["parent", "absolute", "symlink"])
def test_rejects_unsafe_shard_members(tmp_path, monkeypatch, kind):
    names = {"parent": "../frame.npz", "absolute": str(tmp_path / "frame.npz"), "symlink": "alias.npz"}
    member = tarfile.TarInfo(names[kind])
    if kind == "symlink":
        member.type = tarfile.SYMTYPE
        member.linkname = "frame.npz"
    output = tmp_path / "output"
    with pytest.raises(RuntimeError, match="unsafe member"):
        fetch._safe_member_destination(output, member)

    monkeypatch.setattr(tarfile, "open", lambda *args, **kwargs: nullcontext([member]))
    with pytest.raises(RuntimeError, match="unsafe member|unsupported member"):
        fetch._extract_shard(source=tmp_path / "shard.tar", output_root=output, overwrite=False)
    assert not output.exists()


@pytest.mark.parametrize(("entry", "message"), [
    ({"size": 4}, "size mismatch"),
    ({"size": 3, "sha256": "0" * 64}, "SHA256 mismatch"),
])
def test_verify_download_rejects_mismatch(tmp_path, entry, message):
    path = tmp_path / "asset"
    path.write_bytes(b"abc")
    with pytest.raises(RuntimeError, match=message):
        fetch._verify_download(path, {"path": path.name, **entry})


def _http_error(status):
    error = RuntimeError(f"HTTP {status}")
    error.response = Namespace(status_code=status)
    return error


def test_retry_hub_retries_transient_statuses(monkeypatch):
    sleep = Mock()
    monkeypatch.setattr(fetch.time, "sleep", sleep)
    operation = Mock(side_effect=[_http_error(429), _http_error(503), "downloaded"])
    assert fetch._retry_hub(operation, "fetch shard") == "downloaded"
    assert sleep.call_args_list == [call(1), call(2)]


def test_retry_hub_propagates_not_found(monkeypatch):
    error = _http_error(404)
    operation = Mock(side_effect=error)
    sleep = Mock()
    monkeypatch.setattr(fetch.time, "sleep", sleep)
    with pytest.raises(RuntimeError) as exc:
        fetch._retry_hub(operation, "fetch shard")
    assert exc.value is error
    operation.assert_called_once()
    sleep.assert_not_called()


def _mock_hub(monkeypatch, tmp_path, kind, index, files):
    index_path = tmp_path / "index.json"
    index_path.write_text(json.dumps({"schema_version": 1, **index}))
    artifacts = {fetch.INDEX_FILENAME: index_path, **files}

    def download(*, repo_id, repo_type, filename, token):
        assert (repo_id, repo_type) == ("example/grare", kind)
        return str(artifacts[filename])

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)


def test_fetch_features_downloads_selected_shard_and_manifest(tmp_path, monkeypatch):
    relative = Path("relabeled/economicgrasp/realsense/local_cloud/train")
    root = tmp_path / "source" / relative
    frame = Path("scene_0000/realsense/0000.npz")
    (root / frame).parent.mkdir(parents=True)
    np.savez(root / frame, base_scores=[0.8], mu_min=[0.2])
    build_archive_manifest(root)
    shard = tmp_path / "train.tar"
    with tarfile.open(shard, "w") as archive:
        archive.add(root, arcname=relative.as_posix())
    entry = {
        "path": "shards/train.tar", "stage": "local_cloud", "split": "train",
        "size": shard.stat().st_size, "sha256": _sha256(shard),
    }
    index = {"feature_sets": {"economicgrasp/realsense": {
        "complete": True, "archive_counts": {"train": 1}, "shards": [
            entry, {**entry, "split": "test", "path": "shards/test.tar"},
        ],
    }}}
    _mock_hub(monkeypatch, tmp_path, "dataset", index, {entry["path"]: shard})
    output = tmp_path / "download"
    args = Namespace(repo_id="example/grare", output_root=output, detector="economicgrasp",
                     camera="realsense", split="train", stages=["local_cloud"], dry_run=False,
                     overwrite=False, no_verify=False)
    assert fetch._fetch_features(args) == 0
    for path in (frame, "manifest.jsonl", "manifest.summary.json"):
        assert (output / relative / path).read_bytes() == (root / path).read_bytes()


def test_fetch_checkpoint_uses_selected_model_and_configured_output(tmp_path, monkeypatch):
    for name in ("GRARE_OUTPUT_ROOT", "GRARE_DATA_ROOT", "GRASPNET_ROOT", "GRARE_POINT_MAE_CKPT"):
        monkeypatch.setenv(name, str(tmp_path / name))
    checkpoint = tmp_path / "source.pt"
    checkpoint.write_bytes(b"test checkpoint")
    entry = {"path": "checkpoints/eg_realsense/best.pt", "size": checkpoint.stat().st_size,
             "sha256": _sha256(checkpoint)}
    index = {"checkpoints": {"eg_realsense": {"files": [entry]}}}
    _mock_hub(monkeypatch, tmp_path, "model", index, {entry["path"]: checkpoint})
    args = Namespace(repo_id="example/grare", output_root=None, config=None,
                     detector="economicgrasp", camera="realsense", dry_run=False, overwrite=False)
    assert fetch._fetch_checkpoint(args) == 0
    assert (tmp_path / "GRARE_OUTPUT_ROOT" / entry["path"]).read_bytes() == checkpoint.read_bytes()
