from __future__ import annotations

from pathlib import Path

import pytest

from grare.cli.run import _eval_command, _rerank_command, _train_command
from grare.config import CONFIG_NAME_BY_SELECTION, load_config, validate_config


CONFIGS = Path(__file__).resolve().parents[1] / "configs"
RELEASED = sorted(p for p in CONFIGS.glob("*.yaml") if p.name != "_base.yaml")


def _config(rerank_lambda: float) -> dict:
    return {
        "name": "gn_realsense",
        "detector": "graspnet_baseline",
        "camera": "realsense",
        "paths": {
            "graspnet_root": "/data/graspnet",
            "local_cloud_test": "/data/local/test",
            "object_pooled_test": "/data/object/test",
            "checkpoint_dir": "/output/checkpoints/gn_realsense",
            "rerank_dir": "/output/predictions/gn_realsense",
            "eval_dir": "/output/evaluation/gn_realsense",
        },
        "train": {"batch_size": 2048},
        "rerank": {"lambda": rerank_lambda, "device": "cuda", "num_workers": 1},
        "eval": {"proc": 16},
    }


def _value_after(command: list[str], flag: str) -> str:
    return command[command.index(flag) + 1]


def test_train_command_uses_batch_size_override() -> None:
    path = CONFIGS / "gn_realsense.yaml"
    config = load_config(path, ["train.batch_size=1"], allow_missing_environment=True)
    assert _value_after(_train_command(config), "--batch-size") == "1"


@pytest.mark.parametrize("batch_size", [0, -1, 1.5, True, "32", None])
def test_invalid_train_batch_size_is_rejected(batch_size: object) -> None:
    config = _config(1.0)
    config["train"]["batch_size"] = batch_size
    with pytest.raises(ValueError, match=r"train\.batch_size must be a positive integer"):
        validate_config(config)


def test_grare_ranking_lambda_is_accepted() -> None:
    validate_config(_config(1.0))


def test_detector_baseline_lambda_is_accepted() -> None:
    validate_config(_config(0.0))


@pytest.mark.parametrize("lambda_value", [0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
def test_intermediate_lambda_is_accepted(lambda_value: float) -> None:
    validate_config(_config(lambda_value))


@pytest.mark.parametrize("bad_lambda", [-1.0, 1.5, float("nan"), float("inf")])
def test_out_of_range_lambda_is_rejected(bad_lambda: float) -> None:
    with pytest.raises(ValueError, match="rerank.lambda"):
        validate_config(_config(bad_lambda))


def test_grare_run_writes_to_default_directories() -> None:
    config = _config(1.0)
    rerank = _rerank_command(config)
    evaluate = _eval_command(config)
    assert _value_after(rerank, "--output-root") == "/output/predictions/gn_realsense"
    assert _value_after(evaluate, "--dump-folder") == "/output/predictions/gn_realsense"
    assert _value_after(evaluate, "--save-raw") == (
        "/output/evaluation/gn_realsense/per_scene_raw.npy"
    )
    assert _value_after(evaluate, "--tag") == "gn_realsense"
    assert _value_after(rerank, "--rescoring-score-weight") == "1.0"


def test_detector_baseline_does_not_overwrite_grare_artifacts() -> None:
    baseline = _config(0.0)
    rerank = _rerank_command(baseline)
    evaluate = _eval_command(baseline)

    assert _value_after(rerank, "--output-root") == (
        "/output/predictions/gn_realsense_detector_baseline"
    )
    assert _value_after(evaluate, "--dump-folder") == (
        "/output/predictions/gn_realsense_detector_baseline"
    )
    assert _value_after(evaluate, "--save-raw") == (
        "/output/evaluation/gn_realsense_detector_baseline/per_scene_raw.npy"
    )
    assert _value_after(evaluate, "--tag") == "gn_realsense_detector_baseline"
    assert _value_after(rerank, "--rescoring-score-weight") == "0.0"

    reported = _config(1.0)
    assert _value_after(rerank, "--output-root") != _value_after(
        _rerank_command(reported), "--output-root"
    )
    assert _value_after(evaluate, "--save-raw") != _value_after(
        _eval_command(reported), "--save-raw"
    )


def test_intermediate_lambda_does_not_overwrite_reported_artifacts() -> None:
    ablation = _config(0.2)
    rerank = _rerank_command(ablation)
    evaluate = _eval_command(ablation)

    assert _value_after(rerank, "--output-root") == "/output/predictions/gn_realsense_lambda_0p2"
    assert _value_after(evaluate, "--dump-folder") == "/output/predictions/gn_realsense_lambda_0p2"
    assert _value_after(evaluate, "--save-raw") == (
        "/output/evaluation/gn_realsense_lambda_0p2/per_scene_raw.npy"
    )
    assert _value_after(evaluate, "--tag") == "gn_realsense_lambda_0p2"
    assert _value_after(rerank, "--rescoring-score-weight") == "0.2"


def test_released_config_mapping_is_bijective():
    assert len(CONFIG_NAME_BY_SELECTION) == len(RELEASED) == 9
    assert set(CONFIG_NAME_BY_SELECTION.values()) == {p.stem for p in RELEASED}


@pytest.mark.parametrize("path", RELEASED, ids=lambda path: path.stem)
def test_released_config_output_directories(path):
    config = load_config(path, allow_missing_environment=True)
    selection = (config["detector"], config["camera"])
    assert CONFIG_NAME_BY_SELECTION[selection] == config["name"] == path.stem
    assert "REQUIRED_OVERRIDE" not in str(config)

    default = {"graspnet_baseline": 1.0, "rngnet": 0.5}.get(config["detector"], 0.8)
    assert config["rerank"]["lambda"] == default
    overrides = [
        ([], ""),
        ([f"rerank.lambda={default}"], ""),
        (["rerank.lambda=0"], "_detector_baseline"),
        (["rerank.lambda=0.2"], "_lambda_0p2"),
        (["rerank.lambda=1.0"], "" if default == 1.0 else "_lambda_1"),
    ]
    for settings, suffix in overrides:
        selected = load_config(path, settings, allow_missing_environment=True)
        rerank_dir = config["paths"]["rerank_dir"] + suffix
        eval_dir = Path(config["paths"]["eval_dir"] + suffix)
        evaluate = _eval_command(selected)
        assert _value_after(_rerank_command(selected), "--output-root") == rerank_dir
        assert _value_after(evaluate, "--dump-folder") == rerank_dir
        assert _value_after(evaluate, "--save-summary") == str(eval_dir / "per_scene_raw.json")
        assert _value_after(evaluate, "--tag") == config["name"] + suffix


def test_unresolved_placeholder_names_nested_key():
    config = _config(1.0)
    config["paths"]["inputs"] = [{"file": "/data/REQUIRED_OVERRIDE/train"}]
    with pytest.raises(ValueError, match=r"paths\.inputs\.0\.file.*REQUIRED_OVERRIDE"):
        validate_config(config)


def test_base_config_is_rejected():
    with pytest.raises(ValueError, match=r"name.*REQUIRED_OVERRIDE"):
        load_config(CONFIGS / "_base.yaml", allow_missing_environment=True)


def test_custom_zero_default_uses_baseline_directory(tmp_path):
    path = tmp_path / "baseline.yaml"
    path.write_text(f"extends: {CONFIGS / 'eg_realsense.yaml'}\nrerank:\n  lambda: 0\n")
    config = load_config(path, allow_missing_environment=True)
    assert _value_after(_eval_command(config), "--tag") == "eg_realsense_detector_baseline"
    config = load_config(path, ["rerank.lambda=0.8"], allow_missing_environment=True)
    assert _value_after(_eval_command(config), "--tag") == "eg_realsense_lambda_0p8"


def test_yaml_placeholder_can_be_replaced(tmp_path):
    path = tmp_path / "override.yaml"
    path.write_text(f"extends: {CONFIGS / 'eg_realsense.yaml'}\nrerank:\n  lambda: REQUIRED_OVERRIDE\n")
    with pytest.raises(ValueError, match=r"rerank\.lambda.*REQUIRED_OVERRIDE"):
        load_config(path, allow_missing_environment=True)
    config = load_config(path, ["rerank.lambda=1.0"], allow_missing_environment=True)
    assert _value_after(_eval_command(config), "--tag") == "eg_realsense"
