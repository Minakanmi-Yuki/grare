import numpy as np
import pytest

from grare.evaluation.common import summarize_topk_accuracy
from scripts.paired_scene_bootstrap import load_raw, paired_interval


def test_test_scene_breakdown_and_friction_metrics():
    offsets = np.repeat([0.0, 0.25, 0.5], 30)
    values = offsets[:, None, None, None] + [0, 0.125, 0, 0.25, 0, 0]
    summary = summarize_topk_accuracy(
        values, benchmark="graspnet", camera="kinect", split="test", dump_folder="predictions"
    )
    assert (summary.ap, summary.ap_04, summary.ap_08) == (0.3125, 0.375, 0.5)
    splits = summary.extra["split_breakdown"]
    for name, offset in (("seen", 0.0), ("similar", 0.25), ("novel", 0.5), ("overall", 0.25)):
        assert splits[name] == {"ap": offset + 0.0625, "ap_04": offset + 0.125, "ap_08": offset + 0.25}


def test_paired_interval_is_reproducible():
    deltas = np.array([-2.0, 1.0, 4.0])
    expected = {
        "mean_delta": 1.0, "ci95_low": -1.0, "ci95_high": 3.625,
        "positive_scene_fraction": 2 / 3, "positive_scene_count": 2, "scene_count": 3,
    }
    assert paired_interval(deltas, rng=np.random.default_rng(7), count=16) == pytest.approx(expected)


@pytest.mark.parametrize("delta", [np.empty(0), np.zeros((2, 1))])
def test_paired_interval_requires_scene_vector(delta):
    with pytest.raises(ValueError, match="nonempty vector"):
        paired_interval(delta, rng=np.random.default_rng(7), count=16)


def test_bootstrap_rejects_wrong_raw_shape(tmp_path):
    path = tmp_path / "raw.npy"
    np.save(path, np.zeros((90, 6)))
    with pytest.raises(ValueError, match="expected .*found"):
        load_raw(path)
