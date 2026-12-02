from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import pytest
import torch
from torch.utils.data import DataLoader

from grare.rescoring.model import GraspRescorer, RescorerConfig
from grare.rescoring.trainer import TrainerConfig, train_model


class _TinyLoader:
    def __init__(self, *, num_batches: int = 2, batch_size: int = 4) -> None:
        self.num_batches = num_batches
        self.batch_size = batch_size

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self):
        for batch_idx in range(self.num_batches):
            torch.manual_seed(batch_idx + 1)
            yield {
                "pose_features": torch.randn(self.batch_size, 14),
                "local_cloud": torch.randn(self.batch_size, 8, 3),
                "cloud_mask": torch.ones(self.batch_size, 8, dtype=torch.bool),
                "object_pooled": torch.randn(self.batch_size, 768),
                "mu_min": torch.linspace(0.0, 0.8, self.batch_size),
            }


def _model() -> GraspRescorer:
    return GraspRescorer(RescorerConfig(pose_dim=14, hidden_dim=16, object_hidden_dim=16))


CONFIG = TrainerConfig(batch_size=4, max_epochs=1, min_epochs=0, early_stop_patience=20,
                       device="cpu", amp="off")


class TrainerSummaryTests(unittest.TestCase):
    def test_train_model_writes_summary_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            result = train_model(
                _model(),
                _TinyLoader(num_batches=2),
                None,
                CONFIG,
                tmpdir,
                summary_extra={"experiment": "unit"},
            )

            summary_path = Path(result["summary_path"])
            self.assertTrue(summary_path.is_file())
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "completed")
            self.assertEqual(summary["num_epochs"], 1)
            self.assertEqual(summary["num_steps"], 2)
            self.assertEqual(summary["experiment"], "unit")
            self.assertIsNotNone(summary["best_train_loss"])

    def test_interrupted_train_model_writes_summary_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch(
                "grare.rescoring.trainer.run_epoch",
                side_effect=KeyboardInterrupt,
            ):
                with self.assertRaises(KeyboardInterrupt):
                    train_model(
                        _model(),
                        _TinyLoader(num_batches=2),
                        None,
                        CONFIG,
                        tmpdir,
                    )

            summary_path = Path(tmpdir) / "summary.json"
            self.assertTrue(summary_path.is_file())
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "interrupted")
            self.assertEqual(summary["stop_reason"], "keyboard_interrupt")
            self.assertEqual(summary["num_epochs"], 0)


@pytest.mark.parametrize(("min_rms", "min_shuffle", "eligible"), [
    (100.0, 0.0, False), (0.0, 100.0, False), (1e-8, 1e-8, True),
])
def test_local_health_controls_best_checkpoint(tmp_path, min_rms, min_shuffle, eligible):
    torch.manual_seed(7)
    config = replace(CONFIG, local_health_max_batches=1, min_local_raw_rms=min_rms,
                     min_local_shuffle_ratio=min_shuffle)
    loader = _TinyLoader(num_batches=1)
    train_model(_model(), loader, loader, config, tmp_path)
    record, = json.loads((tmp_path / "history.json").read_text())
    assert record["local_health_num_samples"] == 4
    assert record["metric_improved"]
    assert record["local_health_pass"] is eligible
    assert record["checkpoint_eligible"] is eligible
    assert (tmp_path / "best.pt").is_file() is eligible


def test_resume_restores_epoch_global_step_and_best_metric(tmp_path):
    first = train_model(_model(), _TinyLoader(num_batches=2), None, CONFIG, tmp_path)
    best_metric = first["best_train_loss"]
    assert best_metric is not None

    resume = replace(CONFIG, resume_from=str(tmp_path / "best.pt"), max_epochs=2, early_stop_min_delta=1000)
    result = train_model(_model(), _TinyLoader(num_batches=1), None, resume, tmp_path / "resumed")
    record, = json.loads(Path(result["history_path"]).read_text())
    assert (record["epoch"], record["global_step"]) == (1, 3)
    assert not record["improved"]
    assert result["best_epoch"] == 0
    assert result["best_train_loss"] == best_metric


@pytest.mark.parametrize("drop_last", [True, False], ids=["no-batches", "no-samples"])
def test_empty_training_epoch_never_writes_a_checkpoint(tmp_path, drop_last):
    loader = DataLoader([0], batch_size=CONFIG.batch_size, drop_last=drop_last,
                        collate_fn=lambda _: {"pose_features": torch.empty(0, 14)})
    with pytest.raises(ValueError, match=r"no samples.*dataset.*train\.batch_size"):
        train_model(_model(), loader, None, CONFIG, tmp_path)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert (summary["status"], summary["num_steps"], summary["best_epoch"]) == ("failed", 0, -1)
    assert not list(tmp_path.glob("*.pt"))


if __name__ == "__main__":
    unittest.main()
