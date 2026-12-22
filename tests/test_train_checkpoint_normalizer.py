"""Synthetic end-to-end checkpoint test for target normalization metadata."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch

from training.config import TrainingConfig
from training.data_loader import prepare_training_data
from training.normalization import TargetNormalizer
from training.train import train_model


class NormalizerCheckpointTests(unittest.TestCase):
    """Exercise train_model() on a tiny temporary CSV and inspect its checkpoint."""

    def test_checkpoint_saves_training_split_normalizer_statistics(self) -> None:
        """Checkpoint stats equal training-only fit values and are CPU tensors."""
        dataframe = pd.DataFrame(
            {
                "t": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
                "x": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
                "y": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
                "u": [0.0, 1.0, 0.5, 2.0, -0.5, 1.5, 2.5, 3.0],
                "v": [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8],
                "p": [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                "sample_id": [10, 10, 20, 20, 30, 30, 40, 40],
            }
        )
        config = TrainingConfig(
            epochs=1,
            batch_size=4,
            patience=1,
            validation_split=0.25,
            random_seed=13,
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)
            csv_path = temporary_path / "synthetic_flow.csv"
            checkpoint_path = temporary_path / "nested" / "best.pth"
            dataframe.to_csv(csv_path, index=False)

            split = prepare_training_data(csv_path, config)
            expected_normalizer = TargetNormalizer().fit(split.train_targets)
            self.assertFalse(
                torch.equal(
                    expected_normalizer.mean,
                    split.validation_targets.mean(dim=0),
                ),
                "Synthetic data should distinguish training-only from validation stats.",
            )

            model, history = train_model(
                csv_path=csv_path,
                config=config,
                checkpoint_path=checkpoint_path,
                device="cpu",
            )
            checkpoint = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True,
            )

        self.assertIsNotNone(model)
        self.assertEqual(len(history["train_total_loss"]), 1)
        self.assertEqual(len(history["validation_total_loss"]), 1)
        self.assertIn("normalizer_mean", checkpoint)
        self.assertIn("normalizer_std", checkpoint)
        self.assertEqual(checkpoint["normalizer_mean"].device.type, "cpu")
        self.assertEqual(checkpoint["normalizer_std"].device.type, "cpu")
        torch.testing.assert_close(
            checkpoint["normalizer_mean"],
            expected_normalizer.mean.cpu(),
        )
        torch.testing.assert_close(
            checkpoint["normalizer_std"],
            expected_normalizer.std.cpu(),
        )


if __name__ == "__main__":
    unittest.main()
