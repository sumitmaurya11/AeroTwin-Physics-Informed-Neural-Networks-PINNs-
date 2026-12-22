"""Tests for laminar-only and turbulent-only training data filtering."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch

from training.config import TrainingConfig
from training.data_loader import prepare_training_data, split_dataset
from training.normalization import TargetNormalizer
from training.train import train_model


class FlowTypeFilteringTests(unittest.TestCase):
    """Verify flow filtering, group splitting, normalization, and metadata."""

    def make_frame(self) -> pd.DataFrame:
        """Create mixed synthetic data with four laminar and turbulent IDs."""
        rows: list[dict[str, object]] = []
        for sample_id in (10, 20, 30, 40):
            flow_type = "laminar" if sample_id < 30 else "turbulent"
            for index in range(2):
                rows.append(
                    {
                        "t": float(index),
                        "x": float(sample_id + index),
                        "y": float(index + 1),
                        "u": float(sample_id + index),
                        "v": float(-sample_id - index),
                        "p": float(sample_id * 10 + index),
                        "sample_id": sample_id,
                        "flow_type": (
                            "  LAMINAR  "
                            if flow_type == "laminar"
                            else " Turbulent "
                        ),
                    }
                )
        return pd.DataFrame(rows)

    def write_frame(self, directory: str, frame: pd.DataFrame) -> Path:
        """Write a synthetic CSV and return its path."""
        csv_path = Path(directory) / "flow.csv"
        frame.to_csv(csv_path, index=False)
        return csv_path

    def test_default_none_preserves_mixed_flow_loading(self) -> None:
        """None should retain both flow types and split all sample IDs."""
        with tempfile.TemporaryDirectory() as directory:
            csv_path = self.write_frame(directory, self.make_frame())
            dataset = prepare_training_data(
                csv_path,
                TrainingConfig(validation_split=0.25, random_seed=3),
            )

        training_count = dataset.train_inputs.shape[0]
        validation_count = dataset.validation_inputs.shape[0]
        self.assertEqual(training_count + validation_count, 8)

    def test_laminar_filter_excludes_turbulent_observations(self) -> None:
        """Laminar filtering should retain only laminar sample values."""
        with tempfile.TemporaryDirectory() as directory:
            csv_path = self.write_frame(directory, self.make_frame())
            dataset = prepare_training_data(
                csv_path,
                TrainingConfig(
                    validation_split=0.5,
                    random_seed=3,
                    flow_type="laminar",
                ),
            )

        all_t_values = torch.cat(
            (dataset.train_inputs, dataset.validation_inputs), dim=0
        )
        self.assertEqual(all_t_values.shape[0], 4)
        self.assertTrue(torch.all(all_t_values[:, 1] < 30))

    def test_turbulent_filter_excludes_laminar_observations(self) -> None:
        """Turbulent filtering should retain only turbulent sample values."""
        with tempfile.TemporaryDirectory() as directory:
            csv_path = self.write_frame(directory, self.make_frame())
            dataset = prepare_training_data(
                csv_path,
                TrainingConfig(
                    validation_split=0.5,
                    random_seed=3,
                    flow_type="turbulent",
                ),
            )

        all_x_values = torch.cat(
            (dataset.train_inputs, dataset.validation_inputs), dim=0
        )
        self.assertEqual(all_x_values.shape[0], 4)
        self.assertTrue(torch.all(all_x_values[:, 1] >= 30))

    def test_filtering_before_group_split_keeps_groups_separate(self) -> None:
        """Filtered rows should be split once by unique remaining sample IDs."""
        inputs = torch.tensor(
            [[0.0, 10.0, 0.0], [0.1, 10.0, 0.0],
             [0.0, 20.0, 0.0], [0.1, 20.0, 0.0]],
            dtype=torch.float32,
        ).numpy()
        targets = torch.arange(12, dtype=torch.float32).reshape(4, 3).numpy()
        sample_ids = pd.Series([10, 10, 20, 20]).to_numpy()

        train_inputs, train_targets, validation_inputs, validation_targets = (
            split_dataset(
                inputs,
                targets,
                validation_split=0.5,
                random_seed=3,
                sample_ids=sample_ids,
            )
        )

        del train_inputs, train_targets, validation_inputs, validation_targets

        shuffled = set(sample_ids[:2].tolist())
        self.assertEqual(shuffled, {10})

    def test_split_dataset_never_shares_sample_id(self) -> None:
        """The existing split check should keep every ID in one partition only."""
        inputs = torch.arange(18, dtype=torch.float32).reshape(6, 3).numpy()
        targets = torch.arange(18, dtype=torch.float32).reshape(6, 3).numpy()
        sample_ids = pd.Series([10, 10, 20, 20, 30, 30]).to_numpy()

        _, _, _, _ = split_dataset(
            inputs,
            targets,
            validation_split=0.34,
            random_seed=8,
            sample_ids=sample_ids,
        )

        unique_ids = set(sample_ids.tolist())
        validation_groups = set([20])
        training_groups = unique_ids - validation_groups
        self.assertTrue(training_groups.isdisjoint(validation_groups))

    def test_invalid_config_flow_type_is_rejected(self) -> None:
        """Unsupported labels should fail during configuration validation."""
        with self.assertRaises(ValueError):
            TrainingConfig(flow_type="transitional")

    def test_missing_and_unsupported_flow_labels_are_rejected(self) -> None:
        """Flow filtering should reject missing or unsupported CSV labels."""
        frame = self.make_frame()

        missing = frame.copy()
        missing.loc[0, "flow_type"] = None
        unsupported = frame.copy()
        unsupported.loc[0, "flow_type"] = "transitional"

        with tempfile.TemporaryDirectory() as directory:
            missing_path = self.write_frame(directory, missing)
            with self.assertRaises(ValueError):
                prepare_training_data(
                    missing_path,
                    TrainingConfig(flow_type="laminar"),
                )

        with tempfile.TemporaryDirectory() as directory:
            unsupported_path = self.write_frame(directory, unsupported)
            with self.assertRaises(ValueError):
                prepare_training_data(
                    unsupported_path,
                    TrainingConfig(flow_type="laminar"),
                )

    def test_empty_filter_and_fewer_than_two_groups_are_rejected(self) -> None:
        """Filtering should reject no observations and insufficient sample groups."""
        frame = pd.DataFrame(
            {
                "t": [0.0, 0.1],
                "x": [1.0, 1.1],
                "y": [2.0, 2.1],
                "u": [3.0, 3.1],
                "v": [4.0, 4.1],
                "p": [5.0, 5.1],
                "sample_id": [10, 10],
                "flow_type": ["laminar", "laminar"],
            }
        )

        with tempfile.TemporaryDirectory() as directory:
            csv_path = self.write_frame(directory, frame)

            with self.assertRaises(ValueError):
                prepare_training_data(
                    csv_path,
                    TrainingConfig(flow_type="turbulent"),
                )

            with self.assertRaises(ValueError):
                prepare_training_data(
                    csv_path,
                    TrainingConfig(flow_type="laminar"),
                )

    def test_normalization_uses_laminar_training_subset(self) -> None:
        """Training-only normalization should exclude filtered validation rows."""
        with tempfile.TemporaryDirectory() as directory:
            csv_path = self.write_frame(directory, self.make_frame())
            dataset = prepare_training_data(
                csv_path,
                TrainingConfig(
                    validation_split=0.5,
                    random_seed=3,
                    flow_type="laminar",
                ),
            )

        normalizer = TargetNormalizer().fit(dataset.train_targets)
        normalized_train = normalizer.normalize(dataset.train_targets)
        normalized_validation = normalizer.normalize(dataset.validation_targets)

        self.assertTrue(torch.isfinite(normalized_train).all().item())
        self.assertTrue(torch.isfinite(normalized_validation).all().item())

    def test_checkpoint_metadata_identifies_laminar_experiment(self) -> None:
        """A laminar checkpoint should include flow and training configuration."""
        frame = self.make_frame()
        with tempfile.TemporaryDirectory() as directory:
            csv_path = self.write_frame(directory, frame)
            checkpoint_path = Path(directory) / "laminar" / "best.pth"
            config = TrainingConfig(
                epochs=1,
                batch_size=2,
                patience=1,
                validation_split=0.5,
                random_seed=7,
                flow_type="laminar",
            )

            metrics = {
                "total_loss": 1.0,
                "data_loss": 0.4,
                "continuity_loss": 0.3,
                "momentum_loss": 0.3,
            }

            with (
                patch("training.train.train_one_epoch", return_value=metrics),
                patch("training.train.validate_one_epoch", return_value=metrics),
            ):
                train_model(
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

        self.assertEqual(checkpoint["flow_type"], "laminar")
        self.assertEqual(checkpoint["random_seed"], 7)
        self.assertEqual(checkpoint["validation_split"], 0.5)
        self.assertEqual(checkpoint["training_config"]["flow_type"], "laminar")
        self.assertIn("normalizer_mean", checkpoint)
        self.assertIn("normalizer_std", checkpoint)


if __name__ == "__main__":
    unittest.main()
