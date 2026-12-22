"""Focused tests for normalized targets in the training pipeline."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import Tensor
from torch.nn import functional as F

from models.physics_loss import calculate_total_physics_loss
from models.pinn_architecture import PINN
from training.config import TrainingConfig
from training.data_loader import AeroTwinDataset
from training.normalization import TargetNormalizer
from training.train import (
    _calculate_batch_losses,
    train_model,
    train_one_epoch,
    validate_one_epoch,
)


class TrainNormalizationTests(unittest.TestCase):
    """Verify normalized data loss and original-scale physics/checkpoint paths."""

    def setUp(self) -> None:
        torch.manual_seed(19)
        self.config = TrainingConfig(
            epochs=1,
            batch_size=3,
            patience=1,
            random_seed=19,
        )
        self.train_targets = torch.tensor(
            [
                [0.2, -0.02, -2.0],
                [0.5, 0.01, -1.0],
                [0.8, 0.03, 0.5],
                [1.1, -0.01, 2.0],
            ],
            dtype=torch.float32,
        )
        self.inputs = torch.tensor(
            [
                [0.01, 0.1, 0.2],
                [0.02, 0.2, 0.1],
                [0.03, 0.3, 0.2],
                [0.04, 0.4, 0.3],
            ],
            dtype=torch.float32,
        )

    def test_batch_uses_normalized_data_loss_and_original_scale_physics(self) -> None:
        """Real loss uses normalized data targets and original-scale physics predictions."""
        normalizer = TargetNormalizer().fit(self.train_targets)
        normalized_targets = normalizer.normalize(self.train_targets)
        model = PINN(hidden_sizes=(8, 8))
        with patch(
            "training.train.calculate_total_physics_loss",
            wraps=calculate_total_physics_loss,
        ) as loss_spy:
            losses = _calculate_batch_losses(
                model,
                self.inputs,
                normalized_targets,
                self.config,
                normalizer,
            )

        loss_arguments = loss_spy.call_args.kwargs
        torch.testing.assert_close(loss_arguments["actual_data"], normalized_targets)
        torch.testing.assert_close(
            loss_arguments["physics_predictions"],
            normalizer.inverse_transform(loss_arguments["predicted_data"]),
        )
        torch.testing.assert_close(
            losses.data_loss,
            F.mse_loss(loss_arguments["predicted_data"], normalized_targets),
        )

        # Backpropagate only the physics terms to prove that inverse-transformed
        # predictions remain connected to model parameters.
        (losses.continuity_loss + losses.momentum_loss).backward()
        gradients = [parameter.grad for parameter in model.parameters()]
        self.assertTrue(all(gradient is not None for gradient in gradients))
        self.assertTrue(
            any(torch.count_nonzero(gradient).item() for gradient in gradients if gradient is not None),
            "Expected nonzero model gradients through the combined loss.",
        )

    def test_epoch_functions_accept_normalizer_and_keep_incomplete_batch(self) -> None:
        """Normalized train/validation run; validation is read-only and batches cover N."""
        normalizer = TargetNormalizer().fit(self.train_targets)
        normalized_targets = normalizer.normalize(self.train_targets)
        model = PINN(hidden_sizes=(8, 8))
        optimizer = torch.optim.Adam(model.parameters(), lr=self.config.learning_rate)
        observed_batch_sizes: list[int] = []

        def record_forward_batch(module, arguments, output) -> None:
            del module, output
            observed_batch_sizes.append(int(arguments[0].shape[0]))

        hook = model.register_forward_hook(record_forward_batch)
        try:
            training_metrics = train_one_epoch(
                model,
                optimizer,
                self.inputs,
                normalized_targets,
                self.config,
                normalizer,
            )
        finally:
            hook.remove()

        self.assertEqual(observed_batch_sizes, [3, 1])
        self.assertEqual(sum(observed_batch_sizes), len(self.inputs))
        self.assertTrue(
            all(torch.isfinite(torch.tensor(value)) for value in training_metrics.values())
        )

        parameters_before_validation = [
            parameter.detach().clone() for parameter in model.parameters()
        ]
        validation_metrics = validate_one_epoch(
            model,
            self.inputs,
            normalized_targets,
            self.config,
            normalizer,
        )
        parameters_after_validation = list(model.parameters())
        self.assertTrue(
            all(torch.isfinite(torch.tensor(value)) for value in validation_metrics.values())
        )
        self.assertTrue(
            all(
                torch.equal(before, after.detach())
                for before, after in zip(
                    parameters_before_validation,
                    parameters_after_validation,
                    strict=True,
                )
            ),
            "Validation changed model parameters.",
        )

    def test_train_model_saves_training_only_normalizer_statistics(self) -> None:
        """train_model fits on train targets and stores CPU stats in checkpoint."""
        validation_targets = torch.tensor(
            [[100.0, -100.0, 1000.0], [200.0, -200.0, 2000.0]],
            dtype=torch.float32,
        )
        dataset = AeroTwinDataset(
            train_inputs=self.inputs,
            train_targets=self.train_targets,
            validation_inputs=self.inputs[:2],
            validation_targets=validation_targets,
        )
        expected_normalizer = TargetNormalizer().fit(self.train_targets)
        observed: dict[str, object] = {}
        metrics = {
            "total_loss": 1.0,
            "data_loss": 0.5,
            "continuity_loss": 0.25,
            "momentum_loss": 0.25,
        }

        def fake_train_epoch(model, optimizer, inputs, targets, config, normalizer=None):
            observed["train_targets"] = targets.detach().clone()
            observed["normalizer"] = normalizer
            return metrics

        def fake_validate_epoch(model, inputs, targets, config, normalizer=None):
            observed["validation_targets"] = targets.detach().clone()
            observed["validation_normalizer"] = normalizer
            return metrics

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint_path = Path(temporary_directory) / "best.pth"
            with (
                patch("training.train.prepare_training_data", return_value=dataset),
                patch("training.train.train_one_epoch", side_effect=fake_train_epoch),
                patch("training.train.validate_one_epoch", side_effect=fake_validate_epoch),
            ):
                model, history = train_model(
                    config=self.config,
                    checkpoint_path=checkpoint_path,
                    device="cpu",
                )

            checkpoint = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True,
            )

        self.assertIsInstance(model, PINN)
        self.assertEqual(len(history["train_total_loss"]), 1)
        torch.testing.assert_close(
            observed["train_targets"],
            expected_normalizer.normalize(self.train_targets),
        )
        torch.testing.assert_close(
            observed["validation_targets"],
            expected_normalizer.normalize(validation_targets),
        )
        self.assertIs(observed["normalizer"], observed["validation_normalizer"])
        self.assertEqual(checkpoint["epoch"], 1)
        self.assertEqual(checkpoint["best_validation_loss"], metrics["total_loss"])
        self.assertIn("model_state_dict", checkpoint)
        self.assertIn("optimizer_state_dict", checkpoint)
        self.assertEqual(checkpoint["normalizer_mean"].device.type, "cpu")
        self.assertEqual(checkpoint["normalizer_std"].device.type, "cpu")
        torch.testing.assert_close(checkpoint["normalizer_mean"], expected_normalizer.mean)
        torch.testing.assert_close(checkpoint["normalizer_std"], expected_normalizer.std)


if __name__ == "__main__":
    unittest.main()
