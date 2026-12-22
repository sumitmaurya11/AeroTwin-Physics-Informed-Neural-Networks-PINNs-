"""Synthetic unit tests for the AeroTwin target normalizer.

Run from the project root with::

    python -m tests.test_normalization
"""

import unittest

import torch

from training.normalization import TargetNormalizer


class TargetNormalizerTests(unittest.TestCase):
    """Verify target scaling, validation, and autograd behavior."""

    def setUp(self) -> None:
        self.training_targets = torch.tensor(
            [
                [1.0, -2.0, 10.0],
                [2.0, 0.0, 20.0],
                [3.0, 2.0, 30.0],
                [4.0, 4.0, 40.0],
            ],
            dtype=torch.float64,
        )
        self.normalizer = TargetNormalizer()

    def test_fit_statistics_use_per_column_sample_standard_deviation(self) -> None:
        """Fitting records each target's training mean and correction=1 std."""
        returned = self.normalizer.fit(self.training_targets)
        self.assertIs(returned, self.normalizer)
        torch.testing.assert_close(
            self.normalizer.mean,
            self.training_targets.mean(dim=0),
        )
        torch.testing.assert_close(
            self.normalizer.std,
            self.training_targets.std(dim=0, correction=1),
        )

    def test_normalized_training_targets_have_zero_mean_and_unit_std(self) -> None:
        """Standardization centers and scales each non-constant target column."""
        normalized = self.normalizer.fit(self.training_targets).normalize(
            self.training_targets
        )
        torch.testing.assert_close(
            normalized.mean(dim=0),
            torch.zeros(3, dtype=torch.float64),
            atol=1e-12,
            rtol=0.0,
        )
        torch.testing.assert_close(
            normalized.std(dim=0, correction=1),
            torch.ones(3, dtype=torch.float64),
            atol=1e-12,
            rtol=0.0,
        )

    def test_inverse_transform_restores_original_values(self) -> None:
        """Inverse scaling reconstructs targets to floating-point precision."""
        normalized = self.normalizer.fit(self.training_targets).normalize(
            self.training_targets
        )
        restored = self.normalizer.inverse_transform(normalized)
        torch.testing.assert_close(restored, self.training_targets)

    def test_rejects_invalid_shapes(self) -> None:
        """Fit and transformation inputs must have three columns."""
        with self.assertRaises(ValueError):
            self.normalizer.fit(torch.ones(4, 2))
        self.normalizer.fit(self.training_targets)
        with self.assertRaises(ValueError):
            self.normalizer.normalize(torch.ones(4, 2))
        with self.assertRaises(ValueError):
            self.normalizer.inverse_transform(torch.ones(4, 4))

    def test_rejects_non_finite_values(self) -> None:
        """NaN and infinity are rejected at fit and transformation time."""
        invalid_training_targets = self.training_targets.clone()
        invalid_training_targets[0, 1] = torch.nan
        with self.assertRaises(ValueError):
            self.normalizer.fit(invalid_training_targets)

        self.normalizer.fit(self.training_targets)
        invalid_values = self.training_targets.clone()
        invalid_values[0, 0] = torch.inf
        with self.assertRaises(ValueError):
            self.normalizer.normalize(invalid_values)
        with self.assertRaises(ValueError):
            self.normalizer.inverse_transform(invalid_values)

    def test_rejects_transformations_before_fit(self) -> None:
        """Both transformations require learned training statistics."""
        with self.assertRaises(RuntimeError):
            self.normalizer.normalize(self.training_targets)
        with self.assertRaises(RuntimeError):
            self.normalizer.inverse_transform(self.training_targets)

    def test_zero_standard_deviation_does_not_divide_by_zero(self) -> None:
        """A constant target maps to zero and reconstructs to its constant value."""
        constant_targets = self.training_targets.clone()
        constant_targets[:, 1] = 5.0
        self.normalizer.fit(constant_targets)
        self.assertEqual(self.normalizer.std[1].item(), 0.0)

        normalized = self.normalizer.normalize(constant_targets)
        self.assertTrue(torch.equal(normalized[:, 1], torch.zeros(4, dtype=torch.float64)))
        restored = self.normalizer.inverse_transform(normalized)
        torch.testing.assert_close(restored, constant_targets)

    def test_inverse_transform_preserves_gradient(self) -> None:
        """Gradients propagate through inverse scaling to normalized predictions."""
        self.normalizer.fit(self.training_targets)
        normalized_predictions = torch.zeros(
            (2, 3),
            dtype=torch.float64,
            requires_grad=True,
        )
        original_scale_predictions = self.normalizer.inverse_transform(
            normalized_predictions
        )
        original_scale_predictions.sum().backward()

        self.assertIsNotNone(normalized_predictions.grad)
        torch.testing.assert_close(
            normalized_predictions.grad,
            self.normalizer.std.expand_as(normalized_predictions),
        )


if __name__ == "__main__":
    unittest.main()
