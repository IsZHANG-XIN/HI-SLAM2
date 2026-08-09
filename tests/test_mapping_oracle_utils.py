import unittest

import numpy as np
import torch

from hislam2.mapping_replay import canonical_state_fingerprint, select_temporal_bin_centers
from hislam2.oracle_eval import coverage_aware_depth_error


class MappingOracleUtilityTests(unittest.TestCase):
    def test_temporal_bin_centers_are_deterministic(self):
        self.assertEqual(select_temporal_bin_centers([0, 1, 2, 3, 4, 5], 3), [0, 2, 4])
        self.assertEqual(select_temporal_bin_centers([0, 1], 5), [0, 1])

    def test_missing_prediction_receives_full_geometry_penalty(self):
        pred = np.array([[1.0, 0.0, 3.0]], dtype=np.float32)
        gt = np.array([[1.0, 2.0, 4.0]], dtype=np.float32)
        self.assertAlmostEqual(coverage_aware_depth_error(pred, gt, 0.5), 1.0 / 3.0)

    def test_positive_gain_means_error_decreased(self):
        before = coverage_aware_depth_error(
            np.array([[0.0]], dtype=np.float32), np.array([[1.0]], dtype=np.float32)
        )
        after = coverage_aware_depth_error(
            np.array([[1.0]], dtype=np.float32), np.array([[1.0]], dtype=np.float32)
        )
        self.assertGreater(before - after, 0.0)

    def test_fingerprint_changes_when_tensor_changes(self):
        first = canonical_state_fingerprint({"x": torch.tensor([1.0])})
        second = canonical_state_fingerprint({"x": torch.tensor([2.0])})
        self.assertNotEqual(first, second)


if __name__ == "__main__":
    unittest.main()
