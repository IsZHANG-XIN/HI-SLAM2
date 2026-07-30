import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "hislam2"))

from gaussian.utils.slam_utils import get_loss_mapping_rgbd


class MappingRgbdLossTest(unittest.TestCase):
    def test_zero_depth_is_masked_without_nan(self):
        config = {
            "Training": {
                "alpha": 0.95,
                "rgb_boundary_threshold": 0.01,
                "mapping_depth_epsilon": 1e-6,
            }
        }
        viewpoint = SimpleNamespace(
            original_image=torch.ones(3, 2, 2),
            depth=torch.zeros(2, 2),
        )
        image = torch.zeros(3, 2, 2)
        depth = torch.zeros(1, 2, 2, requires_grad=True)

        with patch.object(torch.Tensor, "cuda", lambda tensor: tensor):
            total, rgb, inverse_depth = get_loss_mapping_rgbd(
                config,
                image,
                depth,
                viewpoint,
                return_components=True,
            )

        self.assertTrue(bool(torch.isfinite(total)))
        self.assertTrue(bool(torch.isfinite(rgb)))
        self.assertTrue(bool(torch.isfinite(inverse_depth)))
        self.assertEqual(float(inverse_depth), 0.0)
        total.backward()
        self.assertTrue(bool(torch.isfinite(depth.grad).all()))

    def test_valid_inverse_depth_matches_original_formula(self):
        config = {
            "Training": {
                "alpha": 0.0,
                "rgb_boundary_threshold": 0.01,
                "mapping_depth_epsilon": 1e-6,
            }
        }
        viewpoint = SimpleNamespace(
            original_image=torch.ones(3, 1, 2),
            depth=torch.tensor([[2.0, 4.0]]),
        )
        image = torch.ones(3, 1, 2)
        depth = torch.tensor([[[1.0, 2.0]]], requires_grad=True)

        with patch.object(torch.Tensor, "cuda", lambda tensor: tensor):
            total, _, inverse_depth = get_loss_mapping_rgbd(
                config,
                image,
                depth,
                viewpoint,
                return_components=True,
            )

        expected = torch.tensor((0.5 + 0.25) / 2.0)
        torch.testing.assert_close(inverse_depth, expected)
        torch.testing.assert_close(total, expected * 5.0)


if __name__ == "__main__":
    unittest.main()
