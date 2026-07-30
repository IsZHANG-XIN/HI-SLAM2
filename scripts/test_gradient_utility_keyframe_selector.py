import os
import sys
import unittest
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "hislam2"))

from gaussian.utils.gradient_utility_keyframe_selector import (
    GradientUtilityKeyframeSelector,
)


def make_view(uid, depth):
    height, width = depth.shape
    return SimpleNamespace(
        uid=uid,
        R=torch.eye(3),
        T=torch.zeros(3),
        fx=20.0,
        fy=20.0,
        cx=(width - 1) / 2,
        cy=(height - 1) / 2,
        depth=depth,
        normal=torch.zeros(3, height, width),
        original_image=torch.zeros(3, height, width),
    )


class GradientUtilityKeyframeSelectorTest(unittest.TestCase):
    def make_selector(self, **probe):
        config = {
            "pixel_stride": 1,
            "gradient_probe": {
                "normal_weight": 0.0,
                **probe,
            },
        }
        return GradientUtilityKeyframeSelector(config)

    def test_window_residual_uncertainty_uses_product_coverage(self):
        selector = self.make_selector()
        uncertainty = torch.tensor([[0.8, 0.6]])
        selector.geometry.compute_uncertainty = lambda *args: {
            "combined": uncertainty,
            "reference_depth": torch.ones_like(uncertainty),
        }
        supports = {
            1: torch.tensor([[0.2, 0.5]]),
            2: torch.tensor([[0.3, 0.4]]),
        }
        selector._project_support = lambda current, view, depth: {
            "support": supports[view.uid],
        }
        views = [
            SimpleNamespace(uid=0),
            SimpleNamespace(uid=1),
            SimpleNamespace(uid=2),
        ]

        context = selector.compute_window_context(
            views[0],
            views,
            torch.zeros(3, 1, 2),
            torch.ones(1, 1, 2),
        )

        expected_coverage = torch.tensor([[0.44, 0.70]])
        expected_residual = uncertainty * (1.0 - expected_coverage)
        torch.testing.assert_close(
            context["window_coverage"],
            expected_coverage,
        )
        torch.testing.assert_close(
            context["residual_uncertainty"],
            expected_residual,
        )

    def test_soft_mask_is_bilinear_splat_of_residual_support(self):
        selector = self.make_selector()
        projection = {
            "candidate_height": 3,
            "candidate_width": 4,
            "projected_x": torch.tensor([[1.0, 2.5]]),
            "projected_y": torch.tensor([[1.0, 1.0]]),
            "valid_support": torch.tensor([[True, True]]),
        }

        mask = selector.splat_soft_mask(
            torch.tensor([[0.5, 0.25]]),
            projection,
        )

        expected = torch.zeros(3, 4)
        expected[1, 1] = 0.5
        expected[1, 2] = 0.125
        expected[1, 3] = 0.125
        torch.testing.assert_close(mask, expected)

    def test_support_and_reliability_follow_documented_factors(self):
        selector = self.make_selector()
        selector._project_support = lambda *args: {
            "support": torch.tensor([[1.0, 0.5, 0.0]]),
            "valid_support": torch.tensor([[True, True, False]]),
            "projected_x": torch.tensor([[0.0, 1.0, 2.0]]),
            "projected_y": torch.zeros(1, 3),
            "candidate_height": 1,
            "candidate_width": 3,
        }
        context = {
            "reference_depth": torch.ones(1, 3),
            "residual_uncertainty": torch.tensor([[1.0, 1.0, 2.0]]),
        }

        result = selector.evaluate_candidate(
            SimpleNamespace(uid=0),
            SimpleNamespace(uid=7),
            context,
        )

        self.assertAlmostEqual(float(result["support"]), 0.375)
        self.assertAlmostEqual(float(result["reliability"]), 0.5)
        torch.testing.assert_close(
            result["soft_mask"],
            torch.tensor([[1.0, 0.5, 0.0]]),
        )

    def test_masked_geometry_loss_ignores_pixels_outside_mask(self):
        selector = self.make_selector()
        tracked_depth = torch.ones(3, 3)
        rendered_depth = torch.full((3, 3), 0.25)
        rendered_depth[1, 1] = 0.5
        mask = torch.zeros(3, 3)
        mask[1, 1] = 1.0
        view = make_view(1, tracked_depth)

        loss = selector.geometry_loss(
            rendered_depth[None],
            view,
            mask,
        )

        self.assertAlmostEqual(float(loss), 1.0)

    def test_gradient_alignment_is_direct_cosine(self):
        selector = self.make_selector()
        window = [torch.tensor([1.0, 2.0]), torch.tensor([3.0])]

        aligned = selector.gradient_alignment(
            window,
            [torch.tensor([2.0, 4.0]), torch.tensor([6.0])],
        )
        opposed = selector.gradient_alignment(
            window,
            [torch.tensor([-1.0, -2.0]), torch.tensor([-3.0])],
        )
        orthogonal = selector.gradient_alignment(
            [torch.tensor([1.0, 0.0])],
            [torch.tensor([0.0, 1.0])],
        )

        self.assertAlmostEqual(float(aligned), 1.0, places=6)
        self.assertAlmostEqual(float(opposed), -1.0, places=6)
        self.assertAlmostEqual(float(orthogonal), 0.0)

    def test_score_thresholds_and_dynamic_weight_match_formulas(self):
        selector = self.make_selector(
            support_threshold=0.05,
            reliability_threshold=0.10,
            alignment_threshold=0.05,
            lambda_max=0.25,
        )

        self.assertTrue(selector.passes_thresholds(0.2, 0.8, 0.3))
        self.assertFalse(selector.passes_thresholds(0.05, 0.8, 0.3))
        self.assertFalse(selector.passes_thresholds(0.2, 0.10, 0.3))
        self.assertFalse(selector.passes_thresholds(0.2, 0.8, 0.05))
        self.assertAlmostEqual(
            selector.utility_score(0.2, 0.8, 0.3),
            0.048,
        )
        self.assertEqual(
            selector.utility_score(0.2, 0.8, -0.3),
            0.0,
        )
        expected_weight = 0.25 * ((0.3 - 0.05) / 0.95) * 0.8
        self.assertAlmostEqual(
            selector.auxiliary_weight(0.8, 0.3),
            expected_weight,
        )
        self.assertEqual(selector.auxiliary_weight(0.8, -0.3), 0.0)

    def test_first_version_only_probes_iterations_zero_and_five(self):
        selector = self.make_selector(probe_iterations=[0, 5])
        actual = [
            iteration
            for iteration in range(10)
            if selector.should_probe(iteration)
        ]
        self.assertEqual(actual, [0, 5])


if __name__ == "__main__":
    unittest.main()
