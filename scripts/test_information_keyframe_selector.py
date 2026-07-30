import os
import sys
import unittest
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "hislam2"))

from gaussian.utils.information_keyframe_selector import (
    InformationKeyframeSelector,
)
from gaussian.utils.voxel_covisibility import VoxelCovisibilityIndex


def make_view(uid, depth, center_x=0.0, focal=20.0):
    height, width = depth.shape
    return SimpleNamespace(
        uid=uid,
        R=torch.eye(3),
        T=torch.tensor([-center_x, 0.0, 0.0]),
        fx=focal,
        fy=focal,
        cx=(width - 1) / 2,
        cy=(height - 1) / 2,
        depth=depth,
        normal=torch.zeros(3, height, width),
        original_image=torch.zeros(3, height, width),
    )


class InformationKeyframeSelectorTest(unittest.TestCase):
    def test_coverage_hole_contributes_configured_uncertainty(self):
        selector = InformationKeyframeSelector({"pixel_stride": 1})
        depth = torch.ones(5, 5)
        rendered_depth = depth.clone()
        rendered_depth[2, 2] = 0.0
        view = make_view(10, depth)

        maps = selector.compute_uncertainty(
            view,
            torch.zeros(3, 5, 5),
            rendered_depth[None],
        )

        self.assertAlmostEqual(float(maps["coverage"][2, 2]), 1.0)
        self.assertAlmostEqual(float(maps["combined"][2, 2]), 0.20)
        self.assertAlmostEqual(float(maps["reference_depth"][2, 2]), 1.0)

    def test_normal_uncertainty_is_invariant_to_sign_flip(self):
        selector = InformationKeyframeSelector({"pixel_stride": 1})
        depth = torch.ones(5, 5)
        view = make_view(10, depth)
        view.normal[2].fill_(-1.0)

        maps = selector.compute_uncertainty(
            view,
            torch.zeros(3, 5, 5),
            depth[None],
        )

        self.assertAlmostEqual(float(maps["normal"][2, 2]), 0.0)

    def test_support_prefers_moderate_parallax_and_consistent_depth(self):
        selector = InformationKeyframeSelector({
            "pixel_stride": 1,
            "support": {
                "depth_consistency_threshold": 0.12,
                "optimal_parallax_deg": 12.0,
                "parallax_sigma_deg": 10.0,
                "min_parallax_deg": 3.0,
                "max_parallax_deg": 45.0,
            },
        })
        depth = torch.full((33, 33), 2.0)
        current = make_view(10, depth)
        moderate = make_view(1, depth, center_x=0.42)
        no_parallax = make_view(2, depth, center_x=0.0)
        inconsistent = make_view(3, torch.ones_like(depth), center_x=0.42)

        moderate_support = selector.compute_support(current, moderate, depth)
        no_parallax_support = selector.compute_support(
            current, no_parallax, depth
        )
        inconsistent_support = selector.compute_support(
            current, inconsistent, depth
        )

        self.assertGreater(float(moderate_support[16, 16]), 0.9)
        self.assertEqual(float(no_parallax_support.max()), 0.0)
        self.assertEqual(float(inconsistent_support.max()), 0.0)

    def test_greedy_selection_rewards_complementary_coverage(self):
        selector = InformationKeyframeSelector({
            "information_count": 2,
            "pixel_stride": 1,
            "redundancy_weight": 0.15,
        })
        uncertainty_maps = {
            "combined": torch.ones(1, 3),
            "reference_depth": torch.ones(1, 3),
        }
        supports = {
            1: torch.tensor([[1.0, 1.0, 0.0]]),
            2: torch.tensor([[1.0, 1.0, 0.0]]),
            3: torch.tensor([[0.0, 0.0, 1.0]]),
        }
        selector.compute_uncertainty = lambda *args: uncertainty_maps
        selector.compute_support = (
            lambda current, candidate, depth, reliability=1.0:
            supports[candidate.uid]
        )

        voxel_index = VoxelCovisibilityIndex()
        voxel_index.update(1, {(0, 0, 0), (1, 0, 0)})
        voxel_index.update(2, {(0, 0, 0), (1, 0, 0)})
        voxel_index.update(3, {(2, 0, 0)})
        views = [SimpleNamespace(uid=uid) for uid in (1, 2, 3)]

        selected, diagnostics, _ = selector.select(
            SimpleNamespace(uid=10),
            views,
            torch.zeros(3, 1, 3),
            torch.ones(1, 1, 3),
            voxel_index,
        )

        self.assertEqual(selected, [1, 3])
        self.assertEqual([item["rank"] for item in diagnostics], [1, 2])
        self.assertAlmostEqual(diagnostics[-1]["covered_uncertainty"], 1.0)

    def test_selects_nine_unique_frames_from_thirty_candidates(self):
        selector = InformationKeyframeSelector({
            "information_count": 9,
            "pixel_stride": 1,
        })
        uncertainty_maps = {
            "combined": torch.ones(1, 30),
            "reference_depth": torch.ones(1, 30),
        }
        selector.compute_uncertainty = lambda *args: uncertainty_maps
        selector.compute_support = (
            lambda current, candidate, depth, reliability=1.0:
            torch.nn.functional.one_hot(
                torch.tensor(candidate.uid - 1), num_classes=30
            ).float()[None]
        )
        voxel_index = VoxelCovisibilityIndex()
        views = [SimpleNamespace(uid=uid) for uid in range(1, 31)]

        selected, _, _ = selector.select(
            SimpleNamespace(uid=100),
            views,
            torch.zeros(3, 1, 30),
            torch.ones(1, 1, 30),
            voxel_index,
        )

        self.assertEqual(len(selected), 9)
        self.assertEqual(len(set(selected)), 9)
        self.assertTrue(set(selected).issubset(set(range(1, 31))))


if __name__ == "__main__":
    unittest.main()
