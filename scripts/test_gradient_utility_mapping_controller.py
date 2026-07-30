import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "hislam2"))

from gaussian.utils.gradient_utility_keyframe_selector import (
    GradientUtilityKeyframeSelector,
)
from gaussian.utils.gradient_utility_mapping_controller import (
    GradientUtilityMappingController,
)


def fake_render(viewpoint, gaussians, background):
    depth = (
        viewpoint.xyz_coefficient * gaussians._xyz
        + viewpoint.scaling_coefficient * gaussians._scaling
    ).reshape(1, 1, 1)
    return {"depth": depth}


class GradientUtilityMappingControllerTest(unittest.TestCase):
    def test_top_one_requires_positive_alignment_and_highest_score(self):
        selector = GradientUtilityKeyframeSelector(
            {
                "pixel_stride": 1,
                "gradient_probe": {
                    "support_threshold": 0.05,
                    "reliability_threshold": 0.05,
                    "alignment_threshold": 0.05,
                    "normal_weight": 0.0,
                },
            }
        )
        selector.geometry_loss = (
            lambda rendered_depth, viewpoint, soft_mask=None:
            rendered_depth.sum()
        )
        controller = GradientUtilityMappingController(selector)
        gaussians = SimpleNamespace(
            _xyz=torch.nn.Parameter(torch.tensor([1.0])),
            _scaling=torch.nn.Parameter(torch.tensor([1.0])),
        )
        backend = SimpleNamespace(
            gaussians=gaussians,
            background=None,
            mapping_view_loss=lambda render_pkg, viewpoint: render_pkg["depth"].sum(),
        )
        candidates = [
            self.make_evaluation(1, 1.0, 1.0, 0.20, 0.80),
            self.make_evaluation(2, 1.0, 0.0, 0.20, 0.80),
            self.make_evaluation(3, -1.0, -1.0, 0.90, 0.90),
            self.make_evaluation(4, 1.0, 1.0, 0.01, 0.90),
        ]
        controller.prepare_candidates = lambda *args: {
            "voxel_top_ids": [1, 2, 3, 4],
            "refreshed_ids": [1, 2, 3, 4],
            "prefiltered": candidates,
            "evaluations": candidates,
            "window_context": {},
        }
        window_gradients = (
            torch.tensor([1.0]),
            torch.tensor([1.0]),
        )

        with patch(
            "gaussian.utils.gradient_utility_mapping_controller.render",
            side_effect=fake_render,
        ) as render_mock:
            best, diagnostics, _ = (
                controller.select_by_gradient_utility(
                    backend,
                    [10],
                    {},
                    window_gradients,
                )
            )

        self.assertEqual(best["keyframe_id"], 1)
        self.assertEqual(render_mock.call_count, 4)
        by_id = {item["keyframe_id"]: item for item in diagnostics}
        self.assertTrue(by_id[1]["passed"])
        self.assertTrue(by_id[2]["passed"])
        self.assertFalse(by_id[3]["passed"])
        self.assertEqual(by_id[3]["score"], 0.0)
        self.assertTrue(by_id[4]["passed"])
        self.assertGreater(by_id[4]["alignment"], 0.0)
        self.assertIsNone(gaussians._xyz.grad)
        self.assertIsNone(gaussians._scaling.grad)


    def test_positive_gradient_dot_replaces_GRA_only_for_ranking(self):
        selector = GradientUtilityKeyframeSelector(
            {
                "pixel_stride": 1,
                "gradient_probe": {
                    "score_mode": "positive_gradient_dot",
                    "support_threshold": 0.05,
                    "reliability_threshold": 0.05,
                    "alignment_threshold": 0.05,
                    "normal_weight": 0.0,
                },
            }
        )
        selector.geometry_loss = (
            lambda rendered_depth, viewpoint, soft_mask=None:
            rendered_depth.sum()
        )
        controller = GradientUtilityMappingController(selector)
        gaussians = SimpleNamespace(
            _xyz=torch.nn.Parameter(torch.tensor([1.0])),
            _scaling=torch.nn.Parameter(torch.tensor([1.0])),
        )
        backend = SimpleNamespace(
            gaussians=gaussians,
            background=None,
            mapping_view_loss=lambda render_pkg, viewpoint: render_pkg["depth"].sum(),
        )
        candidates = [
            self.make_evaluation(1, 1.0, 0.0, 0.90, 0.90),
            self.make_evaluation(2, 4.0, 4.0, 0.10, 0.10),
        ]
        controller.prepare_candidates = lambda *args: {
            "voxel_top_ids": [1, 2],
            "refreshed_ids": [1, 2],
            "prefiltered": candidates,
            "evaluations": candidates,
            "window_context": {},
        }

        with patch(
            "gaussian.utils.gradient_utility_mapping_controller.render",
            side_effect=fake_render,
        ):
            best, diagnostics, _ = (
                controller.select_by_gradient_utility(
                    backend,
                    [10],
                    {},
                    (torch.tensor([1.0]), torch.tensor([1.0])),
                )
            )

        self.assertEqual(best["keyframe_id"], 2)
        by_id = {item["keyframe_id"]: item for item in diagnostics}
        self.assertEqual(by_id[1]["score"], 1.0)
        self.assertEqual(by_id[2]["score"], 8.0)

    def test_topk_and_redundancy_are_separate_ablations(self):
        selector = GradientUtilityKeyframeSelector(
            {
                "pixel_stride": 1,
                "gradient_probe": {
                    "score_mode": "positive_gradient_dot",
                    "support_threshold": 0.01,
                    "reliability_threshold": 0.01,
                    "alignment_threshold": 0.0,
                    "normal_weight": 0.0,
                },
            }
        )
        selector.geometry_loss = (
            lambda rendered_depth, viewpoint, soft_mask=None:
            rendered_depth.sum()
        )
        controller = GradientUtilityMappingController(selector)
        gaussians = SimpleNamespace(
            _xyz=torch.nn.Parameter(torch.tensor([1.0])),
            _scaling=torch.nn.Parameter(torch.tensor([1.0])),
        )
        candidates = [
            self.make_evaluation(1, 4.0, 4.0, 0.5, 0.5),
            self.make_evaluation(2, 3.0, 3.0, 0.5, 0.5),
            self.make_evaluation(3, 2.9, 2.9, 0.5, 0.5),
        ]
        backend = SimpleNamespace(
            gaussians=gaussians,
            background=None,
            mapping_view_loss=lambda render_pkg, viewpoint: render_pkg["depth"].sum(),
            voxel_covisibility=SimpleNamespace(
                keyframe_voxels={
                    1: frozenset({(0, 0, 0), (1, 0, 0)}),
                    2: frozenset({(0, 0, 0), (1, 0, 0)}),
                    3: frozenset({(9, 0, 0)}),
                }
            ),
        )
        controller.prepare_candidates = lambda *args: {
            "voxel_top_ids": [1, 2, 3],
            "refreshed_ids": [1, 2, 3],
            "prefiltered": candidates,
            "evaluations": candidates,
            "window_context": {},
        }

        with patch(
            "gaussian.utils.gradient_utility_mapping_controller.render",
            side_effect=fake_render,
        ):
            top2, _, _ = controller.select_topk_by_gradient_utility(
                backend,
                [10],
                {},
                (torch.tensor([1.0]), torch.tensor([1.0])),
                topk=2,
                redundancy_lambda=0.0,
            )
            diverse_top2, _, _ = (
                controller.select_topk_by_gradient_utility(
                    backend,
                    [10],
                    {},
                    (torch.tensor([1.0]), torch.tensor([1.0])),
                    topk=2,
                    redundancy_lambda=0.5,
                )
            )

        self.assertEqual(
            [item["keyframe_id"] for item in top2], [1, 2]
        )
        self.assertEqual(
            [item["keyframe_id"] for item in diverse_top2], [1, 3]
        )
        self.assertAlmostEqual(
            diverse_top2[1]["selection_redundancy_iou"], 0.0
        )

    @staticmethod
    def make_evaluation(
        uid,
        xyz_coefficient,
        scaling_coefficient,
        support,
        reliability,
    ):
        viewpoint = SimpleNamespace(
            uid=uid,
            xyz_coefficient=xyz_coefficient,
            scaling_coefficient=scaling_coefficient,
        )
        return {
            "keyframe_id": uid,
            "viewpoint": viewpoint,
            "soft_mask": torch.ones(1, 1),
            "support": torch.tensor(support),
            "reliability": torch.tensor(reliability),
            "prefilter_score": torch.tensor(support * reliability),
        }


if __name__ == "__main__":
    unittest.main()
