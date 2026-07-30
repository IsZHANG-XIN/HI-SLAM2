import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "hislam2"))

import gs_backend


class FakeOptimizer:
    def step(self):
        pass

    def zero_grad(self, set_to_none=True):
        pass


class FakeGaussians:
    def __init__(self):
        self._xyz = torch.nn.Parameter(torch.ones(1, 3))
        self._scaling = torch.nn.Parameter(torch.ones(1, 3))
        self.max_radii2D = torch.zeros(1)
        self.optimizer = FakeOptimizer()
        self.densification_calls = 0

    @property
    def get_scaling(self):
        return self._scaling

    def add_densification_stats(self, viewspace_points, visibility_filter):
        self.densification_calls += 1


class FakeSelector:
    def __init__(self, gaussians):
        self.gaussians = gaussians

    @staticmethod
    def should_probe(local_iteration):
        return local_iteration in (0, 5)

    def geometry_loss(self, depth, viewpoint, soft_mask=None):
        return (
            self.gaussians._xyz.sum()
            + self.gaussians._scaling.sum()
        ) * 0.0


class ReplacementSelector(FakeSelector):
    @staticmethod
    def should_probe(local_iteration):
        return local_iteration in (0, 5)


class FakeController:
    def __init__(self, information_views):
        self.information_views = information_views
        self.calls = []

    @staticmethod
    def probe_parameters(gaussians):
        return [gaussians._xyz, gaussians._scaling]

    def select_by_gradient_utility(
        self,
        backend,
        window_ids,
        current_render,
        window_gradients,
    ):
        selected_view = self.information_views[len(self.calls) % 2]
        self.calls.append(
            {
                "window_ids": list(window_ids),
                "selected_id": selected_view.uid,
            }
        )
        selected = {
            "keyframe_id": selected_view.uid,
            "viewpoint": selected_view,
            "soft_mask": torch.ones(1, 1),
            "support": 0.5,
            "reliability": 0.8,
            "alignment": 0.4,
            "score": 0.16,
            "weight": 0.1,
            "passed": True,
        }
        prepared = {
            "voxel_top_ids": [selected_view.uid],
            "refreshed_ids": [selected_view.uid],
        }
        return selected, [selected], prepared


class ReplacementController:
    def __init__(self, information_views):
        self.information_views = information_views
        self.calls = []

    @staticmethod
    def probe_parameters(gaussians):
        return [gaussians._xyz, gaussians._scaling]

    def select_topk_by_gradient_utility(
        self,
        backend,
        window_ids,
        current_render,
        window_gradients,
        topk=2,
        redundancy_lambda=0.0,
    ):
        selected = []
        for rank, viewpoint in enumerate(
            self.information_views[:topk], start=1
        ):
            selected.append(
                {
                    "keyframe_id": viewpoint.uid,
                    "viewpoint": viewpoint,
                    "soft_mask": torch.ones(1, 1),
                    "support": 0.5,
                    "reliability": 0.8,
                    "alignment": 0.4,
                    "gradient_dot": 0.2 / rank,
                    "score": 0.2 / rank,
                    "weight": 0.0,
                    "passed": True,
                }
            )
        self.calls.append(
            {
                "window_ids": list(window_ids),
                "selected_ids": [
                    item["keyframe_id"] for item in selected
                ],
                "topk": topk,
                "redundancy_lambda": redundancy_lambda,
            }
        )
        prepared = {
            "voxel_top_ids": [
                viewpoint.uid for viewpoint in self.information_views
            ],
            "refreshed_ids": [
                viewpoint.uid for viewpoint in self.information_views
            ],
        }
        return selected, list(selected), prepared


def fake_render(viewpoint, gaussians, background):
    return {
        "render": torch.zeros(3, 1, 1),
        "viewspace_points": torch.zeros(1, 3),
        "visibility_filter": torch.tensor([True]),
        "radii": torch.ones(1),
        "depth": torch.ones(1, 1, 1),
        "n_touched": torch.ones(1),
    }


class MappingGradientUtilityScheduleTest(unittest.TestCase):
    def test_baseline_is_resampled_ten_times_and_probe_runs_at_zero_five(self):
        backend = gs_backend.GSBackEnd.__new__(gs_backend.GSBackEnd)
        window_ids = list(range(11))
        historical_ids = [100, 101, 102, 103]
        backend.viewpoints = {
            keyframe_id: SimpleNamespace(uid=keyframe_id)
            for keyframe_id in window_ids + historical_ids
        }
        backend.information_selection_active = True
        backend.gradient_probe_active = True
        backend.gradient_auxiliary_active = True
        backend.selection_warning_printed = False
        backend.selection_log_interval = 0
        backend.selection_calls = 0
        backend.last_mapping_keyframes = []
        backend.iteration_count = 0
        backend.lambda_dnormal = 0.1
        backend.config = {}
        backend.gaussians = FakeGaussians()
        backend.background = None
        backend.gaussian_update_every = 1000
        backend.gaussian_update_offset = 999
        backend.gaussian_th = 0.7
        backend.gaussian_extent = 1.0
        backend.size_threshold = 20
        backend.opt_params = SimpleNamespace(
            densify_grad_threshold=0.0002
        )
        backend.gradient_utility_selector = FakeSelector(
            backend.gaussians
        )
        controller = FakeController(
            [backend.viewpoints[100], backend.viewpoints[101]]
        )
        backend.gradient_utility_controller = controller
        backend.one_step_utility_validator = SimpleNamespace(
            should_validate=lambda diagnostics, query_id: False
        )

        random_calls = []

        def deterministic_randperm(count):
            offset = len(random_calls) % count
            random_calls.append(count)
            return torch.roll(torch.arange(count), shifts=-offset)

        def zero_mapping_loss(*args, **kwargs):
            zero = (
                backend.gaussians._xyz.sum()
                + backend.gaussians.get_scaling.sum()
            ) * 0.0
            if kwargs.get("return_components", False):
                return zero, zero, zero
            return zero

        with (
            patch.object(gs_backend, "render", side_effect=fake_render),
            patch.object(
                gs_backend.torch,
                "randperm",
                side_effect=deterministic_randperm,
            ),
            patch.object(
                gs_backend,
                "get_loss_mapping_rgbd",
                side_effect=zero_mapping_loss,
            ),
            patch.object(
                gs_backend,
                "get_loss_normal",
                side_effect=zero_mapping_loss,
            ),
            patch.object(gs_backend, "Log"),
        ):
            backend.map(window_ids, iters=10)

        self.assertEqual(random_calls, [4] * 10)
        self.assertEqual(len(controller.calls), 2)
        self.assertEqual(
            [item["selected_id"] for item in controller.calls],
            [100, 101],
        )
        self.assertTrue(
            all(item["window_ids"] == window_ids for item in controller.calls)
        )
        # Only 11 window + 2 random baseline renders contribute statistics.
        # The two final auxiliary renders must not enter densification.
        self.assertEqual(backend.gaussians.densification_calls, 10 * 13)
        self.assertEqual(backend.selection_calls, 2)

    def test_top2_replaces_random_history_on_every_iteration(self):
        backend = gs_backend.GSBackEnd.__new__(gs_backend.GSBackEnd)
        window_ids = list(range(11))
        historical_ids = [100, 101, 102, 103]
        backend.viewpoints = {
            keyframe_id: SimpleNamespace(uid=keyframe_id)
            for keyframe_id in window_ids + historical_ids
        }
        backend.information_selection_active = True
        backend.gradient_probe_active = True
        backend.gradient_auxiliary_active = False
        backend.mapping_keyframe_policy = "top2_replace"
        backend.history_keyframe_count = 2
        backend.gradient_redundancy_lambda = 0.0
        backend.selection_warning_printed = False
        backend.selection_log_interval = 0
        backend.selection_calls = 0
        backend.last_mapping_keyframes = []
        backend.iteration_count = 0
        backend.lambda_dnormal = 0.1
        backend.config = {}
        backend.gaussians = FakeGaussians()
        backend.background = None
        backend.gaussian_update_every = 1000
        backend.gaussian_update_offset = 999
        backend.gaussian_th = 0.7
        backend.gaussian_extent = 1.0
        backend.size_threshold = 20
        backend.opt_params = SimpleNamespace(
            densify_grad_threshold=0.0002
        )
        backend.gradient_utility_selector = ReplacementSelector(
            backend.gaussians
        )
        controller = ReplacementController(
            [backend.viewpoints[100], backend.viewpoints[101]]
        )
        backend.gradient_utility_controller = controller
        backend.one_step_utility_validator = SimpleNamespace(
            should_validate=lambda diagnostics, query_id: False
        )
        backend._reset_selection_statistics()

        rendered_ids = []

        def recording_render(viewpoint, gaussians, background):
            rendered_ids.append(viewpoint.uid)
            return fake_render(viewpoint, gaussians, background)

        def zero_mapping_loss(*args, **kwargs):
            zero = (
                backend.gaussians._xyz.sum()
                + backend.gaussians.get_scaling.sum()
            ) * 0.0
            if kwargs.get("return_components", False):
                return zero, zero, zero
            return zero

        with (
            patch.object(
                gs_backend, "render", side_effect=recording_render
            ),
            patch.object(
                gs_backend.torch,
                "randperm",
                side_effect=AssertionError(
                    "random fallback must not run with two gradient frames"
                ),
            ),
            patch.object(
                gs_backend,
                "get_loss_mapping_rgbd",
                side_effect=zero_mapping_loss,
            ) as rgbd_mock,
            patch.object(
                gs_backend,
                "get_loss_normal",
                side_effect=zero_mapping_loss,
            ) as normal_mock,
            patch.object(gs_backend, "Log"),
        ):
            backend.map(window_ids, iters=10)

        self.assertEqual(len(controller.calls), 10)
        self.assertTrue(
            all(
                item["selected_ids"] == [100, 101]
                for item in controller.calls
            )
        )
        batches = [
            rendered_ids[index:index + 13]
            for index in range(0, len(rendered_ids), 13)
        ]
        self.assertEqual(len(batches), 10)
        self.assertTrue(all(batch[:11] == window_ids for batch in batches))
        self.assertTrue(
            all(batch[-2:] == [100, 101] for batch in batches)
        )
        self.assertEqual(rgbd_mock.call_count, 10 * 13)
        self.assertEqual(normal_mock.call_count, 10 * 13)
        self.assertEqual(
            backend.gaussians.densification_calls, 10 * 13
        )
        self.assertEqual(backend.selection_calls, 10)
        self.assertEqual(
            backend.selection_statistics["requested_history_slots"], 20
        )
        self.assertEqual(
            backend.selection_statistics["gradient_slots"], 20
        )
        self.assertEqual(
            backend.selection_statistics["voxel_fallback_slots"], 0
        )
        self.assertEqual(
            backend.selection_statistics["random_fallback_slots"], 0
        )
        self.assertEqual(
            backend.last_mapping_keyframes,
            window_ids + [100, 101],
        )


    def test_top1_replaces_one_slot_and_random_fills_each_iteration(self):
        backend = gs_backend.GSBackEnd.__new__(gs_backend.GSBackEnd)
        window_ids = list(range(11))
        historical_ids = [100, 101, 102, 103]
        backend.viewpoints = {
            keyframe_id: SimpleNamespace(uid=keyframe_id)
            for keyframe_id in window_ids + historical_ids
        }
        backend.information_selection_active = True
        backend.gradient_probe_active = True
        backend.gradient_auxiliary_active = False
        backend.mapping_keyframe_policy = "top1_replace"
        backend.history_keyframe_count = 2
        backend.gradient_redundancy_lambda = 0.0
        backend.selection_warning_printed = False
        backend.selection_log_interval = 0
        backend.selection_calls = 0
        backend.last_mapping_keyframes = []
        backend.iteration_count = 0
        backend.lambda_dnormal = 0.1
        backend.config = {}
        backend.gaussians = FakeGaussians()
        backend.background = None
        backend.gaussian_update_every = 1000
        backend.gaussian_update_offset = 999
        backend.gaussian_th = 0.7
        backend.gaussian_extent = 1.0
        backend.size_threshold = 20
        backend.opt_params = SimpleNamespace(
            densify_grad_threshold=0.0002
        )
        backend.gradient_utility_selector = ReplacementSelector(
            backend.gaussians
        )
        controller = ReplacementController(
            [backend.viewpoints[100], backend.viewpoints[101]]
        )
        backend.gradient_utility_controller = controller
        backend.one_step_utility_validator = SimpleNamespace(
            should_validate=lambda diagnostics, query_id: False
        )
        backend._reset_selection_statistics()

        rendered_ids = []

        def recording_render(viewpoint, gaussians, background):
            rendered_ids.append(viewpoint.uid)
            return fake_render(viewpoint, gaussians, background)

        def zero_mapping_loss(*args, **kwargs):
            zero = (
                backend.gaussians._xyz.sum()
                + backend.gaussians.get_scaling.sum()
            ) * 0.0
            if kwargs.get("return_components", False):
                return zero, zero, zero
            return zero

        with (
            patch.object(
                gs_backend, "render", side_effect=recording_render
            ),
            patch.object(
                gs_backend.torch,
                "randperm",
                side_effect=lambda count: torch.arange(count),
            ),
            patch.object(
                gs_backend,
                "get_loss_mapping_rgbd",
                side_effect=zero_mapping_loss,
            ) as rgbd_mock,
            patch.object(
                gs_backend,
                "get_loss_normal",
                side_effect=zero_mapping_loss,
            ) as normal_mock,
            patch.object(gs_backend, "Log"),
        ):
            backend.map(window_ids, iters=10)

        self.assertEqual(len(controller.calls), 10)
        self.assertTrue(
            all(item["topk"] == 1 for item in controller.calls)
        )
        self.assertTrue(
            all(
                item["selected_ids"] == [100]
                for item in controller.calls
            )
        )
        batches = [
            rendered_ids[index:index + 13]
            for index in range(0, len(rendered_ids), 13)
        ]
        self.assertEqual(len(batches), 10)
        self.assertTrue(all(batch[:11] == window_ids for batch in batches))
        self.assertTrue(
            all(batch[-2:] == [100, 101] for batch in batches)
        )
        self.assertEqual(rgbd_mock.call_count, 10 * 13)
        self.assertEqual(normal_mock.call_count, 10 * 13)
        self.assertEqual(
            backend.gaussians.densification_calls, 10 * 13
        )
        self.assertEqual(backend.selection_calls, 10)
        self.assertEqual(
            backend.selection_statistics["requested_history_slots"], 20
        )
        self.assertEqual(
            backend.selection_statistics["gradient_slots"], 10
        )
        self.assertEqual(
            backend.selection_statistics["voxel_fallback_slots"], 0
        )
        self.assertEqual(
            backend.selection_statistics["random_fallback_slots"], 10
        )
        self.assertEqual(
            backend.last_mapping_keyframes,
            window_ids + [100, 101],
        )


if __name__ == "__main__":
    unittest.main()
