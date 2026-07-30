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
        self.scaling = torch.ones(1, 3, requires_grad=True)
        self.max_radii2D = torch.zeros(1)
        self.optimizer = FakeOptimizer()

    @property
    def get_scaling(self):
        return self.scaling

    def add_densification_stats(self, viewspace_points, visibility_filter):
        pass


def fake_render(viewpoint, gaussians, background):
    return {
        "render": torch.zeros(3, 1, 1),
        "viewspace_points": torch.zeros(1, 3),
        "visibility_filter": torch.tensor([True]),
        "radii": torch.ones(1),
        "depth": torch.ones(1, 1, 1),
        "n_touched": torch.ones(1),
    }


class MappingKeyframeResamplingTest(unittest.TestCase):
    def test_original_two_random_history_frames_are_resampled(self):
        backend = gs_backend.GSBackEnd.__new__(gs_backend.GSBackEnd)
        window_ids = list(range(11))
        historical_ids = [100, 101, 102, 103]
        backend.viewpoints = {
            keyframe_id: SimpleNamespace(uid=keyframe_id)
            for keyframe_id in window_ids + historical_ids
        }
        backend.information_selection_active = False
        backend.gradient_probe_active = False
        backend.selection_warning_printed = False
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
        backend.opt_params = SimpleNamespace(densify_grad_threshold=0.0002)

        random_calls = []
        rendered_ids = []

        def deterministic_randperm(count):
            offset = len(random_calls) % count
            random_calls.append(count)
            return torch.roll(torch.arange(count), shifts=-offset)

        def recording_render(viewpoint, gaussians, background):
            rendered_ids.append(viewpoint.uid)
            return fake_render(viewpoint, gaussians, background)

        def zero_mapping_loss(*args, **kwargs):
            zero = backend.gaussians.get_scaling.sum() * 0.0
            if kwargs.get("return_components", False):
                return zero, zero, zero
            return zero

        with (
            patch.object(gs_backend, "render", side_effect=recording_render),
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
        batches = [
            rendered_ids[index:index + 13]
            for index in range(0, len(rendered_ids), 13)
        ]
        self.assertEqual(len(batches), 10)
        self.assertTrue(all(batch[:11] == window_ids for batch in batches))
        self.assertEqual(batches[0][-2:], [100, 101])
        self.assertEqual(batches[1][-2:], [101, 102])

    def test_replacement_fallback_is_random_not_voxel(self):
        backend = gs_backend.GSBackEnd.__new__(gs_backend.GSBackEnd)
        historical = [
            SimpleNamespace(uid=keyframe_id)
            for keyframe_id in (100, 101, 102, 103)
        ]
        selected = [{"keyframe_id": 100}]

        with patch.object(
            gs_backend.torch,
            "randperm",
            return_value=torch.arange(3),
        ):
            viewpoints, sources = backend._resolve_replacement_history(
                historical,
                selected,
                2,
            )
        self.assertEqual(
            [viewpoint.uid for viewpoint in viewpoints], [100, 101]
        )
        self.assertEqual(sources, ["gradient", "random"])

        with patch.object(
            gs_backend.torch,
            "randperm",
            return_value=torch.arange(4),
        ):
            viewpoints, sources = backend._resolve_replacement_history(
                historical,
                [],
                2,
            )
        self.assertEqual(
            [viewpoint.uid for viewpoint in viewpoints], [100, 101]
        )
        self.assertEqual(sources, ["random", "random"])


if __name__ == "__main__":
    unittest.main()
