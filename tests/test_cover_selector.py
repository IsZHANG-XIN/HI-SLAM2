import types
import unittest

import torch

from hislam2.cover_selector import (
    FrameProjection,
    build_local_coverage,
    project_gaussian_centers,
)


def _camera(R=None, T=None):
    return types.SimpleNamespace(
        R=torch.eye(3) if R is None else R,
        T=torch.zeros(3) if T is None else T,
        fx=10.0,
        fy=10.0,
        cx=5.0,
        cy=5.0,
        image_width=10,
        image_height=10,
        camera_center=torch.zeros(3),
    )


class CoverSelectorTests(unittest.TestCase):
    def test_projection_uses_positive_depth_and_strict_bounds(self):
        xyz = torch.tensor([
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 1.0],
        ])
        result = project_gaussian_centers(xyz, _camera(), frame_id=7)
        self.assertEqual(result.gaussian_indices.tolist(), [0])
        self.assertTrue(torch.allclose(result.directions.norm(dim=1), torch.ones(1)))

    def test_local_coverage_ignores_missing_local_reference(self):
        local = FrameProjection(
            1, torch.tensor([0]), torch.tensor([[0.0, 0.0, -1.0]]), 2
        )
        history = FrameProjection(
            2,
            torch.tensor([0, 1]),
            torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]]),
            2,
        )
        candidate = build_local_coverage(2, [local], [history])[0]
        self.assertEqual(candidate.gaussian_indices.tolist(), [0])
        self.assertEqual(candidate.num_visible, 2)
        self.assertEqual(candidate.num_without_local_reference, 1)
        self.assertTrue(torch.allclose(candidate.rho, torch.ones(1)))


if __name__ == "__main__":
    unittest.main()
