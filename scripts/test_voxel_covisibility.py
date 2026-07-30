import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "hislam2"))

from gaussian.utils.voxel_covisibility import VoxelCovisibilityIndex


class VoxelCovisibilityIndexTest(unittest.TestCase):
    def test_visible_gaussians_are_quantized_and_deduplicated(self):
        index = VoxelCovisibilityIndex({
            "voxel_size": 0.1,
            "min_gaussian_pixels": 2,
        })
        xyz = torch.tensor([
            [0.01, 0.01, 0.01],
            [0.09, 0.09, 0.09],
            [0.11, 0.01, 0.01],
            [-0.01, 0.01, 0.01],
        ])
        n_touched = torch.tensor([1, 3, 2, 2])

        voxels = index.update_from_render(7, xyz, n_touched)

        self.assertEqual(voxels, frozenset({
            (0, 0, 0),
            (1, 0, 0),
            (-1, 0, 0),
        }))
        self.assertEqual(index.voxel_keyframes[(0, 0, 0)], {7})

    def test_shared_voxel_count_ranks_only_requested_candidates(self):
        index = VoxelCovisibilityIndex({
            "score": "shared",
            "num_candidates": 2,
            "min_shared_voxels": 2,
        })
        index.update(10, {(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0)})
        index.update(1, {(0, 0, 0), (1, 0, 0), (2, 0, 0)})
        index.update(2, {(0, 0, 0), (1, 0, 0)})
        index.update(3, {(0, 0, 0)})

        ranked = index.rank(10, [1, 2, 3])

        self.assertEqual(ranked, [(1, 3.0, 3), (2, 2.0, 2)])

    def test_iou_can_prefer_less_redundant_visibility_set(self):
        index = VoxelCovisibilityIndex({"score": "iou", "num_candidates": 2})
        query = {(0, 0, 0), (1, 0, 0), (2, 0, 0)}
        index.update(10, query)
        index.update(1, query | {(value, 1, 0) for value in range(7)})
        index.update(2, {(0, 0, 0), (1, 0, 0)})

        ranked = index.rank(10, [1, 2])

        self.assertEqual([item[0] for item in ranked], [2, 1])
        self.assertAlmostEqual(ranked[0][1], 2.0 / 3.0)
        self.assertAlmostEqual(ranked[1][1], 3.0 / 10.0)

    def test_replacing_visibility_removes_stale_inverted_entries(self):
        index = VoxelCovisibilityIndex()
        index.update(10, {(0, 0, 0)})
        index.update(1, {(0, 0, 0)})
        self.assertEqual(index.rank(10, [1]), [(1, 1.0, 1)])

        index.update(1, {(5, 0, 0)})

        self.assertEqual(index.rank(10, [1]), [])
        self.assertNotIn(1, index.voxel_keyframes[(0, 0, 0)])

    def test_minimum_keyframe_gap_filters_nearby_frames(self):
        index = VoxelCovisibilityIndex({"min_keyframe_gap": 3})
        for keyframe_id in (5, 9, 10):
            index.update(keyframe_id, {(0, 0, 0)})

        ranked = index.rank(10, [5, 9])

        self.assertEqual(ranked, [(5, 1.0, 1)])


if __name__ == "__main__":
    unittest.main()
