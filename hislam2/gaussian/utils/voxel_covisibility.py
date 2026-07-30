"""Standalone voxel-covisibility retrieval for Gaussian SLAM keyframes.

This module only builds and queries candidate sets; it does not modify Mapping.
"""

from collections import defaultdict

import torch


class VoxelCovisibilityIndex:
    """Inverted voxel-to-keyframe index built from rendered Gaussians."""

    def __init__(self, config=None):
        config = config or {}
        self.voxel_size = float(config.get("voxel_size", 0.1))
        self.score_mode = str(config.get("score", "shared")).lower()
        self.num_candidates = int(config.get("num_candidates", 2))
        self.min_shared_voxels = int(config.get("min_shared_voxels", 1))
        self.min_gaussian_pixels = int(config.get("min_gaussian_pixels", 1))
        self.min_keyframe_gap = int(config.get("min_keyframe_gap", 0))
        self.max_voxels_per_keyframe = int(
            config.get("max_voxels_per_keyframe", 0)
        )

        if self.voxel_size <= 0:
            raise ValueError("voxel_size must be positive")
        if self.score_mode not in ("shared", "iou"):
            raise ValueError("score must be 'shared' or 'iou'")
        if self.num_candidates < 0:
            raise ValueError("num_candidates must be non-negative")
        if self.min_shared_voxels < 1:
            raise ValueError("min_shared_voxels must be at least 1")
        if self.min_gaussian_pixels < 1:
            raise ValueError("min_gaussian_pixels must be at least 1")
        if self.min_keyframe_gap < 0:
            raise ValueError("min_keyframe_gap must be non-negative")
        if self.max_voxels_per_keyframe < 0:
            raise ValueError("max_voxels_per_keyframe must be non-negative")

        self.keyframe_voxels = {}
        self.voxel_keyframes = defaultdict(set)

    def clear(self):
        self.keyframe_voxels.clear()
        self.voxel_keyframes.clear()

    def quantize_visible(self, xyz, n_touched):
        """Quantize Gaussian centers which actually contributed to rendered pixels."""
        if xyz.ndim != 2 or xyz.shape[-1] != 3:
            raise ValueError("xyz must have shape [N, 3]")
        if n_touched.numel() != xyz.shape[0]:
            raise ValueError("n_touched and xyz must contain the same number of Gaussians")

        visible = n_touched.reshape(-1) >= self.min_gaussian_pixels
        if not bool(visible.any()):
            return frozenset()

        voxel_coords = torch.floor(
            xyz.detach()[visible] / self.voxel_size
        ).to(dtype=torch.int64)
        voxel_coords = torch.unique(voxel_coords, dim=0).cpu()

        if (
            self.max_voxels_per_keyframe > 0
            and voxel_coords.shape[0] > self.max_voxels_per_keyframe
        ):
            # torch.unique returns a deterministic ordering, so truncation keeps
            # repeated runs comparable without another random-number stream.
            voxel_coords = voxel_coords[: self.max_voxels_per_keyframe]

        return frozenset(tuple(coord) for coord in voxel_coords.tolist())

    def update_from_render(self, keyframe_id, xyz, n_touched):
        voxels = self.quantize_visible(xyz, n_touched)
        self.update(keyframe_id, voxels)
        return voxels

    def update(self, keyframe_id, voxels):
        """Replace a keyframe observation and keep both index directions consistent."""
        keyframe_id = int(keyframe_id)
        voxels = frozenset(tuple(int(value) for value in voxel) for voxel in voxels)
        old_voxels = self.keyframe_voxels.get(keyframe_id, frozenset())

        for voxel in old_voxels - voxels:
            observers = self.voxel_keyframes[voxel]
            observers.discard(keyframe_id)
            if not observers:
                del self.voxel_keyframes[voxel]

        for voxel in voxels - old_voxels:
            self.voxel_keyframes[voxel].add(keyframe_id)

        self.keyframe_voxels[keyframe_id] = voxels

    def rank(self, query_id, candidate_ids, num_candidates=None):
        """Return (keyframe_id, score, shared_voxels) sorted by covisibility."""
        query_id = int(query_id)
        query_voxels = self.keyframe_voxels.get(query_id, frozenset())
        if not query_voxels:
            return []

        candidate_ids = {
            int(keyframe_id)
            for keyframe_id in candidate_ids
            if int(keyframe_id) != query_id
            and abs(int(keyframe_id) - query_id) >= self.min_keyframe_gap
        }
        shared_counts = defaultdict(int)
        for voxel in query_voxels:
            for keyframe_id in self.voxel_keyframes.get(voxel, ()):
                if keyframe_id in candidate_ids:
                    shared_counts[keyframe_id] += 1

        ranked = []
        for keyframe_id, shared in shared_counts.items():
            if shared < self.min_shared_voxels:
                continue
            if self.score_mode == "iou":
                union = (
                    len(query_voxels)
                    + len(self.keyframe_voxels.get(keyframe_id, ()))
                    - shared
                )
                score = shared / union if union else 0.0
            else:
                score = float(shared)
            ranked.append((keyframe_id, score, shared))

        ranked.sort(key=lambda item: (-item[1], -item[2], item[0]))
        limit = self.num_candidates if num_candidates is None else int(num_candidates)
        if limit < 0:
            raise ValueError("num_candidates must be non-negative")
        return ranked[:limit]
