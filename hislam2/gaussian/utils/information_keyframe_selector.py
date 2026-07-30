"""Uncertainty-aware, complementary historical keyframe selection."""

import math

import torch
import torch.nn.functional as F


class InformationKeyframeSelector:
    def __init__(self, config=None):
        config = config or {}
        uncertainty = config.get("uncertainty", {})
        support = config.get("support", {})

        self.information_count = int(config.get("information_count", 9))
        self.pixel_stride = int(config.get("pixel_stride", 4))
        self.depth_weight = float(uncertainty.get("depth_weight", 0.45))
        self.normal_weight = float(uncertainty.get("normal_weight", 0.30))
        self.coverage_weight = float(uncertainty.get("coverage_weight", 0.20))
        self.rgb_weight = float(uncertainty.get("rgb_weight", 0.05))
        self.normalization_percentile = float(
            uncertainty.get("normalization_percentile", 0.95)
        )
        self.depth_consistency_threshold = float(
            support.get("depth_consistency_threshold", 0.12)
        )
        self.optimal_parallax = math.radians(
            float(support.get("optimal_parallax_deg", 12.0))
        )
        self.parallax_sigma = math.radians(
            float(support.get("parallax_sigma_deg", 10.0))
        )
        self.min_parallax = math.radians(
            float(support.get("min_parallax_deg", 3.0))
        )
        self.max_parallax = math.radians(
            float(support.get("max_parallax_deg", 45.0))
        )
        self.redundancy_weight = float(config.get("redundancy_weight", 0.15))
        self.pose_weight = float(config.get("pose_weight", 0.0))
        self.depth_epsilon = float(config.get("depth_epsilon", 1e-6))

        if self.information_count < 0:
            raise ValueError("information_count must be non-negative")
        if self.pixel_stride < 1:
            raise ValueError("pixel_stride must be at least 1")
        weights = (
            self.depth_weight,
            self.normal_weight,
            self.coverage_weight,
            self.rgb_weight,
        )
        if any(weight < 0 for weight in weights) or sum(weights) <= 0:
            raise ValueError("uncertainty weights must be non-negative with positive sum")
        if not 0 < self.normalization_percentile <= 1:
            raise ValueError("normalization_percentile must be in (0, 1]")
        if self.depth_consistency_threshold <= 0:
            raise ValueError("depth_consistency_threshold must be positive")
        if not 0 <= self.min_parallax < self.max_parallax <= math.pi:
            raise ValueError("parallax limits are invalid")
        if self.parallax_sigma <= 0:
            raise ValueError("parallax_sigma_deg must be positive")

    @staticmethod
    def _depth_2d(depth, device):
        depth = torch.as_tensor(depth, dtype=torch.float32, device=device)
        while depth.ndim > 2 and depth.shape[0] == 1:
            depth = depth[0]
        if depth.ndim != 2:
            raise ValueError("depth must have shape [H, W] or [1, H, W]")
        return depth

    @staticmethod
    def _camera_parameters(viewpoint, device, dtype):
        rotation = viewpoint.R.to(device=device, dtype=dtype)
        translation = viewpoint.T.to(device=device, dtype=dtype)
        return rotation, translation

    def _robust_normalize(self, values, valid):
        output = torch.zeros_like(values)
        samples = values[valid & torch.isfinite(values)]
        if samples.numel() == 0:
            return output
        scale = torch.quantile(samples, self.normalization_percentile)
        if not torch.isfinite(scale) or scale <= self.depth_epsilon:
            return output
        output[valid] = (values[valid] / scale).clamp(0.0, 1.0)
        return output

    def _depth_to_normal(self, viewpoint, depth):
        height, width = depth.shape
        y, x = torch.meshgrid(
            torch.arange(height, device=depth.device, dtype=depth.dtype),
            torch.arange(width, device=depth.device, dtype=depth.dtype),
            indexing="ij",
        )
        points = torch.stack(
            (
                (x - float(viewpoint.cx)) * depth / float(viewpoint.fx),
                (y - float(viewpoint.cy)) * depth / float(viewpoint.fy),
                depth,
            ),
            dim=-1,
        )
        normals = torch.zeros_like(points)
        dx = points[1:-1, 2:] - points[1:-1, :-2]
        dy = points[2:, 1:-1] - points[:-2, 1:-1]
        normals[1:-1, 1:-1] = F.normalize(
            torch.cross(dx, dy, dim=-1), dim=-1
        )
        return normals

    @torch.no_grad()
    def compute_uncertainty(self, viewpoint, rendered_image, rendered_depth):
        device = rendered_image.device
        rendered_depth = self._depth_2d(rendered_depth, device)
        tracked_depth = self._depth_2d(viewpoint.depth, device)
        gt_image = viewpoint.original_image.to(
            device=device, dtype=rendered_image.dtype
        )

        render_valid = rendered_depth > self.depth_epsilon
        track_valid = tracked_depth > self.depth_epsilon
        depth_valid = render_valid & track_valid
        inverse_depth_error = torch.zeros_like(rendered_depth)
        inverse_depth_error[depth_valid] = torch.abs(
            rendered_depth[depth_valid].reciprocal()
            - tracked_depth[depth_valid].reciprocal()
        )
        depth_uncertainty = self._robust_normalize(
            inverse_depth_error, depth_valid
        )

        rendered_normal = self._depth_to_normal(viewpoint, rendered_depth)
        prior_normal = viewpoint.normal.to(
            device=device, dtype=rendered_depth.dtype
        ).permute(1, 2, 0)
        rendered_normal_norm = torch.linalg.vector_norm(
            rendered_normal, dim=-1
        )
        prior_norm = torch.linalg.vector_norm(prior_normal, dim=-1)
        normal_valid = (
            render_valid
            & (rendered_normal_norm > 0.2)
            & (prior_norm > 0.2)
        )
        prior_normal = F.normalize(prior_normal, dim=-1)
        normal_dot = torch.abs((rendered_normal * prior_normal).sum(dim=-1))
        normal_uncertainty = (1.0 - normal_dot).clamp(0.0, 1.0)
        normal_uncertainty = normal_uncertainty * normal_valid

        coverage_uncertainty = (~render_valid & track_valid).float()
        rgb_uncertainty = torch.abs(rendered_image - gt_image).mean(dim=0)
        rgb_uncertainty = rgb_uncertainty.clamp(0.0, 1.0)

        weight_sum = (
            self.depth_weight
            + self.normal_weight
            + self.coverage_weight
            + self.rgb_weight
        )
        uncertainty = (
            self.depth_weight * depth_uncertainty
            + self.normal_weight * normal_uncertainty
            + self.coverage_weight * coverage_uncertainty
            + self.rgb_weight * rgb_uncertainty
        ) / weight_sum
        reference_depth = torch.where(
            render_valid, rendered_depth, tracked_depth
        )
        uncertainty = uncertainty * (reference_depth > self.depth_epsilon)

        return {
            "combined": uncertainty,
            "depth": depth_uncertainty,
            "normal": normal_uncertainty,
            "coverage": coverage_uncertainty,
            "rgb": rgb_uncertainty,
            "reference_depth": reference_depth,
        }

    @torch.no_grad()
    def compute_support(
        self,
        current_viewpoint,
        candidate_viewpoint,
        reference_depth,
        reliability=1.0,
    ):
        device = reference_depth.device
        dtype = reference_depth.dtype
        stride = self.pixel_stride
        sampled_depth = reference_depth[::stride, ::stride]
        height, width = reference_depth.shape
        y, x = torch.meshgrid(
            torch.arange(0, height, stride, device=device, dtype=dtype),
            torch.arange(0, width, stride, device=device, dtype=dtype),
            indexing="ij",
        )

        points_current = torch.stack(
            (
                (x - float(current_viewpoint.cx))
                * sampled_depth
                / float(current_viewpoint.fx),
                (y - float(current_viewpoint.cy))
                * sampled_depth
                / float(current_viewpoint.fy),
                sampled_depth,
            ),
            dim=-1,
        )
        current_rotation, current_translation = self._camera_parameters(
            current_viewpoint, device, dtype
        )
        candidate_rotation, candidate_translation = self._camera_parameters(
            candidate_viewpoint, device, dtype
        )
        points_world = (points_current - current_translation) @ current_rotation
        points_candidate = (
            points_world @ candidate_rotation.transpose(0, 1)
            + candidate_translation
        )
        projected_depth = points_candidate[..., 2]
        projected_x = (
            float(candidate_viewpoint.fx)
            * points_candidate[..., 0]
            / projected_depth.clamp_min(self.depth_epsilon)
            + float(candidate_viewpoint.cx)
        )
        projected_y = (
            float(candidate_viewpoint.fy)
            * points_candidate[..., 1]
            / projected_depth.clamp_min(self.depth_epsilon)
            + float(candidate_viewpoint.cy)
        )

        candidate_depth = self._depth_2d(candidate_viewpoint.depth, device)
        candidate_height, candidate_width = candidate_depth.shape
        grid_x = 2.0 * projected_x / max(candidate_width - 1, 1) - 1.0
        grid_y = 2.0 * projected_y / max(candidate_height - 1, 1) - 1.0
        sample_grid = torch.stack((grid_x, grid_y), dim=-1)[None]
        sampled_candidate_depth = F.grid_sample(
            candidate_depth[None, None],
            sample_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )[0, 0]

        in_bounds = (
            (projected_x >= 0)
            & (projected_x <= candidate_width - 1)
            & (projected_y >= 0)
            & (projected_y <= candidate_height - 1)
            & (projected_depth > self.depth_epsilon)
            & (sampled_depth > self.depth_epsilon)
        )
        candidate_depth_valid = sampled_candidate_depth > self.depth_epsilon
        relative_depth_error = (
            torch.abs(projected_depth - sampled_candidate_depth)
            / sampled_candidate_depth.clamp_min(self.depth_epsilon)
        )
        depth_consistent = (
            candidate_depth_valid
            & (relative_depth_error < self.depth_consistency_threshold)
        )

        current_center = -current_translation @ current_rotation
        candidate_center = -candidate_translation @ candidate_rotation
        current_ray = F.normalize(points_world - current_center, dim=-1)
        candidate_ray = F.normalize(points_world - candidate_center, dim=-1)
        cosine = (current_ray * candidate_ray).sum(dim=-1).clamp(-1.0, 1.0)
        angle = torch.acos(cosine)
        parallax_valid = (angle > self.min_parallax) & (
            angle < self.max_parallax
        )
        parallax_quality = torch.exp(
            -0.5
            * ((angle - self.optimal_parallax) / self.parallax_sigma) ** 2
        )

        support = (
            in_bounds
            & depth_consistent
            & parallax_valid
        ).to(dtype) * parallax_quality
        reliability = min(max(float(reliability), 0.0), 1.0)
        return support * reliability

    @staticmethod
    def voxel_iou(voxel_index, first_id, second_id):
        first = voxel_index.keyframe_voxels.get(int(first_id), frozenset())
        second = voxel_index.keyframe_voxels.get(int(second_id), frozenset())
        if not first and not second:
            return 0.0
        union = len(first | second)
        return len(first & second) / union if union else 0.0

    @torch.no_grad()
    def select(
        self,
        current_viewpoint,
        candidate_viewpoints,
        rendered_image,
        rendered_depth,
        voxel_index,
        pose_errors=None,
        reliabilities=None,
    ):
        pose_errors = pose_errors or {}
        reliabilities = reliabilities or {}
        uncertainty_maps = self.compute_uncertainty(
            current_viewpoint, rendered_image, rendered_depth
        )
        uncertainty = uncertainty_maps["combined"][
            :: self.pixel_stride, :: self.pixel_stride
        ]
        reference_depth = uncertainty_maps["reference_depth"]
        total_uncertainty = uncertainty.sum().clamp_min(self.depth_epsilon)

        candidates = {
            int(viewpoint.uid): viewpoint for viewpoint in candidate_viewpoints
        }
        supports = {
            keyframe_id: self.compute_support(
                current_viewpoint,
                viewpoint,
                reference_depth,
                reliabilities.get(keyframe_id, 1.0),
            )
            for keyframe_id, viewpoint in candidates.items()
        }

        selected = []
        diagnostics = []
        accumulated_coverage = torch.zeros_like(uncertainty)
        while candidates and len(selected) < self.information_count:
            best = None
            for keyframe_id in sorted(candidates):
                support = supports[keyframe_id]
                marginal_gain = (
                    uncertainty
                    * (1.0 - accumulated_coverage)
                    * support
                ).sum() / total_uncertainty
                redundancy = max(
                    (
                        self.voxel_iou(voxel_index, keyframe_id, selected_id)
                        for selected_id in selected
                    ),
                    default=0.0,
                )
                pose_error = float(pose_errors.get(keyframe_id, 0.0))
                score = (
                    float(marginal_gain)
                    - self.redundancy_weight * redundancy
                    - self.pose_weight * pose_error
                )
                candidate_score = (
                    score,
                    float(marginal_gain),
                    -redundancy,
                    -keyframe_id,
                )
                if best is None or candidate_score > best[0]:
                    best = (
                        candidate_score,
                        keyframe_id,
                        float(marginal_gain),
                        redundancy,
                        pose_error,
                    )

            _, keyframe_id, marginal_gain, redundancy, pose_error = best
            support = supports[keyframe_id]
            accumulated_coverage = 1.0 - (
                1.0 - accumulated_coverage
            ) * (1.0 - support)
            selected.append(keyframe_id)
            diagnostics.append(
                {
                    "rank": len(selected),
                    "keyframe_id": keyframe_id,
                    "score": best[0][0],
                    "marginal_gain": marginal_gain,
                    "redundancy": redundancy,
                    "pose_error": pose_error,
                    "mean_support": float(support.mean()),
                    "covered_uncertainty": float(
                        (uncertainty * accumulated_coverage).sum()
                        / total_uncertainty
                    ),
                }
            )
            del candidates[keyframe_id]

        return selected, diagnostics, uncertainty_maps
