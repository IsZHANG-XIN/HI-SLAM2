"""Gradient-utility selection for auxiliary Gaussian Mapping keyframes."""

import torch
import torch.nn.functional as F

from gaussian.utils.information_keyframe_selector import (
    InformationKeyframeSelector,
)


class GradientUtilityKeyframeSelector:
    """Select one masked auxiliary frame by geometric gradient utility."""

    def __init__(self, config=None):
        config = config or {}
        probe = config.get("gradient_probe", {})

        self.geometry = InformationKeyframeSelector(config)
        self.pixel_stride = self.geometry.pixel_stride
        self.depth_epsilon = self.geometry.depth_epsilon

        self.refresh_topk = int(probe.get("refresh_topk", 8))
        self.prefilter_topk = int(probe.get("prefilter_topk", 4))
        self.probe_iterations = tuple(
            int(value) for value in probe.get("probe_iterations", (0, 5))
        )
        self.probe_param_xyz = bool(probe.get("probe_param_xyz", True))
        self.probe_param_scaling = bool(
            probe.get("probe_param_scaling", True)
        )
        self.probe_param_rotation = bool(
            probe.get("probe_param_rotation", False)
        )
        self.probe_param_opacity = bool(
            probe.get("probe_param_opacity", False)
        )
        self.probe_param_color = bool(probe.get("probe_param_color", False))

        self.support_threshold = float(
            probe.get("support_threshold", 0.05)
        )
        self.reliability_threshold = float(
            probe.get("reliability_threshold", 0.05)
        )
        self.alignment_threshold = float(
            probe.get("alignment_threshold", 0.05)
        )
        self.lambda_max = float(probe.get("lambda_max", 0.25))
        self.normal_weight = float(probe.get("normal_weight", 0.01))
        self.gradient_epsilon = float(
            probe.get("gradient_epsilon", 1e-8)
        )
        self.score_mode = str(
            probe.get("score_mode", "score_GRA")
        )

        if self.refresh_topk < 0:
            raise ValueError("gradient_probe.refresh_topk must be non-negative")
        if self.prefilter_topk < 0:
            raise ValueError(
                "gradient_probe.prefilter_topk must be non-negative"
            )
        if any(value < 0 for value in self.probe_iterations):
            raise ValueError(
                "gradient_probe.probe_iterations must be non-negative"
            )
        if not self.probe_param_xyz or not self.probe_param_scaling:
            raise ValueError(
                "the first gradient-probe version requires xyz and scaling"
            )
        if (
            self.probe_param_rotation
            or self.probe_param_opacity
            or self.probe_param_color
        ):
            raise ValueError(
                "the first gradient-probe version only supports xyz/scaling"
            )
        thresholds = (
            self.support_threshold,
            self.reliability_threshold,
            self.alignment_threshold,
        )
        if any(value < 0 for value in thresholds):
            raise ValueError("gradient-probe thresholds must be non-negative")
        if self.alignment_threshold >= 1:
            raise ValueError(
                "gradient_probe.alignment_threshold must be below 1"
            )
        if self.lambda_max < 0:
            raise ValueError("gradient_probe.lambda_max must be non-negative")
        if self.normal_weight < 0:
            raise ValueError(
                "gradient_probe.normal_weight must be non-negative"
            )
        if self.gradient_epsilon <= 0:
            raise ValueError(
                "gradient_probe.gradient_epsilon must be positive"
            )
        if self.score_mode not in {
            "score_GRA",
            "positive_gradient_dot",
        }:
            raise ValueError(
                "gradient_probe.score_mode must be score_GRA or "
                "positive_gradient_dot"
            )

    def should_probe(self, local_iteration):
        return int(local_iteration) in self.probe_iterations

    def _project_support(
        self,
        current_viewpoint,
        candidate_viewpoint,
        reference_depth,
    ):
        """Compute Q_kj and the current-to-candidate projection."""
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
        current_rotation, current_translation = (
            self.geometry._camera_parameters(
                current_viewpoint, device, dtype
            )
        )
        candidate_rotation, candidate_translation = (
            self.geometry._camera_parameters(
                candidate_viewpoint, device, dtype
            )
        )
        points_world = (
            points_current - current_translation
        ) @ current_rotation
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

        candidate_depth = self.geometry._depth_2d(
            candidate_viewpoint.depth, device
        )
        candidate_height, candidate_width = candidate_depth.shape
        grid_x = (
            2.0 * projected_x / max(candidate_width - 1, 1) - 1.0
        )
        grid_y = (
            2.0 * projected_y / max(candidate_height - 1, 1) - 1.0
        )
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
        candidate_depth_valid = (
            sampled_candidate_depth > self.depth_epsilon
        )
        relative_depth_error = (
            torch.abs(projected_depth - sampled_candidate_depth)
            / sampled_candidate_depth.clamp_min(self.depth_epsilon)
        )
        depth_consistent = (
            candidate_depth_valid
            & (
                relative_depth_error
                < self.geometry.depth_consistency_threshold
            )
        )

        current_center = (
            -current_translation @ current_rotation
        )
        candidate_center = (
            -candidate_translation @ candidate_rotation
        )
        current_ray = F.normalize(
            points_world - current_center, dim=-1
        )
        candidate_ray = F.normalize(
            points_world - candidate_center, dim=-1
        )
        cosine = (
            current_ray * candidate_ray
        ).sum(dim=-1).clamp(-1.0, 1.0)
        angle = torch.acos(cosine)
        parallax_valid = (
            angle > self.geometry.min_parallax
        ) & (
            angle < self.geometry.max_parallax
        )
        parallax_quality = torch.exp(
            -0.5
            * (
                (angle - self.geometry.optimal_parallax)
                / self.geometry.parallax_sigma
            )
            ** 2
        )

        valid_support = (
            in_bounds
            & depth_consistent
            & parallax_valid
        )
        support = valid_support.to(dtype) * parallax_quality
        return {
            "support": support,
            "valid_support": valid_support,
            "projected_x": projected_x,
            "projected_y": projected_y,
            "candidate_height": candidate_height,
            "candidate_width": candidate_width,
        }

    @torch.no_grad()
    def compute_window_context(
        self,
        current_viewpoint,
        window_viewpoints,
        rendered_image,
        rendered_depth,
    ):
        """Compute U_res = U_k * (1 - C_W) for the complete window."""
        uncertainty_maps = self.geometry.compute_uncertainty(
            current_viewpoint,
            rendered_image,
            rendered_depth,
        )
        uncertainty = uncertainty_maps["combined"][
            :: self.pixel_stride, :: self.pixel_stride
        ]
        reference_depth = uncertainty_maps["reference_depth"]
        window_coverage = torch.zeros_like(uncertainty)
        window_supports = {}

        for viewpoint in window_viewpoints:
            if int(viewpoint.uid) == int(current_viewpoint.uid):
                continue
            details = self._project_support(
                current_viewpoint,
                viewpoint,
                reference_depth,
            )
            support = details["support"]
            window_supports[int(viewpoint.uid)] = support
            window_coverage = 1.0 - (
                1.0 - window_coverage
            ) * (
                1.0 - support
            )

        residual_uncertainty = uncertainty * (
            1.0 - window_coverage
        )
        return {
            "uncertainty_maps": uncertainty_maps,
            "uncertainty": uncertainty,
            "reference_depth": reference_depth,
            "window_coverage": window_coverage,
            "window_supports": window_supports,
            "residual_uncertainty": residual_uncertainty,
        }

    @staticmethod
    def _scatter_add(
        flat_mask,
        x_index,
        y_index,
        values,
        width,
        height,
    ):
        valid = (
            (x_index >= 0)
            & (x_index < width)
            & (y_index >= 0)
            & (y_index < height)
            & torch.isfinite(values)
        )
        if bool(valid.any()):
            flat_indices = (
                y_index[valid] * width + x_index[valid]
            ).long()
            flat_mask.scatter_add_(
                0,
                flat_indices,
                values[valid],
            )

    @torch.no_grad()
    def splat_soft_mask(
        self,
        source_weights,
        projection,
    ):
        """Bilinearly splat U_res(p) Q_kj(p) into candidate pixels."""
        height = int(projection["candidate_height"])
        width = int(projection["candidate_width"])
        projected_x = projection["projected_x"].reshape(-1)
        projected_y = projection["projected_y"].reshape(-1)
        values = source_weights.reshape(-1)
        valid = (
            projection["valid_support"].reshape(-1)
            & torch.isfinite(projected_x)
            & torch.isfinite(projected_y)
            & torch.isfinite(values)
            & (values > 0)
        )
        flat_mask = torch.zeros(
            height * width,
            device=values.device,
            dtype=values.dtype,
        )
        if not bool(valid.any()):
            return flat_mask.view(height, width)

        x = projected_x[valid]
        y = projected_y[valid]
        value = values[valid]
        x0 = torch.floor(x).long()
        y0 = torch.floor(y).long()
        x1 = x0 + 1
        y1 = y0 + 1
        wx = x - x0.to(x.dtype)
        wy = y - y0.to(y.dtype)

        self._scatter_add(
            flat_mask, x0, y0, value * (1.0 - wx) * (1.0 - wy),
            width, height,
        )
        self._scatter_add(
            flat_mask, x1, y0, value * wx * (1.0 - wy),
            width, height,
        )
        self._scatter_add(
            flat_mask, x0, y1, value * (1.0 - wx) * wy,
            width, height,
        )
        self._scatter_add(
            flat_mask, x1, y1, value * wx * wy,
            width, height,
        )
        return flat_mask.view(height, width).clamp(0.0, 1.0)

    @torch.no_grad()
    def evaluate_candidate(
        self,
        current_viewpoint,
        candidate_viewpoint,
        window_context,
    ):
        """Compute G_support, R and the candidate-space soft mask."""
        projection = self._project_support(
            current_viewpoint,
            candidate_viewpoint,
            window_context["reference_depth"],
        )
        residual = window_context["residual_uncertainty"]
        support = projection["support"]
        residual_total = residual.sum().clamp_min(
            self.depth_epsilon
        )
        weighted_support = residual * support
        support_score = weighted_support.sum() / residual_total

        # R_j is the residual-uncertainty-weighted valid support rate.
        # Unlike G_support, it does not include the Gaussian parallax quality.
        reliability = (
            residual
            * projection["valid_support"].to(residual.dtype)
        ).sum() / residual_total

        soft_mask = self.splat_soft_mask(
            weighted_support,
            projection,
        )
        return {
            "keyframe_id": int(candidate_viewpoint.uid),
            "viewpoint": candidate_viewpoint,
            "support": support_score,
            "reliability": reliability,
            "prefilter_score": support_score * reliability,
            "soft_mask": soft_mask,
        }

    @torch.no_grad()
    def prefilter_candidates(
        self,
        current_viewpoint,
        candidate_viewpoints,
        window_context,
    ):
        evaluations = [
            self.evaluate_candidate(
                current_viewpoint,
                viewpoint,
                window_context,
            )
            for viewpoint in candidate_viewpoints
        ]
        evaluations.sort(
            key=lambda item: (
                -float(item["prefilter_score"]),
                item["keyframe_id"],
            )
        )
        return evaluations[: self.prefilter_topk], evaluations

    def geometry_loss(
        self,
        rendered_depth,
        viewpoint,
        soft_mask=None,
    ):
        """Inverse-depth plus masked normal loss, with no RGB term."""
        device = rendered_depth.device
        rendered_depth = self.geometry._depth_2d(
            rendered_depth, device
        )
        tracked_depth = self.geometry._depth_2d(
            viewpoint.depth, device
        )
        if soft_mask is None:
            weight = torch.ones_like(rendered_depth)
        else:
            weight = torch.as_tensor(
                soft_mask,
                device=device,
                dtype=rendered_depth.dtype,
            ).detach().clamp(0.0, 1.0)
            if weight.shape != rendered_depth.shape:
                raise ValueError(
                    "soft_mask and rendered_depth shapes must match"
                )

        depth_valid = (
            (rendered_depth > 0.01)
            & (tracked_depth > 0.01)
        )
        depth_weight = weight * depth_valid.to(weight.dtype)
        inverse_depth_error = torch.abs(
            rendered_depth.clamp_min(
                self.depth_epsilon
            ).reciprocal()
            - tracked_depth.clamp_min(
                self.depth_epsilon
            ).reciprocal()
        )
        depth_loss = (
            inverse_depth_error * depth_weight
        ).sum() / depth_weight.sum().clamp_min(
            self.depth_epsilon
        )

        rendered_normal = self.geometry._depth_to_normal(
            viewpoint, rendered_depth
        )
        prior_normal = viewpoint.normal.to(
            device=device,
            dtype=rendered_depth.dtype,
        ).permute(1, 2, 0)
        prior_norm = torch.linalg.vector_norm(
            prior_normal, dim=-1
        )
        rendered_norm = torch.linalg.vector_norm(
            rendered_normal, dim=-1
        )
        normal_valid = (
            depth_valid
            & (prior_norm > 0.2)
            & (rendered_norm > 0.2)
        )
        prior_normal = F.normalize(prior_normal, dim=-1)
        normal_error = 1.0 - (
            prior_normal * rendered_normal
        ).sum(dim=-1)
        normal_weight = weight * normal_valid.to(weight.dtype)
        normal_loss = (
            normal_error * normal_weight
        ).sum() / normal_weight.sum().clamp_min(
            self.depth_epsilon
        )

        return depth_loss + self.normal_weight * normal_loss

    def gradient_alignment(
        self,
        window_gradients,
        candidate_gradients,
    ):
        return self.gradient_statistics(
            window_gradients,
            candidate_gradients,
        )["alignment"]

    def gradient_statistics(
        self,
        window_gradients,
        candidate_gradients,
    ):
        dot = None
        norm_window = None
        norm_candidate = None
        for window_gradient, candidate_gradient in zip(
            window_gradients, candidate_gradients
        ):
            window_gradient = window_gradient.detach()
            candidate_gradient = candidate_gradient.detach()
            current_dot = torch.sum(
                window_gradient * candidate_gradient
            )
            current_window_norm = torch.sum(
                window_gradient * window_gradient
            )
            current_candidate_norm = torch.sum(
                candidate_gradient * candidate_gradient
            )
            dot = current_dot if dot is None else dot + current_dot
            norm_window = (
                current_window_norm
                if norm_window is None
                else norm_window + current_window_norm
            )
            norm_candidate = (
                current_candidate_norm
                if norm_candidate is None
                else norm_candidate + current_candidate_norm
            )

        if dot is None:
            raise ValueError("gradient lists must be non-empty")
        window_l2_norm = torch.sqrt(norm_window)
        candidate_l2_norm = torch.sqrt(norm_candidate)
        denominator = (
            window_l2_norm
            * candidate_l2_norm
            + self.gradient_epsilon
        )
        return {
            "alignment": dot / denominator,
            "dot": dot,
            "window_norm": window_l2_norm,
            "candidate_norm": candidate_l2_norm,
        }

    def passes_thresholds(
        self,
        support,
        reliability,
        alignment,
    ):
        """Legacy diagnostic gate; final selection uses positive dot."""
        return (
            float(support) > self.support_threshold
            and float(reliability) > self.reliability_threshold
            and float(alignment) > self.alignment_threshold
        )

    def utility_score(
        self,
        support,
        reliability,
        alignment,
        gradient_dot=None,
    ):
        if self.score_mode == "positive_gradient_dot":
            if gradient_dot is None:
                raise ValueError(
                    "positive_gradient_dot scoring requires gradient_dot"
                )
            return max(0.0, float(gradient_dot))
        return (
            float(support)
            * float(reliability)
            * max(0.0, float(alignment))
        )

    def auxiliary_weight(self, reliability, alignment):
        normalized_alignment = (
            float(alignment) - self.alignment_threshold
        ) / (
            1.0 - self.alignment_threshold
        )
        normalized_alignment = min(
            max(normalized_alignment, 0.0), 1.0
        )
        return (
            self.lambda_max
            * normalized_alignment
            * float(reliability)
        )
