"""Mapping-side orchestration for gradient-utility keyframe probing."""

import math

import torch

from gaussian.renderer import render


class GradientUtilityMappingController:
    """Run Top-30 -> Top-8 -> Top-4 -> gradient-utility Top-k selection."""

    def __init__(self, selector):
        self.selector = selector

    @staticmethod
    def probe_parameters(gaussians):
        """The first version probes geometry parameters only: mu and s."""
        return [gaussians._xyz, gaussians._scaling]

    @torch.no_grad()
    def prepare_candidates(
        self,
        backend,
        window_ids,
        current_render,
    ):
        """Refresh voxel candidates and prefilter them without gradients."""
        window_ids = [int(keyframe_id) for keyframe_id in window_ids]
        if not window_ids:
            return {
                "voxel_top_ids": [],
                "refreshed_ids": [],
                "prefiltered": [],
                "evaluations": [],
                "window_context": None,
            }

        current_viewpoint = backend.viewpoints[window_ids[0]]
        window_viewpoints = [
            backend.viewpoints[keyframe_id]
            for keyframe_id in window_ids
        ]
        backend.update_voxel_visibility(
            current_viewpoint,
            current_render,
        )

        window_set = set(window_ids)
        historical_ids = [
            int(keyframe_id)
            for keyframe_id in backend.viewpoints
            if int(keyframe_id) not in window_set
        ]
        voxel_matches = backend.voxel_covisibility.rank(
            current_viewpoint.uid,
            historical_ids,
            num_candidates=backend.voxel_candidate_count,
        )
        voxel_top_ids = [item[0] for item in voxel_matches]

        # Only the first eight voxel matches are re-rendered against the
        # current Gaussian state. Their refreshed visibility never enters
        # densification or opacity statistics.
        refresh_ids = voxel_top_ids[: self.selector.refresh_topk]
        for keyframe_id in refresh_ids:
            viewpoint = backend.viewpoints[keyframe_id]
            refresh_render = render(
                viewpoint,
                backend.gaussians,
                backend.background,
            )
            backend.update_voxel_visibility(
                viewpoint,
                refresh_render,
            )
            del refresh_render

        # Re-rank the refreshed subset because its voxel sets now correspond
        # to the current map, then keep at most eight candidates.
        refreshed_matches = backend.voxel_covisibility.rank(
            current_viewpoint.uid,
            refresh_ids,
            num_candidates=self.selector.refresh_topk,
        )
        refreshed_ids = [item[0] for item in refreshed_matches]
        refreshed_viewpoints = [
            backend.viewpoints[keyframe_id]
            for keyframe_id in refreshed_ids
        ]

        window_context = self.selector.compute_window_context(
            current_viewpoint,
            window_viewpoints,
            current_render["render"].detach(),
            current_render["depth"].detach(),
        )
        prefiltered, evaluations = self.selector.prefilter_candidates(
            current_viewpoint,
            refreshed_viewpoints,
            window_context,
        )
        return {
            "voxel_top_ids": voxel_top_ids,
            "refreshed_ids": refreshed_ids,
            "prefiltered": prefiltered,
            "evaluations": evaluations,
            "window_context": window_context,
        }

    @staticmethod
    def _voxel_iou(backend, first_id, second_id):
        voxel_sets = backend.voxel_covisibility.keyframe_voxels
        first = voxel_sets.get(int(first_id), frozenset())
        second = voxel_sets.get(int(second_id), frozenset())
        union = len(first | second)
        if union == 0:
            return 0.0
        return len(first & second) / union

    def _greedy_topk(
        self,
        backend,
        diagnostics,
        topk,
        redundancy_lambda,
    ):
        eligible = [item for item in diagnostics if item["passed"]]
        selected = []
        topk = max(0, int(topk))
        redundancy_lambda = max(0.0, float(redundancy_lambda))
        max_score = max(
            (float(item["score"]) for item in eligible),
            default=0.0,
        )

        while eligible and len(selected) < topk:
            best = None
            for item in eligible:
                redundancy = max(
                    (
                        self._voxel_iou(
                            backend,
                            item["keyframe_id"],
                            chosen["keyframe_id"],
                        )
                        for chosen in selected
                    ),
                    default=0.0,
                )
                normalized_score = (
                    float(item["score"]) / max_score
                    if max_score > 0.0
                    else 0.0
                )
                greedy_score = (
                    normalized_score
                    - redundancy_lambda * redundancy
                )
                candidate_key = (
                    greedy_score,
                    float(item["score"]),
                    -int(item["keyframe_id"]),
                )
                if best is None or candidate_key > best[0]:
                    best = (candidate_key, item, redundancy, greedy_score)

            _, chosen, redundancy, greedy_score = best
            chosen["selection_redundancy_iou"] = redundancy
            chosen["greedy_selection_score"] = greedy_score
            selected.append(chosen)
            eligible = [
                item
                for item in eligible
                if item["keyframe_id"] != chosen["keyframe_id"]
            ]
        return selected

    def select_topk_by_gradient_utility(
        self,
        backend,
        window_ids,
        current_render,
        window_gradients,
        topk=1,
        redundancy_lambda=0.0,
    ):
        """Probe Top-4 and greedily return up to ``topk`` candidates."""
        prepared = self.prepare_candidates(
            backend,
            window_ids,
            current_render,
        )
        probe_parameters = self.probe_parameters(backend.gaussians)
        diagnostics = []

        for prefilter_rank, evaluation in enumerate(
            prepared["prefiltered"],
            start=1,
        ):
            support = float(evaluation["support"])
            reliability = float(evaluation["reliability"])
            alignment = float("-inf")
            gradient_dot = 0.0
            window_gradient_norm = 0.0
            candidate_gradient_norm = 0.0
            score = 0.0
            weight = 0.0
            passed = False

            # G/R define the refreshed Top-4 only. Every prefiltered
            # candidate is probed; final admission is determined solely by a
            # finite, strictly positive Mapping gradient dot product.
            candidate_render = render(
                evaluation["viewpoint"],
                backend.gaussians,
                backend.background,
            )
            candidate_loss = backend.mapping_view_loss(
                candidate_render,
                evaluation["viewpoint"],
            )
            candidate_gradients = torch.autograd.grad(
                candidate_loss,
                probe_parameters,
                retain_graph=False,
                create_graph=False,
                allow_unused=False,
            )
            gradient_statistics = (
                self.selector.gradient_statistics(
                    window_gradients, candidate_gradients
                )
            )
            alignment = float(gradient_statistics["alignment"])
            gradient_dot = float(gradient_statistics["dot"])
            window_gradient_norm = float(
                gradient_statistics["window_norm"]
            )
            candidate_gradient_norm = float(
                gradient_statistics["candidate_norm"]
            )
            finite_statistics = all(
                math.isfinite(value)
                for value in (
                    alignment,
                    gradient_dot,
                    window_gradient_norm,
                    candidate_gradient_norm,
                )
            )
            score = (
                max(0.0, gradient_dot)
                if finite_statistics
                else 0.0
            )
            passed = finite_statistics and gradient_dot > 0.0
            if passed:
                weight = self.selector.auxiliary_weight(
                    reliability,
                    alignment,
                )
            del candidate_gradients
            del candidate_loss
            del candidate_render

            item = {
                "keyframe_id": evaluation["keyframe_id"],
                "prefilter_rank": prefilter_rank,
                "viewpoint": evaluation["viewpoint"],
                "soft_mask": evaluation["soft_mask"],
                "support": support,
                "reliability": reliability,
                "alignment": alignment,
                "gradient_dot": gradient_dot,
                "window_gradient_norm": window_gradient_norm,
                "candidate_gradient_norm": candidate_gradient_norm,
                "score": score,
                "weight": weight,
                "passed": passed,
            }
            diagnostics.append(item)
        diagnostics.sort(
            key=lambda item: (
                -item["score"],
                item["keyframe_id"],
            )
        )
        selected = self._greedy_topk(
            backend,
            diagnostics,
            topk,
            redundancy_lambda,
        )
        return selected, diagnostics, prepared

    def select_by_gradient_utility(
        self,
        backend,
        window_ids,
        current_render,
        window_gradients,
    ):
        """Compatibility wrapper returning the single best candidate."""
        selected, diagnostics, prepared = (
            self.select_topk_by_gradient_utility(
                backend,
                window_ids,
                current_render,
                window_gradients,
                topk=1,
            )
        )
        best = selected[0] if selected else None
        return best, diagnostics, prepared
