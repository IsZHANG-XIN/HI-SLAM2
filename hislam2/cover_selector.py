"""Sparse Gaussian projection and local-reference coverage for COVER."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from hislam2.rtguide_selector import UncertaintySummary


def resolve_history_selection_mode(training: Mapping[str, Any]) -> str:
    """Resolve the configured selector mode, preserving the RT-GuIDE flag."""

    mode = "rtguide" if bool(training.get("rtguide_selection", False)) else str(
        training.get("history_selection_mode", "random")
    ).lower()
    if mode not in {"random", "rtguide", "cover", "joint"}:
        raise ValueError(f"unknown history_selection_mode: {mode!r}")
    if not bool(training.get("cover_marginal", True)) and mode in {"cover", "joint"}:
        raise ValueError("cover_marginal must be enabled for cover or joint mode")
    return mode


def summarize_history_usage(
    selected_pairs: Sequence[Sequence[int]], candidate_count: int
) -> dict[str, int]:
    """Summarize selected history slots and reuse across a map event."""

    if int(candidate_count) < 0:
        raise ValueError("candidate_count must be non-negative")
    selected = [int(frame_id) for pair in selected_pairs for frame_id in pair]
    unique_count = len(set(selected))
    return {
        "selected_slots": len(selected),
        "unique_history_frames": unique_count,
        "history_reuse_count": len(selected) - unique_count,
    }


@dataclass
class FrameProjection:
    frame_id: int
    gaussian_indices: Tensor
    directions: Tensor
    num_gaussians: int


@dataclass
class CoverageCandidate:
    frame_id: int
    gaussian_indices: Tensor
    directions: Tensor
    rho: Tensor
    num_visible: int
    num_without_local_reference: int
    all_visible_gaussian_indices: Tensor | None = None


@dataclass
class FrameMarginalScore:
    frame_id: int
    cover_score: float
    rtguide_score: float
    joint_score: float
    mean_novelty: float
    num_visible: int
    num_without_local_reference: int
    num_joint_valid: int = 0


def normalize_rtguide_quality(
    uncertainty: Tensor, summary: UncertaintySummary, eps: float = 1e-12
) -> tuple[Tensor, Tensor]:
    """Normalize RT-GuIDE uncertainty for fixed use during one map event."""

    denominator = float(summary.threshold_high - summary.threshold_low)
    if not math.isfinite(denominator) or denominator <= eps:
        raise ValueError("invalid RT-GuIDE uncertainty thresholds")
    joint_valid = summary.effective_valid.clone()
    q_norm = torch.full_like(uncertainty, float("nan"))
    q_norm[joint_valid] = torch.clamp(
        (uncertainty[joint_valid] - summary.threshold_low) / (denominator + eps),
        0.0,
        1.0,
    )
    return q_norm, joint_valid


class CoverageMapState:
    """Mutable, map-start-only state for greedy COVER selection."""

    def __init__(
        self,
        candidates: Sequence[CoverageCandidate],
        *,
        q_norm: Tensor | None = None,
        joint_valid: Tensor | None = None,
        uncertainty_summary: UncertaintySummary | None = None,
        lambda_low: float = 1.0,
    ):
        self.candidates = [
            CoverageCandidate(
                frame_id=int(candidate.frame_id),
                gaussian_indices=candidate.gaussian_indices.clone(),
                directions=candidate.directions.clone(),
                rho=candidate.rho.clone(),
                num_visible=int(candidate.num_visible),
                num_without_local_reference=int(
                    candidate.num_without_local_reference
                ),
                all_visible_gaussian_indices=(
                    None
                    if candidate.all_visible_gaussian_indices is None
                    else candidate.all_visible_gaussian_indices.clone()
                ),
            )
            for candidate in candidates
        ]
        self._candidate_by_id = {candidate.frame_id: candidate for candidate in self.candidates}
        self.num_gaussians = max(
            (int(candidate.gaussian_indices.max().item()) + 1
             for candidate in self.candidates
             if candidate.gaussian_indices.numel()),
            default=0,
        )
        self.q_norm = None if q_norm is None else q_norm.clone()
        self.joint_valid = None if joint_valid is None else joint_valid.bool().clone()
        self.uncertainty_summary = uncertainty_summary
        self.lambda_low = float(lambda_low)
        self.scoring_time_seconds = 0.0

    def score(
        self, mode: str, exclude: set[int] | None = None
    ) -> list[FrameMarginalScore]:
        start_time = time.perf_counter()
        if mode not in {"cover", "joint"}:
            raise ValueError(f"unsupported COVER marginal mode: {mode!r}")
        excluded = set() if exclude is None else {int(frame_id) for frame_id in exclude}
        scores = []
        for candidate in self.candidates:
            if candidate.frame_id in excluded:
                continue
            novelty = (1.0 - candidate.rho.clamp(-1.0, 1.0)) * 0.5
            cover_score = (
                float(novelty.mean().item())
                if novelty.numel()
                else float("-inf")
            )
            rtguide_score = float("-inf")
            if self.uncertainty_summary is not None:
                summary = self.uncertainty_summary
                visible_indices = candidate.all_visible_gaussian_indices
                if visible_indices is None:
                    visible_indices = candidate.gaussian_indices
                indices = visible_indices.to(summary.high.device)
                n_high = int(summary.high[indices].sum().item())
                n_low = int(summary.low[indices].sum().item())
                rtguide_score = float(n_high - self.lambda_low * n_low)

            joint_score = float("-inf")
            num_joint_valid = 0
            if mode == "joint" and self.q_norm is not None and self.joint_valid is not None:
                indices = candidate.gaussian_indices.to(self.joint_valid.device)
                candidate_joint_valid = self.joint_valid[indices]
                num_joint_valid = int(candidate_joint_valid.sum().item())
                if num_joint_valid:
                    q_norm = self.q_norm[indices][candidate_joint_valid].to(
                        device=novelty.device, dtype=novelty.dtype
                    )
                    joint_novelty = novelty[candidate_joint_valid.to(novelty.device)]
                    joint_score = float((q_norm * joint_novelty).mean().item())
            scores.append(
                FrameMarginalScore(
                    frame_id=candidate.frame_id,
                    cover_score=cover_score,
                    rtguide_score=rtguide_score,
                    joint_score=joint_score,
                    mean_novelty=cover_score,
                    num_visible=candidate.num_visible,
                    num_without_local_reference=candidate.num_without_local_reference,
                    num_joint_valid=num_joint_valid,
                )
            )
        score_key = "joint_score" if mode == "joint" else "cover_score"
        scores.sort(key=lambda item: (-getattr(item, score_key), item.frame_id))
        self.scoring_time_seconds += time.perf_counter() - start_time
        return scores

    def update(self, frame_id: int) -> None:
        try:
            selected = self._candidate_by_id[int(frame_id)]
        except KeyError as exc:
            raise ValueError(f"unknown coverage frame: {frame_id}") from exc

        if selected.gaussian_indices.numel() == 0:
            return
        device = selected.gaussian_indices.device
        selected_visible = torch.zeros(self.num_gaussians, device=device, dtype=torch.bool)
        selected_directions = torch.zeros(
            (self.num_gaussians, selected.directions.shape[1]),
            device=selected.directions.device,
            dtype=selected.directions.dtype,
        )
        selected_visible[selected.gaussian_indices] = True
        selected_directions[selected.gaussian_indices] = selected.directions

        for candidate in self.candidates:
            overlap = selected_visible[candidate.gaussian_indices]
            if not overlap.any():
                continue
            indices = candidate.gaussian_indices[overlap]
            dot = (
                candidate.directions[overlap] * selected_directions[indices]
            ).sum(dim=1)
            candidate.rho[overlap] = torch.maximum(candidate.rho[overlap], dot)


def select_marginal_history_pair(
    state: CoverageMapState, mode: str
) -> list[FrameMarginalScore]:
    """Select and commit up to two sequentially rescored history frames."""

    first_scores = state.score(mode)
    if not first_scores:
        return []
    first = first_scores[0]
    state.update(first.frame_id)

    second_scores = state.score(mode, exclude={first.frame_id})
    if not second_scores:
        return [first]
    second = second_scores[0]
    state.update(second.frame_id)
    return [first, second]


def project_gaussian_centers(
    xyz: Tensor, viewpoint: object, frame_id: int
) -> FrameProjection:
    """Project Gaussian centers and retain only strictly visible centers."""

    R = torch.as_tensor(viewpoint.R, device=xyz.device, dtype=xyz.dtype)
    T = torch.as_tensor(viewpoint.T, device=xyz.device, dtype=xyz.dtype)
    xyz_cam = xyz @ R.transpose(0, 1) + T
    z = xyz_cam[:, 2]
    safe_z = torch.where(z > 0, z, torch.ones_like(z))
    u = float(viewpoint.fx) * xyz_cam[:, 0] / safe_z + float(viewpoint.cx)
    v = float(viewpoint.fy) * xyz_cam[:, 1] / safe_z + float(viewpoint.cy)
    visible = (
        (z > 0)
        & (u >= 0)
        & (u < int(viewpoint.image_width))
        & (v >= 0)
        & (v < int(viewpoint.image_height))
    )

    camera_center = torch.as_tensor(
        viewpoint.camera_center, device=xyz.device, dtype=xyz.dtype
    )
    directions = F.normalize(camera_center - xyz[visible], dim=1, eps=1e-12)
    return FrameProjection(
        frame_id=int(frame_id),
        gaussian_indices=torch.nonzero(visible, as_tuple=False).flatten(),
        directions=directions,
        num_gaussians=int(xyz.shape[0]),
    )


def compute_view_directions(
    xyz: Tensor, viewpoints: Mapping[int, object], frame_ids: Sequence[int]
) -> dict[int, FrameProjection]:
    """Build sparse projections for the requested frames."""

    return {
        int(frame_id): project_gaussian_centers(xyz, viewpoints[frame_id], frame_id)
        for frame_id in frame_ids
    }


def build_local_coverage(
    num_gaussians: int,
    local: Sequence[FrameProjection],
    history: Sequence[FrameProjection],
) -> list[CoverageCandidate]:
    """Initialize local references and score each history frame's coverage."""

    if local:
        reference = local[0].directions
    elif history:
        reference = history[0].directions
    else:
        return []

    device = reference.device
    dtype = reference.dtype
    local_directions = torch.zeros(
        (int(num_gaussians), len(local), 3), device=device, dtype=dtype
    )
    local_reference = torch.zeros(
        (int(num_gaussians), len(local)), device=device, dtype=torch.bool
    )
    for local_slot, projection in enumerate(local):
        indices = projection.gaussian_indices.to(device=device, dtype=torch.long)
        local_directions[indices, local_slot] = projection.directions.to(
            device=device, dtype=dtype
        )
        local_reference[indices, local_slot] = True

    candidates = []
    for projection in history:
        indices = projection.gaussian_indices.to(device=device, dtype=torch.long)
        directions = projection.directions.to(device=device, dtype=dtype)
        has_reference = local_reference[indices].any(dim=1)
        selected_indices = indices[has_reference]
        selected_directions = directions[has_reference]
        num_visible = int(indices.numel())
        num_without_reference = int((~has_reference).sum().item())

        if selected_indices.numel():
            local_dirs = local_directions[selected_indices]
            local_mask = local_reference[selected_indices]
            dots = torch.einsum("mi,mli->ml", selected_directions, local_dirs)
            rho = torch.where(local_mask, dots, torch.full_like(dots, -torch.inf)).max(
                dim=1
            ).values
        else:
            rho = torch.empty((0,), device=device, dtype=dtype)

        candidates.append(
            CoverageCandidate(
                frame_id=int(projection.frame_id),
                gaussian_indices=selected_indices,
                directions=selected_directions,
                rho=rho,
                num_visible=num_visible,
                num_without_local_reference=num_without_reference,
                all_visible_gaussian_indices=indices,
            )
        )
    return candidates
