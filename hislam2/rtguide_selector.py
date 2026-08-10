"""Uncertainty-aware history keyframe selection for Gaussian mapping.

This module contains the geometry and sampling logic only.  It deliberately
does not know about HI-SLAM2's backend process, optimizer, or tracking code so
that the ranking and paired-sampling behavior can be tested on CPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import torch


@dataclass
class UncertaintySummary:
    high: torch.Tensor
    mid: torch.Tensor
    low: torch.Tensor
    effective_valid: torch.Tensor
    mean: float
    std: float
    threshold_high: float
    threshold_low: float
    num_valid: int
    num_high: int
    num_mid: int
    num_low: int
    num_unknown: int


@dataclass
class CandidateScore:
    frame_id: int
    score: float
    n_high: int
    n_low: int
    n_visible: int
    rank: int = 0


def sample_baseline_history(
    history_ids: Sequence[int], count: int = 2, allow_replacement: bool = False
) -> list[int]:
    """Sample history exactly as HI-SLAM2's original mapping path does."""

    history_ids = [int(item) for item in history_ids]
    permutation = torch.randperm(len(history_ids)).tolist()
    selected = [history_ids[index] for index in permutation[: int(count)]]
    if allow_replacement and history_ids:
        while len(selected) < int(count):
            index = int(torch.randint(len(history_ids), ()).item())
            selected.append(history_ids[index])
    return selected


def summarize_uncertainty(
    uncertainty: torch.Tensor,
    uncertainty_valid: torch.Tensor,
    alpha: float = 0.5,
    min_valid: int = 1,
) -> UncertaintySummary | None:
    """Classify valid Gaussian displacement magnitudes.

    Invalid/unknown values are excluded from the statistics and remain false
    in all three class masks.  A missing or constant valid population returns
    ``None`` so the caller can use the original random-history fallback.
    """

    if uncertainty.ndim != 1 or uncertainty_valid.ndim != 1:
        return None
    if uncertainty.shape != uncertainty_valid.shape:
        return None

    effective_valid = uncertainty_valid.bool() & torch.isfinite(uncertainty)
    values = uncertainty[effective_valid]
    if values.numel() < int(min_valid):
        return None

    mean = values.mean()
    std = values.std(unbiased=False)
    if not torch.isfinite(mean) or not torch.isfinite(std) or std <= 0:
        return None

    threshold_high = mean + float(alpha) * std
    threshold_low = mean - float(alpha) * std
    high = effective_valid & (uncertainty > threshold_high)
    low = effective_valid & (uncertainty < threshold_low)
    mid = effective_valid & ~(high | low)

    return UncertaintySummary(
        high=high,
        mid=mid,
        low=low,
        effective_valid=effective_valid,
        mean=float(mean.item()),
        std=float(std.item()),
        threshold_high=float(threshold_high.item()),
        threshold_low=float(threshold_low.item()),
        num_valid=int(effective_valid.sum().item()),
        num_high=int(high.sum().item()),
        num_mid=int(mid.sum().item()),
        num_low=int(low.sum().item()),
        num_unknown=int((~effective_valid).sum().item()),
    )


def _visible_mask(xyz: torch.Tensor, viewpoint) -> torch.Tensor:
    """Return strict pinhole visibility: positive depth and image bounds."""

    R = torch.as_tensor(viewpoint.R, device=xyz.device, dtype=xyz.dtype)
    T = torch.as_tensor(viewpoint.T, device=xyz.device, dtype=xyz.dtype)
    xyz_cam = xyz @ R.transpose(0, 1) + T
    z = xyz_cam[:, 2]
    safe_z = torch.where(z > 0, z, torch.ones_like(z))
    u = float(viewpoint.fx) * xyz_cam[:, 0] / safe_z + float(viewpoint.cx)
    v = float(viewpoint.fy) * xyz_cam[:, 1] / safe_z + float(viewpoint.cy)
    return (
        (z > 0)
        & (u >= 0)
        & (u < int(viewpoint.image_width))
        & (v >= 0)
        & (v < int(viewpoint.image_height))
    )


def rank_history_candidates(
    xyz: torch.Tensor,
    uncertainty: torch.Tensor,
    uncertainty_valid: torch.Tensor,
    viewpoints: Mapping[int, object],
    history_ids: Iterable[int],
    pool_size: int = 12,
    alpha: float = 0.5,
    lambda_low: float = 1.0,
    min_valid: int = 1,
) -> list[CandidateScore]:
    """Score and rank every historical candidate, returning the top pool."""

    summary = summarize_uncertainty(
        uncertainty, uncertainty_valid, alpha=alpha, min_valid=min_valid
    )
    if summary is None:
        return []

    candidates = []
    with torch.no_grad():
        for frame_id in history_ids:
            frame_id = int(frame_id)
            visible = _visible_mask(xyz, viewpoints[frame_id])
            visible_high = visible & summary.high
            visible_low = visible & summary.low
            n_high = int(visible_high.sum().item())
            n_low = int(visible_low.sum().item())
            candidates.append(
                CandidateScore(
                    frame_id=frame_id,
                    score=float(n_high - float(lambda_low) * n_low),
                    n_high=n_high,
                    n_low=n_low,
                    n_visible=int(visible.sum().item()),
                )
            )

    candidates.sort(key=lambda item: (-item.score, item.frame_id))
    for rank, candidate in enumerate(candidates[: int(pool_size)], start=1):
        candidate.rank = rank
    return candidates[: int(pool_size)]


def sample_paired_history(
    history_ids: Sequence[int], pool_ids: Sequence[int], count: int = 2
) -> tuple[list[int], list[int]]:
    """Sample baseline and pool-restricted pairs from one shared permutation."""

    history_ids = [int(item) for item in history_ids]
    if not history_ids or count <= 0:
        return [], []

    permutation = torch.randperm(len(history_ids)).tolist()
    baseline = [history_ids[index] for index in permutation[: int(count)]]
    pool = set(int(item) for item in pool_ids)
    selected = [
        history_ids[index]
        for index in permutation
        if history_ids[index] in pool
    ][: int(count)]
    if pool and selected:
        pool_candidates = [history_ids[index] for index in permutation if history_ids[index] in pool]
        while len(selected) < int(count):
            index = int(torch.randint(len(pool_candidates), ()).item())
            selected.append(pool_candidates[index])
    return baseline, selected


def uncertainty_stats_dict(summary: UncertaintySummary | None) -> dict[str, float | int]:
    """Convert summary values into JSON/CSV-friendly scalars."""

    if summary is None:
        return {
            "num_valid_uncertainty": 0,
            "uncertainty_mean": float("nan"),
            "uncertainty_std": float("nan"),
            "threshold_high": float("nan"),
            "threshold_low": float("nan"),
            "num_high": 0,
            "num_mid": 0,
            "num_low": 0,
            "num_unknown": 0,
        }
    return {
        "num_valid_uncertainty": summary.num_valid,
        "uncertainty_mean": summary.mean,
        "uncertainty_std": summary.std,
        "threshold_high": summary.threshold_high,
        "threshold_low": summary.threshold_low,
        "num_high": summary.num_high,
        "num_mid": summary.num_mid,
        "num_low": summary.num_low,
        "num_unknown": summary.num_unknown,
    }
