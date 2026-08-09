"""Offline metrics for the single-frame mapping Oracle."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def _valid_gt_mask(gt: np.ndarray) -> np.ndarray:
    return np.isfinite(gt) & (gt > 0)


def coverage_aware_depth_error(
    pred: np.ndarray,
    gt: np.ndarray,
    clip_distance: float = 0.5,
) -> float:
    """Compute clipped absolute depth error including missing predictions."""

    pred = np.asarray(pred, dtype=np.float32)
    gt = np.asarray(gt, dtype=np.float32)
    if pred.shape != gt.shape:
        raise ValueError(f"depth shapes differ: {pred.shape} != {gt.shape}")
    if not np.isfinite(clip_distance) or clip_distance <= 0:
        raise ValueError("clip_distance must be finite and positive")

    valid_gt = _valid_gt_mask(gt)
    if not np.any(valid_gt):
        raise ValueError("ground truth contains no valid depth")

    valid_pred = valid_gt & np.isfinite(pred) & (pred > 1e-6)
    errors = np.full(gt.shape, clip_distance, dtype=np.float32)
    errors[valid_pred] = np.minimum(
        np.abs(pred[valid_pred] - gt[valid_pred]), clip_distance
    )
    return float(errors[valid_gt].mean())


def depth_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    clip_distance: float = 0.5,
) -> dict[str, float]:
    """Return Oracle geometry error and overlap/coverage diagnostics."""

    pred = np.asarray(pred, dtype=np.float32)
    gt = np.asarray(gt, dtype=np.float32)
    valid_gt = _valid_gt_mask(gt)
    if not np.any(valid_gt):
        raise ValueError("ground truth contains no valid depth")
    valid_pred = valid_gt & np.isfinite(pred) & (pred > 1e-6)
    overlap_error = np.abs(pred[valid_pred] - gt[valid_pred])
    if overlap_error.size:
        depth_mae = float(overlap_error.mean())
        absrel = float((overlap_error / np.maximum(gt[valid_pred], 1e-6)).mean())
    else:
        depth_mae = float("nan")
        absrel = float("nan")
    return {
        "e_geo": coverage_aware_depth_error(pred, gt, clip_distance),
        "depth_mae": depth_mae,
        "absrel": absrel,
        "coverage": float(valid_pred.sum() / valid_gt.sum()),
    }


def sim3_from_camera_centers(
    estimated: np.ndarray,
    ground_truth: np.ndarray,
) -> np.ndarray:
    """Fit a map-to-GT similarity transform with Umeyama's method."""

    estimated = np.asarray(estimated, dtype=np.float64)
    ground_truth = np.asarray(ground_truth, dtype=np.float64)
    if estimated.shape != ground_truth.shape or estimated.ndim != 2 or estimated.shape[1] != 3:
        raise ValueError("camera centers must have matching shape (N, 3)")
    if estimated.shape[0] < 3:
        raise ValueError("at least three camera centers are required")

    x_mean = estimated.mean(axis=0)
    y_mean = ground_truth.mean(axis=0)
    x_centered = estimated - x_mean
    y_centered = ground_truth - y_mean
    covariance = (y_centered.T @ x_centered) / estimated.shape[0]
    u, singular_values, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        correction[-1, -1] = -1.0
    rotation = u @ correction @ vt
    variance = np.sum(x_centered * x_centered) / estimated.shape[0]
    if not np.isfinite(variance) or variance <= 1e-12:
        raise ValueError("estimated camera centers are degenerate")
    scale = float(np.sum(singular_values * np.diag(correction)) / variance)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("fitted Sim(3) scale is invalid")

    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = scale * rotation
    transform[:3, 3] = y_mean - scale * rotation @ x_mean
    return transform


def bootstrap_median_difference(
    current: Sequence[float],
    historical: Sequence[float],
    samples: int = 10000,
    seed: int = 0,
) -> dict[str, float]:
    """Compare group medians with deterministic independent bootstrap draws."""

    current = np.asarray(list(current), dtype=np.float64)
    historical = np.asarray(list(historical), dtype=np.float64)
    if current.size == 0 or historical.size == 0:
        raise ValueError("both groups must contain at least one gain")
    if samples <= 0:
        raise ValueError("samples must be positive")
    if not np.all(np.isfinite(current)) or not np.all(np.isfinite(historical)):
        raise ValueError("gain groups must be finite")

    rng = np.random.default_rng(seed)
    current_draws = rng.choice(current, size=(samples, current.size), replace=True)
    historical_draws = rng.choice(historical, size=(samples, historical.size), replace=True)
    differences = np.median(current_draws, axis=1) - np.median(historical_draws, axis=1)
    pairwise = current[:, None] - historical[None, :]
    effect = float((pairwise > 0).mean() + 0.5 * (pairwise == 0).mean())
    return {
        "median_current": float(np.median(current)),
        "median_historical": float(np.median(historical)),
        "median_difference": float(np.median(current) - np.median(historical)),
        "ci_low": float(np.percentile(differences, 2.5)),
        "ci_high": float(np.percentile(differences, 97.5)),
        "common_language_effect": effect,
    }


__all__ = [
    "coverage_aware_depth_error",
    "depth_metrics",
    "sim3_from_camera_centers",
    "bootstrap_median_difference",
]
