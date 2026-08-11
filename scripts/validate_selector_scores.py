"""Replay ablation for uncertainty, residual, and novelty frame scores.

The experiment uses the same Gaussian snapshot and fixed single-frame budget
for every selector.  It evaluates history Top-K candidates selected by:

* the current RT-GuIDE uncertainty utility;
* online RGB-D reconstruction residual;
* a z-normalized combination of uncertainty, residual, and viewpoint novelty.

GT depth is used only for held-out evaluation, never for score construction.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.validate_rtguide_utility import (  # noqa: E402
    _evaluate,
    _fit_alignment,
    _load_gt_poses,
)


def zscore(values: Iterable[float]) -> list[float]:
    """Return deterministic population z-scores, using zero for constants."""

    import numpy as np

    values = [float(item) for item in values]
    if not values:
        return []
    mean = float(np.mean(values))
    std = float(np.std(values))
    if not math.isfinite(std) or std <= 1e-12:
        return [0.0] * len(values)
    return [(item - mean) / std for item in values]


def rank_score_records(records: list[dict[str, Any]], score_key: str) -> list[dict[str, Any]]:
    """Sort records by a score and assign a one-based rank."""

    ranked = sorted(
        records,
        key=lambda item: (-float(item[score_key]), int(item["frame_id"])),
    )
    for rank, item in enumerate(ranked, start=1):
        item["rank"] = rank
    return ranked


def choose_disjoint_random(
    candidate_ids: list[int], top_ids: list[int], count: int, seed: int
) -> list[int] | None:
    """Sample a random control without overlapping the selected Top-K."""

    pool = [int(item) for item in candidate_ids if int(item) not in set(top_ids)]
    if len(pool) < int(count):
        return None
    return random.Random(int(seed)).sample(pool, int(count))


def _rank_uncertainty(backend, candidate_ids: list[int], config) -> list[dict[str, Any]]:
    from rtguide_selector import rank_history_candidates

    uncertainty = getattr(backend.gaussians, "gaussian_uncertainty", None)
    valid = getattr(backend.gaussians, "uncertainty_valid", None)
    if uncertainty is None or valid is None:
        return []
    training = config["Training"]
    ranked = rank_history_candidates(
        backend.gaussians.get_xyz.detach(),
        uncertainty,
        valid,
        backend.viewpoints,
        candidate_ids,
        pool_size=len(candidate_ids),
        alpha=float(training.get("rtguide_alpha", 0.5)),
        lambda_low=float(training.get("rtguide_lambda_low", 1.0)),
        min_valid=int(training.get("rtguide_min_valid_gaussians", 32)),
    )
    return [
        {
            "frame_id": int(item.frame_id),
            "uncertainty_raw": float(item.score),
            "n_high": int(item.n_high),
            "n_low": int(item.n_low),
            "n_visible": int(item.n_visible),
        }
        for item in ranked
    ]


def _frame_residual_and_novelty(backend, candidate_ids: list[int], current_window: list[int]):
    import torch
    from gaussian.renderer import render

    local_centers = [
        backend.viewpoints[int(frame_id)].camera_center.detach()
        for frame_id in current_window
        if int(frame_id) in backend.viewpoints
    ]
    local_centers = torch.stack(local_centers) if local_centers else None
    records = []
    with torch.no_grad():
        for frame_id in candidate_ids:
            viewpoint = backend.viewpoints[int(frame_id)]
            rendered = render(viewpoint, backend.gaussians, backend.background)
            rendered_image = rendered["render"]
            reference_image = viewpoint.original_image.to(
                device=rendered_image.device,
                dtype=rendered_image.dtype,
            )
            rgb_residual = float(
                (rendered_image - reference_image).abs().mean().item()
            )
            predicted_depth = rendered["depth"].squeeze()
            observed_depth = viewpoint.depth.to(
                device=predicted_depth.device,
                dtype=predicted_depth.dtype,
            )
            valid = (
                torch.isfinite(predicted_depth)
                & torch.isfinite(observed_depth)
                & (observed_depth > 1e-6)
                & (predicted_depth > 1e-6)
            )
            if bool(valid.any()):
                depth_residual = float(
                    (
                        (predicted_depth[valid] - observed_depth[valid]).abs()
                        / observed_depth[valid].abs().clamp_min(1e-6)
                    )
                    .mean()
                    .item()
                )
            else:
                depth_residual = 1.0
            if local_centers is None:
                novelty = 0.0
            else:
                novelty = float(
                    torch.linalg.vector_norm(
                        local_centers - viewpoint.camera_center.detach(), dim=1
                    )
                    .min()
                    .item()
                )
            records.append({
                "frame_id": int(frame_id),
                "rgb_residual": rgb_residual,
                "depth_residual": depth_residual,
                "residual_raw": rgb_residual + depth_residual,
                "viewpoint_novelty": novelty,
            })
    return records


def build_selector_rankings(backend, candidate_ids: list[int], current_window: list[int], config):
    """Build uncertainty, residual, and combined rankings on one snapshot."""

    uncertainty = _rank_uncertainty(backend, candidate_ids, config)
    if len(uncertainty) != len(candidate_ids):
        return {}
    residual = _frame_residual_and_novelty(backend, candidate_ids, current_window)
    residual_by_id = {item["frame_id"]: item for item in residual}
    records = []
    for item in uncertainty:
        records.append({**item, **residual_by_id[item["frame_id"]]})
    uncertainty_z = zscore([item["uncertainty_raw"] for item in records])
    residual_z = zscore([item["residual_raw"] for item in records])
    novelty_z = zscore([item["viewpoint_novelty"] for item in records])
    for index, item in enumerate(records):
        item["uncertainty_z"] = uncertainty_z[index]
        item["residual_z"] = residual_z[index]
        item["novelty_z"] = novelty_z[index]
        item["combined_score"] = uncertainty_z[index] + residual_z[index] + novelty_z[index]
    rankings = {
        "uncertainty": rank_score_records([dict(item) for item in records], "uncertainty_raw"),
        "residual": rank_score_records([dict(item) for item in records], "residual_raw"),
        "combined": rank_score_records([dict(item) for item in records], "combined_score"),
    }
    return rankings


def run_scene(args):
    import numpy as np
    import torch
    from scipy.stats import spearmanr

    from hislam2.mapping_replay import ReplayReader, restore_rng_state, select_temporal_bin_centers
    backend_root = str(PROJECT_ROOT / "hislam2")
    if backend_root not in sys.path:
        sys.path.insert(0, backend_root)
    from util.utils import load_config

    from gs_backend import GSBackEnd

    image_paths = sorted(path for path in Path(args.imagedir).iterdir() if path.is_file())
    depth_paths = sorted(path for path in Path(args.gtdepthdir).iterdir() if path.is_file())
    if len(image_paths) != len(depth_paths):
        raise RuntimeError("RGB and GT-depth frame counts differ")
    gt_pose_file = args.gt_pose_file or str(Path(args.imagedir).parent / "traj_tum.txt")
    gt_poses = _load_gt_poses(gt_pose_file)
    reader = ReplayReader(args.replay_root)
    accepted_ids = sorted({
        int(timestamp)
        for record in reader.iter_event_records()
        for timestamp in record["frame_timestamps"]
    })
    if not accepted_ids:
        raise RuntimeError("replay contains no accepted keyframes")

    config = load_config(args.config)
    training = config["Training"]
    training["rtguide_selection"] = True
    training["rtguide_start_ratio"] = 2.0
    training["rtguide_total_keyframes"] = len(accepted_ids)
    training["rtguide_include_current_window"] = False
    training["rtguide_fixed_top_k"] = 0
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    backend = GSBackEnd(config, str(output), use_gui=False, replay_reader=reader)

    targets = {
        int(percent): int(math.ceil(percent / 100.0 * len(accepted_ids)))
        for percent in args.checkpoint_percentages
    }
    checkpoints = {}
    checkpoint_states = []
    for packet in reader.iter_events():
        restore_rng_state(packet["rng_state"])
        backend.process_track_data(packet)
        for percent, target in targets.items():
            if percent in checkpoints or len(backend.viewpoints) < target:
                continue
            current = [int(item) for item in backend.current_window]
            history = [
                int(item) for item in backend.viewpoints if int(item) not in set(current)
            ]
            if len(history) < args.top_k:
                continue
            snapshot = backend.capture_snapshot()
            newest = max(int(item) for item in backend.viewpoints)
            heldout = select_temporal_bin_centers(
                [
                    frame_id
                    for frame_id in range(min(len(image_paths), newest + 1))
                    if frame_id not in backend.viewpoints
                ],
                int(args.heldout_count),
            )
            if len(heldout) < 16:
                continue
            alignment = _fit_alignment(backend, gt_poses)
            checkpoints[percent] = {
                "snapshot": snapshot,
                "current_window": current,
                "history": history,
                "heldout": heldout,
                "alignment": alignment,
                "event_id": int(packet["event_id"]),
                "newest_timestamp": newest,
            }
            uncertainty = getattr(backend.gaussians, "gaussian_uncertainty", None)
            valid = getattr(backend.gaussians, "uncertainty_valid", None)
            valid_count = int(valid.bool().sum().item()) if valid is not None else 0
            checkpoint_states.append({
                "checkpoint": int(percent),
                "event_id": int(packet["event_id"]),
                "viewpoint_count": len(backend.viewpoints),
                "current_window_count": len(current),
                "history_count": len(history),
                "num_gaussians": int(backend.gaussians.get_xyz.shape[0]),
                "num_valid_uncertainty": valid_count,
                "uncertainty_mean": float(uncertainty[valid.bool()].mean().item())
                if uncertainty is not None and valid is not None and valid_count else float("nan"),
                "uncertainty_std": float(uncertainty[valid.bool()].std(unbiased=False).item())
                if uncertainty is not None and valid is not None and valid_count else float("nan"),
            })
    if set(checkpoints) != set(targets):
        raise RuntimeError(f"missing checkpoints: expected {sorted(targets)}, got {sorted(checkpoints)}")

    rows = []
    for percent in sorted(checkpoints):
        checkpoint = checkpoints[percent]
        backend.restore_snapshot(checkpoint["snapshot"])
        before = _evaluate(
            backend,
            checkpoint["heldout"],
            checkpoint["alignment"],
            image_paths,
            depth_paths,
            gt_poses,
        )
        rankings = build_selector_rankings(
            backend, checkpoint["history"], checkpoint["current_window"], config
        )
        if not rankings:
            raise RuntimeError(f"uncertainty/residual scores invalid at checkpoint {percent}")
        for selector, ranked in rankings.items():
            top = ranked[: int(args.top_k)]
            top_ids = [int(item["frame_id"]) for item in top]
            random_ids = choose_disjoint_random(
                checkpoint["history"], top_ids, int(args.top_k),
                seed=args.seed + percent * 1009 + list(rankings).index(selector) * 100003,
            )
            candidates = [("top", item) for item in top]
            if random_ids is not None:
                by_id = {int(item["frame_id"]): item for item in ranked}
                candidates.extend(("random", by_id[frame_id]) for frame_id in random_ids)
            for tier, candidate in candidates:
                frame_id = int(candidate["frame_id"])
                backend.restore_snapshot(checkpoint["snapshot"])
                audit: dict[str, Any] = {}
                started = time.perf_counter()
                result = backend.map_views([frame_id], int(args.optimizer_steps), audit=audit)
                expected = {
                    "frame_renders": int(args.optimizer_steps),
                    "backward_passes": int(args.optimizer_steps),
                    "optimizer_steps": int(args.optimizer_steps),
                }
                observed = {
                    key: int(audit.get(key, result.get(key, 0))) for key in expected
                }
                if observed != expected:
                    raise RuntimeError(f"single-frame budget mismatch: {expected} != {observed}")
                after = _evaluate(
                    backend,
                    checkpoint["heldout"],
                    checkpoint["alignment"],
                    image_paths,
                    depth_paths,
                    gt_poses,
                )
                rows.append({
                    "checkpoint": int(percent),
                    "event_id": checkpoint["event_id"],
                    "selector": selector,
                    "tier": tier,
                    "frame_id": frame_id,
                    "rank": int(candidate["rank"]),
                    "uncertainty_raw": candidate["uncertainty_raw"],
                    "residual_raw": candidate["residual_raw"],
                    "combined_score": candidate["combined_score"],
                    "rgb_residual": candidate["rgb_residual"],
                    "depth_residual": candidate["depth_residual"],
                    "viewpoint_novelty": candidate["viewpoint_novelty"],
                    "e_geo_before": before["e_geo"],
                    "e_geo_after": after["e_geo"],
                    "geometry_gain": before["e_geo"] - after["e_geo"],
                    "depth_mae_gain": before["depth_mae"] - after["depth_mae"],
                    "psnr_gain": after["psnr"] - before["psnr"],
                    "ssim_gain": after["ssim"] - before["ssim"],
                    "frame_age": checkpoint["newest_timestamp"] - frame_id,
                    "update_time_seconds": time.perf_counter() - started,
                    **observed,
                })

    if not rows:
        raise RuntimeError("no score validation rows were generated")
    with (output / "selector_score_validation.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    correlation = {}
    for selector in ("uncertainty", "residual", "combined"):
        selected = [row for row in rows if row["selector"] == selector]
        top = [row for row in selected if row["tier"] == "top"]
        random_rows = [row for row in selected if row["tier"] == "random"]
        summary.append({
            "selector": selector,
            "top_count": len(top),
            "random_count": len(random_rows),
            "top_mean_geometry_gain": float(np.mean([row["geometry_gain"] for row in top])),
            "random_mean_geometry_gain": float(np.mean([row["geometry_gain"] for row in random_rows]))
            if random_rows else float("nan"),
            "top_mean_psnr_gain": float(np.mean([row["psnr_gain"] for row in top])),
            "random_mean_psnr_gain": float(np.mean([row["psnr_gain"] for row in random_rows]))
            if random_rows else float("nan"),
            "top_median_geometry_gain": float(np.median([row["geometry_gain"] for row in top])),
        })
        correlation[f"{selector}_score_geometry_spearman"] = float(
            spearmanr(
                [row["combined_score"] if selector == "combined" else row["residual_raw"] if selector == "residual" else row["uncertainty_raw"] for row in selected],
                [row["geometry_gain"] for row in selected],
            ).statistic
        )
        correlation[f"{selector}_score_psnr_spearman"] = float(
            spearmanr(
                [row["combined_score"] if selector == "combined" else row["residual_raw"] if selector == "residual" else row["uncertainty_raw"] for row in selected],
                [row["psnr_gain"] for row in selected],
            ).statistic
        )
    with (output / "selector_score_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (output / "selector_score_correlation.json").write_text(
        json.dumps(correlation, indent=2), encoding="utf-8"
    )
    checkpoint_states_path = output / "checkpoint_state.csv"
    with checkpoint_states_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(checkpoint_states[0]))
        writer.writeheader()
        writer.writerows(checkpoint_states)
    manifest = {
        "replay_root": str(Path(args.replay_root).resolve()),
        "checkpoints": sorted(checkpoints),
        "top_k": int(args.top_k),
        "optimizer_steps": int(args.optimizer_steps),
        "heldout_count": int(args.heldout_count),
        "row_count": len(rows),
        "random_disjoint": True,
        "selectors": ["uncertainty", "residual", "combined"],
        "correlation": correlation,
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def parse_args():
    parser = argparse.ArgumentParser(description="Validate selector scores against single-frame gains")
    parser.add_argument("--replay-root", required=True)
    parser.add_argument("--imagedir", required=True)
    parser.add_argument("--gtdepthdir", required=True)
    parser.add_argument("--gt-pose-file", default=None)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--optimizer-steps", type=int, default=5)
    parser.add_argument("--heldout-count", type=int, default=32)
    parser.add_argument("--checkpoint-percentages", type=int, nargs="+", default=[20, 30, 40, 50, 60, 70, 80])
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    run_scene(parse_args())
