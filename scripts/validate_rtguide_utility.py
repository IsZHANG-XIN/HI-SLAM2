"""Validate RT-GuIDE utility against equal-budget single-frame gains.

The script replays one fixed tracking replay with RT-GuIDE enabled, captures
the same Gaussian state used to score candidates at selected checkpoints, and
then evaluates top-score, bottom-score, and seeded-random historical frames
from isolated five-step mapping branches.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def select_validation_candidates(
    ranked: Iterable[Any],
    top_k: int,
    bottom_k: int,
    random_k: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Select disjoint top/bottom tiers plus a seeded all-history random tier."""

    ranked = list(ranked)
    if not ranked:
        return []
    top = ranked[: max(0, int(top_k))]
    bottom = ranked[-max(0, int(bottom_k)) :] if bottom_k > 0 else []
    top_ids = {int(item.frame_id) for item in top}
    bottom = [item for item in bottom if int(item.frame_id) not in top_ids]
    reserved = top_ids | {int(item.frame_id) for item in bottom}

    rng = random.Random(int(seed))
    random_pool = [item for item in ranked if int(item.frame_id) not in reserved]
    if len(random_pool) < int(random_k):
        random_pool = ranked
    random_items = rng.sample(random_pool, min(max(0, int(random_k)), len(random_pool)))

    rows = []
    rank_lookup = {int(item.frame_id): index + 1 for index, item in enumerate(ranked)}
    for tier, items in (("top", top), ("bottom", bottom), ("random", random_items)):
        for item in items:
            rows.append({
                "tier": tier,
                "frame_id": int(item.frame_id),
                "score": float(item.score),
                "score_rank": int(getattr(item, "rank", rank_lookup[int(item.frame_id)])),
                "n_high": int(getattr(item, "n_high", 0)),
                "n_low": int(getattr(item, "n_low", 0)),
                "n_visible": int(getattr(item, "n_visible", 0)),
            })
    return rows


def _load_gt_poses(path: str):
    import numpy as np
    from scipy.spatial.transform import Rotation

    rows = np.atleast_2d(np.loadtxt(path))
    poses = {}
    for row in rows:
        frame_id = int(round(float(row[0])))
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = Rotation.from_quat(row[4:8]).as_matrix()
        pose[:3, 3] = row[1:4]
        poses[frame_id] = pose
    return poses


def _load_rgb(path: Path, height: int, width: int):
    import cv2
    import torch

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"cannot read RGB frame: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(image).permute(2, 0, 1).float() / 255.0


def _load_depth(path: Path, height: int, width: int):
    import cv2
    import numpy as np

    depth = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH)
    if depth is None:
        raise RuntimeError(f"cannot read GT depth frame: {path}")
    depth = depth.astype(np.float32) / 6553.5
    return cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST)


def _fit_alignment(backend, gt_poses):
    import numpy as np
    from hislam2.oracle_eval import sim3_from_camera_centers

    estimated, ground_truth = [], []
    for timestamp, viewpoint in backend.viewpoints.items():
        timestamp = int(timestamp)
        if timestamp not in gt_poses:
            continue
        estimated.append(viewpoint.camera_center.detach().cpu().numpy())
        ground_truth.append(gt_poses[timestamp][:3, 3])
    if len(estimated) < 3:
        raise RuntimeError("checkpoint has fewer than three GT-aligned viewpoints")
    return sim3_from_camera_centers(np.stack(estimated), np.stack(ground_truth))


def _evaluate(backend, heldout_ids, alignment, image_paths, depth_paths, gt_poses):
    import numpy as np
    import torch

    from gaussian.renderer import render
    from gaussian.utils.camera_utils import Camera
    from gaussian.utils.loss_utils import psnr, ssim
    from hislam2.oracle_eval import depth_metrics

    reference = next(iter(backend.viewpoints.values()))
    height, width = int(reference.image_height), int(reference.image_width)
    scaled_rotation = alignment[:3, :3]
    scale = float(np.linalg.norm(scaled_rotation[:, 0]))
    rotation = scaled_rotation / scale
    translation = alignment[:3, 3]
    pred_depths, gt_depths, psnr_values, ssim_values = [], [], [], []

    with torch.no_grad():
        for frame_id in heldout_ids:
            frame_id = int(frame_id)
            gt_c2w = gt_poses[frame_id]
            map_c2w = np.eye(4, dtype=np.float64)
            map_c2w[:3, :3] = rotation.T @ gt_c2w[:3, :3]
            map_c2w[:3, 3] = rotation.T @ (gt_c2w[:3, 3] - translation) / scale
            map_w2c = np.linalg.inv(map_c2w)
            color = _load_rgb(image_paths[frame_id], height, width)
            camera = Camera.init_from_tracking(
                color,
                None,
                None,
                torch.from_numpy(map_w2c).float().cuda(),
                frame_id,
                backend.projection_matrix,
                backend.K,
                frame_id,
            )
            rendered = render(camera, backend.gaussians, backend.background)
            pred_image = rendered["render"].clamp(0.0, 1.0)
            pred_depths.append(rendered["depth"].squeeze().detach().cpu().numpy() * scale)
            gt_depths.append(_load_depth(depth_paths[frame_id], height, width))
            gt_image = color.cuda()
            psnr_values.append(float(psnr(pred_image[None], gt_image[None]).item()))
            ssim_values.append(float(ssim(pred_image[None], gt_image[None]).item()))

    metrics = depth_metrics(np.stack(pred_depths), np.stack(gt_depths))
    metrics["psnr"] = float(np.mean(psnr_values))
    metrics["ssim"] = float(np.mean(ssim_values))
    return metrics


def _rank_backend_history(backend, config):
    from rtguide_selector import rank_history_candidates

    current = {int(item) for item in backend.current_window}
    history_ids = [int(item) for item in backend.viewpoints if int(item) not in current]
    uncertainty = getattr(backend.gaussians, "gaussian_uncertainty", None)
    valid = getattr(backend.gaussians, "uncertainty_valid", None)
    if not history_ids or uncertainty is None or valid is None:
        return []
    training = config["Training"]
    return rank_history_candidates(
        backend.gaussians.get_xyz.detach(),
        uncertainty,
        valid,
        backend.viewpoints,
        history_ids,
        pool_size=len(history_ids),
        alpha=float(training.get("rtguide_alpha", 0.5)),
        lambda_low=float(training.get("rtguide_lambda_low", 1.0)),
        min_valid=int(training.get("rtguide_min_valid_gaussians", 32)),
    )


def run_scene(args):
    import numpy as np
    import torch

    backend_root = str(PROJECT_ROOT / "hislam2")
    if backend_root not in sys.path:
        sys.path.insert(0, backend_root)
    from gs_backend import GSBackEnd
    from mapping_replay import ReplayReader, restore_rng_state, select_temporal_bin_centers
    from util.utils import load_config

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
    config["Training"]["rtguide_selection"] = True
    config["Training"]["rtguide_history_pool_size"] = int(args.pool_size)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    backend = GSBackEnd(config, str(output), use_gui=False, replay_reader=reader)

    targets = {
        int(percent): int(math.ceil(percent / 100.0 * len(accepted_ids)))
        for percent in args.checkpoints
    }
    checkpoints = {}
    for packet in reader.iter_events():
        restore_rng_state(packet["rng_state"])
        backend.process_track_data(packet)
        for percent, target in targets.items():
            if percent in checkpoints or len(backend.viewpoints) < target:
                continue
            snapshot = backend.capture_snapshot()
            backend.restore_snapshot(snapshot)
            ranked = _rank_backend_history(backend, config)
            if not ranked:
                continue
            newest = max(int(item) for item in backend.viewpoints)
            prefix = [
                frame_id
                for frame_id in range(min(len(image_paths), newest + 1))
                if frame_id not in backend.viewpoints
            ]
            heldout = select_temporal_bin_centers(prefix, int(args.heldout_count))
            if len(heldout) < 8:
                continue
            alignment = _fit_alignment(backend, gt_poses)
            checkpoints[percent] = {
                "snapshot": snapshot,
                "ranked": ranked,
                "heldout": heldout,
                "alignment": alignment,
                "event_id": int(packet["event_id"]),
                "viewpoint_count": len(backend.viewpoints),
                "newest_timestamp": newest,
            }

    rows = []
    for percent in sorted(checkpoints):
        checkpoint = checkpoints[percent]
        snapshot = checkpoint["snapshot"]
        backend.restore_snapshot(snapshot)
        before = _evaluate(
            backend,
            checkpoint["heldout"],
            checkpoint["alignment"],
            image_paths,
            depth_paths,
            gt_poses,
        )
        selected = select_validation_candidates(
            checkpoint["ranked"],
            args.top_k,
            args.bottom_k,
            args.random_k,
            seed=args.seed + percent,
        )
        rank_lookup = {int(item.frame_id): item for item in checkpoint["ranked"]}
        for item in selected:
            candidate_id = int(item["frame_id"])
            backend.restore_snapshot(snapshot)
            started = time.perf_counter()
            audit = {}
            result = backend.map_views([candidate_id], int(args.optimizer_steps), audit=audit)
            expected = int(args.optimizer_steps)
            if int(audit.get("optimizer_steps", result.get("optimizer_steps", 0))) != expected:
                raise RuntimeError("single-frame optimizer budget mismatch")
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
                "viewpoint_count": checkpoint["viewpoint_count"],
                "tier": item["tier"],
                "frame_id": candidate_id,
                "score": item["score"],
                "score_rank": item["score_rank"],
                "n_high": item["n_high"],
                "n_low": item["n_low"],
                "n_visible": item["n_visible"],
                "frame_age": int(checkpoint["newest_timestamp"]) - candidate_id,
                "e_geo_before": before["e_geo"],
                "e_geo_after": after["e_geo"],
                "geometry_gain": before["e_geo"] - after["e_geo"],
                "psnr_before": before["psnr"],
                "psnr_after": after["psnr"],
                "psnr_gain": after["psnr"] - before["psnr"],
                "ssim_before": before["ssim"],
                "ssim_after": after["ssim"],
                "ssim_gain": after["ssim"] - before["ssim"],
                "depth_mae_before": before["depth_mae"],
                "depth_mae_after": after["depth_mae"],
                "depth_mae_gain": before["depth_mae"] - after["depth_mae"],
                "optimizer_steps": int(args.optimizer_steps),
                "frame_renders": int(audit.get("frame_renders", result.get("frame_renders", 0))),
                "update_time_seconds": time.perf_counter() - started,
            })

    if not rows:
        raise RuntimeError("no validation rows were generated")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "utility_validation.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    import numpy as np
    from scipy.stats import spearmanr

    summaries = []
    for tier in ("top", "bottom", "random"):
        selected = [row for row in rows if row["tier"] == tier]
        summaries.append({
            "tier": tier,
            "count": len(selected),
            "mean_score": float(np.mean([float(row["score"]) for row in selected])),
            "mean_geometry_gain": float(np.mean([float(row["geometry_gain"]) for row in selected])),
            "median_geometry_gain": float(np.median([float(row["geometry_gain"]) for row in selected])),
            "mean_psnr_gain": float(np.mean([float(row["psnr_gain"]) for row in selected])),
            "mean_depth_mae_gain": float(np.mean([float(row["depth_mae_gain"]) for row in selected])),
        })
    score_values = np.asarray([float(row["score"]) for row in rows])
    geometry_values = np.asarray([float(row["geometry_gain"]) for row in rows])
    psnr_values = np.asarray([float(row["psnr_gain"]) for row in rows])
    correlation = {
        "score_geometry_spearman": float(spearmanr(score_values, geometry_values).statistic),
        "score_psnr_spearman": float(spearmanr(score_values, psnr_values).statistic),
        "higher_score_geometry_positive_fraction": float(
            np.mean(geometry_values[score_values >= np.median(score_values)] > 0)
        ),
    }
    with (output / "utility_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    (output / "utility_correlation.json").write_text(
        json.dumps(correlation, indent=2), encoding="utf-8"
    )
    (output / "run_manifest.json").write_text(json.dumps({
        "replay_root": str(Path(args.replay_root).resolve()),
        "checkpoints": sorted(checkpoints),
        "pool_size": int(args.pool_size),
        "top_k": int(args.top_k),
        "bottom_k": int(args.bottom_k),
        "random_k": int(args.random_k),
        "optimizer_steps": int(args.optimizer_steps),
        "heldout_count": int(args.heldout_count),
        "row_count": len(rows),
        "correlation": correlation,
    }, indent=2), encoding="utf-8")
    return correlation


def parse_args():
    parser = argparse.ArgumentParser(description="Validate RT-GuIDE score against fixed-budget rendering gain")
    parser.add_argument("--replay-root", required=True)
    parser.add_argument("--imagedir", required=True)
    parser.add_argument("--gtdepthdir", required=True)
    parser.add_argument("--gt-pose-file", default=None)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--pool-size", type=int, default=12)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--bottom-k", type=int, default=8)
    parser.add_argument("--random-k", type=int, default=8)
    parser.add_argument("--optimizer-steps", type=int, default=5)
    parser.add_argument("--heldout-count", type=int, default=32)
    parser.add_argument("--checkpoints", type=int, nargs="+", default=[20, 40, 60, 80])
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    run_scene(parse_args())
