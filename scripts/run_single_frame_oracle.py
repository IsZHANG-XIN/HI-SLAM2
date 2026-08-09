"""Replay and run the Stage 1A single-frame mapping Oracle."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from hislam2.mapping_replay import (
        ReplayReader,
        mapping_iteration_budget,
        restore_rng_state,
        select_temporal_bin_centers,
    )
    from hislam2.oracle_eval import (
        bootstrap_median_difference,
        depth_metrics,
        sim3_from_camera_centers,
    )
except ImportError:
    from mapping_replay import (
        ReplayReader,
        mapping_iteration_budget,
        restore_rng_state,
        select_temporal_bin_centers,
    )
    from oracle_eval import bootstrap_median_difference, depth_metrics, sim3_from_camera_centers


def build_candidate_groups(reader, checkpoint: dict[str, Any], history_count: int = 30):
    """Return current-window IDs and deterministic historical candidate IDs."""

    del reader
    current = [int(item) for item in checkpoint["current_window"]]
    current_set = set(current)
    viewpoint_ids = [int(item) for item in checkpoint["viewpoint_ids"]]
    historical = [item for item in viewpoint_ids if item not in current_set]
    return current, select_temporal_bin_centers(historical, history_count)


def run_candidate_branch(backend, snapshot: dict[str, Any], candidate_id: int, iters: int):
    """Restore one checkpoint and optimize exactly one candidate viewpoint."""

    backend.restore_snapshot(snapshot)
    started = time.perf_counter()
    audit: dict[str, Any] = {}
    result = backend.map_views([int(candidate_id)], int(iters), audit=audit)
    expected = mapping_iteration_budget(1, int(iters))
    observed = {key: int(audit.get(key, result.get(key, 0))) for key in expected}
    if observed != expected:
        raise RuntimeError(f"single-frame budget mismatch: expected {expected}, got {observed}")
    return {**result, **observed, "update_time_seconds": time.perf_counter() - started}


def validate_run_contract(root) -> bool:
    """Validate the minimum Stage 1A artifact layout and budget columns."""

    import csv
    import json
    from pathlib import Path

    root = Path(root)
    for relative in (
        "single_frame_gains.csv",
        "checkpoint_group_summary.csv",
        "run_manifest.json",
    ):
        if not (root / relative).exists():
            raise ValueError(f"missing Stage 1A artifact: {relative}")
    for percent in (20, 40, 60, 80):
        checkpoint_dir = root / "checkpoints" / str(percent)
        for filename in ("snapshot.pt", "alignment.json", "heldout_frames.json"):
            if not (checkpoint_dir / filename).exists():
                raise ValueError(f"missing checkpoint artifact: {percent}/{filename}")
    for relative in (
        "plots/gain_by_group.png",
        "plots/gain_vs_age.png",
        "plots/gain_vs_window_position.png",
    ):
        if not (root / relative).exists():
            raise ValueError(f"missing Stage 1A plot: {relative}")
    with (root / "single_frame_gains.csv").open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {"frame_renders", "backward_passes", "optimizer_steps"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("single_frame_gains.csv has incomplete budget columns")
    for row in rows:
        if any(int(row[key]) != 5 for key in required):
            raise ValueError("Stage 1A candidate does not use the five-step budget")
    with (root / "run_manifest.json").open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if int(manifest.get("candidate_count", len(rows))) != len(rows):
        raise ValueError("candidate count does not match CSV rows")
    return True


def run_scene(args):
    import cv2
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation

    project_root = PROJECT_ROOT
    sys.path.insert(0, str(project_root / "hislam2"))
    from gaussian.renderer import render
    from gaussian.utils.camera_utils import Camera
    from gaussian.utils.loss_utils import psnr, ssim
    from gs_backend import GSBackEnd
    from util.utils import load_config

    def sorted_files(directory):
        return sorted(path for path in Path(directory).iterdir() if path.is_file())

    image_paths = sorted_files(args.imagedir)
    depth_paths = sorted_files(args.gtdepthdir)
    if len(image_paths) != len(depth_paths):
        raise RuntimeError("RGB and GT-depth frame counts differ")

    def load_rgb(frame_id, height, width):
        image = cv2.imread(str(image_paths[frame_id]), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"cannot read RGB frame {frame_id}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        return torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

    def load_gt_depth(frame_id, height, width):
        depth = cv2.imread(str(depth_paths[frame_id]), cv2.IMREAD_ANYDEPTH)
        if depth is None:
            raise RuntimeError(f"cannot read GT depth frame {frame_id}")
        depth = depth.astype(np.float32) / 6553.5
        return cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST)

    def load_gt_poses(path):
        rows = np.loadtxt(path)
        rows = np.atleast_2d(rows)
        poses = {}
        for row in rows:
            frame_id = int(round(float(row[0])))
            pose = np.eye(4, dtype=np.float64)
            pose[:3, :3] = Rotation.from_quat(row[4:8]).as_matrix()
            pose[:3, 3] = row[1:4]
            poses[frame_id] = pose
        return poses

    gt_pose_file = args.gt_pose_file
    if gt_pose_file is None:
        gt_pose_file = str(Path(args.imagedir).parent / "traj_tum.txt")
    gt_poses = load_gt_poses(gt_pose_file)
    reader = ReplayReader(args.replay_root)
    event_records = list(reader.iter_event_records())
    accepted_ids = sorted({
        int(timestamp)
        for record in event_records
        for timestamp in record["frame_timestamps"]
    })
    if not accepted_ids:
        raise RuntimeError("replay contains no accepted keyframes")

    config = load_config(args.config)
    os.makedirs(args.output, exist_ok=True)
    backend = GSBackEnd(
        config,
        args.output,
        use_gui=False,
        replay_reader=reader,
    )

    target_counts = {
        int(percent): int(math.ceil(percent / 100.0 * len(accepted_ids)))
        for percent in args.checkpoint_percentages
    }
    checkpoints = {}
    for packet in reader.iter_events():
        restore_rng_state(packet["rng_state"])
        backend.process_track_data(packet)
        for percent, target in target_counts.items():
            if percent in checkpoints or len(backend.viewpoints) < target:
                continue
            snapshot = backend.capture_snapshot()
            checkpoint_dir = Path(args.output) / "checkpoints" / str(percent)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            snapshot_path = checkpoint_dir / "snapshot.pt"
            torch.save(snapshot, snapshot_path)
            checkpoints[percent] = {
                "snapshot": snapshot,
                "snapshot_path": str(snapshot_path),
                "current_window": [int(item) for item in backend.current_window],
                "viewpoint_ids": sorted(int(item) for item in backend.viewpoints),
                "newest_timestamp": max(int(item) for item in backend.viewpoints),
            }
    if set(checkpoints) != set(target_counts):
        raise RuntimeError(f"missing checkpoints: expected {sorted(target_counts)}, got {sorted(checkpoints)}")

    expected_audit = reader.load_audit()
    if len(expected_audit) != len(backend.audit_log):
        raise RuntimeError(f"audit event count mismatch: {len(expected_audit)} != {len(backend.audit_log)}")
    for expected, actual in zip(expected_audit, backend.audit_log):
        for key in ("event_id", "frame_renders", "backward_passes", "optimizer_steps"):
            if int(expected[key]) != int(actual[key]):
                raise RuntimeError(f"audit mismatch at event {expected['event_id']}: {key}")
        for expected_step, actual_step in zip(expected["steps"], actual["steps"]):
            if expected_step["current_window"] != actual_step["current_window"]:
                raise RuntimeError(f"current-window replay mismatch at event {expected['event_id']}")
            if expected_step["historical"] != actual_step["historical"]:
                raise RuntimeError(f"historical replay mismatch at event {expected['event_id']}")

    def fit_checkpoint_alignment(checkpoint):
        backend.restore_snapshot(checkpoint["snapshot"])
        estimated = []
        ground_truth = []
        for timestamp, viewpoint in backend.viewpoints.items():
            if int(timestamp) not in gt_poses:
                continue
            estimated.append(viewpoint.camera_center.detach().cpu().numpy())
            ground_truth.append(gt_poses[int(timestamp)][:3, 3])
        if len(estimated) < 3:
            raise RuntimeError("checkpoint has fewer than three GT-aligned camera centers")
        alignment = sim3_from_camera_centers(np.stack(estimated), np.stack(ground_truth))
        return alignment

    def evaluate_backend(heldout_ids, alignment):
        if not backend.viewpoints:
            raise RuntimeError("backend has no viewpoints")
        reference = next(iter(backend.viewpoints.values()))
        height, width = int(reference.image_height), int(reference.image_width)
        scaled_rotation = alignment[:3, :3]
        scale = float(np.linalg.norm(scaled_rotation[:, 0]))
        rotation = scaled_rotation / scale
        translation = alignment[:3, 3]
        pred_depths, gt_depths = [], []
        psnr_values, ssim_values = [], []
        with torch.no_grad():
            for frame_id in heldout_ids:
                if frame_id not in gt_poses:
                    raise RuntimeError(f"missing GT pose for held-out frame {frame_id}")
                gt_c2w = gt_poses[frame_id]
                map_c2w = np.eye(4, dtype=np.float64)
                map_c2w[:3, :3] = rotation.T @ gt_c2w[:3, :3]
                map_c2w[:3, 3] = rotation.T @ (gt_c2w[:3, 3] - translation) / scale
                map_w2c = np.linalg.inv(map_c2w)
                color = load_rgb(frame_id, height, width)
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
                gt_depths.append(load_gt_depth(frame_id, height, width))
                gt_image = color.cuda()
                psnr_values.append(float(psnr(pred_image[None], gt_image[None]).item()))
                ssim_values.append(float(ssim(pred_image[None], gt_image[None]).item()))
        metrics = depth_metrics(np.stack(pred_depths), np.stack(gt_depths))
        metrics["psnr"] = float(np.mean(psnr_values))
        metrics["ssim"] = float(np.mean(ssim_values))
        return metrics

    rows = []
    for percent in sorted(checkpoints):
        checkpoint = checkpoints[percent]
        alignment = fit_checkpoint_alignment(checkpoint)
        checkpoint_dir = Path(args.output) / "checkpoints" / str(percent)
        with (checkpoint_dir / "alignment.json").open("w", encoding="utf-8") as handle:
            json.dump(alignment.tolist(), handle, indent=2)
        prefix = list(range(min(len(image_paths), checkpoint["newest_timestamp"] + 1)))
        accepted_prefix = set(checkpoint["viewpoint_ids"])
        heldout = select_temporal_bin_centers(
            [frame_id for frame_id in prefix if frame_id not in accepted_prefix],
            args.heldout_count,
        )
        if len(heldout) < 16:
            raise RuntimeError(f"checkpoint {percent} has fewer than 16 held-out frames")
        with (checkpoint_dir / "heldout_frames.json").open("w", encoding="utf-8") as handle:
            json.dump(heldout, handle, indent=2)

        backend.restore_snapshot(checkpoint["snapshot"])
        before = evaluate_backend(heldout, alignment)
        current_ids, historical_ids = build_candidate_groups(reader, checkpoint, args.history_count)
        for group, candidate_ids in (("current", current_ids), ("historical", historical_ids)):
            for candidate_id in candidate_ids:
                result = run_candidate_branch(backend, checkpoint["snapshot"], candidate_id, args.single_frame_iters)
                evaluation_started = time.perf_counter()
                after = evaluate_backend(heldout, alignment)
                row = {
                    "scene": reader.manifest.get("scene", Path(args.imagedir).parent.name),
                    "checkpoint": percent,
                    "frame_id": candidate_id,
                    "group": group,
                    "window_position": current_ids.index(candidate_id) if candidate_id in current_ids else -1,
                    "frame_age": checkpoint["newest_timestamp"] - candidate_id,
                    "e_geo_before": before["e_geo"],
                    "e_geo_after": after["e_geo"],
                    "geometry_gain": before["e_geo"] - after["e_geo"],
                    "depth_mae_before": before["depth_mae"],
                    "depth_mae_after": after["depth_mae"],
                    "absrel_before": before["absrel"],
                    "absrel_after": after["absrel"],
                    "coverage_before": before["coverage"],
                    "coverage_after": after["coverage"],
                    "psnr_before": before["psnr"],
                    "psnr_after": after["psnr"],
                    "ssim_before": before["ssim"],
                    "ssim_after": after["ssim"],
                    "gaussians_before": int(checkpoint["snapshot"]["gaussians"]["parameters"]["xyz"].shape[0]),
                    "gaussians_after": int(backend.gaussians.get_xyz.shape[0]),
                    "update_time_seconds": result["update_time_seconds"],
                    "evaluation_time_seconds": time.perf_counter() - evaluation_started,
                    **{key: result[key] for key in ("frame_renders", "backward_passes", "optimizer_steps")},
                }
                rows.append(row)

    row_path = Path(args.output) / "single_frame_gains.csv"
    if rows:
        with row_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    summary_rows = []
    for percent in sorted(checkpoints):
        for group in ("current", "historical"):
            gains = [float(row["geometry_gain"]) for row in rows if row["checkpoint"] == percent and row["group"] == group]
            if not gains:
                continue
            summary_rows.append({
                "checkpoint": percent,
                "group": group,
                "count": len(gains),
                "mean_gain": float(np.mean(gains)),
                "median_gain": float(np.median(gains)),
                "std_gain": float(np.std(gains)),
                "iqr_gain": float(np.percentile(gains, 75) - np.percentile(gains, 25)),
                "min_gain": float(np.min(gains)),
                "max_gain": float(np.max(gains)),
            })
    summary_path = Path(args.output) / "checkpoint_group_summary.csv"
    if summary_rows:
        with summary_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
            writer.writeheader()
            writer.writerows(summary_rows)

    if rows:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plot_dir = Path(args.output) / "plots"
        plot_dir.mkdir(parents=True, exist_ok=True)
        groups = ("current", "historical")
        colors = {"current": "tab:blue", "historical": "tab:orange"}

        figure, axis = plt.subplots(figsize=(6, 4))
        axis.boxplot(
            [[float(row["geometry_gain"]) for row in rows if row["group"] == group] for group in groups],
            labels=groups,
            showfliers=False,
        )
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.set_ylabel("geometry gain (before - after)")
        axis.set_title("Stage 1A gain distribution")
        figure.tight_layout()
        figure.savefig(plot_dir / "gain_by_group.png", dpi=160)
        plt.close(figure)

        figure, axis = plt.subplots(figsize=(6, 4))
        for group in groups:
            selected = [row for row in rows if row["group"] == group]
            axis.scatter(
                [int(row["frame_age"]) for row in selected],
                [float(row["geometry_gain"]) for row in selected],
                label=group,
                alpha=0.8,
                color=colors[group],
            )
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.set_xlabel("frame age")
        axis.set_ylabel("geometry gain")
        axis.set_title("Geometry gain versus frame age")
        axis.legend()
        figure.tight_layout()
        figure.savefig(plot_dir / "gain_vs_age.png", dpi=160)
        plt.close(figure)

        figure, axis = plt.subplots(figsize=(6, 4))
        selected = [row for row in rows if row["group"] == "current"]
        axis.scatter(
            [int(row["window_position"]) for row in selected],
            [float(row["geometry_gain"]) for row in selected],
            color=colors["current"],
            alpha=0.8,
        )
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.set_xlabel("current-window position")
        axis.set_ylabel("geometry gain")
        axis.set_title("Current-window position versus gain")
        figure.tight_layout()
        figure.savefig(plot_dir / "gain_vs_window_position.png", dpi=160)
        plt.close(figure)

    run_manifest = {
        "scene": reader.manifest.get("scene", Path(args.imagedir).parent.name),
        "checkpoints": sorted(checkpoints),
        "history_count": args.history_count,
        "heldout_count": args.heldout_count,
        "single_frame_iters": args.single_frame_iters,
        "candidate_count": len(rows),
        "replay_root": str(Path(args.replay_root).resolve()),
        "plots": [
            "plots/gain_by_group.png",
            "plots/gain_vs_age.png",
            "plots/gain_vs_window_position.png",
        ],
    }
    with (Path(args.output) / "run_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(run_manifest, handle, indent=2)
    return run_manifest


def parse_args():
    parser = argparse.ArgumentParser(description="Run HI-SLAM2 Stage 1A single-frame Oracle")
    parser.add_argument("--replay-root", required=True)
    parser.add_argument("--imagedir", required=True)
    parser.add_argument("--gtdepthdir", required=True)
    parser.add_argument("--gt-pose-file", default=None)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--history-count", type=int, default=30)
    parser.add_argument("--heldout-count", type=int, default=32)
    parser.add_argument("--single-frame-iters", type=int, default=5)
    parser.add_argument("--checkpoint-percentages", type=int, nargs="+", default=[20, 40, 60, 80])
    return parser.parse_args()


if __name__ == "__main__":
    run_scene(parse_args())
