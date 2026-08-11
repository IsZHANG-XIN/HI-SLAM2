"""Run Stage 1B fixed-budget mapping-frame selection replay experiments."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hislam2.mapping_replay import ReplayReader
from hislam2.selection_experiment import (
    is_opacity_reset_sensitive,
    mapping_budget_for_slots,
    opacity_reset_steps,
    round_robin_slots,
    select_policy_frame_ids,
)


def _observed_budget(audit: dict[str, Any], result: dict[str, Any] | None) -> dict[str, int]:
    result = result or {}
    return {
        key: int(audit.get(key, result.get(key, 0)))
        for key in ("frame_renders", "backward_passes", "optimizer_steps")
    }


def run_policy_branch(
    backend,
    snapshot: dict[str, Any],
    policy_ids: list[int],
    mode: str,
    optimizer_steps: int,
    current_window: list[int],
    method: str,
    total_renders: int = 65,
):
    """Restore one checkpoint and execute one auditable policy branch."""

    backend.restore_snapshot(snapshot)
    started = time.perf_counter()
    audit: dict[str, Any] = {}
    if mode == "fixed_k":
        if method == "original":
            raise ValueError("original policy is only available in fixed_budget mode")
        result = backend.map_views(policy_ids, int(optimizer_steps), audit=audit)
        expected = mapping_budget_for_slots(len(policy_ids), optimizer_steps)
    elif mode == "fixed_budget":
        if total_renders <= 0 or total_renders % int(optimizer_steps) != 0:
            raise ValueError("total_renders must be divisible by optimizer_steps")
        slot_count = total_renders // int(optimizer_steps)
        if method == "original":
            result = backend.map(current_window, int(optimizer_steps), audit=audit)
        else:
            slots = round_robin_slots(policy_ids, slot_count)
            result = backend.map_views(slots, int(optimizer_steps), audit=audit)
        expected = mapping_budget_for_slots(slot_count, optimizer_steps)
    else:
        raise ValueError(f"unknown selection mode: {mode}")

    observed = _observed_budget(audit, result if isinstance(result, dict) else None)
    if observed != expected:
        raise RuntimeError(f"selection budget mismatch: expected {expected}, got {observed}")
    actual_ids = [int(item) for item in audit.get("viewpoint_ids", [])]
    for step in audit.get("steps", []):
        actual_ids.extend(int(item) for item in step.get("viewpoint_ids", []))
        actual_ids.extend(int(item) for item in step.get("historical", []))
    return {
        **observed,
        "audit": audit,
        "actual_frame_ids": sorted(set(actual_ids)),
        "update_time_seconds": time.perf_counter() - started,
    }


def _load_csv(path: str) -> list[dict[str, str]]:
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _load_checkpoint(stage1a_root: Path, percent: int):
    checkpoint_dir = stage1a_root / "checkpoints" / str(percent)
    snapshot_path = checkpoint_dir / "snapshot.pt"
    if not snapshot_path.exists():
        raise FileNotFoundError(snapshot_path)
    import torch

    snapshot = torch.load(snapshot_path, map_location="cpu")
    alignment = json.loads((checkpoint_dir / "alignment.json").read_text(encoding="utf-8"))
    heldout = json.loads((checkpoint_dir / "heldout_frames.json").read_text(encoding="utf-8"))
    return snapshot, alignment, heldout


def _parse_numbered_method(method: str, default_k: int):
    match = re.fullmatch(r"(.+?)(\d+)", method)
    if match:
        return match.group(1), int(match.group(2))
    return method, default_k


def _method_repeat_count(method: str, random_repeats: int) -> int:
    """Return repeats for policies whose frame set is randomly sampled."""

    method_base, _ = _parse_numbered_method(method, 1)
    if method_base in {"random", "current", "historical", "mixed"}:
        return int(random_repeats)
    return 1


def _policy_ids(rows, checkpoint, method, k, seed, current_window, viewpoint_ids):
    if method == "current_all":
        return [int(item) for item in current_window]
    if method == "original":
        return [int(item) for item in current_window]
    policy_method, policy_k = _parse_numbered_method(method, k)
    aliases = {
        "oracle_topk": "oracle_topk",
        "oracle_top": "oracle_topk",
        "random_k": "random_k",
        "random": "random_k",
        "current": "current_only",
        "current_only": "current_only",
        "historical": "historical_only",
        "historical_only": "historical_only",
        "mixed": "mixed",
    }
    if policy_method not in aliases:
        raise ValueError(f"unknown policy method: {method}")
    selected = select_policy_frame_ids(rows, checkpoint, aliases[policy_method], policy_k, seed)
    allowed = set(int(item) for item in viewpoint_ids)
    if not set(selected).issubset(allowed):
        raise RuntimeError(f"selected frame is absent from checkpoint: {selected}")
    return selected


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


def _evaluate_backend(backend, heldout_ids, alignment, image_paths, depth_paths, gt_poses):
    import cv2
    import numpy as np
    import torch

    from gaussian.renderer import render
    from gaussian.utils.camera_utils import Camera
    from gaussian.utils.loss_utils import psnr, ssim

    if not backend.viewpoints:
        raise RuntimeError("backend has no viewpoints")
    reference = next(iter(backend.viewpoints.values()))
    height, width = int(reference.image_height), int(reference.image_width)

    def load_rgb(frame_id):
        image = cv2.imread(str(image_paths[frame_id]), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"cannot read RGB frame {frame_id}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        return torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

    def load_depth(frame_id):
        depth = cv2.imread(str(depth_paths[frame_id]), cv2.IMREAD_ANYDEPTH)
        if depth is None:
            raise RuntimeError(f"cannot read GT depth frame {frame_id}")
        depth = depth.astype(np.float32) / 6553.5
        return cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST)

    alignment = np.asarray(alignment, dtype=np.float64)
    scaled_rotation = alignment[:3, :3]
    scale = float(np.linalg.norm(scaled_rotation[:, 0]))
    rotation = scaled_rotation / scale
    translation = alignment[:3, 3]
    pred_depths, gt_depths = [], []
    psnr_values, ssim_values = [], []
    with torch.no_grad():
        for frame_id in heldout_ids:
            frame_id = int(frame_id)
            if frame_id not in gt_poses or frame_id >= len(image_paths):
                raise RuntimeError(f"missing GT pose or image for held-out frame {frame_id}")
            gt_c2w = gt_poses[frame_id]
            map_c2w = np.eye(4, dtype=np.float64)
            map_c2w[:3, :3] = rotation.T @ gt_c2w[:3, :3]
            map_c2w[:3, 3] = rotation.T @ (gt_c2w[:3, 3] - translation) / scale
            map_w2c = np.linalg.inv(map_c2w)
            color = load_rgb(frame_id)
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
            gt_depths.append(load_depth(frame_id))
            gt_image = color.cuda()
            psnr_values.append(float(psnr(pred_image[None], gt_image[None]).item()))
            ssim_values.append(float(ssim(pred_image[None], gt_image[None]).item()))

    from hislam2.oracle_eval import depth_metrics

    metrics = depth_metrics(np.stack(pred_depths), np.stack(gt_depths))
    metrics["psnr"] = float(np.mean(psnr_values))
    metrics["ssim"] = float(np.mean(ssim_values))
    return metrics


def _method_specs(args):
    if args.methods:
        return list(args.methods)
    if args.mode == "fixed_k":
        return ["oracle_topk", "random_k", "current_only", "historical_only", "mixed"]
    return ["original", "current_all", "oracle_top3", "random3", "historical_only3", "mixed3"]


def run_scene(args):
    import cv2
    import numpy as np
    import torch

    project_root = PROJECT_ROOT
    sys.path.insert(0, str(project_root / "hislam2"))
    from gs_backend import GSBackEnd
    from util.utils import load_config

    image_paths = sorted(path for path in Path(args.imagedir).iterdir() if path.is_file())
    depth_paths = sorted(path for path in Path(args.gtdepthdir).iterdir() if path.is_file())
    if len(image_paths) != len(depth_paths):
        raise RuntimeError("RGB and GT-depth frame counts differ")
    gt_pose_file = args.gt_pose_file or str(Path(args.imagedir).parent / "traj_tum.txt")
    gt_poses = _load_gt_poses(gt_pose_file)
    reader = ReplayReader(args.replay_root)
    rows = _load_csv(args.oracle_csv)
    stage1a_root = Path(args.stage1a_root)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    config = load_config(args.config)
    backend = GSBackEnd(config, str(output), use_gui=False, replay_reader=reader)
    experiments = []
    skipped_checkpoints = []
    methods = _method_specs(args)

    for percent in args.checkpoint_percentages:
        snapshot, alignment, heldout = _load_checkpoint(stage1a_root, int(percent))
        iteration_before = int(snapshot["iteration_count"])
        reset_steps = opacity_reset_steps(iteration_before, args.optimizer_steps)
        reset_sensitive = is_opacity_reset_sensitive(iteration_before, args.optimizer_steps)
        if reset_sensitive and not args.include_opacity_reset:
            skipped_checkpoints.append(int(percent))
            continue
        current_window = [int(item) for item in snapshot["current_window"]]
        viewpoint_ids = [int(item) for item in snapshot["viewpoints"].keys()]
        backend.restore_snapshot(snapshot)
        before = _evaluate_backend(backend, heldout, alignment, image_paths, depth_paths, gt_poses)

        for method in methods:
            method_base, method_k = _parse_numbered_method(method, args.k[0])
            if args.mode == "fixed_k":
                method_k_values = args.k
            else:
                method_k_values = [method_k]
            for k in method_k_values:
                repeats = _method_repeat_count(method, args.random_repeats)
                for repeat in range(repeats):
                    seed = args.seed + repeat + int(percent) * 1000 + int(k) * 10000
                    if method == "original":
                        selected = current_window
                    elif method == "current_all":
                        selected = current_window
                    else:
                        selected = _policy_ids(
                            rows,
                            int(percent),
                            method if args.mode == "fixed_budget" else method_base,
                            k,
                            seed,
                            current_window,
                            viewpoint_ids,
                        )
                    branch = run_policy_branch(
                        backend,
                        snapshot,
                        selected,
                        args.mode,
                        args.optimizer_steps,
                        current_window,
                        method,
                        total_renders=args.total_renders,
                    )
                    evaluation_started = time.perf_counter()
                    after = _evaluate_backend(backend, heldout, alignment, image_paths, depth_paths, gt_poses)
                    evaluation_time = time.perf_counter() - evaluation_started
                    reported_ids = branch["actual_frame_ids"] or sorted(set(selected))
                    reported_set = set(reported_ids)
                    experiments.append({
                        "scene": reader.manifest.get("scene", Path(args.imagedir).parent.name),
                        "checkpoint": int(percent),
                        "method": method,
                        "mode": args.mode,
                        "k": int(k),
                        "repeat": int(repeat),
                        "seed": int(seed),
                        "selected_frame_ids": json.dumps(reported_ids),
                        "actual_frame_ids": json.dumps(branch["actual_frame_ids"]),
                        "current_count": sum(item in current_window for item in reported_set),
                        "historical_count": sum(item not in set(current_window) for item in reported_set),
                        "iteration_before": iteration_before,
                        "opacity_reset_steps": json.dumps(reset_steps),
                        "reset_sensitive": bool(reset_sensitive),
                        "e_geo_before": before["e_geo"],
                        "e_geo_after": after["e_geo"],
                        "geometry_gain": before["e_geo"] - after["e_geo"],
                        "gain_per_render": (before["e_geo"] - after["e_geo"]) / branch["frame_renders"],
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
                        "gaussians_before": int(snapshot["gaussians"]["parameters"]["xyz"].shape[0]),
                        "gaussians_after": int(backend.gaussians.get_xyz.shape[0]),
                        "update_time_seconds": branch["update_time_seconds"],
                        "evaluation_time_seconds": evaluation_time,
                        "frame_renders": branch["frame_renders"],
                        "backward_passes": branch["backward_passes"],
                        "optimizer_steps": branch["optimizer_steps"],
                    })

    if not experiments:
        raise RuntimeError("no selection experiment rows were generated")
    result_path = output / "selection_results.csv"
    with result_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(experiments[0]))
        writer.writeheader()
        writer.writerows(experiments)

    summary = []
    grouped = {}
    for row in experiments:
        key = (row["checkpoint"], row["method"], row["k"])
        grouped.setdefault(key, []).append(float(row["geometry_gain"]))
    for (checkpoint, method, k), gains in sorted(grouped.items()):
        summary.append({
            "checkpoint": checkpoint,
            "method": method,
            "k": k,
            "count": len(gains),
            "mean_gain": float(np.mean(gains)),
            "median_gain": float(np.median(gains)),
            "std_gain": float(np.std(gains)),
            "min_gain": float(np.min(gains)),
            "max_gain": float(np.max(gains)),
            "mean_gain_per_render": float(np.mean([
                float(row["gain_per_render"])
                for row in experiments
                if row["checkpoint"] == checkpoint and row["method"] == method and row["k"] == k
            ])),
        })
    with (output / "selection_method_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    manifest = {
        "scene": reader.manifest.get("scene", Path(args.imagedir).parent.name),
        "mode": args.mode,
        "methods": methods,
        "k": args.k,
        "optimizer_steps": args.optimizer_steps,
        "total_renders": args.total_renders,
        "random_repeats": args.random_repeats,
        "repeatable_methods": [
            method for method in methods if _method_repeat_count(method, args.random_repeats) > 1
        ],
        "checkpoint_percentages": args.checkpoint_percentages,
        "skipped_reset_sensitive_checkpoints": skipped_checkpoints,
        "row_count": len(experiments),
        "replay_root": str(Path(args.replay_root).resolve()),
        "stage1a_root": str(stage1a_root.resolve()),
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def parse_args():
    parser = argparse.ArgumentParser(description="Run HI-SLAM2 Stage 1B selection replay")
    parser.add_argument("--replay-root", required=True)
    parser.add_argument("--stage1a-root", required=True)
    parser.add_argument("--oracle-csv", required=True)
    parser.add_argument("--imagedir", required=True)
    parser.add_argument("--gtdepthdir", required=True)
    parser.add_argument("--gt-pose-file", default=None)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=("fixed_k", "fixed_budget"), default="fixed_k")
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--random-repeats", type=int, default=10)
    parser.add_argument("--optimizer-steps", "--single-frame-iters", dest="optimizer_steps", type=int, default=5)
    parser.add_argument("--total-renders", type=int, default=65)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint-percentages", type=int, nargs="+", default=[20, 40, 60, 80])
    reset_group = parser.add_mutually_exclusive_group()
    reset_group.add_argument("--include-opacity-reset", action="store_true")
    reset_group.add_argument("--exclude-opacity-reset", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_scene(parse_args())
