"""Replay validation for local-frame recency and history-frame replacement.

At fixed replay checkpoints this script measures two questions with identical
Gaussian snapshots and optimizer budgets:

1. Are the newest local-window frames more useful than the older local frames?
2. Can the older five local frames be replaced by five scored historical
   frames while keeping the newest five local frames fixed?

The script does not modify tracking or the online mapping policy.  It uses
isolated mapping branches and evaluates the resulting maps on held-out GT
views before any global refinement.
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
from typing import Any, Iterable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.validate_rtguide_utility import (  # noqa: E402
    _evaluate,
    _fit_alignment,
    _load_gt_poses,
)


def split_local_window(
    current_window: Sequence[int], recent_count: int = 5, older_count: int = 5
) -> tuple[list[int], list[int]] | None:
    """Split a newest-first local window into equal recent/older groups."""

    current = [int(item) for item in current_window]
    required = int(recent_count) + int(older_count)
    if recent_count <= 0 or older_count <= 0 or len(current) < required:
        return None
    return current[: int(recent_count)], current[int(recent_count) : required]


def choose_history_groups(
    history_ids: Sequence[int],
    ranked_history: Sequence[Any],
    count: int,
    seed: int,
) -> tuple[list[int], list[int] | None] | None:
    """Return scored Top-K and a disjoint deterministic random group."""

    history_ids = [int(item) for item in history_ids]
    if len(history_ids) < int(count) or len(ranked_history) < int(count):
        return None
    top = [int(item.frame_id) for item in ranked_history[: int(count)]]
    random_pool = [item for item in history_ids if item not in set(top)]
    if len(random_pool) < int(count):
        return top, None
    random_items = random.Random(int(seed)).sample(random_pool, int(count))
    return top, random_items


def _rank_all_candidates(backend, candidate_ids: Iterable[int], config):
    from rtguide_selector import rank_history_candidates

    uncertainty = getattr(backend.gaussians, "gaussian_uncertainty", None)
    valid = getattr(backend.gaussians, "uncertainty_valid", None)
    candidate_ids = [int(item) for item in candidate_ids]
    if uncertainty is None or valid is None or not candidate_ids:
        return []
    training = config["Training"]
    return rank_history_candidates(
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


def _run_group_branch(
    backend,
    snapshot: dict[str, Any],
    frame_ids: Sequence[int],
    optimizer_steps: int,
    heldout_ids: Sequence[int],
    alignment,
    image_paths,
    depth_paths,
    gt_poses,
    before: dict[str, float],
) -> dict[str, Any]:
    from hislam2.mapping_replay import mapping_iteration_budget

    frame_ids = [int(item) for item in frame_ids]
    backend.restore_snapshot(snapshot)
    started = time.perf_counter()
    audit: dict[str, Any] = {}
    result = backend.map_views(frame_ids, int(optimizer_steps), audit=audit)
    expected = mapping_iteration_budget(len(frame_ids), int(optimizer_steps))
    observed = {
        key: int(audit.get(key, result.get(key, 0))) for key in expected
    }
    if observed != expected:
        raise RuntimeError(f"group budget mismatch: expected {expected}, got {observed}")
    after = _evaluate(
        backend, heldout_ids, alignment, image_paths, depth_paths, gt_poses
    )
    return {
        "e_geo_before": before["e_geo"],
        "e_geo_after": after["e_geo"],
        "geometry_gain": before["e_geo"] - after["e_geo"],
        "depth_mae_before": before["depth_mae"],
        "depth_mae_after": after["depth_mae"],
        "depth_mae_gain": before["depth_mae"] - after["depth_mae"],
        "psnr_before": before["psnr"],
        "psnr_after": after["psnr"],
        "psnr_gain": after["psnr"] - before["psnr"],
        "ssim_before": before["ssim"],
        "ssim_after": after["ssim"],
        "ssim_gain": after["ssim"] - before["ssim"],
        "frame_renders": observed["frame_renders"],
        "backward_passes": observed["backward_passes"],
        "optimizer_steps": observed["optimizer_steps"],
        "gaussians_after": int(backend.gaussians.get_xyz.shape[0]),
        "update_time_seconds": time.perf_counter() - started,
    }


def run_scene(args):
    import cv2
    import numpy as np
    import torch

    from hislam2.mapping_replay import ReplayReader, restore_rng_state, select_temporal_bin_centers
    backend_root = str(PROJECT_ROOT / "hislam2")
    if backend_root not in sys.path:
        sys.path.insert(0, backend_root)
    from gs_backend import GSBackEnd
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
    # Accumulate optimizer-induced uncertainty but force the replayed mapping
    # path to remain baseline throughout checkpoint construction.
    config["Training"]["rtguide_start_ratio"] = 2.0
    config["Training"]["rtguide_total_keyframes"] = len(accepted_ids)
    config["Training"]["rtguide_include_current_window"] = False
    config["Training"]["rtguide_fixed_top_k"] = 0

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    backend = GSBackEnd(config, str(output), use_gui=False, replay_reader=reader)
    targets = {
        int(percent): int(math.ceil(percent / 100.0 * len(accepted_ids)))
        for percent in args.checkpoint_percentages
    }
    checkpoints: dict[int, dict[str, Any]] = {}
    checkpoint_states = []
    for packet in reader.iter_events():
        restore_rng_state(packet["rng_state"])
        backend.process_track_data(packet)
        for percent, target in targets.items():
            if percent in checkpoints or len(backend.viewpoints) < target:
                continue
            current = [int(item) for item in backend.current_window]
            if split_local_window(current, args.recent_count, args.older_count) is None:
                continue
            snapshot = backend.capture_snapshot()
            newest = max(int(item) for item in backend.viewpoints)
            prefix = [
                frame_id
                for frame_id in range(min(len(image_paths), newest + 1))
                if frame_id not in backend.viewpoints
            ]
            heldout = select_temporal_bin_centers(prefix, int(args.heldout_count))
            if len(heldout) < 16:
                continue
            alignment = _fit_alignment(backend, gt_poses)
            checkpoints[percent] = {
                "snapshot": snapshot,
                "current_window": current,
                "viewpoint_ids": sorted(int(item) for item in backend.viewpoints),
                "newest_timestamp": newest,
                "heldout": heldout,
                "alignment": alignment,
                "event_id": int(packet["event_id"]),
            }
            uncertainty = getattr(backend.gaussians, "gaussian_uncertainty", None)
            uncertainty_valid = getattr(backend.gaussians, "uncertainty_valid", None)
            valid_count = int(uncertainty_valid.bool().sum().item()) if uncertainty_valid is not None else 0
            last_audit = backend.audit_log[-1] if backend.audit_log else {}
            last_steps = last_audit.get("steps", [])
            checkpoint_states.append({
                "checkpoint": int(percent),
                "event_id": int(packet["event_id"]),
                "viewpoint_count": len(backend.viewpoints),
                "current_window_count": len(current),
                "iteration_count": int(backend.iteration_count),
                "num_gaussians": int(backend.gaussians.get_xyz.shape[0]),
                "num_valid_uncertainty": valid_count,
                "uncertainty_mean": float(uncertainty[uncertainty_valid.bool()].mean().item())
                if uncertainty is not None and uncertainty_valid is not None and valid_count else float("nan"),
                "uncertainty_std": float(uncertainty[uncertainty_valid.bool()].std(unbiased=False).item())
                if uncertainty is not None and uncertainty_valid is not None and valid_count else float("nan"),
                "last_event_gaussians_before": int(last_steps[0].get("gaussians_before", 0)) if last_steps else 0,
                "last_event_gaussians_after": int(last_steps[-1].get("gaussians_after", 0)) if last_steps else 0,
            })

    if set(checkpoints) != set(targets):
        raise RuntimeError(
            f"missing checkpoints: expected {sorted(targets)}, got {sorted(checkpoints)}"
        )

    rows = []
    group_rows = []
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
        current = checkpoint["current_window"]
        local_split = split_local_window(current, args.recent_count, args.older_count)
        assert local_split is not None
        recent, older_local = local_split
        current_set = set(current)
        history = [
            frame_id
            for frame_id in checkpoint["viewpoint_ids"]
            if frame_id not in current_set
        ]
        all_ranked = _rank_all_candidates(backend, current + history, config)
        history_ranked = [item for item in all_ranked if item.frame_id in set(history)]
        if len(history_ranked) < args.history_group_count:
            raise RuntimeError(
                f"checkpoint {percent} has insufficient valid scored history candidates"
            )
        history_groups = choose_history_groups(
            history,
            history_ranked,
            args.history_group_count,
            seed=args.seed + percent,
        )
        assert history_groups is not None
        history_top, first_random = history_groups
        rank_lookup = {int(item.frame_id): item for item in all_ranked}

        for position, frame_id in enumerate(current):
            candidate = rank_lookup.get(int(frame_id))
            backend.restore_snapshot(checkpoint["snapshot"])
            result = _run_group_branch(
                backend,
                checkpoint["snapshot"],
                [frame_id],
                args.single_frame_iters,
                checkpoint["heldout"],
                checkpoint["alignment"],
                image_paths,
                depth_paths,
                gt_poses,
                before,
            )
            rows.append({
                "checkpoint": percent,
                "event_id": checkpoint["event_id"],
                "frame_id": frame_id,
                "group": "local",
                "window_position": position,
                "frame_age": checkpoint["newest_timestamp"] - frame_id,
                "score": float(candidate.score) if candidate is not None else float("nan"),
                "score_rank": int(candidate.rank) if candidate is not None else -1,
                **result,
            })

        group_specs = [
            ("recent5_olderlocal6", recent + older_local, ""),
            ("recent5_historytop6", recent + history_top, ""),
        ]
        if first_random is not None:
            group_specs.append(("recent5_randomhistory6", recent + first_random, 0))
            for repeat in range(1, int(args.random_repeats)):
                random_groups = choose_history_groups(
                    history,
                    history_ranked,
                    args.history_group_count,
                    seed=args.seed + percent + repeat * 100003,
                )
                if random_groups is not None and random_groups[1] is not None:
                    group_specs.append((
                        "recent5_randomhistory6",
                        recent + random_groups[1],
                        repeat,
                    ))
        for group, frame_ids, random_repeat in group_specs:
            result = _run_group_branch(
                backend,
                checkpoint["snapshot"],
                frame_ids,
                args.group_iters,
                checkpoint["heldout"],
                checkpoint["alignment"],
                image_paths,
                depth_paths,
                gt_poses,
                before,
            )
            group_rows.append({
                "checkpoint": percent,
                "event_id": checkpoint["event_id"],
                "group": group,
                "random_repeat": random_repeat,
                "frame_ids": ",".join(str(item) for item in frame_ids),
                "recent_ids": ",".join(str(item) for item in recent),
                "older_local_ids": ",".join(str(item) for item in older_local),
                "history_top_ids": ",".join(str(item) for item in history_top),
                "history_random_ids": ",".join(
                    str(item) for item in frame_ids[len(recent):]
                ) if "randomhistory" in group else "",
                "history_top_score_mean": float(np.mean([
                    rank_lookup[item].score for item in history_top
                ])),
                "frame_count": len(frame_ids),
                **result,
            })

    if not rows or not group_rows:
        raise RuntimeError("no local/history validation rows were generated")
    with (output / "local_frame_gains.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output / "group_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(group_rows[0]))
        writer.writeheader()
        writer.writerows(group_rows)

    summary_rows = []
    for group in ("local",):
        selected = [row for row in rows if row["group"] == group]
        summary_rows.append({
            "group": group,
            "count": len(selected),
            "mean_geometry_gain": float(np.mean([row["geometry_gain"] for row in selected])),
            "median_geometry_gain": float(np.median([row["geometry_gain"] for row in selected])),
            "mean_psnr_gain": float(np.mean([row["psnr_gain"] for row in selected])),
        })
    for group in (
        "recent5_olderlocal6",
        "recent5_historytop6",
        "recent5_randomhistory6",
    ):
        selected = [row for row in group_rows if row["group"] == group]
        summary_rows.append({
            "group": group,
            "count": len(selected),
            "mean_geometry_gain": float(np.mean([row["geometry_gain"] for row in selected])),
            "median_geometry_gain": float(np.median([row["geometry_gain"] for row in selected])),
            "mean_psnr_gain": float(np.mean([row["psnr_gain"] for row in selected])),
        })
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    with (output / "checkpoint_state.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(checkpoint_states[0]))
        writer.writeheader()
        writer.writerows(checkpoint_states)

    from scipy.stats import spearmanr

    local_age = [float(row["frame_age"]) for row in rows]
    local_gain = [float(row["geometry_gain"]) for row in rows]
    by_checkpoint = defaultdict(dict)
    for row in group_rows:
        by_checkpoint[int(row["checkpoint"])][row["group"]] = row
    replacement_rows = []
    for checkpoint, groups in sorted(by_checkpoint.items()):
        local_row = groups["recent5_olderlocal6"]
        history_row = groups["recent5_historytop6"]
        replacement_rows.append({
            "checkpoint": checkpoint,
            "random_repeat": "",
            "history_minus_older_geometry_gain": history_row["geometry_gain"] - local_row["geometry_gain"],
            "history_minus_older_psnr_gain": history_row["psnr_gain"] - local_row["psnr_gain"],
            "random_minus_older_geometry_gain": float("nan"),
            "random_minus_older_psnr_gain": float("nan"),
        })
        for random_row in [
            row for row in group_rows
            if int(row["checkpoint"]) == checkpoint
            and row["group"] == "recent5_randomhistory6"
        ]:
            replacement_rows.append({
                "checkpoint": checkpoint,
                "random_repeat": random_row["random_repeat"],
                "history_minus_older_geometry_gain": float("nan"),
                "history_minus_older_psnr_gain": float("nan"),
                "random_minus_older_geometry_gain": random_row["geometry_gain"] - local_row["geometry_gain"],
                "random_minus_older_psnr_gain": random_row["psnr_gain"] - local_row["psnr_gain"],
            })
    with (output / "replacement_differences.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(replacement_rows[0]))
        writer.writeheader()
        writer.writerows(replacement_rows)

    history_deltas = [
        row["history_minus_older_geometry_gain"]
        for row in replacement_rows
        if math.isfinite(float(row["history_minus_older_geometry_gain"]))
    ]
    random_deltas = [
        row["random_minus_older_geometry_gain"]
        for row in replacement_rows
        if math.isfinite(float(row["random_minus_older_geometry_gain"]))
    ]
    correlation = {
        "local_age_geometry_spearman": float(spearmanr(local_age, local_gain).statistic),
        "local_count": len(rows),
        "group_count": len(group_rows),
        "recent5_olderlocal6_vs_historytop6_mean_geometry_delta": float(np.mean(history_deltas)),
        "recent5_olderlocal6_vs_randomhistory6_mean_geometry_delta": float(np.mean(random_deltas))
        if random_deltas else float("nan"),
        "disjoint_random_count": len(random_deltas),
    }
    (output / "correlation.json").write_text(
        json.dumps(correlation, indent=2), encoding="utf-8"
    )
    manifest = {
        "replay_root": str(Path(args.replay_root).resolve()),
        "checkpoints": sorted(checkpoints),
        "recent_count": int(args.recent_count),
        "older_count": int(args.older_count),
        "history_group_count": int(args.history_group_count),
        "random_repeats": int(args.random_repeats),
        "single_frame_iters": int(args.single_frame_iters),
        "group_iters": int(args.group_iters),
        "heldout_count": int(args.heldout_count),
        "local_row_count": len(rows),
        "group_row_count": len(group_rows),
        "correlation": correlation,
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def parse_args():
    parser = argparse.ArgumentParser(
        description="Validate local-frame recency and history-frame replacement"
    )
    parser.add_argument("--replay-root", required=True)
    parser.add_argument("--imagedir", required=True)
    parser.add_argument("--gtdepthdir", required=True)
    parser.add_argument("--gt-pose-file", default=None)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--recent-count", type=int, default=5)
    parser.add_argument("--older-count", type=int, default=6)
    parser.add_argument("--history-group-count", type=int, default=6)
    parser.add_argument("--heldout-count", type=int, default=32)
    parser.add_argument("--single-frame-iters", type=int, default=5)
    parser.add_argument("--group-iters", type=int, default=5)
    parser.add_argument("--random-repeats", type=int, default=5)
    parser.add_argument(
        "--checkpoint-percentages",
        type=int,
        nargs="+",
        default=[20, 30, 40, 50, 60, 70, 80],
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    run_scene(parse_args())
