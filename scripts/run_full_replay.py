"""Run a strict full online-mapping replay comparison.

The tracker is not started here.  Both branches consume the same immutable
ReplayReader artifact, including the same accepted-keyframe tensors, poses,
depths, initial Gaussian birth tensors, and per-event RNG states.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def online_event_ids(manifest: dict[str, Any], include_terminate: bool = False) -> list[int]:
    """Return the replay events used by the online mapping comparison."""

    event_count = int(manifest.get("event_count", 0))
    if event_count <= 0:
        return []
    if include_terminate:
        end = event_count - 1
    else:
        end = int(manifest.get("online_end_event", event_count - 1))
        end = min(end, event_count - 1)
    return list(range(end + 1))


def branch_output_name(method: str) -> str:
    """Validate and normalize a strict-replay branch."""

    method = str(method).strip().lower()
    if method not in {"baseline", "rtguide", "cover", "joint"}:
        raise ValueError(f"unknown replay branch: {method}")
    return method


def history_mode_for_method(method: str) -> str:
    """Map a strict-replay branch to its history selection mode."""

    return {
        "baseline": "random",
        "rtguide": "rtguide",
        "cover": "cover",
        "joint": "joint",
    }[branch_output_name(method)]


def _seed_everything(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _manifest_digest(manifest: dict[str, Any]) -> str:
    payload = json.dumps(
        {
            "format_version": manifest.get("format_version"),
            "event_count": manifest.get("event_count"),
            "online_end_event": manifest.get("online_end_event"),
            "files": manifest.get("files", {}),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _pose_matrix(viewpoint):
    import torch

    pose = torch.eye(4, device="cuda", dtype=viewpoint.R.dtype)
    pose[:3, :3] = viewpoint.R
    pose[:3, 3] = viewpoint.T
    return pose


def _fixed_keyframe_inputs(backend):
    """Build the fixed replay-keyframe RGB and pose inputs for evaluation."""

    gtimages = {}
    traj = {}
    for frame_id, viewpoint in backend.viewpoints.items():
        frame_id = int(frame_id)
        # eval_rendering expects uint8-like RGB input and divides it by 255.
        gtimages[frame_id] = (viewpoint.original_image.detach().cpu() * 255.0).clamp(0, 255)
        traj[frame_id] = _pose_matrix(viewpoint)
    return gtimages, traj, sorted(gtimages)


def _evaluate_keyframes(backend, gtdepthdir: str | None, iteration: str) -> dict[str, Any]:
    from gaussian.utils.eval_utils import eval_rendering, eval_rendering_kf

    gtimages, traj, kf_ids = _fixed_keyframe_inputs(backend)
    if not kf_ids:
        raise RuntimeError("replay produced no keyframes")
    metrics = eval_rendering(
        gtimages,
        gtdepthdir,
        traj,
        backend.gaussians,
        backend.save_dir,
        backend.background,
        backend.projection_matrix,
        backend.K,
        kf_ids,
        iteration=iteration,
    )
    metrics["keyframe_metrics"] = eval_rendering_kf(
        backend.viewpoints,
        backend.gaussians,
        backend.save_dir,
        backend.background,
        iteration=iteration,
    )
    metrics["num_keyframes"] = len(kf_ids)
    return metrics


def _json_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=True), encoding="utf-8")


def _run_branch(
    args,
    method: str,
    replay_manifest: dict[str, Any],
    total_keyframes: int,
) -> dict[str, Any]:
    import torch

    backend_root = str(PROJECT_ROOT / "hislam2")
    if backend_root not in sys.path:
        sys.path.insert(0, backend_root)
    from mapping_replay import ReplayReader, restore_rng_state
    from gs_backend import GSBackEnd
    from util.utils import load_config

    method = branch_output_name(method)
    branch_output = Path(args.output_root) / method
    branch_output.mkdir(parents=True, exist_ok=True)
    _seed_everything(args.seed)

    config = load_config(args.config)
    config = copy.deepcopy(config)
    training = config.setdefault("Training", {})
    training["history_selection_mode"] = history_mode_for_method(method)
    training["rtguide_selection"] = method == "rtguide"
    training["rtguide_shadow_only"] = False
    training["rtguide_fixed_top_k"] = 0
    training["rtguide_include_current_window"] = False
    training["rtguide_history_pool_size"] = args.rtguide_pool_size
    training["cover_marginal"] = True

    reader = ReplayReader(args.replay_root)
    if reader.manifest != replay_manifest:
        raise RuntimeError("replay manifest changed while starting branch")
    backend = GSBackEnd(config, str(branch_output), use_gui=False, replay_reader=reader)
    event_ids = online_event_ids(reader.manifest, include_terminate=args.include_terminate_event)
    event_started = time.perf_counter()
    for expected_event_id, packet in zip(event_ids, reader.iter_events()):
        event_id = int(packet["event_id"])
        if event_id != expected_event_id:
            raise RuntimeError(f"replay event order mismatch: expected {expected_event_id}, got {event_id}")
        # The recorded state is the state immediately before the original
        # mapping call.  It is the authoritative RNG state for both branches.
        restore_rng_state(packet.pop("rng_state"))
        backend.process_track_data(packet)

    if len(event_ids) != len(backend.audit_log):
        raise RuntimeError(
            f"audit/event mismatch: replayed {len(event_ids)} events, "
            f"recorded {len(backend.audit_log)} audits"
        )

    online_snapshot = backend.capture_snapshot()
    backend.save_snapshot(str(branch_output / "online_end.pt"))
    backend.gaussians.save_ply(str(branch_output / "online_end.ply"))
    online_metrics = _evaluate_keyframes(backend, args.gtdepthdir, "online_end")

    refinement_started = time.perf_counter()
    _seed_everything(args.refinement_seed)
    backend.finalize()
    refinement_seconds = time.perf_counter() - refinement_started
    final_metrics = _evaluate_keyframes(backend, args.gtdepthdir, "post_refinement")

    audit_path = branch_output / "mapping_audit.json"
    _json_dump(audit_path, backend.audit_log)
    total_budget = {"frame_renders": 0, "backward_passes": 0, "optimizer_steps": 0}
    for audit in backend.audit_log:
        for key in total_budget:
            total_budget[key] += int(audit.get(key, 0))

    result = {
        "method": method,
        "replay_root": str(Path(args.replay_root).resolve()),
        "replay_manifest_digest": _manifest_digest(replay_manifest),
        "event_ids": event_ids,
        "online_end_event": int(reader.manifest.get("online_end_event", event_ids[-1] if event_ids else -1)),
        "include_terminate_event": bool(args.include_terminate_event),
        "seed": int(args.seed),
        "refinement_seed": int(args.refinement_seed),
        "rtguide_pool_size": int(args.rtguide_pool_size),
        "online_seconds": time.perf_counter() - event_started,
        "refinement_seconds": refinement_seconds,
        "mapping_budget": total_budget,
        "num_keyframes": len(backend.viewpoints),
        "num_gaussians_online": int(online_snapshot["gaussians"]["parameters"]["xyz"].shape[0]),
        "num_gaussians_final": int(backend.gaussians.get_xyz.shape[0]),
        "online_metrics": online_metrics,
        "post_refinement_metrics": final_metrics,
    }
    _json_dump(branch_output / "comparison.json", result)
    del backend
    torch.cuda.empty_cache()
    return result


def run_comparison(args) -> dict[str, Any]:
    backend_root = str(PROJECT_ROOT / "hislam2")
    if backend_root not in sys.path:
        sys.path.insert(0, backend_root)
    from mapping_replay import ReplayReader

    reader = ReplayReader(args.replay_root)
    manifest = reader.manifest
    event_ids = online_event_ids(manifest, include_terminate=args.include_terminate_event)
    if not event_ids:
        raise RuntimeError("replay has no events to process")
    total_keyframes = len({
        int(timestamp)
        for record in reader.iter_event_records()
        for timestamp in record["frame_timestamps"]
    })
    if total_keyframes <= 0:
        raise RuntimeError("replay contains no accepted keyframes")
    results = {
        "replay_root": str(Path(args.replay_root).resolve()),
        "replay_manifest_digest": _manifest_digest(manifest),
        "event_ids": event_ids,
        "methods": [branch_output_name(item) for item in args.methods],
        "seed": int(args.seed),
        "refinement_seed": int(args.refinement_seed),
        "rtguide_pool_size": int(args.rtguide_pool_size),
        "total_replay_keyframes": total_keyframes,
        "branches": {},
    }
    for method in results["methods"]:
        results["branches"][method] = _run_branch(args, method, manifest, total_keyframes)
    _json_dump(Path(args.output_root) / "comparison.json", results)
    return results


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run baseline and RT-GuIDE on one immutable HI-SLAM2 tracking replay"
    )
    parser.add_argument("--replay-root", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--gtdepthdir", default=None)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("baseline", "rtguide", "cover", "joint"),
        default=["baseline", "rtguide"],
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--refinement-seed", type=int, default=100000)
    parser.add_argument("--rtguide-pool-size", type=int, default=12)
    parser.add_argument(
        "--include-terminate-event",
        action="store_true",
        help="include events after manifest online_end_event; normally leave disabled",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_comparison(parse_args())
