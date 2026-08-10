import csv
import random
import time
import os
import numpy as np
import torch
import torch.multiprocessing as mp
from tqdm import trange
from munch import munchify
from lietorch import SE3, SO3

from util.utils import Log, clone_obj
from gaussian.renderer import render
from gaussian.utils.loss_utils import l1_loss, ssim
from gaussian.scene.gaussian_model import GaussianModel
from gaussian.utils.graphics_utils import getProjectionMatrix2
from gaussian.utils.slam_utils import update_pose, to_se3_vec, get_loss_normal, get_loss_mapping_rgbd
from gaussian.utils.camera_utils import Camera
from gaussian.utils.eval_utils import eval_rendering, eval_rendering_kf
from gaussian.gui import gui_utils, slam_gui
from mapping_replay import (
    canonical_state_fingerprint,
    capture_rng_state,
    mapping_iteration_budget,
    restore_rng_state,
)
from rtguide_selector import (
    rank_history_candidates,
    sample_baseline_history,
    sample_paired_history,
    summarize_uncertainty,
    uncertainty_stats_dict,
)
from cover_selector import (
    CoverageMapState,
    build_local_coverage,
    compute_view_directions,
    normalize_rtguide_quality,
    resolve_history_selection_mode,
    select_marginal_history_pair,
    summarize_history_usage,
)


def _cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_copy(item) for item in value)
    return value


HISTORY_SELECTION_ITERATION_FIELDS = [
    "map_event", "mode", "iteration", "baseline_frame_1", "baseline_frame_2",
    "selected_frame_1", "selected_frame_2", "cover_score_1", "cover_score_2",
    "rtguide_score_1", "rtguide_score_2", "joint_score_1", "joint_score_2",
    "mean_novelty_1", "mean_novelty_2", "num_visible_1", "num_visible_2",
    "num_local_referenced_1", "num_local_referenced_2",
    "num_joint_valid_1", "num_joint_valid_2",
    "num_without_local_reference_1", "num_without_local_reference_2",
    "score_valid_1", "score_valid_2", "fallback_reason",
]

HISTORY_SELECTION_MAP_FIELDS = [
    "map_event", "mode", "local_count", "candidate_count", "requested_iterations",
    "completed_iterations", "selected_slots", "unique_history_frames",
    "history_reuse_count", "projection_time_ms", "marginal_time_ms",
    "scoring_time_ms", "fallback_iterations",
]

class GSBackEnd(mp.Process):
    def __init__(self, config, save_dir, use_gui=False, replay_recorder=None, replay_reader=None):
        super().__init__()
        self.config = config
        
        self.iteration_count = 0
        self.viewpoints = {}
        self.current_window = []
        self.initialized = False
        self.audit_log = []
        self.save_dir = save_dir
        self.use_gui = use_gui
        self.replay_recorder = replay_recorder
        self.replay_reader = replay_reader

        self.opt_params = munchify(config["opt_params"])
        self.config["Training"]["monocular"] = False

        self.gaussians = GaussianModel(sh_degree=0, config=self.config)
        self.gaussians.init_lr(6.0)
        self.gaussians.training_setup(self.opt_params)
        self.background = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda")

        self.cameras_extent = 6.0
        self.set_hyperparams()

        if self.use_gui:
            self.q_main2vis = mp.Queue()
            self.q_vis2main = mp.Queue()
            self.params_gui = gui_utils.ParamsGUI(
                background=self.background,
                gaussians=self.gaussians,
                q_main2vis=self.q_main2vis,
                q_vis2main=self.q_vis2main,
            )
            gui_process = mp.Process(target=slam_gui.run, args=(self.params_gui,))
            gui_process.start()
            time.sleep(3)

    def set_hyperparams(self):
        self.init_itr_num = self.config["Training"]["init_itr_num"]
        self.init_gaussian_update = self.config["Training"]["init_gaussian_update"]
        self.init_gaussian_reset = self.config["Training"]["init_gaussian_reset"]
        self.init_gaussian_th = self.config["Training"]["init_gaussian_th"]
        self.init_gaussian_extent = self.cameras_extent * self.config["Training"]["init_gaussian_extent"]
        self.gaussian_update_every = self.config["Training"]["gaussian_update_every"]
        self.gaussian_update_offset = self.config["Training"]["gaussian_update_offset"]
        self.gaussian_th = self.config["Training"]["gaussian_th"]
        self.gaussian_extent = self.cameras_extent * self.config["Training"]["gaussian_extent"]
        self.gaussian_reset = self.config["Training"]["gaussian_reset"]
        self.size_threshold = self.config["Training"]["size_threshold"]
        self.window_size = self.config["Training"]["window_size"]
        self.lambda_dnormal = self.config["Training"]["lambda_dnormal"]
        training = self.config["Training"]
        self.rtguide_selection = bool(training.get("rtguide_selection", False))
        self.rtguide_mode = str(training.get("rtguide_mode", "history_only"))
        self.rtguide_alpha = float(training.get("rtguide_alpha", 0.5))
        self.rtguide_lambda_low = float(training.get("rtguide_lambda_low", 1.0))
        self.rtguide_history_pool_size = int(training.get("rtguide_history_pool_size", 12))
        self.rtguide_shadow_only = bool(training.get("rtguide_shadow_only", False))
        self.rtguide_min_valid_gaussians = int(training.get("rtguide_min_valid_gaussians", 32))
        self.rtguide_start_ratio = float(training.get("rtguide_start_ratio", 0.0))
        self.rtguide_total_keyframes = int(training.get("rtguide_total_keyframes", 0))
        self.rtguide_fixed_top_k = int(training.get("rtguide_fixed_top_k", 0))
        self.rtguide_include_current_window = bool(
            training.get("rtguide_include_current_window", False)
        )
        self.rtguide_map_event = 0
        self.history_selection_mode = resolve_history_selection_mode(training)
        self.cover_marginal = bool(training.get("cover_marginal", True))
        self.track_gaussian_uncertainty = self.history_selection_mode in {
            "rtguide", "joint"
        }
        self.history_selection_map_event = 0

    def _rtguide_phase_active(self):
        """Whether uncertainty-aware history selection is active."""

        if self.history_selection_mode != "rtguide":
            return False
        if self.rtguide_start_ratio <= 0.0 or self.rtguide_total_keyframes <= 0:
            return True
        progress = len(self.viewpoints) / float(self.rtguide_total_keyframes)
        return progress >= self.rtguide_start_ratio

    @staticmethod
    def _rtguide_candidate_dict(candidate):
        return {
            "frame_id": int(candidate.frame_id),
            "score": float(candidate.score),
            "n_high": int(candidate.n_high),
            "n_low": int(candidate.n_low),
            "n_visible": int(candidate.n_visible),
            "rank": int(candidate.rank),
        }

    def _append_rtguide_rows(self, filename, fieldnames, rows):
        if not rows:
            return
        path = os.path.join(self.save_dir, filename)
        os.makedirs(self.save_dir, exist_ok=True)
        write_header = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerows(rows)

    def _append_history_rows(self, filename, fieldnames, rows):
        if not rows:
            return
        path = os.path.join(self.save_dir, filename)
        os.makedirs(self.save_dir, exist_ok=True)
        write_header = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def _history_score_value(score, name, active):
        if not active or score is None:
            return float("nan")
        value = float(getattr(score, name))
        return value if np.isfinite(value) else float("nan")

    def _history_iteration_row(
        self,
        *,
        mode,
        iteration,
        baseline_history,
        selected_history,
        pair_scores=None,
        rtguide_scores=None,
        fallback_reason="",
    ):
        pair_scores = [] if pair_scores is None else pair_scores
        rtguide_scores = {} if rtguide_scores is None else rtguide_scores
        row = {
            "iteration": int(iteration),
            "baseline_frame_1": baseline_history[0] if len(baseline_history) > 0 else "",
            "baseline_frame_2": baseline_history[1] if len(baseline_history) > 1 else "",
            "selected_frame_1": selected_history[0] if len(selected_history) > 0 else "",
            "selected_frame_2": selected_history[1] if len(selected_history) > 1 else "",
            "fallback_reason": fallback_reason,
        }
        for slot in range(2):
            selected_id = selected_history[slot] if slot < len(selected_history) else None
            score = None
            if not fallback_reason and mode in {"cover", "joint"}:
                if slot < len(pair_scores) and pair_scores[slot].frame_id == selected_id:
                    score = pair_scores[slot]
            elif not fallback_reason and mode == "rtguide":
                score = rtguide_scores.get(selected_id)

            cover_active = mode in {"cover", "joint"}
            rtguide_active = mode in {"rtguide", "joint"}
            joint_active = mode == "joint"
            row[f"cover_score_{slot + 1}"] = self._history_score_value(
                score, "cover_score", cover_active
            )
            if mode == "rtguide" and score is not None:
                rtguide_value = float(score)
                row[f"rtguide_score_{slot + 1}"] = (
                    rtguide_value if np.isfinite(rtguide_value) else float("nan")
                )
            else:
                row[f"rtguide_score_{slot + 1}"] = self._history_score_value(
                    score, "rtguide_score", rtguide_active
                )
            row[f"joint_score_{slot + 1}"] = self._history_score_value(
                score, "joint_score", joint_active
            )
            row[f"mean_novelty_{slot + 1}"] = self._history_score_value(
                score, "mean_novelty", cover_active
            )
            row[f"num_visible_{slot + 1}"] = (
                int(score.num_visible) if score is not None and mode != "rtguide" else 0
            )
            row[f"num_local_referenced_{slot + 1}"] = (
                int(score.num_visible - score.num_without_local_reference)
                if score is not None and mode != "rtguide" else 0
            )
            row[f"num_joint_valid_{slot + 1}"] = (
                int(score.num_joint_valid) if score is not None and mode == "joint" else 0
            )
            row[f"num_without_local_reference_{slot + 1}"] = (
                int(score.num_without_local_reference)
                if score is not None and mode != "rtguide" else 0
            )
            primary_score = {
                "cover": row[f"cover_score_{slot + 1}"],
                "rtguide": row[f"rtguide_score_{slot + 1}"],
                "joint": row[f"joint_score_{slot + 1}"],
            }.get(mode, float("nan"))
            row[f"score_valid_{slot + 1}"] = int(np.isfinite(primary_score))
        return row

    def _log_history_selection(
        self,
        *,
        mode,
        local_count,
        candidate_count,
        requested_iterations,
        iteration_rows,
        selected_pairs,
        projection_time_seconds,
        marginal_time_seconds,
        scoring_time_seconds,
    ):
        event_id = int(self.history_selection_map_event)
        rows = []
        for row in iteration_rows:
            row = dict(row)
            row["map_event"] = event_id
            row["mode"] = mode
            rows.append(row)
        self._append_history_rows(
            "history_selection_iterations.csv", HISTORY_SELECTION_ITERATION_FIELDS, rows
        )
        usage = summarize_history_usage(selected_pairs, candidate_count)
        self._append_history_rows(
            "history_selection_maps.csv",
            HISTORY_SELECTION_MAP_FIELDS,
            [{
                "map_event": event_id,
                "mode": mode,
                "local_count": int(local_count),
                "candidate_count": int(candidate_count),
                "requested_iterations": int(requested_iterations),
                "completed_iterations": len(iteration_rows),
                **usage,
                "projection_time_ms": float(projection_time_seconds) * 1000.0,
                "marginal_time_ms": float(marginal_time_seconds) * 1000.0,
                "scoring_time_ms": float(scoring_time_seconds) * 1000.0,
                "fallback_iterations": sum(
                    bool(row["fallback_reason"]) for row in iteration_rows
                ),
            }],
        )
        self.history_selection_map_event += 1

    def _build_coverage_map_state(self, current_window, history_ids, mode):
        start_time = time.perf_counter()
        xyz = self.gaussians.get_xyz.detach()
        local_projections = list(
            compute_view_directions(xyz, self.viewpoints, current_window).values()
        )
        history_projections = list(
            compute_view_directions(xyz, self.viewpoints, history_ids).values()
        )
        candidates = build_local_coverage(
            int(xyz.shape[0]), local_projections, history_projections
        )
        state_kwargs = {"lambda_low": self.rtguide_lambda_low}
        fallback_reason = ""
        if mode == "joint":
            uncertainty = getattr(self.gaussians, "gaussian_uncertainty", None)
            uncertainty_valid = getattr(self.gaussians, "uncertainty_valid", None)
            if uncertainty is None or uncertainty_valid is None:
                fallback_reason = "uncertainty_not_initialized"
            elif (
                uncertainty.ndim != 1
                or uncertainty_valid.ndim != 1
                or uncertainty.shape != uncertainty_valid.shape
                or uncertainty.shape[0] != xyz.shape[0]
            ):
                fallback_reason = "uncertainty_state_mismatch"
            else:
                summary = summarize_uncertainty(
                    uncertainty,
                    uncertainty_valid,
                    alpha=self.rtguide_alpha,
                    min_valid=self.rtguide_min_valid_gaussians,
                )
                if summary is None:
                    fallback_reason = "uncertainty_invalid_or_constant"
                else:
                    q_norm, joint_valid = normalize_rtguide_quality(uncertainty, summary)
                    state_kwargs.update({
                        "q_norm": q_norm,
                        "joint_valid": joint_valid,
                        "uncertainty_summary": summary,
                    })
        state = CoverageMapState(candidates, **state_kwargs)
        return state, fallback_reason, time.perf_counter() - start_time

    def _select_rtguide_history(self, current_window):
        current_set = set(int(item) for item in current_window)
        history_ids = [int(frame_id) for frame_id in self.viewpoints]
        if not self.rtguide_include_current_window:
            history_ids = [frame_id for frame_id in history_ids if frame_id not in current_set]
        result = {
            "history_ids": history_ids,
            "include_current_window": bool(self.rtguide_include_current_window),
            "scores": [],
            "pool_ids": [],
            "fallback_reason": "",
            "summary": uncertainty_stats_dict(None),
        }
        if self.rtguide_mode != "history_only":
            result["fallback_reason"] = "unsupported_mode"
            return result
        if len(history_ids) == 0:
            result["fallback_reason"] = "history_empty"
            return result

        uncertainty = getattr(self.gaussians, "gaussian_uncertainty", None)
        uncertainty_valid = getattr(self.gaussians, "uncertainty_valid", None)
        if uncertainty is None or uncertainty_valid is None:
            result["fallback_reason"] = "uncertainty_not_initialized"
            return result
        if (
            uncertainty.ndim != 1
            or uncertainty_valid.ndim != 1
            or uncertainty.shape != uncertainty_valid.shape
            or uncertainty.shape[0] != self.gaussians.get_xyz.shape[0]
        ):
            result["fallback_reason"] = "uncertainty_state_mismatch"
            return result

        summary = summarize_uncertainty(
            uncertainty,
            uncertainty_valid,
            alpha=self.rtguide_alpha,
            min_valid=self.rtguide_min_valid_gaussians,
        )
        result["summary"] = uncertainty_stats_dict(summary)
        if summary is None:
            result["fallback_reason"] = "uncertainty_invalid_or_constant"
            return result

        ranked = rank_history_candidates(
            self.gaussians.get_xyz.detach(),
            uncertainty,
            uncertainty_valid,
            self.viewpoints,
            history_ids,
            pool_size=len(history_ids),
            alpha=self.rtguide_alpha,
            lambda_low=self.rtguide_lambda_low,
            min_valid=self.rtguide_min_valid_gaussians,
        )
        result["scores"] = [self._rtguide_candidate_dict(item) for item in ranked]
        pool_size = min(max(2, self.rtguide_history_pool_size), len(ranked))
        result["pool_ids"] = [item.frame_id for item in ranked[:pool_size]]
        if len(result["pool_ids"]) == 0:
            result["fallback_reason"] = "history_pool_empty"
        return result

    def _log_rtguide_selection(self, selection, iteration_rows, actual_counts, rtguide_counts):
        event_id = int(self.rtguide_map_event)
        candidate_rows = []
        for candidate in selection["scores"]:
            frame_id = int(candidate["frame_id"])
            candidate_rows.append({
                "map_event": event_id,
                "frame_id": frame_id,
                "score": candidate["score"],
                "n_high": candidate["n_high"],
                "n_low": candidate["n_low"],
                "n_visible": candidate["n_visible"],
                "pool_rank": candidate["rank"] if frame_id in selection["pool_ids"] else "",
                "in_top_pool": int(frame_id in selection["pool_ids"]),
                "rtguide_sampled_count": int(rtguide_counts.get(frame_id, 0)),
                "actual_sampled_count": int(actual_counts.get(frame_id, 0)),
            })
        self._append_rtguide_rows(
            "rtguide_candidates.csv",
            [
                "map_event", "frame_id", "score", "n_high", "n_low", "n_visible",
                "pool_rank", "in_top_pool", "rtguide_sampled_count", "actual_sampled_count",
            ],
            candidate_rows,
        )
        for row in iteration_rows:
            row["map_event"] = event_id
        self._append_rtguide_rows(
            "rtguide_selection.csv",
            [
                "map_event", "iteration", "baseline_frame_1", "baseline_frame_2",
                "rtguide_frame_1", "rtguide_frame_2", "actual_frame_1", "actual_frame_2",
                "overlap_count", "overlap_ratio", "fallback_reason",
            ],
            iteration_rows,
        )
        self.rtguide_map_event += 1


    def process_track_data(self, packet):
        if not hasattr(self, "projection_matrix"):
            H, W = packet["images"].shape[-2:]
            self.K = K = list(packet["intrinsics"][0]) + [W, H]
            self.projection_matrix = getProjectionMatrix2(znear=0.01, zfar=100.0, fx=K[0], fy=K[1], cx=K[2], cy=K[3], W=W, H=H).transpose(0, 1).cuda()

        if packet['pose_updates'] is not None:
            with torch.no_grad():
                tstamps = packet['tstamp']
                indices = (tstamps.unsqueeze(1) == self.gaussians.unique_kfIDs.unsqueeze(0)).nonzero()[:, 0]
                updates = packet['pose_updates'].cuda()[indices]
                updates_scale = packet['scale_updates'].cuda()[indices]

                xyz = self.gaussians.get_xyz
                xyz = (updates * xyz) / updates_scale
                self.gaussians._xyz[:] = xyz

                scale = self.gaussians.get_scaling
                scale = scale / updates_scale
                self.gaussians._scaling[:] = self.gaussians.scaling_inverse_activation(scale)
 
                rot = SO3(self.gaussians.get_rotation)
                rot = SO3(updates.data[:,3:]) * rot
                self.gaussians._rotation[:] = rot.data

        w2c = SE3(packet["poses"]).matrix().cuda()
        for i, idx in enumerate(packet['viz_idx']):
            idx = idx.item()
            idx = packet['tstamp'][i].item()
            tstamp = packet['tstamp'][i].item()
            viewpoint = Camera.init_from_tracking(packet["images"][i]/255.0, packet["depths"][i], packet["normals"][i], w2c[i], idx, self.projection_matrix, self.K, tstamp)
            if idx not in self.current_window:
                self.current_window = [idx] + self.current_window[:-1] if len(self.current_window) > 10 else [idx] + self.current_window
                if not self.initialized:
                    self.reset()
                    self.viewpoints[idx] = viewpoint
                    self.add_next_kf(0, viewpoint, depth_map=packet["depths"][0].numpy(), init=True)
                    self.initialize_map(0, viewpoint)
                    self.initialized = True
                elif idx not in self.viewpoints:
                    self.viewpoints[idx] = viewpoint
                    self.add_next_kf(idx, viewpoint, depth_map=packet["depths"][i].numpy())
                else:
                    self.viewpoints[idx] = viewpoint

        map_audit = {} if (self.replay_recorder is not None or self.replay_reader is not None) else None
        self.map(self.current_window, iters=10, audit=map_audit)
        if map_audit is not None:
            event_id = packet.get("replay_event_id", packet.get("event_id"))
            audit_record = {"event_id": event_id, **map_audit}
            self.audit_log.append(audit_record)
            if self.replay_recorder is not None and event_id is not None:
                self.replay_recorder.record_audit(event_id, map_audit)
        # self.map(self.current_window, iters=1, prune=True)

        if self.use_gui:
            keyframes = [self.viewpoints[kf_idx] for kf_idx in self.current_window]
            current_window_dict = {}
            current_window_dict[self.current_window[0]] = self.current_window[1:]
            self.q_main2vis.put(
                gui_utils.GaussianPacket(
                    gaussians=clone_obj(self.gaussians),
                    current_frame=viewpoint,
                    keyframes=keyframes,
                    kf_window=current_window_dict,
                    gtcolor=viewpoint.original_image,
                    gtdepth=viewpoint.depth.numpy()))

    def finalize(self):
        self.color_refinement(iteration_total=self.gaussians.max_steps)
        self.gaussians.save_ply(f'{self.save_dir}/3dgs_final.ply')

        poses_cw = []
        for view in self.viewpoints.values():
            T_w2c = np.eye(4)
            T_w2c[0:3, 0:3] = view.R.cpu().numpy()
            T_w2c[0:3, 3] = view.T.cpu().numpy()
            poses_cw.append(np.hstack(([view.tstamp], to_se3_vec(T_w2c))))
        poses_cw.sort(key=lambda x: x[0])
        return np.stack(poses_cw)

    @torch.no_grad()
    def eval_rendering(self, gtimages, gtdepthdir, traj, kf_idx):
        eval_rendering(gtimages, gtdepthdir, traj, self.gaussians,self.save_dir, self.background,
            self.projection_matrix, self.K, kf_idx, iteration="after_opt")
        eval_rendering_kf(self.viewpoints, self.gaussians, self.save_dir, self.background, iteration="after_opt")

    def add_next_kf(self, frame_idx, viewpoint, init=False, scale=2.0, depth_map=None):
        if self.replay_reader is not None:
            initial = self.replay_reader.load_initialization(frame_idx)
            initial = {
                key: value.to(device="cuda") if isinstance(value, torch.Tensor) else value
                for key, value in initial.items()
            }
            self.gaussians.extend_from_pcd(
                initial["fused_point_cloud"],
                initial["features"],
                initial["scales"],
                initial["rots"],
                initial["opacities"],
                kf_id=frame_idx,
            )
            return

        fused_point_cloud, features, scales, rots, opacities = self.gaussians.create_pcd_from_image(
            viewpoint, init, scale=scale, depthmap=depth_map
        )
        if self.replay_recorder is not None:
            self.replay_recorder.record_initialization(
                frame_idx,
                {
                    "fused_point_cloud": fused_point_cloud,
                    "features": features,
                    "scales": scales,
                    "rots": rots,
                    "opacities": opacities,
                    "kf_id": int(frame_idx),
                    "init": bool(init),
                },
            )
        self.gaussians.extend_from_pcd(
            fused_point_cloud, features, scales, rots, opacities, kf_id=frame_idx
        )

    @staticmethod
    def _capture_viewpoint(viewpoint):
        return {
            "uid": int(viewpoint.uid),
            "tstamp": int(round(float(viewpoint.tstamp))),
            "original_image": _cpu_copy(viewpoint.original_image),
            "depth": _cpu_copy(viewpoint.depth),
            "normal": _cpu_copy(viewpoint.normal),
            "R": _cpu_copy(viewpoint.R),
            "T": _cpu_copy(viewpoint.T),
            "cam_rot_delta": _cpu_copy(viewpoint.cam_rot_delta),
            "cam_trans_delta": _cpu_copy(viewpoint.cam_trans_delta),
            "exposure_a": _cpu_copy(viewpoint.exposure_a),
            "exposure_b": _cpu_copy(viewpoint.exposure_b),
            "fx": float(viewpoint.fx),
            "fy": float(viewpoint.fy),
            "cx": float(viewpoint.cx),
            "cy": float(viewpoint.cy),
            "FoVx": float(viewpoint.FoVx),
            "FoVy": float(viewpoint.FoVy),
            "image_height": int(viewpoint.image_height),
            "image_width": int(viewpoint.image_width),
        }

    def _restore_viewpoint(self, state):
        pose = torch.eye(4, device="cuda")
        pose[:3, :3] = state["R"].to(device="cuda")
        pose[:3, 3] = state["T"].to(device="cuda")
        viewpoint = Camera.init_from_tracking(
            state["original_image"],
            state["depth"],
            state["normal"],
            pose,
            state["uid"],
            self.projection_matrix,
            self.K,
            state["tstamp"],
        )
        with torch.no_grad():
            viewpoint.cam_rot_delta.copy_(state["cam_rot_delta"].to(device="cuda"))
            viewpoint.cam_trans_delta.copy_(state["cam_trans_delta"].to(device="cuda"))
            viewpoint.exposure_a.copy_(state["exposure_a"].to(device="cuda"))
            viewpoint.exposure_b.copy_(state["exposure_b"].to(device="cuda"))
        return viewpoint

    def capture_snapshot(self):
        """Capture all backend state needed for an isolated Oracle branch."""

        return {
            "gaussians": self.gaussians.capture_training_state(),
            "iteration_count": int(self.iteration_count),
            "current_window": [int(item) for item in self.current_window],
            "initialized": bool(self.initialized),
            "K": [float(item) for item in self.K] if hasattr(self, "K") else None,
            "projection_matrix": _cpu_copy(getattr(self, "projection_matrix", None)),
            "rng_state": capture_rng_state(),
            "viewpoints": {
                int(key): self._capture_viewpoint(viewpoint)
                for key, viewpoint in self.viewpoints.items()
            },
        }

    def restore_snapshot(self, snapshot):
        """Restore a previously captured backend snapshot."""

        self.gaussians.restore_training_state(snapshot["gaussians"])
        self.iteration_count = int(snapshot["iteration_count"])
        self.current_window = [int(item) for item in snapshot["current_window"]]
        self.initialized = bool(snapshot["initialized"])
        if snapshot["K"] is not None:
            self.K = list(snapshot["K"])
            self.projection_matrix = snapshot["projection_matrix"].to(device="cuda")
        restore_rng_state(snapshot["rng_state"])
        self.viewpoints = {
            int(key): self._restore_viewpoint(value)
            for key, value in snapshot["viewpoints"].items()
        }

    def snapshot_fingerprint(self):
        return canonical_state_fingerprint(self.capture_snapshot())

    def save_snapshot(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.capture_snapshot(), path)

    def load_snapshot(self, path):
        self.restore_snapshot(torch.load(path, map_location="cpu"))

    def reset(self):
        self.iteration_count = 0
        self.current_window = []
        self.initialized = False
        # remove all gaussians
        self.gaussians.prune_points(self.gaussians.unique_kfIDs >= 0)

    def initialize_map(self, cur_frame_idx, viewpoint):
        for mapping_iteration in range(self.init_itr_num):
            self.iteration_count += 1
            render_pkg = render(viewpoint, self.gaussians, self.background)
            (image, viewspace_point_tensor, visibility_filter, radii, depth, n_touched) = (
                render_pkg["render"],
                render_pkg["viewspace_points"],
                render_pkg["visibility_filter"],
                render_pkg["radii"],
                render_pkg["depth"],
                render_pkg["n_touched"]
            )
            loss_init = get_loss_mapping_rgbd(self.config, image, depth, viewpoint)
            loss_init.backward()

            with torch.no_grad():
                self.gaussians.max_radii2D[visibility_filter] = torch.max(
                    self.gaussians.max_radii2D[visibility_filter],
                    radii[visibility_filter],
                )
                self.gaussians.add_densification_stats(
                    viewspace_point_tensor, visibility_filter
                )
                if mapping_iteration % self.init_gaussian_update == 0:
                    self.gaussians.densify_and_prune(
                        self.opt_params.densify_grad_threshold,
                        self.init_gaussian_th,
                        self.init_gaussian_extent,
                        None,
                    )

                if self.iteration_count == self.init_gaussian_reset:
                    self.gaussians.reset_opacity()

                self.gaussians.optimizer.step()
                self.gaussians.optimizer.zero_grad(set_to_none=True)

        Log("Initialized map")
        return render_pkg

    def map_views(self, viewpoint_ids, iters, audit=None):
        viewpoint_ids = [int(item) for item in viewpoint_ids]
        if len(viewpoint_ids) == 0 or iters <= 0:
            return mapping_iteration_budget(len(viewpoint_ids), max(0, iters))
        viewpoints = [self.viewpoints[kf_idx] for kf_idx in viewpoint_ids]
        stats = mapping_iteration_budget(len(viewpoints), iters)
        for _ in range(iters):
            self.iteration_count += 1

            loss_mapping = 0
            viewspace_point_tensor_acm = []
            visibility_filter_acm = []
            radii_acm = []

            for viewpoint in viewpoints:
                render_pkg = render(viewpoint, self.gaussians, self.background)
                image, viewspace_point_tensor, visibility_filter, radii, depth, n_touched = (
                    render_pkg["render"],
                    render_pkg["viewspace_points"],
                    render_pkg["visibility_filter"],
                    render_pkg["radii"],
                    render_pkg["depth"],
                    render_pkg["n_touched"])

                loss_mapping += self.lambda_dnormal * get_loss_normal(depth, viewpoint) / 10.
                loss_mapping += get_loss_mapping_rgbd(self.config, image, depth, viewpoint)
                viewspace_point_tensor_acm.append(viewspace_point_tensor)
                visibility_filter_acm.append(visibility_filter)
                radii_acm.append(radii)

            scaling = self.gaussians.get_scaling
            isotropic_loss = torch.abs(scaling - scaling.mean(dim=1).view(-1, 1))
            loss_mapping += 10 * isotropic_loss.mean()
            loss_mapping.backward()
            ## Deinsifying / Pruning Gaussians
            with torch.no_grad():
                for idx in range(len(viewspace_point_tensor_acm)):
                    self.gaussians.max_radii2D[visibility_filter_acm[idx]] = torch.max(
                        self.gaussians.max_radii2D[visibility_filter_acm[idx]],
                        radii_acm[idx][visibility_filter_acm[idx]],
                    )
                    self.gaussians.add_densification_stats(
                        viewspace_point_tensor_acm[idx], visibility_filter_acm[idx]
                    )

                update_gaussian = self.iteration_count % self.gaussian_update_every == self.gaussian_update_offset
                if update_gaussian:
                    self.gaussians.densify_and_prune(
                        self.opt_params.densify_grad_threshold,
                        self.gaussian_th,
                        self.gaussian_extent,
                        self.size_threshold,
                    )

                ## Opacity reset
                self.gaussian_reset = 501
                if (self.iteration_count % self.gaussian_reset) == 0 and (not update_gaussian):
                    Log("Resetting the opacity of non-visible Gaussians")
                    self.gaussians.reset_opacity_nonvisible(visibility_filter_acm)

                xyz_before_step = None
                xyz_step_valid = False
                if self.track_gaussian_uncertainty:
                    xyz_before_step = self.gaussians.get_xyz.detach().clone()
                    xyz_step_valid = (
                        self.gaussians._xyz.grad is not None
                        and self.gaussians._xyz.grad.shape == self.gaussians._xyz.shape
                    )
                self.gaussians.optimizer.step()
                if self.track_gaussian_uncertainty:
                    self.gaussians.record_optimizer_xyz_update(
                        xyz_before_step,
                        self.gaussians.get_xyz.detach(),
                        valid=xyz_step_valid,
                    )
                self.gaussians.optimizer.zero_grad(set_to_none=True)
                # self.gaussians.update_learning_rate(self.iteration_count)

        if audit is not None:
            for key, value in stats.items():
                audit[key] = int(audit.get(key, 0) + value)
            audit.setdefault("viewpoint_ids", []).extend(viewpoint_ids)
        return stats

    def map(self, current_window, iters, prune=False, audit=None):
        if len(current_window) == 0 or iters <= 0:
            return

        # Keep the original HI-SLAM2 path byte-for-byte in behavior when the
        # feature is disabled.  Hybrid mode also uses this path before its
        # configured switch point, while still accumulating uncertainty.
        mode = self.history_selection_mode
        rtguide_phase_active = self._rtguide_phase_active()
        if self.track_gaussian_uncertainty:
            self.gaussians.begin_uncertainty_accumulation()

        if mode == "random" or (mode == "rtguide" and not rtguide_phase_active):
            random_viewpoint_ids = [
                cam_idx for cam_idx in self.viewpoints if cam_idx not in set(current_window)
            ]
            history_iteration_rows = []
            selected_pairs = []
            for iteration in range(iters):
                selected_history = sample_baseline_history(random_viewpoint_ids, count=2)
                selected_ids = list(current_window) + selected_history
                step_audit = {
                    "selection_policy": "baseline",
                    "current_window": [int(item) for item in current_window],
                    "historical": [int(item) for item in selected_history],
                    "iteration_before": int(self.iteration_count),
                    "gaussians_before": int(self.gaussians.get_xyz.shape[0]),
                }
                self.map_views(selected_ids, iters=1, audit=step_audit)
                step_audit["iteration_after"] = int(self.iteration_count)
                step_audit["gaussians_after"] = int(self.gaussians.get_xyz.shape[0])
                fallback_reason = "rtguide_phase_inactive" if mode == "rtguide" else ""
                history_iteration_rows.append(self._history_iteration_row(
                    mode=mode,
                    iteration=iteration,
                    baseline_history=selected_history,
                    selected_history=selected_history,
                    fallback_reason=fallback_reason,
                ))
                selected_pairs.append(selected_history)
                if audit is not None:
                    audit.setdefault("steps", []).append(step_audit)
                    for key in ("frame_renders", "backward_passes", "optimizer_steps"):
                        audit[key] = int(audit.get(key, 0) + step_audit[key])
            if self.track_gaussian_uncertainty:
                self.gaussians.finish_uncertainty_accumulation()
                if audit is not None:
                    audit["rtguide"] = {
                        "active": False,
                        "start_ratio": float(self.rtguide_start_ratio),
                        "progress": len(self.viewpoints) / float(self.rtguide_total_keyframes)
                        if self.rtguide_total_keyframes > 0 else 0.0,
                    }
            self._log_history_selection(
                mode=mode,
                local_count=len(current_window),
                candidate_count=len(random_viewpoint_ids),
                requested_iterations=iters,
                iteration_rows=history_iteration_rows,
                selected_pairs=selected_pairs,
                projection_time_seconds=0.0,
                marginal_time_seconds=0.0,
                scoring_time_seconds=0.0,
            )
            return

        if mode == "rtguide":
            selection_start_time = time.perf_counter()
            selection = self._select_rtguide_history(current_window)
            scoring_time_seconds = time.perf_counter() - selection_start_time
            history_ids = selection["history_ids"]
            pool_ids = selection["pool_ids"]
            selection_valid = not selection["fallback_reason"]
            iteration_rows = []
            history_iteration_rows = []
            selected_pairs = []
            actual_counts = {}
            rtguide_counts = {}
            rtguide_score_by_id = {
                int(item["frame_id"]): float(item["score"])
                for item in selection["scores"]
            }

            if selection_valid:
                top10 = selection["scores"][:10]
                Log(
                    "RT-GuIDE history pool top-{}: {}".format(
                        len(pool_ids),
                        [(item["frame_id"], item["score"]) for item in top10],
                    )
                )
            else:
                Log("RT-GuIDE fallback to baseline history sampling: {}".format(selection["fallback_reason"]))

            for iteration in range(iters):
                if selection_valid:
                    if self.rtguide_fixed_top_k > 0:
                        # Consume the same baseline sampler budget for replay
                        # comparability, but use the scored top-2 frames fixed
                        # throughout this map() call.
                        baseline_ids = [
                            frame_id for frame_id in history_ids if frame_id not in set(current_window)
                        ]
                        baseline_history = sample_baseline_history(
                            baseline_ids, count=2, allow_replacement=True
                        )
                        rtguide_history = pool_ids[: self.rtguide_fixed_top_k]
                    else:
                        baseline_history, rtguide_history = sample_paired_history(
                            history_ids, pool_ids, count=2
                        )
                else:
                    # Use the baseline sampler during selector fallbacks. When
                    # one candidate exists, use it twice so the selector still
                    # fills both historical mapping slots.
                    baseline_ids = [
                        frame_id for frame_id in history_ids if frame_id not in set(current_window)
                    ]
                    baseline_history = sample_baseline_history(
                        baseline_ids, count=2, allow_replacement=True
                    )
                    rtguide_history = []
                required = (
                    self.rtguide_fixed_top_k
                    if self.rtguide_include_current_window and self.rtguide_fixed_top_k > 0
                    else (2 if history_ids else 0)
                )
                if selection_valid and len(rtguide_history) >= required:
                    selected_history = baseline_history if self.rtguide_shadow_only else rtguide_history
                else:
                    selected_history = baseline_history
                    if selection_valid:
                        selection_valid = False
                        selection["fallback_reason"] = "sampling_pool_insufficient"

                if (
                    self.rtguide_include_current_window
                    and not self.rtguide_shadow_only
                    and selection_valid
                ):
                    selected_ids = list(selected_history)
                else:
                    selected_ids = list(current_window) + selected_history
                step_audit = {
                    "selection_policy": "rtguide",
                    "current_window": [int(item) for item in current_window],
                    "mapping_frame_ids": [int(item) for item in selected_ids],
                    "historical": [int(item) for item in selected_history],
                    "baseline_historical": [int(item) for item in baseline_history],
                    "rtguide_historical": [int(item) for item in rtguide_history],
                    "iteration_before": int(self.iteration_count),
                    "gaussians_before": int(self.gaussians.get_xyz.shape[0]),
                }
                self.map_views(selected_ids, iters=1, audit=step_audit)
                step_audit["iteration_after"] = int(self.iteration_count)
                step_audit["gaussians_after"] = int(self.gaussians.get_xyz.shape[0])

                baseline_set = set(baseline_history)
                rtguide_set = set(rtguide_history)
                actual_set = set(selected_history)
                overlap_count = len(baseline_set & rtguide_set)
                denominator = max(1, min(2, len(history_ids)))
                iteration_rows.append({
                    "iteration": iteration,
                    "baseline_frame_1": baseline_history[0] if len(baseline_history) > 0 else "",
                    "baseline_frame_2": baseline_history[1] if len(baseline_history) > 1 else "",
                    "rtguide_frame_1": rtguide_history[0] if len(rtguide_history) > 0 else "",
                    "rtguide_frame_2": rtguide_history[1] if len(rtguide_history) > 1 else "",
                    "actual_frame_1": selected_history[0] if len(selected_history) > 0 else "",
                    "actual_frame_2": selected_history[1] if len(selected_history) > 1 else "",
                    "overlap_count": overlap_count,
                    "overlap_ratio": overlap_count / denominator,
                    "fallback_reason": selection["fallback_reason"],
                })
                history_iteration_rows.append(self._history_iteration_row(
                    mode=mode,
                    iteration=iteration,
                    baseline_history=baseline_history,
                    selected_history=selected_history,
                    rtguide_scores=rtguide_score_by_id,
                    fallback_reason=selection["fallback_reason"],
                ))
                selected_pairs.append(selected_history)
                for frame_id in actual_set:
                    actual_counts[frame_id] = actual_counts.get(frame_id, 0) + 1
                for frame_id in rtguide_set:
                    rtguide_counts[frame_id] = rtguide_counts.get(frame_id, 0) + 1

                if audit is not None:
                    audit.setdefault("steps", []).append(step_audit)
                    for key in ("frame_renders", "backward_passes", "optimizer_steps"):
                        audit[key] = int(audit.get(key, 0) + step_audit.get(key, 0))

            if self.track_gaussian_uncertainty:
                self.gaussians.finish_uncertainty_accumulation()
            self._log_rtguide_selection(selection, iteration_rows, actual_counts, rtguide_counts)
            self._log_history_selection(
                mode=mode,
                local_count=len(current_window),
                candidate_count=len(history_ids),
                requested_iterations=iters,
                iteration_rows=history_iteration_rows,
                selected_pairs=selected_pairs,
                projection_time_seconds=0.0,
                marginal_time_seconds=0.0,
                scoring_time_seconds=scoring_time_seconds,
            )
            if audit is not None:
                audit["rtguide"] = {
                    "active": True,
                    "mode": self.rtguide_mode,
                    "fixed_top_k": int(self.rtguide_fixed_top_k),
                    "include_current_window": bool(self.rtguide_include_current_window),
                    "shadow_only": bool(self.rtguide_shadow_only),
                    "start_ratio": float(self.rtguide_start_ratio),
                    "progress": len(self.viewpoints) / float(self.rtguide_total_keyframes)
                    if self.rtguide_total_keyframes > 0 else 1.0,
                    "pool_size": len(pool_ids),
                    "pool_ids": [int(item) for item in pool_ids],
                    "fallback_reason": selection["fallback_reason"],
                    **selection["summary"],
                }
            return

        current_set = set(int(item) for item in current_window)
        history_ids = [
            int(frame_id) for frame_id in self.viewpoints if int(frame_id) not in current_set
        ]
        state, joint_fallback_reason, projection_time_seconds = self._build_coverage_map_state(
            current_window, history_ids, mode
        )
        history_iteration_rows = []
        selected_pairs = []
        marginal_time_seconds = 0.0
        score_time_before = state.scoring_time_seconds
        for iteration in range(iters):
            baseline_history = sample_baseline_history(history_ids, count=2)
            marginal_start_time = time.perf_counter()
            pair_scores = select_marginal_history_pair(state, mode=mode)
            marginal_time_seconds += time.perf_counter() - marginal_start_time
            fallback_reason = joint_fallback_reason
            if mode == "joint" and not fallback_reason:
                if any(not np.isfinite(float(item.joint_score)) for item in pair_scores):
                    fallback_reason = "joint_score_invalid"
            if len(pair_scores) < min(2, len(history_ids)) and not fallback_reason:
                fallback_reason = "coverage_pair_insufficient"
            selected_history = [item.frame_id for item in pair_scores]
            if fallback_reason or len(selected_history) < min(2, len(history_ids)):
                selected_history = baseline_history

            step_audit = {
                "selection_policy": mode,
                "current_window": [int(item) for item in current_window],
                "historical": [int(item) for item in selected_history],
                "baseline_historical": [int(item) for item in baseline_history],
                "iteration_before": int(self.iteration_count),
                "gaussians_before": int(self.gaussians.get_xyz.shape[0]),
            }
            self.map_views(list(current_window) + selected_history, iters=1, audit=step_audit)
            step_audit["iteration_after"] = int(self.iteration_count)
            step_audit["gaussians_after"] = int(self.gaussians.get_xyz.shape[0])
            history_iteration_rows.append(self._history_iteration_row(
                mode=mode,
                iteration=iteration,
                baseline_history=baseline_history,
                selected_history=selected_history,
                pair_scores=pair_scores,
                fallback_reason=fallback_reason,
            ))
            selected_pairs.append(selected_history)
            if audit is not None:
                audit.setdefault("steps", []).append(step_audit)
                for key in ("frame_renders", "backward_passes", "optimizer_steps"):
                    audit[key] = int(audit.get(key, 0) + step_audit.get(key, 0))

        if self.track_gaussian_uncertainty:
            self.gaussians.finish_uncertainty_accumulation()
        self._log_history_selection(
            mode=mode,
            local_count=len(current_window),
            candidate_count=len(state.candidates),
            requested_iterations=iters,
            iteration_rows=history_iteration_rows,
            selected_pairs=selected_pairs,
            projection_time_seconds=projection_time_seconds,
            marginal_time_seconds=marginal_time_seconds,
            scoring_time_seconds=state.scoring_time_seconds - score_time_before,
        )

    def color_refinement(self, iteration_total):
        Log("Starting color refinement")

        opt_params = []
        for view in self.viewpoints.values():
            opt_params.append({
                    "params": [view.cam_rot_delta],
                    "lr": self.config["opt_params"]["pose_lr"],
                    "name": "rot_{}".format(view.uid)})
            opt_params.append({
                    "params": [view.cam_trans_delta],
                    "lr": self.config["opt_params"]["pose_lr"],
                    "name": "trans_{}".format(view.uid)})
            if self.config["Training"]["compensate_exposure"]:
                opt_params.append({
                        "params": [view.exposure_a],
                        "lr": self.config["opt_params"]["exposure_lr"],
                        "name": "exposure_a_{}".format(view.uid)})
                opt_params.append({
                        "params": [view.exposure_b],
                        "lr": self.config["opt_params"]["exposure_lr"],
                        "name": "exposure_b_{}".format(view.uid)})
        self.keyframe_optimizers = torch.optim.Adam(opt_params)

        for iteration in (pbar := trange(1, iteration_total + 1)):
            viewpoint_idx_stack = list(self.viewpoints.keys())
            viewpoint_cam_idx = viewpoint_idx_stack.pop(random.randint(0, len(viewpoint_idx_stack) - 1))
            viewpoint_cam = self.viewpoints[viewpoint_cam_idx]
            render_pkg = render(viewpoint_cam, self.gaussians, self.background)
            image, depth = render_pkg["render"], render_pkg["depth"]
            image = (torch.exp(viewpoint_cam.exposure_a)) * image + viewpoint_cam.exposure_b

            gt_image = viewpoint_cam.original_image.cuda()
            loss = (1.0 - self.opt_params.lambda_dssim) * l1_loss(image, gt_image) + self.opt_params.lambda_dssim * (1.0 - ssim(image, gt_image))
            loss += get_loss_mapping_rgbd(self.config, image, depth, viewpoint_cam)
            if iteration < 7000:
                loss += self.lambda_dnormal * get_loss_normal(depth, viewpoint_cam)
            else:
                loss += self.lambda_dnormal * get_loss_normal(depth, viewpoint_cam) / 2
            loss.backward()
            with torch.no_grad():
                self.gaussians.optimizer.step()
                self.gaussians.optimizer.zero_grad(set_to_none=True)
                lr = self.gaussians.update_learning_rate(iteration)

                self.keyframe_optimizers.step()
                self.keyframe_optimizers.zero_grad(set_to_none=True)
                update_pose(viewpoint_cam)

            if self.use_gui and iteration % 50 == 0:
                self.q_main2vis.put(gui_utils.GaussianPacket(gaussians=clone_obj(self.gaussians)))

            pbar.set_description(f"Global GS Refinement lr {lr:.3E} loss {loss.item():.3f}")

        Log("Map refinement done")
