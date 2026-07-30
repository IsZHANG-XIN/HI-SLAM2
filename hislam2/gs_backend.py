import json
import os
import random
import time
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
from gaussian.utils.gradient_utility_keyframe_selector import (
    GradientUtilityKeyframeSelector,
)
from gaussian.utils.gradient_utility_mapping_controller import (
    GradientUtilityMappingController,
)
from gaussian.utils.one_step_utility_sweep_validator import (
    OneStepUtilitySweepValidator,
)
from gaussian.utils.voxel_covisibility import VoxelCovisibilityIndex
from gaussian.gui import gui_utils, slam_gui

class GSBackEnd(mp.Process):
    def __init__(self, config, save_dir, use_gui=False):
        super().__init__()
        self.config = config
        
        self.iteration_count = 0
        self.viewpoints = {}
        self.current_window = []
        self.initialized = False
        self.save_dir = save_dir
        self.use_gui = use_gui

        self.opt_params = munchify(config["opt_params"])
        self.config["Training"]["monocular"] = False

        self.gaussians = GaussianModel(sh_degree=0, config=self.config)
        self.gaussians.init_lr(6.0)
        self.gaussians.training_setup(self.opt_params)
        self.background = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda")

        self.selection_config = config["Training"].get("keyframe_selection", {})
        self.information_selection_active = bool(
            self.selection_config.get("active", False)
        )
        self.voxel_candidate_count = int(
            self.selection_config.get("voxel_candidate_count", 30)
        )
        self.voxel_covisibility = VoxelCovisibilityIndex(
            self.selection_config.get("voxel_covisibility", {})
        )
        self.gradient_utility_selector = GradientUtilityKeyframeSelector(
            self.selection_config
        )
        self.gradient_utility_controller = (
            GradientUtilityMappingController(
                self.gradient_utility_selector
            )
        )
        self.one_step_utility_validator = OneStepUtilitySweepValidator(
            self.selection_config,
            self.save_dir,
            self.gradient_utility_selector,
        )
        self.gradient_probe_config = self.selection_config.get(
            "gradient_probe", {}
        )
        self.gradient_probe_active = bool(
            self.gradient_probe_config.get("active", True)
        )
        self.gradient_auxiliary_active = bool(
            self.gradient_probe_config.get("apply_auxiliary", True)
        )
        self.mapping_keyframe_policy = str(
            self.gradient_probe_config.get(
                "mapping_keyframe_policy", "auxiliary_top1"
            )
        )
        self.history_keyframe_count = int(
            self.gradient_probe_config.get("history_keyframe_count", 2)
        )
        self.gradient_redundancy_lambda = float(
            self.gradient_probe_config.get("redundancy_lambda", 0.0)
        )
        if self.mapping_keyframe_policy not in {
            "auxiliary_top1",
            "top1_replace",
            "top2_replace",
        }:
            raise ValueError(
                "gradient_probe.mapping_keyframe_policy must be "
                "auxiliary_top1, top1_replace, or top2_replace"
            )
        if self.history_keyframe_count < 0:
            raise ValueError(
                "gradient_probe.history_keyframe_count must be non-negative"
            )
        if self.gradient_redundancy_lambda < 0:
            raise ValueError(
                "gradient_probe.redundancy_lambda must be non-negative"
            )
        self.selection_log_interval = int(
            self.selection_config.get("log_interval", 10)
        )
        self.selection_calls = 0
        self.selection_warning_printed = False
        self.last_mapping_keyframes = []
        self._reset_selection_statistics()
        if self.voxel_candidate_count < 0:
            raise ValueError(
                "keyframe_selection.voxel_candidate_count must be non-negative"
            )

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

    def mapping_view_loss(self, render_pkg, viewpoint):
        """Return the finite, view-dependent loss used by Mapping."""
        rgbd_loss, rgb_loss, depth_loss = get_loss_mapping_rgbd(
            self.config,
            render_pkg["render"],
            render_pkg["depth"],
            viewpoint,
            return_components=True,
        )
        normal_loss = get_loss_normal(
            render_pkg["depth"], viewpoint
        )
        viewpoint_id = int(viewpoint.uid)
        if not bool(torch.isfinite(rgb_loss).all()):
            raise ValueError(
                f"non-finite Mapping RGB loss for keyframe {viewpoint_id}"
            )
        if not bool(torch.isfinite(depth_loss).all()):
            raise ValueError(
                f"non-finite Mapping depth loss for keyframe {viewpoint_id}"
            )
        if not bool(torch.isfinite(rgbd_loss).all()):
            raise ValueError(
                f"non-finite Mapping RGBD loss for keyframe {viewpoint_id}"
            )
        if not bool(torch.isfinite(normal_loss).all()):
            raise ValueError(
                f"non-finite Mapping normal loss for keyframe {viewpoint_id}"
            )
        total = rgbd_loss + self.lambda_dnormal * normal_loss / 10.0
        if not bool(torch.isfinite(total).all()):
            raise ValueError(
                f"non-finite Mapping view loss for keyframe {viewpoint_id}"
            )
        return total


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

        self.map(self.current_window, iters=10)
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
        self._write_selection_statistics()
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
        self.gaussians.extend_from_pcd_seq(
            viewpoint, kf_id=frame_idx, init=init, scale=scale, depthmap=depth_map
        )

    @torch.no_grad()
    def update_voxel_visibility(self, viewpoint, render_pkg):
        if not self.information_selection_active:
            return
        self.voxel_covisibility.update_from_render(
            viewpoint.uid,
            self.gaussians.get_xyz,
            render_pkg["n_touched"],
        )

    def _reset_selection_statistics(self):
        self.selection_statistics = {
            "mapping_iterations": 0,
            "requested_history_slots": 0,
            "gradient_slots": 0,
            "voxel_fallback_slots": 0,
            "random_fallback_slots": 0,
            "unfilled_slots": 0,
        }

    def _write_selection_statistics(self):
        if self.mapping_keyframe_policy not in {
            "top1_replace",
            "top2_replace",
        }:
            return
        statistics = dict(self.selection_statistics)
        requested = statistics["requested_history_slots"]
        statistics["gradient_fill_rate"] = (
            statistics["gradient_slots"] / requested
            if requested
            else 0.0
        )
        statistics["nonrandom_fill_rate"] = (
            statistics["gradient_slots"] / requested
            if requested
            else 0.0
        )
        statistics["mapping_keyframe_policy"] = self.mapping_keyframe_policy
        statistics["history_keyframe_count"] = self.history_keyframe_count
        statistics["redundancy_lambda"] = self.gradient_redundancy_lambda
        output_path = os.path.join(
            self.save_dir, "mapping_selection_stats.json"
        )
        with open(output_path, "w") as stream:
            json.dump(statistics, stream, indent=2)
            stream.write("\n")

    @staticmethod
    def _sample_random_viewpoints(viewpoints, count, excluded_ids=()):
        excluded_ids = {int(value) for value in excluded_ids}
        available = [
            viewpoint
            for viewpoint in viewpoints
            if int(viewpoint.uid) not in excluded_ids
        ]
        sample_count = min(max(0, int(count)), len(available))
        if sample_count == 0:
            return []
        indices = torch.randperm(len(available))[:sample_count]
        return [available[int(index)] for index in indices]

    def _resolve_replacement_history(
        self,
        historical_viewpoints,
        selected,
        count,
    ):
        historical_by_id = {
            int(viewpoint.uid): viewpoint
            for viewpoint in historical_viewpoints
        }
        chosen = []
        sources = []
        used_ids = set()

        def add_keyframe(keyframe_id, source):
            keyframe_id = int(keyframe_id)
            if (
                keyframe_id in used_ids
                or keyframe_id not in historical_by_id
                or len(chosen) >= count
            ):
                return
            chosen.append(historical_by_id[keyframe_id])
            sources.append(source)
            used_ids.add(keyframe_id)

        for item in selected:
            add_keyframe(item["keyframe_id"], "gradient")

        random_fill = self._sample_random_viewpoints(
            historical_viewpoints,
            count - len(chosen),
            excluded_ids=used_ids,
        )
        for viewpoint in random_fill:
            add_keyframe(viewpoint.uid, "random")
        return chosen, sources

    def _record_replacement_statistics(self, requested, sources):
        statistics = self.selection_statistics
        statistics["mapping_iterations"] += 1
        statistics["requested_history_slots"] += requested
        statistics["gradient_slots"] += sources.count("gradient")
        statistics["voxel_fallback_slots"] += sources.count("voxel")
        statistics["random_fallback_slots"] += sources.count("random")
        statistics["unfilled_slots"] += max(0, requested - len(sources))

    def reset(self):
        self.iteration_count = 0
        self.current_window = []
        self.initialized = False
        self.voxel_covisibility.clear()
        self.last_mapping_keyframes = []
        self._reset_selection_statistics()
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

        if self.information_selection_active:
            with torch.no_grad():
                visibility_render = render(
                    viewpoint, self.gaussians, self.background
                )
                self.update_voxel_visibility(viewpoint, visibility_render)

        Log("Initialized map")
        return render_pkg

    def map(self, current_window, iters, prune=False):
        if len(current_window) == 0:
            return

        current_window = [int(keyframe_id) for keyframe_id in current_window]
        viewpoint_stack = [
            self.viewpoints[kf_idx] for kf_idx in current_window
        ]
        current_window_set = set(current_window)
        historical_viewpoints = [
            viewpoint
            for cam_idx, viewpoint in self.viewpoints.items()
            if int(cam_idx) not in current_window_set
        ]
        mapping_keyframe_policy = getattr(
            self, "mapping_keyframe_policy", "auxiliary_top1"
        )
        replacement_active = (
            self.information_selection_active
            and self.gradient_probe_active
            and mapping_keyframe_policy in {
                "top1_replace",
                "top2_replace",
            }
        )
        gradient_history_count = (
            1 if mapping_keyframe_policy == "top1_replace" else 2
        )
        history_count = int(
            getattr(self, "history_keyframe_count", 2)
        )

        for local_iteration in range(iters):
            self.iteration_count += 1

            loss_mapping = 0
            window_mapping_loss = 0
            current_render = None
            viewspace_point_tensor_acm = []
            visibility_filter_acm = []
            radii_acm = []
            selected = None
            selected_topk = []
            diagnostics = []
            prepared = None
            history_sources = []
            history_viewpoints = []
            window_mapping_loss_before = None

            selection_iteration = (
                self.information_selection_active
                and self.gradient_probe_active
                and (
                    replacement_active
                    or self.gradient_utility_selector.should_probe(
                        local_iteration
                    )
                )
            )

            # In replacement mode the window is rendered first so g_W is
            # independent of historical frames. The information slots are
            # chosen afterwards, missing history slots are randomly filled,
            # and all receive the same full Mapping loss as the original
            # random history frames.
            if replacement_active:
                initial_viewpoints = viewpoint_stack
            else:
                random_history = self._sample_random_viewpoints(
                    historical_viewpoints,
                    history_count,
                )
                initial_viewpoints = viewpoint_stack + random_history
                history_viewpoints = random_history
                history_sources = ["random"] * len(random_history)

            for viewpoint in initial_viewpoints:
                render_pkg = render(
                    viewpoint, self.gaussians, self.background
                )
                (
                    image,
                    viewspace_point_tensor,
                    visibility_filter,
                    radii,
                    depth,
                    n_touched,
                ) = (
                    render_pkg["render"],
                    render_pkg["viewspace_points"],
                    render_pkg["visibility_filter"],
                    render_pkg["radii"],
                    render_pkg["depth"],
                    render_pkg["n_touched"],
                )

                viewpoint_id = int(viewpoint.uid)
                if viewpoint_id == current_window[0]:
                    current_render = render_pkg
                view_mapping_loss = self.mapping_view_loss(
                    render_pkg,
                    viewpoint,
                )
                if selection_iteration and viewpoint_id in current_window_set:
                    window_mapping_loss = (
                        window_mapping_loss + view_mapping_loss
                    )

                loss_mapping += view_mapping_loss
                viewspace_point_tensor_acm.append(
                    viewspace_point_tensor
                )
                visibility_filter_acm.append(visibility_filter)
                radii_acm.append(radii)

            if selection_iteration and current_render is not None:
                try:
                    probe_parameters = (
                        self.gradient_utility_controller.probe_parameters(
                            self.gaussians
                        )
                    )
                    window_mapping_loss_before = float(
                        window_mapping_loss.detach()
                    )
                    window_gradients = torch.autograd.grad(
                        window_mapping_loss,
                        probe_parameters,
                        retain_graph=True,
                        create_graph=False,
                        allow_unused=False,
                    )
                    if replacement_active:
                        selected_topk, diagnostics, prepared = (
                            self.gradient_utility_controller
                            .select_topk_by_gradient_utility(
                                self,
                                current_window,
                                current_render,
                                window_gradients,
                                topk=min(
                                    gradient_history_count,
                                    history_count,
                                ),
                                redundancy_lambda=(
                                    self.gradient_redundancy_lambda
                                ),
                            )
                        )
                        selected = (
                            selected_topk[0]
                            if selected_topk
                            else None
                        )
                    else:
                        selected, diagnostics, prepared = (
                            self.gradient_utility_controller
                            .select_by_gradient_utility(
                                self,
                                current_window,
                                current_render,
                                window_gradients,
                            )
                        )
                        selected_topk = (
                            [selected] if selected is not None else []
                        )
                    del window_gradients

                    if (
                        not replacement_active
                        and selected is not None
                        and self.gradient_auxiliary_active
                    ):
                        auxiliary_render = render(
                            selected["viewpoint"],
                            self.gaussians,
                            self.background,
                        )
                        auxiliary_loss = (
                            self.gradient_utility_selector.geometry_loss(
                                auxiliary_render["depth"],
                                selected["viewpoint"],
                                selected["soft_mask"],
                            )
                        )
                        loss_mapping = (
                            loss_mapping
                            + selected["weight"] * auxiliary_loss
                        )
                        del auxiliary_render
                except (RuntimeError, ValueError) as error:
                    if not self.selection_warning_printed:
                        Log(
                            "Gradient-utility keyframe selection failed; "
                            "using the configured fallback"
                        )
                        print(f" - {error}")
                        self.selection_warning_printed = True

            if replacement_active:
                requested = min(history_count, len(historical_viewpoints))
                history_viewpoints, history_sources = (
                    self._resolve_replacement_history(
                        historical_viewpoints,
                        selected_topk,
                        requested,
                    )
                )
                self._record_replacement_statistics(
                    requested, history_sources
                )

                # These are the actual replacement Mapping views. Unlike
                # candidate refresh/probe renders, they contribute the full
                # RGBD/normal loss and densification statistics.
                for viewpoint in history_viewpoints:
                    render_pkg = render(
                        viewpoint, self.gaussians, self.background
                    )
                    (
                        image,
                        viewspace_point_tensor,
                        visibility_filter,
                        radii,
                        depth,
                        n_touched,
                    ) = (
                        render_pkg["render"],
                        render_pkg["viewspace_points"],
                        render_pkg["visibility_filter"],
                        render_pkg["radii"],
                        render_pkg["depth"],
                        render_pkg["n_touched"],
                    )
                    loss_mapping += self.mapping_view_loss(
                        render_pkg,
                        viewpoint,
                    )
                    viewspace_point_tensor_acm.append(
                        viewspace_point_tensor
                    )
                    visibility_filter_acm.append(visibility_filter)
                    radii_acm.append(radii)

            self.last_mapping_keyframes = [
                int(viewpoint.uid)
                for viewpoint in viewpoint_stack + history_viewpoints
            ]
            if (
                not replacement_active
                and selected is not None
                and self.gradient_auxiliary_active
            ):
                self.last_mapping_keyframes.append(
                    selected["keyframe_id"]
                )

            if selection_iteration:
                self.selection_calls += 1
                if (
                    self.selection_log_interval > 0
                    and self.selection_calls
                    % self.selection_log_interval == 0
                ):
                    selected_ids = [
                        item["keyframe_id"] for item in selected_topk
                    ]
                    history_ids = [
                        int(viewpoint.uid)
                        for viewpoint in history_viewpoints
                    ]
                    voxel_ids = (
                        []
                        if prepared is None
                        else prepared["voxel_top_ids"]
                    )
                    refreshed_ids = (
                        []
                        if prepared is None
                        else prepared["refreshed_ids"]
                    )
                    statistics = self.selection_statistics
                    requested_total = statistics[
                        "requested_history_slots"
                    ]
                    fill_rate = (
                        statistics["gradient_slots"]
                        / requested_total
                        if requested_total
                        else 0.0
                    )
                    Log(
                        f"Gradient utility query={current_window[0]}, "
                        f"voxel_top={voxel_ids}, "
                        f"refreshed_top={refreshed_ids}, "
                        f"selected={selected_ids}, "
                        f"history={history_ids}, "
                        f"sources={history_sources}, "
                        f"gradient_fill_rate={fill_rate:.4f}"
                    )
                    for rank, item in enumerate(
                        diagnostics, start=1
                    ):
                        print(
                            " - rank={} id={} support={:.4f} "
                            "reliability={:.4f} alignment={:.4f} "
                            "dot={:.6e} score={:.6e} passed={}".format(
                                rank,
                                item["keyframe_id"],
                                item["support"],
                                item["reliability"],
                                item["alignment"],
                                item["gradient_dot"],
                                item["score"],
                                item["passed"],
                            )
                        )

            scaling = self.gaussians.get_scaling
            isotropic_loss = torch.abs(
                scaling - scaling.mean(dim=1).view(-1, 1)
            )
            loss_mapping += 10 * isotropic_loss.mean()
            loss_mapping.backward()

            # The optional one-step protocol runs only after backward has
            # consumed the live baseline graph. Temporary parameter updates
            # are restored exactly before the real Adam step, while .grad is
            # left untouched.
            if (
                window_mapping_loss_before is not None
                and self.one_step_utility_validator.should_validate(
                    diagnostics,
                    current_window[0],
                )
            ):
                try:
                    validation_summary = (
                        self.one_step_utility_validator.validate_state(
                            self,
                            viewpoint_stack,
                            window_mapping_loss_before,
                            diagnostics,
                        )
                    )
                    if self.one_step_utility_validator.complete:
                        recommended = validation_summary[
                            "recommended_step_size_by_predictor"
                        ]
                        Log(
                            "One-step utility probe complete: "
                            f"recommended_by_predictor={recommended}, "
                            f"output="
                            f"{self.one_step_utility_validator.output_path}"
                        )
                except (RuntimeError, ValueError) as error:
                    Log("One-step utility probe state failed")
                    print(f" - {error}")

            with torch.no_grad():
                for idx in range(len(viewspace_point_tensor_acm)):
                    self.gaussians.max_radii2D[
                        visibility_filter_acm[idx]
                    ] = torch.max(
                        self.gaussians.max_radii2D[
                            visibility_filter_acm[idx]
                        ],
                        radii_acm[idx][visibility_filter_acm[idx]],
                    )
                    self.gaussians.add_densification_stats(
                        viewspace_point_tensor_acm[idx],
                        visibility_filter_acm[idx],
                    )

                update_gaussian = (
                    self.iteration_count
                    % self.gaussian_update_every
                    == self.gaussian_update_offset
                )
                if update_gaussian:
                    self.gaussians.densify_and_prune(
                        self.opt_params.densify_grad_threshold,
                        self.gaussian_th,
                        self.gaussian_extent,
                        self.size_threshold,
                    )

                self.gaussian_reset = 501
                if (
                    self.iteration_count % self.gaussian_reset == 0
                    and not update_gaussian
                ):
                    Log("Resetting the opacity of non-visible Gaussians")
                    self.gaussians.reset_opacity_nonvisible(
                        visibility_filter_acm
                    )

                self.gaussians.optimizer.step()
                self.gaussians.optimizer.zero_grad(set_to_none=True)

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
