import random
import os
import csv
import json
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
from gaussian.utils.hard_keyframe_scheduler import HardKeyframeScheduler
from gaussian.utils.eval_utils import eval_rendering, eval_rendering_kf
from gaussian.gui import gui_utils, slam_gui
from gaussian.utils.map_feedback_renderer import render_tracking_feedback as _render_tracking_feedback
from util.uncertainty_logger import UncertaintyLogger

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
        self.scheduler_cfg = config.get("Training", {}).get("hard_keyframe_scheduler", {})
        self.scheduler_active = self.scheduler_cfg.get("active", False)
        self.scheduler = HardKeyframeScheduler(self.scheduler_cfg, self.scheduler_active)
        self.pose_prior_weight = config.get("opt_params", {}).get("pose_prior_weight", 1e-3)
        self.uncertainty_cfg = config.get("Tracking", {}).get("uncertainty", {})
        self.map_feedback_cfg = self.uncertainty_cfg.get("map_feedback", {}) if self.uncertainty_cfg.get("active", False) else {}
        self.map_feedback_active = bool(self.map_feedback_cfg.get("active", False))
        self.uncertainty_logger = UncertaintyLogger(save_dir, config)
        self.feedback_version = 0
        self.feedback_counter = 0
        self._feedback_shape_printed = False
        self._feedback_fallback_warned = False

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


    @torch.no_grad()
    def render_tracking_feedback(self, frame_indices, config):
        return _render_tracking_feedback(self, frame_indices, config)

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
            viewpoint.pose_cov = packet.get("pose_cov", torch.eye(6).unsqueeze(0))[i].to(viewpoint.device)
            viewpoint.pose_unc_px = float(packet.get("pose_unc_px", torch.zeros(len(packet['viz_idx'])))[i])
            viewpoint.pose_unc_valid = bool(packet.get("pose_unc_valid", torch.zeros(len(packet['viz_idx']),dtype=torch.bool))[i])
            viewpoint.pose_unc_num_edges = int(packet.get("pose_unc_num_edges", torch.zeros(len(packet['viz_idx'])))[i])
            viewpoint.pose_unc_num_pixels = int(packet.get("pose_unc_num_pixels", torch.zeros(len(packet['viz_idx'])))[i])
            viewpoint.pose_unc_condition = float(packet.get("pose_unc_condition", torch.zeros(len(packet['viz_idx'])))[i])
            viewpoint.depth_cov_low = packet.get("depth_cov", torch.ones_like(packet["depths"]))[i].to(viewpoint.device)
            viewpoint.mono_conf_low = packet.get("mono_conf", torch.ones_like(packet["depths"]))[i].to(viewpoint.device)
            viewpoint.mono_alpha_low = packet.get("mono_alpha_map", torch.zeros_like(packet["depths"]))[i].to(viewpoint.device)
            self.scheduler.register_keyframe(idx)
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

        if not self.map_feedback_active:
            return None
        try:
            self.feedback_version += 1
            pairs = [(int(packet["viz_idx"][i]), int(packet["tstamp"][i])) for i in range(len(packet["viz_idx"]))]
            return self.render_tracking_feedback(pairs, self.map_feedback_cfg)
        except Exception as exc:
            print(f"[MapFeedback] warning={exc}; feedback skipped")
            return None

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
        self.gaussians.extend_from_pcd_seq(
            viewpoint, kf_id=frame_idx, init=init, scale=scale, depthmap=depth_map
        )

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

    @torch.no_grad()
    def _update_scheduler_stats(self, view, image, depth, step):
        gt=view.original_image.to(image.device)
        rgb=(1-self.opt_params.lambda_dssim)*l1_loss(image,gt)+self.opt_params.lambda_dssim*(1-ssim(image,gt))
        gt_depth=view.depth.to(depth.device)[None]
        mask=(gt_depth>.01)&(depth>.01)
        dep=torch.abs(1/depth[mask]-1/gt_depth[mask]).mean() if mask.any() else None
        normal=get_loss_normal(depth,view)
        coverage=(depth>.01).float().mean()
        self.scheduler.update_stats(view.uid,float(rgb),float(dep) if dep is not None and torch.isfinite(dep) else None,float(normal) if torch.isfinite(normal) else None,float(coverage),step)

    def _pose_prior(self, view):
        if not (self.scheduler_cfg.get("use_pose_prior",True) and view.pose_unc_valid): return view.cam_trans_delta.sum()*0
        cov=.5*(view.pose_cov+view.pose_cov.T); vals,vecs=torch.linalg.eigh(cov.double())
        vals=vals.clamp(1e-6,1e2)  # precision eigenvalues are <= 1e6
        precision=(vecs*vals.reciprocal().unsqueeze(0))@vecs.T
        current=torch.cat([view.cam_trans_delta,view.cam_rot_delta])
        xi=(view.pose_delta_accum.detach()+current).double()
        return (xi@precision@xi).float()

    @torch.no_grad()
    def _collect_refinement_metrics(self, update_stats=False, step=0):
        """Render every keyframe for paired before/after ablation diagnostics."""
        metrics = {}
        for uid, view in self.viewpoints.items():
            pkg = render(view, self.gaussians, self.background)
            image, depth = pkg["render"], pkg["depth"]
            image = torch.exp(view.exposure_a) * image + view.exposure_b
            gt = view.original_image.to(image.device)
            l1 = l1_loss(image, gt)
            dssim = 1 - ssim(image, gt)
            rgb = (1-self.opt_params.lambda_dssim)*l1 + self.opt_params.lambda_dssim*dssim
            gt_depth = view.depth.to(depth.device)[None]
            mask = (gt_depth > .01) & (depth > .01)
            depth_error = torch.abs(1/depth[mask]-1/gt_depth[mask]).mean() if mask.any() else torch.tensor(float("nan"),device=depth.device)
            normal_error = get_loss_normal(depth, view)
            coverage = (depth > .01).float().mean()
            metrics[int(uid)] = {
                "rgb_error": float(rgb), "l1": float(l1), "dssim": float(dssim),
                "depth_error": float(depth_error), "normal_error": float(normal_error),
                "coverage": float(coverage), "pose_unc_px": float(view.pose_unc_px),
                "pose_unc_valid": bool(view.pose_unc_valid),
            }
            if update_stats:
                self.scheduler.update_stats(uid, float(rgb), float(depth_error) if torch.isfinite(depth_error) else None,
                    float(normal_error) if torch.isfinite(normal_error) else None, float(coverage), step)
        return metrics

    @staticmethod
    def _metric_summary(before, after, ids):
        result = {"count": len(ids)}
        for name in ("rgb_error", "depth_error", "normal_error", "coverage"):
            pairs = [(before[i][name], after[i][name]) for i in ids
                     if np.isfinite(before[i][name]) and np.isfinite(after[i][name])]
            if not pairs:
                continue
            b, a = np.asarray(pairs).T
            delta = a-b
            result[name] = {"before_mean": float(b.mean()), "after_mean": float(a.mean()),
                "delta_mean": float(delta.mean()),
                "relative_change_percent": float(100*delta.mean()/(abs(b.mean())+1e-12)),
                "improved_fraction": float((delta < 0).mean()) if name != "coverage" else float((delta > 0).mean())}
        return result

    def _save_ablation_metrics(self, before, after, pose_deltas, mode_acc):
        save_dir = os.path.join(self.save_dir, "hard_scheduler")
        os.makedirs(save_dir, exist_ok=True)
        ids = sorted(set(before) & set(after))
        valid = [i for i in ids if before[i]["pose_unc_valid"]]
        groups = {"all": ids, "uncertainty_invalid": [i for i in ids if i not in valid]}
        if valid:
            order = sorted(valid, key=lambda i: before[i]["pose_unc_px"])
            chunks = np.array_split(order, 3)
            groups.update({"uncertainty_low": list(chunks[0]), "uncertainty_mid": list(chunks[1]), "uncertainty_high": list(chunks[2])})
        report = {
            "components": {"online_hard_replay": self.scheduler_cfg.get("online_hard_replay",True),
                "offline_hard_refinement": self.scheduler_cfg.get("offline_hard_refinement",True),
                "pose_reliability_gating": self.scheduler_cfg.get("use_pose_reliability_gating",True),
                "pose_prior": self.scheduler_cfg.get("use_pose_prior",True), "ratios": self.scheduler.ratios},
            "paired_improvement": {name:self._metric_summary(before,after,gids) for name,gids in groups.items()},
            "mode_statistics": mode_acc,
        }
        with open(os.path.join(save_dir,"ablation_metrics.json"),"w") as f: json.dump(report,f,indent=2)
        fields=["kf_id","pose_unc_px","pose_unc_valid","sample_count","map_sample_count","pose_sample_count","joint_sample_count","translation_delta_norm","rotation_delta_norm"]
        for metric in ("rgb_error","depth_error","normal_error","coverage"): fields += [f"{metric}_before",f"{metric}_after",f"{metric}_delta"]
        with open(os.path.join(save_dir,"keyframe_improvement.csv"),"w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
            for uid in ids:
                s=self.scheduler.stats[uid]; row={"kf_id":uid,"pose_unc_px":before[uid]["pose_unc_px"],"pose_unc_valid":before[uid]["pose_unc_valid"],
                    "sample_count":s.sample_count,"map_sample_count":s.map_sample_count,"pose_sample_count":s.pose_sample_count,"joint_sample_count":s.joint_sample_count,**pose_deltas[uid]}
                for metric in ("rgb_error","depth_error","normal_error","coverage"):
                    row[f"{metric}_before"]=before[uid][metric]; row[f"{metric}_after"]=after[uid][metric]; row[f"{metric}_delta"]=after[uid][metric]-before[uid][metric]
                writer.writerow(row)
        return report

    def map(self, current_window, iters, prune=False):
        if len(current_window) == 0:
            return

        viewpoint_stack = [self.viewpoints[kf_idx] for kf_idx in current_window]
        random_viewpoint_stack = []

        current_window_set = set(current_window)
        for cam_idx, viewpoint in self.viewpoints.items():
            if cam_idx not in current_window_set:
                random_viewpoint_stack.append(viewpoint)

        for _ in range(iters):
            self.iteration_count += 1

            loss_mapping = 0
            viewspace_point_tensor_acm = []
            visibility_filter_acm = []
            radii_acm = []

            if self.scheduler_active and self.scheduler_cfg.get("online_hard_replay",True):
                self.scheduler.compute_priorities(self.viewpoints.values(),self.iteration_count)
                hist=self.scheduler.sample_online_history([v.uid for v in random_viewpoint_stack],self.iteration_count)
                viewpoints=viewpoint_stack+[self.viewpoints[i] for i in hist]
            else:
                viewpoints = viewpoint_stack + [random_viewpoint_stack[idx] for idx in torch.randperm(len(random_viewpoint_stack))[:2]]
            weighted_losses=[]; reliabilities=[]
            for viewpoint in viewpoints:
                render_pkg = render(viewpoint, self.gaussians, self.background)
                image, viewspace_point_tensor, visibility_filter, radii, depth, n_touched = (
                    render_pkg["render"],
                    render_pkg["viewspace_points"],
                    render_pkg["visibility_filter"],
                    render_pkg["radii"],
                    render_pkg["depth"],
                    render_pkg["n_touched"])

                view_loss=self.lambda_dnormal*get_loss_normal(depth,viewpoint)/10.+get_loss_mapping_rgbd(self.config,image,depth,viewpoint)
                if self.scheduler_active:
                    self._update_scheduler_stats(viewpoint,image.detach(),depth.detach(),self.iteration_count)
                    r=self.scheduler.get_pose_reliability(viewpoint.uid) if self.scheduler_cfg.get("use_pose_reliability_gating",True) else 1.
                    weighted_losses.append(r*view_loss); reliabilities.append(r)
                else:
                    loss_mapping += view_loss
                viewspace_point_tensor_acm.append(viewspace_point_tensor)
                visibility_filter_acm.append(visibility_filter)
                radii_acm.append(radii)

            scaling = self.gaussians.get_scaling
            isotropic_loss = torch.abs(scaling - scaling.mean(dim=1).view(-1, 1))
            if self.scheduler_active and weighted_losses:
                loss_mapping=sum(weighted_losses)*len(weighted_losses)/(sum(reliabilities)+1e-8)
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

                self.gaussians.optimizer.step()
                self.gaussians.optimizer.zero_grad(set_to_none=True)
                # self.gaussians.update_learning_rate(self.iteration_count)

    def color_refinement(self, iteration_total):
        if self.scheduler_active and self.scheduler_cfg.get("offline_hard_refinement",True):
            self._color_refinement_hard(iteration_total)
            return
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

    def _color_refinement_hard(self, iteration_total):
        pose_params=[]; exposure_params=[]
        pose_lr=self.config['opt_params']['pose_lr']*self.scheduler_cfg.get('pose_lr_scale',.25)
        trans_lr=pose_lr*self.scheduler_cfg.get('translation_lr_scale',1.)
        rot_lr=pose_lr*self.scheduler_cfg.get('rotation_lr_scale',1.)
        for v in self.viewpoints.values():
            v.pose_delta_accum.zero_()
            pose_params += [{'params':[v.cam_rot_delta],'lr':rot_lr}, {'params':[v.cam_trans_delta],'lr':trans_lr}]
            if self.config['Training'].get('compensate_exposure',False):
                exposure_params += [{'params':[v.exposure_a],'lr':self.config['opt_params'].get('exposure_lr',.001)}, {'params':[v.exposure_b],'lr':self.config['opt_params'].get('exposure_lr',.001)}]
        self.pose_optimizer=torch.optim.Adam(pose_params)
        self.exposure_optimizer=torch.optim.Adam(exposure_params) if exposure_params else None
        prescan=self.scheduler_cfg.get('prescan',True)
        diagnostics=self.scheduler_cfg.get('save_ablation_metrics',True)
        before_metrics=self._collect_refinement_metrics(update_stats=prescan,step=0) if prescan or diagnostics else {}
        if prescan:
            self.scheduler.compute_priorities(self.viewpoints.values(),0)
            unc=[v.pose_unc_px for v in self.viewpoints.values() if v.pose_unc_valid]
            print(f"[HARD-SCHED-INIT] keyframes={len(self.viewpoints)} valid_uncertainty={len(unc)}")
        lr=0.; ids=list(self.viewpoints)
        pose_budget=int(self.scheduler_cfg.get('pose_refinement_iterations', iteration_total))
        pose_start=int(self.scheduler_cfg.get('pose_refinement_start', 1))
        fine_start=int(self.scheduler_cfg.get('pose_fine_start', iteration_total+1))
        fine_scale=float(self.scheduler_cfg.get('pose_fine_scale',1.))
        gating_mode=self.scheduler_cfg.get('pose_gating_mode','gradient')
        gate_low=float(self.scheduler_cfg.get('pose_gate_low',0.))
        gate_high=float(self.scheduler_cfg.get('pose_gate_high',1.))
        mode_acc={m:{"count":0,"data_loss_sum":0.,"pose_prior_sum":0.,"weighted_pose_prior_sum":0.,"translation_delta_norm_sum":0.,"rotation_delta_norm_sum":0.} for m in ('map-hard','pose-hard','uniform-joint')}
        for iteration in (pbar:=trange(1,iteration_total+1)):
            self.gaussians.optimizer.zero_grad(set_to_none=True); self.pose_optimizer.zero_grad(set_to_none=True)
            if self.exposure_optimizer: self.exposure_optimizer.zero_grad(set_to_none=True)
            self.scheduler.compute_priorities(self.viewpoints.values(),iteration)
            uid,mode=self.scheduler.sample_refinement(ids,iteration); v=self.viewpoints[uid]
            pkg=render(v,self.gaussians,self.background); image,depth=pkg['render'],pkg['depth']
            image=torch.exp(v.exposure_a)*image+v.exposure_b; gt=v.original_image.cuda()
            data=(1-self.opt_params.lambda_dssim)*l1_loss(image,gt)+self.opt_params.lambda_dssim*(1-ssim(image,gt))
            data=data+get_loss_mapping_rgbd(self.config,image,depth,v)
            data=data+self.lambda_dnormal*get_loss_normal(depth,v)*(1 if iteration<7000 else .5)
            reliability=self.scheduler.get_pose_reliability(uid) if self.scheduler_cfg.get('use_pose_reliability_gating',True) else 1.
            prior=self._pose_prior(v)
            # Reliability describes pose trust, not RGB-D supervision. Scaling
            # the whole data term also weakens Gaussian refinement.
            loss=data
            pose_enabled=pose_start <= iteration < pose_start + pose_budget
            step_scale=fine_scale if iteration >= fine_start else 1.
            if self.scheduler_cfg.get('use_pose_reliability_gating',True):
                if gating_mode == 'step':
                    step_scale *= reliability
                elif gating_mode == 'ternary':
                    if reliability < gate_low:
                        pose_enabled=False
                    elif reliability < gate_high:
                        step_scale *= reliability
            if mode!='map-hard' and pose_enabled: loss=loss+self.pose_prior_weight*prior
            finite_loss=bool(torch.isfinite(loss).item())
            if finite_loss and mode!='map-hard' and float(prior)>100*max(float(data),1e-12):
                print(f"[HARD-SCHED-WARN] pose prior is >100x data loss: kf={uid} prior={float(prior):.4g} data={float(data):.4g}")
            if finite_loss:
                loss.backward()
                if pose_enabled and mode in ('pose-hard','uniform-joint') and gating_mode == 'gradient' and reliability != 1.:
                    if v.cam_trans_delta.grad is not None:
                        v.cam_trans_delta.grad.mul_(reliability)
                    if v.cam_rot_delta.grad is not None:
                        v.cam_rot_delta.grad.mul_(reliability)
            else:
                self.scheduler.mark_invalid_loss(uid)
                print(f"[HARD-SCHED-WARN] skipping non-finite loss: iter={iteration} mode={mode} kf={uid}")
            with torch.no_grad():
                if finite_loss and mode in ('map-hard','uniform-joint'): self.gaussians.optimizer.step()
                pose_step=finite_loss and pose_enabled and mode in ('pose-hard','uniform-joint')
                if pose_step: self.pose_optimizer.step()
                if finite_loss and self.exposure_optimizer and mode in ('map-hard','uniform-joint'): self.exposure_optimizer.step()
                lr=self.gaussians.update_learning_rate(iteration)
                if pose_step:
                    if step_scale != 1.:
                        v.cam_trans_delta.mul_(step_scale)
                        v.cam_rot_delta.mul_(step_scale)
                    increment=torch.cat([v.cam_trans_delta.detach(),v.cam_rot_delta.detach()]).clone()
                    v.pose_delta_accum.add_(increment)
                    update_pose(v)
                if finite_loss: self._update_scheduler_stats(v,image.detach(),depth.detach(),iteration)
                trans_norm=float(v.pose_delta_accum[:3].norm()); rot_norm=float(v.pose_delta_accum[3:].norm())
                acc=mode_acc[mode]; acc.setdefault("invalid_loss_count",0)
                if finite_loss:
                    acc["count"]+=1; acc["data_loss_sum"]+=float(data); acc["pose_prior_sum"]+=float(prior)
                    acc["weighted_pose_prior_sum"]+=float(self.pose_prior_weight*prior if mode!='map-hard' else 0.)
                    acc["translation_delta_norm_sum"]+=trans_norm; acc["rotation_delta_norm_sum"]+=rot_norm
                else: acc["invalid_loss_count"]+=1
            if iteration % self.scheduler_cfg.get('log_interval',50)==0:
                s=self.scheduler.stats[uid]
                self.scheduler.record_trace(iteration,uid,mode,float(data),float(prior),trans_norm,rot_norm)
                print(f"[HARD-SCHED] iter={iteration} mode={mode} kf={uid} pose_unc_px={v.pose_unc_px:.4f} reliability={s.pose_reliability:.3f} step_scale={step_scale:.3f} pose_enabled={pose_enabled} map_priority={s.map_priority:.3f} pose_priority={s.pose_priority:.3f} data_loss={float(data):.4f} pose_prior={float(prior):.4f} sample_count={s.sample_count}")
            pbar.set_description(f"Global GS Refinement {mode} lr {lr:.3E} loss {float(loss):.3f}")
        after_metrics=self._collect_refinement_metrics(update_stats=False) if diagnostics else {}
        pose_deltas={int(v.uid):{"translation_delta_norm":float(v.pose_delta_accum[:3].norm()),"rotation_delta_norm":float(v.pose_delta_accum[3:].norm())} for v in self.viewpoints.values()}
        for values in mode_acc.values():
            n=max(1,values["count"])
            for key in ("data_loss_sum","pose_prior_sum","weighted_pose_prior_sum","translation_delta_norm_sum","rotation_delta_norm_sum"):
                values[key.replace("_sum","_mean")]=values[key]/n
        ablation=self._save_ablation_metrics(before_metrics,after_metrics,pose_deltas,mode_acc) if diagnostics else None
        summary=self.scheduler.save_statistics(os.path.join(self.save_dir,'hard_scheduler'),self.viewpoints.values()) if self.scheduler_cfg.get('save_statistics',True) else self.scheduler.totals
        if ablation:
            overall=ablation['paired_improvement']['all']
            print(f"[HARD-ABLATION] rgb_delta={overall.get('rgb_error',{}).get('delta_mean',float('nan')):.6f} depth_delta={overall.get('depth_error',{}).get('delta_mean',float('nan')):.6f} normal_delta={overall.get('normal_error',{}).get('delta_mean',float('nan')):.6f} coverage_delta={overall.get('coverage',{}).get('delta_mean',float('nan')):.6f}")
        print(f"[HARD-SCHED-SUMMARY] {summary}")
        Log("Map refinement done")
