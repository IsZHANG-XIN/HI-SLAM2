import time
import torch
import torch.nn.functional as F

from gaussian.renderer import render
from gaussian.utils.slam_utils import depth_to_normal
from util.map_feedback_utils import build_stable_gaussian_mask, confidence_weighted_downsample


@torch.no_grad()
def render_tracking_feedback(backend, frame_pairs, config):
    cfg = config or {}
    if len(backend.viewpoints) < int(cfg.get("start_after_kf", 15)):
        return None
    selected = list(frame_pairs)[-max(1, int(cfg.get("max_feedback_frames", 2))):]
    outputs = []
    for buffer_idx, tstamp in selected:
        if tstamp not in backend.viewpoints:
            continue
        started = time.perf_counter()
        view = backend.viewpoints[tstamp]
        ids = backend.gaussians.unique_kfIDs
        opacity = backend.gaussians.get_opacity.detach()
        mask = build_stable_gaussian_mask(
            ids, opacity, tstamp, int(cfg.get("min_kf_age",2)),
            float(cfg.get("min_gaussian_opacity",.2)))
        excluded_self = int((ids == int(tstamp)).sum())
        if not bool(mask.any()):
            print(f"[MapFeedback] tstamp={tstamp} no stable Gaussians")
            continue
        pkg = render(view, backend.gaussians, backend.background, gaussian_mask=mask)
        if pkg is None:
            continue
        rgb = pkg["render"].detach()
        depth = pkg["depth"].detach()
        map_normal, _ = depth_to_normal(view, depth, world_frame=False)
        map_normal = map_normal.permute(2,0,1).contiguous().detach()
        observed = view.original_image.to(rgb.device)
        prior_normal = view.normal.to(rgb.device).reshape_as(map_normal)
        front_depth = torch.as_tensor(view.depth, device=rgb.device, dtype=torch.float32).reshape_as(depth[0])
        valid = torch.isfinite(depth[0]) & (depth[0]>.01) & torch.isfinite(map_normal).all(0) & torch.isfinite(prior_normal).all(0)
        rgb_error = (rgb-observed).abs().mean(0)
        q_photo = torch.exp(-rgb_error/max(float(cfg.get("rgb_tau",.1)),1e-6))
        mn = F.normalize(map_normal,dim=0,eps=1e-6)
        pn = F.normalize(prior_normal,dim=0,eps=1e-6)
        normal_cos = (mn*pn).sum(0)
        cos_min = float(cfg.get("normal_cos_min",.6))
        q_normal = ((normal_cos-cos_min)/(1-cos_min+1e-6)).clamp(0,1)
        touched = pkg["n_touched"].detach()
        compatible = touched.numel() == depth[0].numel()
        if not backend._feedback_shape_printed:
            print(f"[MapFeedback] n_touched_shape={tuple(touched.shape)} depth_shape={tuple(depth.shape)}")
            backend._feedback_shape_printed = True
        if compatible:
            touched_image = touched.reshape_as(depth[0]).float()
            q_support = ((touched_image-float(cfg.get("min_touched",1)))/
                         (float(cfg.get("support_saturation",5))-float(cfg.get("min_touched",1))+1e-6)).clamp(0,1)
            touched_mean = float(touched_image.mean())
        else:
            q_support = valid.float()
            touched_mean = -1.
            if not backend._feedback_fallback_warned:
                print("[MapFeedbackFallback] n_touched is not image-aligned; using valid mask")
                backend._feedback_fallback_warned = True
        conf = valid.float()*q_photo*q_normal*q_support
        rel_depth = (depth[0]-front_depth).abs()/front_depth.clamp_min(.01)
        safety = rel_depth < float(cfg.get("max_relative_depth_error",.35))
        final_valid = valid & safety & (normal_cos>cos_min) & (conf>float(cfg.get("confidence_min",.15)))
        max_ratio = float(cfg.get("max_valid_ratio", 1.0))
        if 0 < max_ratio < 1 and bool(final_valid.any()):
            keep_n = max(1, int(final_valid.numel()*max_ratio))
            scores = torch.where(final_valid, conf, torch.full_like(conf, -1))
            keep_flat = torch.zeros(scores.numel(), device=scores.device, dtype=torch.bool)
            keep_flat[torch.topk(scores.reshape(-1), min(keep_n, scores.numel())).indices] = True
            final_valid &= keep_flat.view_as(final_valid)
        conf = torch.where(final_valid,conf,torch.zeros_like(conf))
        disp = depth[0].clamp_min(.01).reciprocal()
        disp_low, normal_low, conf_low, valid_low = confidence_weighted_downsample(
            disp,map_normal,conf,8,float(cfg.get("lowres_conf_min",.1)))
        stats = {
            "tstamp":int(tstamp),"num_total_gaussians":int(ids.numel()),
            "num_stable_gaussians":int(mask.sum()),"stable_gaussian_ratio":float(mask.float().mean()),
            "map_valid_ratio_full":float(final_valid.float().mean()),
            "map_valid_ratio_low":float(valid_low.float().mean()),
            "rgb_error_mean":float(rgb_error.mean()),"normal_cos_mean":float(normal_cos[valid].mean()) if valid.any() else 0.,
            "relative_depth_error_mean":float(rel_depth[valid].mean()) if valid.any() else 0.,
            "map_conf_mean":float(conf.mean()),"map_conf_p90":float(torch.quantile(conf,.9)),
            "n_touched_mean_if_available":touched_mean,
            "feedback_time_ms":1000*(time.perf_counter()-started),
            "excluded_self_gaussians":excluded_self}
        backend.uncertainty_logger.log_map(stats)
        backend.feedback_counter += 1
        debug_every = max(1,int(cfg.get("debug_every",20)))
        if bool(cfg.get("save_debug_maps",True)) and backend.feedback_counter%debug_every==0:
            mono = getattr(view,"mono_conf_low",torch.ones_like(disp_low))
            ba_unc = getattr(view,"depth_cov_low",torch.ones_like(disp_low))
            alpha_mono = getattr(view,"mono_alpha_low",torch.zeros_like(disp_low))
            alpha_map = conf_low*float(cfg.get("map_alpha_abs_max",.02))
            backend.uncertainty_logger.save_maps(tstamp,{
                "map_depth":depth[0],"frontend_depth":front_depth,
                "relative_depth_error":rel_depth,"map_normal_consistency":normal_cos,
                "map_confidence":conf,"map_valid_mask":final_valid.float(),
                "mono_confidence":mono,"ba_uncertainty":ba_unc,
                "alpha_mono":alpha_mono,"alpha_map":alpha_map})
        print(f"[MapFeedback] tstamp={tstamp} stable={int(mask.sum())}/{ids.numel()} valid_low={float(valid_low.float().mean()):.3f} excluded_self_gaussians={excluded_self}")
        outputs.append((buffer_idx,disp_low,normal_low,conf_low,valid_low,stats))
    if not outputs:
        return None
    return {
        "indices":torch.tensor([x[0] for x in outputs],device=outputs[0][1].device),
        "map_disps":torch.stack([x[1] for x in outputs]),
        "map_normals":torch.stack([x[2] for x in outputs]),
        "map_conf":torch.stack([x[3] for x in outputs]),
        "map_valid":torch.stack([x[4] for x in outputs]),
        "version":backend.feedback_version,
        "stats":[x[5] for x in outputs]}
