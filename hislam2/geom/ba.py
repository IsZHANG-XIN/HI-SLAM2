import lietorch
import torch
import torch.nn.functional as F
import droid_backends

from .chol import block_solve, schur_solve, schur_solve_mono_prior
import geom.projective_ops as pops

from torch_scatter import scatter_sum


# utility functions for scattering ops
def safe_scatter_add_mat(A, ii, jj, n, m):
    v = (ii >= 0) & (jj >= 0) & (ii < n) & (jj < m)
    return scatter_sum(A[:,v], ii[v]*m + jj[v], dim=1, dim_size=n*m)

def safe_scatter_add_vec(b, ii, n):
    v = (ii >= 0) & (ii < n)
    return scatter_sum(b[:,v], ii[v], dim=1, dim_size=n)

# apply retraction operator to inv-depth maps
def disp_retr(disps, dz, ii):
    ii = ii.to(device=dz.device)
    return disps + scatter_sum(dz, ii, dim=1, dim_size=disps.shape[1])

# apply retraction operator to poses
def pose_retr(poses, dx, ii):
    ii = ii.to(device=dx.device)
    return poses.retr(scatter_sum(dx, ii, dim=1, dim_size=poses.shape[1]))


def BA(target, weight, eta, poses, disps, intrinsics, ii, jj, fixedp=1):
    """ Full Bundle Adjustment """

    B, P, ht, wd = disps.shape
    N = ii.shape[0]
    D = poses.manifold_dim

    ### 1: commpute jacobians and residuals ###
    coords, valid, (Ji, Jj, Jz) = pops.projective_transform(
        poses, disps, intrinsics, ii, jj, jacobian=True)

    r = (target - coords).view(B, N, -1, 1)
    w = .001 * (valid * weight).view(B, N, -1, 1)

    ### 2: construct linear system ###
    Ji = Ji.reshape(B, N, -1, D)
    Jj = Jj.reshape(B, N, -1, D)
    wJiT = (w * Ji).transpose(2,3)
    wJjT = (w * Jj).transpose(2,3)

    Jz = Jz.reshape(B, N, ht*wd, -1)

    Hii = torch.matmul(wJiT, Ji)
    Hij = torch.matmul(wJiT, Jj)
    Hji = torch.matmul(wJjT, Ji)
    Hjj = torch.matmul(wJjT, Jj)

    vi = torch.matmul(wJiT, r).squeeze(-1)
    vj = torch.matmul(wJjT, r).squeeze(-1)

    Ei = (wJiT.view(B,N,D,ht*wd,-1) * Jz[:,:,None]).sum(dim=-1)
    Ej = (wJjT.view(B,N,D,ht*wd,-1) * Jz[:,:,None]).sum(dim=-1)

    w = w.view(B, N, ht*wd, -1)
    r = r.view(B, N, ht*wd, -1)
    wk = torch.sum(w*r*Jz, dim=-1)
    Ck = torch.sum(w*Jz*Jz, dim=-1)

    kx, kk = torch.unique(ii, return_inverse=True)
    M = kx.shape[0]

    # only optimize keyframe poses
    P = P - fixedp
    ii = ii - fixedp
    jj = jj - fixedp

    H = safe_scatter_add_mat(Hii, ii, ii, P, P) + \
        safe_scatter_add_mat(Hij, ii, jj, P, P) + \
        safe_scatter_add_mat(Hji, jj, ii, P, P) + \
        safe_scatter_add_mat(Hjj, jj, jj, P, P)

    E = safe_scatter_add_mat(Ei, ii, kk, P, M) + \
        safe_scatter_add_mat(Ej, jj, kk, P, M)

    v = safe_scatter_add_vec(vi, ii, P) + \
        safe_scatter_add_vec(vj, jj, P)

    C = safe_scatter_add_vec(Ck, kk, M)
    w = safe_scatter_add_vec(wk, kk, M)

    C = C + eta.view(*C.shape) + 1e-7

    H = H.view(B, P, P, D, D)
    E = E.view(B, P, M, D, ht*wd)

    ### 3: solve the system ###
    dx, dz, dzcov = schur_solve(H, E, C, v, w)
    
    ### 4: apply retraction ###
    poses = pose_retr(poses, dx, torch.arange(P) + fixedp)
    disps = disp_retr(disps, dz.view(B,-1,ht,wd), kx)

    disps = torch.where(disps > 10, torch.zeros_like(disps), disps)
    disps = disps.clamp(min=0.001)

    return poses, disps, dzcov


def MoBA(target, weight, eta, poses, disps, intrinsics, ii, jj, fixedp=1, rig=1):
    """ Motion only bundle adjustment """

    B, P, ht, wd = disps.shape
    N = ii.shape[0]
    D = poses.manifold_dim

    ### 1: commpute jacobians and residuals ###
    coords, valid, (Ji, Jj, Jz) = pops.projective_transform(
        poses, disps, intrinsics, ii, jj, jacobian=True)

    r = (target - coords).view(B, N, -1, 1)
    w = .001 * (valid * weight).view(B, N, -1, 1)

    ### 2: construct linear system ###
    Ji = Ji.reshape(B, N, -1, D)
    Jj = Jj.reshape(B, N, -1, D)
    wJiT = (w * Ji).transpose(2,3)
    wJjT = (w * Jj).transpose(2,3)

    Hii = torch.matmul(wJiT, Ji)
    Hij = torch.matmul(wJiT, Jj)
    Hji = torch.matmul(wJjT, Ji)
    Hjj = torch.matmul(wJjT, Jj)

    vi = torch.matmul(wJiT, r).squeeze(-1)
    vj = torch.matmul(wJjT, r).squeeze(-1)

    # only optimize keyframe poses
    P = P // rig - fixedp
    ii = ii // rig - fixedp
    jj = jj // rig - fixedp

    H = safe_scatter_add_mat(Hii, ii, ii, P, P) + \
        safe_scatter_add_mat(Hij, ii, jj, P, P) + \
        safe_scatter_add_mat(Hji, jj, ii, P, P) + \
        safe_scatter_add_mat(Hjj, jj, jj, P, P)

    v = safe_scatter_add_vec(vi, ii, P) + \
        safe_scatter_add_vec(vj, jj, P)
    
    H = H.view(B, P, P, D, D)

    ### 3: solve the system ###
    dx = block_solve(H, v)

    ### 4: apply retraction ###
    poses = pose_retr(poses, dx, torch.arange(P) + fixedp)
    return poses


def get_prior_depth_aligned(depth_prior, scales):
    M, ht, wd = depth_prior.shape
    hs, ws = scales.shape[-2:]
    meshx, meshy = torch.meshgrid(torch.linspace(0, hs-1-1e-6, ht), torch.linspace(0, ws-1-1e-6, wd), indexing='ij')
    grid = torch.stack((meshy, meshx), -1).cuda()
    grid = grid.unsqueeze(0).expand(M, -1, -1, -1).contiguous()
    mscales_bi, Jbi = droid_backends.bi_inter(scales, grid)
    depth_prior_aligned = depth_prior * mscales_bi
    return depth_prior_aligned, Jbi




def _finite_stats(values):
    values = values[torch.isfinite(values)]
    if values.numel() == 0:
        return {"mean": 0., "median": 0., "p10": 0., "p90": 0., "max": 0.}
    values = values.float()
    return {"mean": float(values.mean()), "median": float(values.median()),
            "p10": float(torch.quantile(values, .10)), "p90": float(torch.quantile(values, .90)),
            "max": float(values.max())}


def robust_covariance_to_confidence(cov, valid_mask, q_low=.10, q_high=.90, eps=1e-6):
    cov = torch.nan_to_num(cov.detach().float(), nan=0., posinf=1e4, neginf=0.).clamp_min(0)
    valid_mask = valid_mask.bool() & torch.isfinite(cov)
    ba_conf = torch.full_like(cov, .5)
    uncertainty_need = torch.full_like(cov, .5)
    for k in range(cov.shape[0]):
        valid = valid_mask[k]
        if int(valid.sum()) < 8:
            continue
        x = torch.log1p(cov[k])
        xv = x[valid]
        lo, hi = torch.quantile(xv, q_low), torch.quantile(xv, q_high)
        if not bool(torch.isfinite(lo) and torch.isfinite(hi)) or float(hi-lo) <= eps:
            continue
        u = ((x-lo)/(hi-lo+eps)).clamp(0, 1)
        ba_conf[k] = torch.where(valid, 1-u, ba_conf[k])
        uncertainty_need[k] = torch.where(valid, u, uncertainty_need[k])
    return torch.nan_to_num(ba_conf, nan=.5).clamp(0,1), torch.nan_to_num(uncertainty_need, nan=.5).clamp(0,1)


def compute_adaptive_mono_alpha(disps_current, disps_bi, valid_prior, base_alpha,
                                uncertainty_need, flow_conf, cfg):
    eps = float(cfg.get("cov_eps", 1e-6))
    tau = max(float(cfg.get("mono_residual_tau", .15)), eps)
    rel = (disps_current-disps_bi).abs()/disps_current.abs().clamp_min(eps)
    mono_conf = (1/(1+(rel/tau).square())).clamp(float(cfg.get("mono_conf_floor", .05)), 1)
    scale = float(cfg.get("alpha_min_scale", .25)) + float(cfg.get("alpha_uncertainty_gain", 2.))*uncertainty_need
    scale = scale.clamp(float(cfg.get("alpha_min_scale", .25)), float(cfg.get("alpha_max_scale", 3.)))
    floor = float(cfg.get("flow_conf_floor", .25))
    flow_gate = floor+(1-floor)*flow_conf.clamp(0,1)
    alpha = float(base_alpha)*mono_conf*flow_gate*scale
    alpha = torch.where(valid_prior, alpha, torch.zeros_like(alpha))
    alpha = torch.nan_to_num(alpha, nan=0., posinf=0., neginf=0.).clamp(0, float(cfg.get("alpha_abs_max", .05)))
    return alpha.detach(), mono_conf.detach(), rel.detach()


def apply_map_disparity_factor(C, w, disps_current, map_disps, map_conf, map_valid,
                               uncertainty_need, mono_depth_alpha, mono_conf, cfg):
    finite_map = torch.isfinite(map_disps) & torch.isfinite(map_conf)
    safe_map = torch.nan_to_num(map_disps.detach(), nan=0., posinf=0., neginf=0.)
    residual = disps_current-safe_map
    rel = residual.abs()/disps_current.abs().clamp_min(1e-6)
    tau = max(float(cfg.get("map_residual_tau", .15)), 1e-6)
    robust = 1/(1+(rel/tau).square())
    base = float(mono_depth_alpha)*float(cfg.get("map_alpha_ratio_to_mono", .5))
    alpha = base*map_conf.detach().clamp(0,1)*robust*(.5+uncertainty_need.detach())
    if bool(cfg.get("complementary_gate", False)):
        complement = ((map_conf.detach()-mono_conf.detach()).clamp_min(0) /
                      (1-mono_conf.detach()).clamp_min(1e-3)).clamp(0, 1)
        alpha = alpha*complement
    valid = map_valid.detach().bool() & finite_map & (safe_map > 0) & (map_conf > 0) & torch.isfinite(disps_current)
    if float(valid.float().mean()) < float(cfg.get("min_valid_ratio", .01)):
        valid = torch.zeros_like(valid)
    alpha = torch.where(valid, alpha, torch.zeros_like(alpha))
    alpha = torch.nan_to_num(alpha, nan=0., posinf=0., neginf=0.).clamp(0, float(cfg.get("map_alpha_abs_max", .02)))
    return C+alpha, w-alpha*residual, alpha.detach(), residual.detach(), rel.detach(), valid


def _aggregate_flow_confidence(weight, valid, ii, kx, floor):
    edge = torch.nan_to_num(weight.detach().mean(dim=1), nan=0., posinf=0., neginf=0.).clamp(0,1)
    valid = valid.detach().squeeze(0).squeeze(-1).bool()
    out = torch.full((len(kx), *edge.shape[-2:]), float(floor), device=edge.device)
    for m, source in enumerate(kx):
        select = ii == source
        if not bool(select.any()):
            continue
        vw, values = valid[select], edge[select]
        count = vw.float().sum(dim=0)
        out[m] = torch.where(count>0, (values*vw).sum(dim=0)/count.clamp_min(1), out[m])
    return out.clamp(0,1)


def JDSA(target, weight, eta, poses, disps, intrinsics, disps_prior, dscales,
         ii, jj, alpha, adaptive_cfg=None, previous_depth_cov=None,
         previous_flow_conf=None, map_disps=None, map_conf=None, map_valid=None,
         map_cfg=None):
    adaptive_cfg, map_cfg = adaptive_cfg or {}, map_cfg or {}
    B, P, ht, wd = disps.shape
    C, w = droid_backends.proj_trans(poses.data.squeeze(), disps[0], intrinsics[0], target, weight, ii, jj)
    kx, kk = torch.unique(ii, return_inverse=True)
    M = kx.shape[0]
    priors = disps_prior[kx]
    valid_prior = priors > 0
    m = valid_prior.float().view(M, ht*wd)
    hs, ws = dscales.shape[-2:]
    disps_bi, Jbi = get_prior_depth_aligned(priors, dscales[kx])
    current = disps[0,kx]
    rd = (current-disps_bi).view(M, ht*wd)
    Jd = torch.ones_like(rd).view(1, M, 1, ht*wd)
    Jso = -m.unsqueeze(-1)*priors.view(M,ht*wd).unsqueeze(-1)*Jbi.view(M,ht*wd,-1)[None]

    adaptive_active = bool(adaptive_cfg.get("active", False))
    if adaptive_active:
        cov = previous_depth_cov[kx].detach() if previous_depth_cov is not None else torch.ones_like(current)
        cov = torch.nan_to_num(cov, nan=1., posinf=float(adaptive_cfg.get("cov_abs_max",1e4)), neginf=0.)
        ba_conf, uncertainty_need = robust_covariance_to_confidence(
            cov, valid_prior, float(adaptive_cfg.get("cov_q_low",.1)),
            float(adaptive_cfg.get("cov_q_high",.9)), float(adaptive_cfg.get("cov_eps",1e-6)))
        if adaptive_cfg.get("covariance_mode", "need") == "confidence":
            uncertainty_need = ba_conf
        blend = float(adaptive_cfg.get("covariance_blend", 0.0))
        if blend > 0:
            uncertainty_need = (1-blend)*uncertainty_need + blend*ba_conf
        _, proj_valid = pops.projective_transform(poses, disps, intrinsics, ii, jj)
        flow = _aggregate_flow_confidence(weight, proj_valid, ii, kx,
                                          float(adaptive_cfg.get("flow_conf_floor",.25)))
        alpha_mono, mono_conf, mono_rel = compute_adaptive_mono_alpha(
            current, disps_bi, valid_prior, alpha, uncertainty_need, flow, adaptive_cfg)
        target_ratio = float(adaptive_cfg.get("alpha_mean_target_ratio", 0.0))
        if target_ratio > 0:
            valid_alpha = alpha_mono[valid_prior]
            if valid_alpha.numel() > 0:
                target = float(alpha)*target_ratio
                alpha_mono = (alpha_mono * target / valid_alpha.mean().clamp_min(1e-6)).clamp(0, float(adaptive_cfg.get("alpha_abs_max", .05)))
                alpha_mono = torch.where(valid_prior, alpha_mono, torch.zeros_like(alpha_mono))
    else:
        uncertainty_need = torch.full_like(current, .5)
        flow = previous_flow_conf[kx].detach().clamp(0,1) if previous_flow_conf is not None else torch.ones_like(current)
        mono_rel = (current-disps_bi).abs()/current.abs().clamp_min(1e-6)
        mono_conf = torch.ones_like(current)
        alpha_mono = torch.where(valid_prior, torch.full_like(current,float(alpha)), torch.zeros_like(current))

    alpha_flat = alpha_mono.view(M,ht*wd,1)
    D, fixedp = hs*ws, kx[0]
    kxr = kx-fixedp
    wJsoT = (alpha_flat*Jso).transpose(2,3)
    Hs = safe_scatter_add_mat(wJsoT@Jso,kxr,kxr,M,M).view(B,M,M,D,D)
    Es = safe_scatter_add_mat(wJsoT*Jd,kxr,kxr,M,M).view(B,M,M,D,ht*wd)
    vs = safe_scatter_add_vec(-wJsoT@rd[None].unsqueeze(-1),kxr,M)
    kxr += fixedp
    alpha_flat = alpha_flat.squeeze(-1)
    C = C[None]+m*alpha_flat+(1-m)*eta.view(*C.shape)
    w = w[None]-m*alpha_flat*rd

    alpha_map = torch.zeros(M,ht*wd,device=current.device)
    map_residual = torch.zeros_like(alpha_map)
    map_rel = torch.zeros_like(alpha_map)
    map_used = torch.zeros_like(alpha_map,dtype=torch.bool)
    C_before, w_before = C.clone(), w.clone()
    if bool(map_cfg.get("active",False)) and map_disps is not None:
        C0,w0,alpha_map,map_residual,map_rel,map_used = apply_map_disparity_factor(
            C[0],w[0],current.view(M,ht*wd),map_disps[kx].view(M,ht*wd),map_conf[kx].view(M,ht*wd),map_valid[kx].view(M,ht*wd),
            uncertainty_need.view(M,ht*wd),alpha,mono_conf.view(M,ht*wd),map_cfg)
        C,w = C0[None],w0[None]

    dso,dz,dzcov = schur_solve_mono_prior(C,w,Hs,Es,vs,dzcov=True)
    disps = disp_retr(disps,dz.view(B,-1,ht,wd),kxr)
    dscales[kxr] += dso.view(-1,hs,ws)
    disps = torch.where(disps>10,torch.zeros_like(disps),disps).clamp(min=.001)

    cov_stats = previous_depth_cov[kx] if previous_depth_cov is not None else torch.ones_like(current)
    a_stats,m_stats,c_stats = _finite_stats(alpha_mono),_finite_stats(mono_rel[valid_prior]),_finite_stats(cov_stats[valid_prior])
    map_conf_values = map_conf[kx].view(M,ht*wd)[map_used] if map_conf is not None and map_used.any() else torch.empty(0,device=current.device)
    mc_stats,mr_stats,am_stats = _finite_stats(map_conf_values),_finite_stats(map_rel[map_used]),_finite_stats(alpha_map)
    stats = {
        "valid_prior_ratio":float(valid_prior.float().mean()),"flow_conf_mean":float(flow.mean()),
        "depth_cov_mean":c_stats["mean"],"depth_cov_median":c_stats["median"],"depth_cov_p90":c_stats["p90"],
        "mono_error_mean":m_stats["mean"],"mono_error_median":m_stats["median"],"mono_error_p90":m_stats["p90"],
        "mono_conf_mean":float(mono_conf[valid_prior].mean()) if valid_prior.any() else 0.,
        "alpha_mono_mean":a_stats["mean"],"alpha_mono_median":a_stats["median"],
        "alpha_mono_p10":a_stats["p10"],"alpha_mono_p90":a_stats["p90"],"alpha_mono_max":a_stats["max"],
        "map_feedback_available_ratio":float(map_valid[kx].float().mean()) if map_valid is not None else 0.,
        "map_valid_ratio":float(map_used.float().mean()),"map_conf_mean":mc_stats["mean"],
        "map_conf_median":mc_stats["median"],"map_conf_p90":mc_stats["p90"],
        "map_relative_error_mean":mr_stats["mean"],"map_relative_error_median":mr_stats["median"],
        "map_relative_error_p90":mr_stats["p90"],"alpha_map_mean":am_stats["mean"],
        "alpha_map_median":am_stats["median"],"alpha_map_p90":am_stats["p90"],"alpha_map_max":am_stats["max"],
        "map_residual_before_mean":float(map_residual[map_used].abs().mean()) if map_used.any() else 0.,
        "map_residual_after_estimated_mean":float((map_residual-dz.view_as(map_residual))[map_used].abs().mean()) if map_used.any() else 0.,
        "map_factor_contribution_to_C":float((C-C_before).abs().mean()),
        "map_factor_contribution_to_w":float((w-w_before).abs().mean()),
        "dz_abs_mean":float(dz.abs().mean()),"dz_abs_max":float(dz.abs().max()),
        "dscale_update_abs_mean":float(dso.abs().mean()),"dscale_update_abs_max":float(dso.abs().max()),
        "nan_count":int((~torch.isfinite(dz)).sum()+(~torch.isfinite(dzcov)).sum())}
    aux={"kx":kx,"flow_conf":flow,"mono_conf":mono_conf,"alpha_mono":alpha_mono,"alpha_map":alpha_map.view_as(current)}
    return disps,dscales,dzcov,stats,aux
