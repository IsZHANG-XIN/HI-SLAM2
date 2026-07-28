import torch
import torch.nn.functional as F


def build_stable_gaussian_mask(unique_kf_ids, opacity, target_tstamp,
                               min_kf_age=2, min_opacity=.2):
    ids = torch.as_tensor(unique_kf_ids, device=opacity.device, dtype=torch.long)
    op = torch.as_tensor(opacity, device=opacity.device).reshape(-1)
    if ids.numel() != op.numel():
        raise ValueError("unique_kfIDs and opacity length mismatch")
    cutoff = int(target_tstamp) - int(min_kf_age)
    mask = (ids <= cutoff) & (op >= float(min_opacity))
    mask &= ids != int(target_tstamp)
    return mask


def confidence_weighted_downsample(map_disp, map_normal, map_conf,
                                   factor=8, conf_min=.1, eps=1e-6):
    conf = torch.nan_to_num(map_conf.float(), nan=0., posinf=0., neginf=0.).clamp(0,1)
    disp = torch.nan_to_num(map_disp.float(), nan=0., posinf=0., neginf=0.)
    normal = torch.nan_to_num(map_normal.float(), nan=0., posinf=0., neginf=0.)
    conf_low = F.avg_pool2d(conf[None,None], factor, factor)[0,0]
    disp_low = F.avg_pool2d((disp*conf)[None,None], factor, factor)[0,0] / conf_low.clamp_min(eps)
    normal_low = F.avg_pool2d((normal*conf[None])[None], factor, factor)[0] / conf_low.clamp_min(eps)[None]
    normal_low = F.normalize(normal_low, dim=0, eps=eps)
    valid_low = conf_low > float(conf_min)
    disp_low = torch.where(valid_low, disp_low, torch.zeros_like(disp_low))
    conf_low = torch.where(valid_low, conf_low, torch.zeros_like(conf_low))
    normal_low = torch.where(valid_low[None], normal_low, torch.zeros_like(normal_low))
    return disp_low, normal_low, conf_low, valid_low
