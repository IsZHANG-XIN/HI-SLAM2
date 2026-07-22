"""Pose-aware hard keyframe scheduling (independent of the renderer)."""
from dataclasses import asdict, dataclass
import csv
import json
import math
import os
import random

import torch


@dataclass
class KeyframeStats:
    rgb_ema: float = float("nan")
    depth_ema: float = float("nan")
    normal_ema: float = float("nan")
    coverage_ema: float = float("nan")
    last_sample_step: int = -1
    last_hard_step: int = -1000000000
    sample_count: int = 0
    map_sample_count: int = 0
    pose_sample_count: int = 0
    joint_sample_count: int = 0
    no_improve_count: int = 0
    invalid_loss_count: int = 0
    last_difficulty_check_step: int = -1
    previous_difficulty: float = float("nan")
    map_priority: float = 0.0
    pose_priority: float = 0.0
    pose_reliability: float = 1.0
    pose_unc_norm: float = 0.0


class HardKeyframeScheduler:
    def __init__(self, config=None, active=True):
        c = config or {}
        self.active = bool(active and c.get("active", True))
        self.c = c
        self.stats = {}
        self.ema_beta = c.get("ema_beta", .90)
        self.power = c.get("priority_power", 1.5)
        self.qlo, self.qhi = c.get("quantile_low", .2), c.get("quantile_high", .8)
        self.stale_steps = c.get("stale_steps", 200)
        self.cooldown = c.get("cooldown_steps", 5)
        self.max_consecutive = c.get("max_consecutive_samples", 3)
        self.patience = c.get("no_improve_patience", 8)
        self.improve_threshold = c.get("no_improve_relative_threshold", .01)
        self.stuck_penalty = c.get("stuck_penalty", .5)
        self.rel_min, self.rel_gamma = c.get("reliability_min", .5), c.get("reliability_gamma", .5)
        ratios = torch.tensor([c.get("map_hard_ratio", .15), c.get("pose_hard_ratio", .05), c.get("uniform_joint_ratio", .80)]).clamp_min(0)
        if not torch.isfinite(ratios).all() or ratios.sum() <= 0:
            ratios = torch.tensor([0., 0., 1.])
        if abs(float(ratios.sum()) - 1.) > 1e-6:
            print("[HARD-SCHED-WARN] refinement ratios normalized")
        self.ratios = (ratios / ratios.sum()).tolist()
        self.totals = {"map-hard": 0, "pose-hard": 0, "uniform-joint": 0}
        self.trace = []

    def register_keyframe(self, uid):
        return self.stats.setdefault(int(uid), KeyframeStats())

    @staticmethod
    def _finite(x):
        try: return math.isfinite(float(x))
        except (TypeError, ValueError): return False

    def update_stats(self, uid, rgb_error=None, depth_error=None, normal_error=None, coverage=None, global_step=0):
        s = self.register_keyframe(uid)
        for name, value in (("rgb_ema", rgb_error), ("depth_ema", depth_error),
                            ("normal_ema", normal_error), ("coverage_ema", coverage)):
            if value is not None and self._finite(value):
                old = getattr(s, name)
                setattr(s, name, float(value) if not self._finite(old) else self.ema_beta*old+(1-self.ema_beta)*float(value))

    def _normalize(self, values, log=False):
        valid = {k: (math.log(max(v, 0)+1e-6) if log else v) for k,v in values.items() if self._finite(v)}
        if not valid: return {k: .5 for k in values}
        t = torch.tensor(list(valid.values()), dtype=torch.float64)
        if len(t) >= 5: lo, hi = torch.quantile(t, self.qlo), torch.quantile(t, self.qhi)
        else: lo, hi = t.min(), t.max()
        out = {}
        for k in values:
            if k not in valid: out[k] = .5
            elif float(hi-lo) < 1e-8: out[k] = .5
            else: out[k] = float(((torch.tensor(valid[k])-lo)/(hi-lo+1e-8)).clamp(0,1))
        return out

    def compute_priorities(self, viewpoints, global_step):
        views = {int(v.uid): v for v in viewpoints}
        for uid in views: self.register_keyframe(uid)
        rgb = self._normalize({u:s.rgb_ema for u,s in self.stats.items()})
        dep = self._normalize({u:s.depth_ema for u,s in self.stats.items()})
        nor = self._normalize({u:s.normal_ema for u,s in self.stats.items()})
        cov = self._normalize({u:1-s.coverage_ema for u,s in self.stats.items()})
        unc = self._normalize({u:(float(getattr(views.get(u), "pose_unc_px", float("nan"))) if views.get(u) is not None and getattr(views[u], "pose_unc_valid", False) else float("nan")) for u in self.stats}, log=True)
        for uid, s in self.stats.items():
            v = views.get(uid); valid = bool(getattr(v, "pose_unc_valid", False)) if v else False
            stale = 1. if s.last_sample_step < 0 else min(max((global_step-s.last_sample_step)/max(1,self.stale_steps),0),1)
            difficulty = (self.c.get("rgb_weight",.4)*rgb[uid] + self.c.get("depth_weight",.3)*dep[uid] +
                          self.c.get("normal_weight",.15)*nor[uid] + self.c.get("coverage_weight",.1)*cov[uid] +
                          self.c.get("stale_weight",.05)*stale)
            if not self._finite(s.previous_difficulty):
                s.previous_difficulty = difficulty
            elif s.last_sample_step > s.last_difficulty_check_step:
                improvement = (s.previous_difficulty-difficulty)/max(abs(s.previous_difficulty),1e-8)
                s.no_improve_count = s.no_improve_count+1 if improvement < self.improve_threshold else 0
                s.previous_difficulty = difficulty
                s.last_difficulty_check_step = s.last_sample_step
            s.pose_unc_norm = unc[uid] if valid else 0.
            s.pose_reliability = max(self.rel_min, math.exp(-self.rel_gamma*s.pose_unc_norm**2)) if valid else 1.
            penalty = self.stuck_penalty if s.no_improve_count >= self.patience else 1.
            s.map_priority = difficulty*s.pose_reliability*penalty
            s.pose_priority = s.pose_unc_norm*(.65+.35*difficulty) if valid else 0.
        return self.stats

    def get_pose_reliability(self, uid):
        return self.stats.get(int(uid), KeyframeStats()).pose_reliability

    def _sample(self, candidates, field, step, hard=True):
        ids = [int(i) for i in candidates if int(i) in self.stats]
        if not ids: return None
        cooled = [i for i in ids if step-self.stats[i].last_hard_step >= self.cooldown]
        pool = cooled or ids
        p = torch.tensor([max(0., getattr(self.stats[i], field)) for i in pool])
        p = (p+1e-8).pow(self.power)
        chosen = random.choice(pool) if not torch.isfinite(p).all() or float(p.sum()) <= 0 else pool[int(torch.multinomial(p,1))]
        if hard: self.stats[chosen].last_hard_step = step
        return chosen

    def _mark(self, uid, mode, step):
        s=self.stats[uid]; s.last_sample_step=step; s.sample_count+=1
        if mode=="map-hard": s.map_sample_count+=1
        elif mode=="pose-hard": s.pose_sample_count+=1
        else: s.joint_sample_count+=1
        self.totals[mode]+=1

    def mark_invalid_loss(self, uid):
        s=self.register_keyframe(uid); s.invalid_loss_count+=1
        s.map_priority=0.; s.pose_priority=0.

    def sample_online_history(self, candidate_ids, global_step):
        ids=list(dict.fromkeys(int(i) for i in candidate_ids)); hard=self._sample(ids,"map_priority",global_step)
        rest=[i for i in ids if i!=hard]; uniform=random.choice(rest) if rest else None
        if hard is not None: self._mark(hard,"map-hard",global_step)
        return [i for i in (hard,uniform) if i is not None]

    def sample_refinement(self, candidate_ids, global_step):
        ids=[int(i) for i in candidate_ids if int(i) in self.stats]
        valid_pose=[i for i in ids if self.stats[i].pose_priority>0]
        ratios=list(self.ratios)
        if not valid_pose and ratios[1]>0:
            ratios[2]+=ratios[1]; ratios[1]=0
        mode=random.choices(["map-hard","pose-hard","uniform-joint"],weights=ratios,k=1)[0]
        uid = self._sample(ids,"map_priority" if mode=="map-hard" else "pose_priority",global_step) if mode!="uniform-joint" else (random.choice(ids) if ids else None)
        if uid is None: return None, "uniform-joint"
        self._mark(uid,mode,global_step); return uid,mode

    def record_trace(self, iteration, uid, mode, data_loss, pose_prior, trans_norm, rot_norm):
        s = self.stats[int(uid)]
        self.trace.append({"iteration": int(iteration), "kf_id": int(uid), "mode": mode,
            "data_loss": float(data_loss), "pose_prior": float(pose_prior),
            "translation_delta_norm": float(trans_norm), "rotation_delta_norm": float(rot_norm),
            "pose_unc_norm": s.pose_unc_norm, "pose_reliability": s.pose_reliability,
            "map_priority": s.map_priority, "pose_priority": s.pose_priority})

    def save_statistics(self, save_dir, viewpoints=None):
        os.makedirs(save_dir,exist_ok=True); views={int(v.uid):v for v in (viewpoints or [])}
        with open(os.path.join(save_dir,"keyframe_stats.csv"),"w",newline="") as f:
            fields=["kf_id"]+list(asdict(KeyframeStats()).keys()); w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
            for uid,s in sorted(self.stats.items()): w.writerow({"kf_id":uid,**asdict(s)})
        counts=[s.sample_count for s in self.stats.values()] or [0]
        summary={**self.totals,"sample_min":min(counts),"sample_max":max(counts),"sample_median":float(torch.tensor(counts).float().median()),"sample_std":float(torch.tensor(counts).float().std(unbiased=False)),
                 "no_improve_keyframes":sum(s.no_improve_count>=self.patience for s in self.stats.values())}
        if self.trace:
            with open(os.path.join(save_dir,"scheduler_trace.csv"),"w",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=list(self.trace[0])); writer.writeheader(); writer.writerows(self.trace)
        with open(os.path.join(save_dir,"scheduler_summary.json"),"w") as f: json.dump(summary,f,indent=2)
        payload={u:{
            "kf_id":u,
            "tstamp":getattr(views.get(u),"tstamp",u),
            "pose_cov":getattr(views.get(u),"pose_cov",torch.eye(6)).cpu(),
            "pose_unc_px":getattr(views.get(u),"pose_unc_px",0.),
            "pose_unc_valid":getattr(views.get(u),"pose_unc_valid",False),
            "num_edges":getattr(views.get(u),"pose_unc_num_edges",0),
            "num_pixels":getattr(views.get(u),"pose_unc_num_pixels",0),
            "condition_number":getattr(views.get(u),"pose_unc_condition",0.),
        } for u in self.stats}
        torch.save(payload,os.path.join(save_dir,"pose_uncertainty.pt")); return summary
