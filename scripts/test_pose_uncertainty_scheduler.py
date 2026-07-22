#!/usr/bin/env python3
"""CPU-only numerical smoke tests for the hard-keyframe scheduler."""
import os
import sys
from types import SimpleNamespace
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "hislam2"))
from gaussian.utils.hard_keyframe_scheduler import HardKeyframeScheduler
from gaussian.utils.slam_utils import masked_inverse_depth_l1


def view(uid, uncertainty, valid=True):
    return SimpleNamespace(uid=uid, pose_unc_px=uncertainty, pose_unc_valid=valid)


def main():
    # Stable covariance construction used by FactorGraph.
    A=torch.randn(6,6,dtype=torch.float64); H=A.T@A+1e-4*torch.eye(6,dtype=torch.float64)
    vals,vecs=torch.linalg.eigh(H); cov=(vecs*vals.clamp_min(1e-4).reciprocal().unsqueeze(0))@vecs.T
    assert torch.allclose(cov,cov.T,atol=1e-10)
    assert torch.linalg.eigvalsh(cov).min()>=-1e-10 and torch.isfinite(cov).all()
    # Invalid zero/negative depths stay finite in forward and backward.
    depth=torch.tensor([[[0.,-1.,2.]]],requires_grad=True)
    gt=torch.tensor([[[1.,1.,2.5]]]); mask=(depth>.01)&(gt>.01)
    inverse_loss=masked_inverse_depth_l1(depth,gt,mask)
    inverse_loss.backward()
    assert torch.isfinite(inverse_loss) and torch.isfinite(depth.grad).all()


    cfg={"active":True,"cooldown_steps":5,"map_hard_ratio":.6,"pose_hard_ratio":.25,"uniform_joint_ratio":.15}
    sched=HardKeyframeScheduler(cfg)
    views=[view(i,u) for i,u in enumerate([.1,.3,1.,3.,10.,30.])]
    for v in views:
        sched.update_stats(v.uid,1.,1.,1.,.5,0)
    sched.compute_priorities(views,0)
    assert sched.get_pose_reliability(0)>sched.get_pose_reliability(5)
    assert sched.stats[0].map_priority>sched.stats[5].map_priority
    assert sched.stats[5].pose_priority>sched.stats[0].pose_priority

    first=sched._sample(range(6),"map_priority",10)
    second_pool=[i for i in range(6) if 11-sched.stats[i].last_hard_step>=sched.cooldown]
    assert first not in second_pool

    for s in sched.stats.values(): s.map_priority=0
    assert sched._sample(range(6),"map_priority",20) in range(6)

    views[-1].pose_unc_valid=False
    sched.compute_priorities(views,21)
    assert sched.stats[5].pose_priority==0 and sched.stats[5].pose_reliability==1

    normalized=HardKeyframeScheduler({"active":True,"map_hard_ratio":2,"pose_hard_ratio":1,"uniform_joint_ratio":1})
    assert abs(sum(normalized.ratios)-1)<1e-6

    disabled=HardKeyframeScheduler({"active":False})
    assert not disabled.active
    print("pose uncertainty/scheduler tests: PASS")


if __name__ == "__main__":
    main()
