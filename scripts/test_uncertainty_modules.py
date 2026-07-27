#!/usr/bin/env python
import os
import sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "hislam2"))

from geom.ba import (robust_covariance_to_confidence,
                     compute_adaptive_mono_alpha,
                     apply_map_disparity_factor)
from util.map_feedback_utils import (build_stable_gaussian_mask,
                                     confidence_weighted_downsample)


def assert_unit(x):
    assert torch.isfinite(x).all()
    assert bool(((x >= 0) & (x <= 1)).all())


def test_covariance():
    cases = [
        (torch.ones(2,8,8), torch.ones(2,8,8,dtype=torch.bool)),
        (torch.tensor([[[float("nan"),float("inf")]]]), torch.ones(1,1,2,dtype=torch.bool)),
        (torch.rand(2,8,8), torch.zeros(2,8,8,dtype=torch.bool)),
        (torch.rand(2,8,8)*10, torch.ones(2,8,8,dtype=torch.bool))]
    for cov, valid in cases:
        confidence, need = robust_covariance_to_confidence(cov,valid)
        assert_unit(confidence); assert_unit(need)


def test_adaptive_alpha():
    cfg={"mono_residual_tau":.15,"mono_conf_floor":.05,"flow_conf_floor":.25,
         "alpha_min_scale":.25,"alpha_uncertainty_gain":2.,
         "alpha_max_scale":3.,"alpha_abs_max":.05}
    current=torch.ones(1,4,4); valid=torch.ones_like(current,dtype=torch.bool)
    low,_,_=compute_adaptive_mono_alpha(current,current,valid,.01,torch.zeros_like(current),torch.ones_like(current),cfg)
    high,_,_=compute_adaptive_mono_alpha(current,current,valid,.01,torch.ones_like(current),torch.ones_like(current),cfg)
    bad,_,_=compute_adaptive_mono_alpha(current,current*3,valid,.01,torch.ones_like(current),torch.ones_like(current),cfg)
    noflow,_,_=compute_adaptive_mono_alpha(current,current,valid,.01,torch.ones_like(current),torch.zeros_like(current),cfg)
    assert float(high.mean()) > float(low.mean())
    assert float(bad.mean()) < float(high.mean())
    assert float(noflow.mean()) > 0
    assert float(high.max()) <= cfg["alpha_abs_max"]


def test_map_factor():
    shape=(1,4,4); C=torch.ones(shape); w=torch.zeros(shape)
    cur=torch.ones(shape); md=torch.ones(shape); conf=torch.ones(shape); need=torch.ones(shape)*.5
    cfg={"map_residual_tau":.15,"map_alpha_ratio_to_mono":.5,"map_alpha_abs_max":.02}
    C0,w0,a0,*_=apply_map_disparity_factor(C,w,cur,md,conf,torch.zeros_like(cur,dtype=torch.bool),need,.01,torch.full_like(cur,.5),cfg)
    assert torch.equal(C,C0) and torch.equal(w,w0)
    C1,w1,a1,*_=apply_map_disparity_factor(C,w,cur,md*1.01,conf,torch.ones_like(cur,dtype=torch.bool),need,.01,torch.full_like(cur,.5),cfg)
    _,_,a2,*_=apply_map_disparity_factor(C,w,cur,md*10,conf,torch.ones_like(cur,dtype=torch.bool),need,.01,torch.full_like(cur,.5),cfg)
    assert float(a1.mean()) > float(a2.mean()) and torch.isfinite(C1).all() and torch.isfinite(w1).all()
    assert C1.shape == C.shape


def test_stable_mask():
    ids=torch.tensor([0,2,7,8,9,10]); opacity=torch.ones(6,1)
    mask=build_stable_gaussian_mask(ids,opacity,target_tstamp=10,min_kf_age=2,min_opacity=.2)
    assert bool(mask[:3].all())
    assert bool(mask[3])
    assert not bool(mask[4:].any())
    assert not bool(mask[ids==10].any())


def test_downsample():
    disp=torch.ones(16,24)*2
    normal=torch.zeros(3,16,24); normal[2]=1
    conf=torch.ones(16,24); conf[:8,:8]=0
    dl,nl,cl,vl=confidence_weighted_downsample(disp,normal,conf,8,.1)
    assert dl.shape==(2,3) and nl.shape==(3,2,3) and cl.shape==(2,3)
    assert float(dl[0,0])==0 and float(cl[0,0])==0 and not bool(vl[0,0])
    norms=nl[:,vl].norm(dim=0)
    assert torch.allclose(norms,torch.ones_like(norms),atol=1e-5)


if __name__ == "__main__":
    test_covariance(); test_adaptive_alpha(); test_map_factor()
    test_stable_mask(); test_downsample()
    print("uncertainty module tests: PASS")
