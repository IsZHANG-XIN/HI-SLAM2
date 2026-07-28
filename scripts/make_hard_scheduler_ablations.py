#!/usr/bin/env python3
"""Generate controlled Replica configs that change one scheduler component at a time."""
import argparse
import copy
import os
import yaml


def configure(base, name, pose_unc=True, scheduler=True, online=False, offline=True,
              ratios=(0.15, 0.05, 0.80), gating=True, prior=True, pose_lr_scale=0.25):
    cfg = copy.deepcopy(base)
    unc = cfg.setdefault("Tracking", {}).setdefault("pose_uncertainty", {})
    hard = cfg.setdefault("Training", {}).setdefault("hard_keyframe_scheduler", {})
    unc["active"] = pose_unc
    hard.update({
        "experiment_name": name,
        "active": scheduler,
        "online_hard_replay": online,
        "offline_hard_refinement": offline,
        "map_hard_ratio": float(ratios[0]),
        "pose_hard_ratio": float(ratios[1]),
        "uniform_joint_ratio": float(ratios[2]),
        "use_pose_reliability_gating": gating,
        "use_pose_prior": prior,
        "pose_lr_scale": float(pose_lr_scale),
        "save_statistics": scheduler,
        "save_ablation_metrics": scheduler and offline,
    })
    return cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="config/replica_config.yaml")
    parser.add_argument("--output", default="config/ablations")
    args = parser.parse_args()
    with open(args.base) as f:
        base = yaml.safe_load(f)
    variants = {
        # Exact original behavior; establishes a same-seed reference.
        "00_baseline": configure(base, "baseline", pose_unc=False, scheduler=False,
                                  online=False, offline=False, ratios=(0,0,1), gating=False, prior=False, pose_lr_scale=1),
        # Covariance computation must be behavior-neutral.
        "01_uncertainty_only": configure(base, "uncertainty_only", pose_unc=True, scheduler=False,
                                          online=False, offline=False, ratios=(0,0,1), gating=False, prior=False, pose_lr_scale=1),
        # Isolates accumulated Full-BA-relative pose parameterization and split optimizers.
        "02_uniform_scheduler": configure(base, "uniform_scheduler", pose_unc=True, scheduler=True,
                                           online=False, offline=True, ratios=(0,0,1), gating=False, prior=False, pose_lr_scale=1),
        # Isolates online map-hard replay; final refinement remains original baseline.
        "03_online_hard_only": configure(base, "online_hard_only", pose_unc=True, scheduler=True,
                                          online=True, offline=False, ratios=(0,0,1), gating=False, prior=False, pose_lr_scale=1),
        # Tests scheduling without uncertainty, reliability gating, pose-hard, or prior.
        "04_map_hard_only": configure(base, "map_hard_only", pose_unc=False, scheduler=True,
                                       online=False, offline=True, ratios=(.15,0,.85), gating=False, prior=False, pose_lr_scale=1),
        # Tests all offline pose-aware components while preserving baseline online mapping.
        "05_offline_pose_aware": configure(base, "offline_pose_aware", pose_unc=True, scheduler=True,
                                             online=False, offline=True, ratios=(.15,.05,.80), gating=True, prior=True, pose_lr_scale=.25),
        "06_full_v2": configure(base, "full_v2", pose_unc=True, scheduler=True,
                                online=True, offline=True, ratios=(.15,.05,.80), gating=True, prior=True, pose_lr_scale=.25),
    }
    os.makedirs(args.output, exist_ok=True)
    for stem, cfg in variants.items():
        path = os.path.join(args.output, stem + ".yaml")
        with open(path, "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        print(path)


if __name__ == "__main__":
    main()
