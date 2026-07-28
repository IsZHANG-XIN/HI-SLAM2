#!/usr/bin/env python3
"""Run controlled Replica uncertainty ablations with config-only overrides."""

import argparse
import subprocess
from pathlib import Path

import yaml


EXPERIMENTS = {
    "a0_baseline": {"uncertainty": False, "adaptive": False, "map": False},
    "a1_covariance": {"uncertainty": True, "adaptive": False, "map": False},
    "a2_adaptive": {"uncertainty": True, "adaptive": True, "map": False},
    "a3_map_only": {"uncertainty": True, "adaptive": False, "map": True,
                    "map_alpha_ratio_to_mono": 0.10},
    "e08_conservative_full": {
        "uncertainty": True, "adaptive": True, "map": True,
        "map_alpha_ratio_to_mono": 0.10, "confidence_min": 0.20,
        "max_relative_depth_error": 0.25,
        "alpha_uncertainty_gain": 1.0, "alpha_max_scale": 2.0,
    },
}


def make_config(base, spec):
    cfg = yaml.safe_load(Path(base).read_text())
    unc = cfg.setdefault("Tracking", {}).setdefault("uncertainty", {})
    unc["active"] = spec["uncertainty"]
    adaptive = unc.setdefault("adaptive_jdsa", {})
    adaptive["active"] = spec["adaptive"]
    feedback = unc.setdefault("map_feedback", {})
    feedback["active"] = spec["map"]
    for key in ("alpha_uncertainty_gain", "alpha_max_scale"):
        if key in spec:
            adaptive[key] = spec[key]
    for key in ("map_alpha_ratio_to_mono", "confidence_min",
                "max_relative_depth_error"):
        if key in spec:
            feedback[key] = spec[key]
    return cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", nargs="+", choices=EXPERIMENTS,
                        default=list(EXPERIMENTS))
    parser.add_argument("--sequences", nargs="+", default=["room0", "room1"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--base-config", default="config/ablations/30_uncertainty_baseline.yaml")
    parser.add_argument("--output", default="outputs/uncertainty_ablation_seed0")
    args = parser.parse_args()

    root = Path(args.output)
    config_dir = root / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    for name in args.experiments:
        config_path = config_dir / f"{name}.yaml"
        config_path.write_text(yaml.safe_dump(
            make_config(args.base_config, EXPERIMENTS[name]), sort_keys=False))
        command = [
            "python", "scripts/run_replica.py", "--config", str(config_path),
            "--output", str(root / name), "--seed", str(args.seed),
            "--sequences", *args.sequences,
        ]
        print("[Ablation]", " ".join(command), flush=True)
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
