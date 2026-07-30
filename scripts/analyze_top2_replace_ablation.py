"""Aggregate the paired two-scene B0/B1 Top-2 replacement ablation."""

import argparse
import ast
import json
import re
from pathlib import Path

import numpy as np


SCENES = ("room0", "office0")
METRICS = {
    "ate_cm": "lower",
    "psnr": "higher",
    "ssim": "higher",
    "lpips": "lower",
    "accuracy_m": "lower",
    "completion_m": "lower",
    "recall": "higher",
}


def parse_scene(scene_dir):
    ape = (scene_dir / "ape.txt").read_text()
    match = re.search(
        r"^\s*rmse\s+([0-9.eE+-]+)", ape, re.MULTILINE
    )
    if match is None:
        raise ValueError(f"Could not parse {scene_dir / 'ape.txt'}")
    render = ast.literal_eval(
        (
            scene_dir
            / "psnr"
            / "after_opt"
            / "final_result.json"
        ).read_text()
    )
    recon = ast.literal_eval(
        (scene_dir / "eval_recon_w2.0.txt").read_text()
    )
    metrics = {
        "ate_cm": 100.0 * float(match.group(1)),
        "psnr": float(render["mean_psnr"]),
        "ssim": float(render["mean_ssim"]),
        "lpips": float(render["mean_lpips"]),
        "accuracy_m": float(recon["mean precision"]),
        "completion_m": float(recon["mean recall"]),
        "recall": float(recon["recall"]),
    }
    if not all(np.isfinite(value) for value in metrics.values()):
        raise ValueError(f"Non-finite metrics in {scene_dir}")
    statistics_path = scene_dir / "mapping_selection_stats.json"
    selection = (
        json.loads(statistics_path.read_text())
        if statistics_path.exists()
        else None
    )
    return {"metrics": metrics, "selection": selection}


def describe(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "values": values.tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--b1-root", default="outputs/top2_replace_b1"
    )
    parser.add_argument(
        "--baseline-seed0-root",
        default="outputs/replica_baseline",
    )
    parser.add_argument(
        "--baseline-root",
        default="outputs/formal_score_ablation/baseline",
    )
    parser.add_argument(
        "--output",
        default="outputs/top2_replace_b1/summary.json",
    )
    args = parser.parse_args()

    roots = {
        "B0_random_history": {
            0: Path(args.baseline_seed0_root),
            1: Path(args.baseline_root) / "seed1",
            2: Path(args.baseline_root) / "seed2",
        },
        "B1_top2_replace": {
            seed: Path(args.b1_root) / f"seed{seed}"
            for seed in range(3)
        },
    }
    records = {
        method: {
            seed: {
                scene: parse_scene(root / scene)
                for scene in SCENES
            }
            for seed, root in seed_roots.items()
        }
        for method, seed_roots in roots.items()
    }

    summary = {
        "scenes": list(SCENES),
        "seeds": [0, 1, 2],
        "methods": {},
        "paired_B1_minus_B0": {},
        "selection": {},
    }
    for method, seed_records in records.items():
        summary["methods"][method] = {
            scene: {
                metric: describe(
                    [
                        seed_records[seed][scene]["metrics"][metric]
                        for seed in range(3)
                    ]
                )
                for metric in METRICS
            }
            for scene in SCENES
        }

    baseline = records["B0_random_history"]
    b1 = records["B1_top2_replace"]
    for scene in SCENES:
        summary["paired_B1_minus_B0"][scene] = {}
        for metric, direction in METRICS.items():
            deltas = [
                (
                    b1[seed][scene]["metrics"][metric]
                    - baseline[seed][scene]["metrics"][metric]
                )
                for seed in range(3)
            ]
            favorable = [
                delta < 0 if direction == "lower" else delta > 0
                for delta in deltas
            ]
            summary["paired_B1_minus_B0"][scene][metric] = {
                **describe(deltas),
                "desirable_direction": direction,
                "favorable_seeds": int(sum(favorable)),
            }

        selection_totals = {
            key: sum(
                b1[seed][scene]["selection"][key]
                for seed in range(3)
            )
            for key in (
                "mapping_iterations",
                "requested_history_slots",
                "gradient_slots",
                "voxel_fallback_slots",
                "random_fallback_slots",
                "unfilled_slots",
            )
        }
        requested = selection_totals["requested_history_slots"]
        selection_totals["gradient_fill_rate"] = (
            selection_totals["gradient_slots"] / requested
        )
        selection_totals["nonrandom_fill_rate"] = (
            (
                selection_totals["gradient_slots"]
                + selection_totals["voxel_fallback_slots"]
            )
            / requested
        )
        summary["selection"][scene] = selection_totals

    gate = {
        "required_gradient_fill_rate": 0.70,
        "per_scene": {},
    }
    for scene in SCENES:
        deltas = summary["paired_B1_minus_B0"][scene]
        fill_pass = (
            summary["selection"][scene]["gradient_fill_rate"]
            >= gate["required_gradient_fill_rate"]
        )
        ate_pass = deltas["ate_cm"]["mean"] <= 0.0
        quality_pass = (
            deltas["psnr"]["mean"] > 0.0
            or deltas["completion_m"]["mean"] < 0.0
            or deltas["recall"]["mean"] > 0.0
        )
        gate["per_scene"][scene] = {
            "gradient_fill_pass": fill_pass,
            "ate_non_degradation_pass": ate_pass,
            "quality_improvement_pass": quality_pass,
            "passed": fill_pass and ate_pass and quality_pass,
        }
    gate["passed"] = all(
        item["passed"] for item in gate["per_scene"].values()
    )
    gate["launch_B2"] = gate["passed"]
    summary["gate"] = gate

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
