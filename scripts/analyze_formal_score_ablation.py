"""Aggregate the paired Replica score-ablation experiment.

The default layout deliberately treats the existing seed-0 baseline as the
paired baseline and the two freshly repeated baselines as seeds 1 and 2.
"""

import argparse
import ast
import csv
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats


SCENES = (
    "room0",
    "room1",
    "room2",
    "office0",
    "office1",
    "office2",
    "office3",
    "office4",
)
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
    ape_text = (scene_dir / "ape.txt").read_text()
    match = re.search(r"^\s*rmse\s+([0-9.eE+-]+)\s*$", ape_text, re.MULTILINE)
    if match is None:
        raise ValueError(f"Could not parse ATE from {scene_dir / 'ape.txt'}")

    render = ast.literal_eval(
        (scene_dir / "psnr" / "after_opt" / "final_result.json").read_text()
    )
    recon = ast.literal_eval((scene_dir / "eval_recon_w2.0.txt").read_text())
    values = {
        "ate_cm": 100.0 * float(match.group(1)),
        "psnr": float(render["mean_psnr"]),
        "ssim": float(render["mean_ssim"]),
        "lpips": float(render["mean_lpips"]),
        "accuracy_m": float(recon["mean precision"]),
        "completion_m": float(recon["mean recall"]),
        "recall": float(recon["recall"]),
    }
    if not all(np.isfinite(value) for value in values.values()):
        raise ValueError(f"Non-finite metric in {scene_dir}: {values}")
    return values


def mean_std(values):
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if array.size > 1 else 0.0,
    }


def bootstrap_ci(values, rng, repetitions):
    array = np.asarray(values, dtype=np.float64)
    samples = rng.choice(array, size=(repetitions, array.size), replace=True)
    means = samples.mean(axis=1)
    lower, upper = np.quantile(means, (0.025, 0.975))
    return [float(lower), float(upper)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--positive-root",
        default="outputs/formal_score_ablation/positive_dot",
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
        default="outputs/formal_score_ablation/summary.json",
    )
    parser.add_argument(
        "--csv-output",
        default="outputs/formal_score_ablation/paired_scene_seed.csv",
    )
    parser.add_argument("--bootstrap-repetitions", type=int, default=100000)
    args = parser.parse_args()

    roots = {
        "baseline": {
            0: Path(args.baseline_seed0_root),
            1: Path(args.baseline_root) / "seed1",
            2: Path(args.baseline_root) / "seed2",
        },
        "positive_gradient_dot": {
            seed: Path(args.positive_root) / f"seed{seed}"
            for seed in range(3)
        },
    }

    records = {}
    for method, seed_roots in roots.items():
        records[method] = {}
        for seed, root in seed_roots.items():
            records[method][seed] = {
                scene: parse_scene(root / scene)
                for scene in SCENES
            }

    summary = {
        "scenes": list(SCENES),
        "seeds": [0, 1, 2],
        "methods": {},
        "paired_positive_minus_baseline": {},
    }
    for method, seed_records in records.items():
        per_seed = {}
        for seed, scene_records in seed_records.items():
            per_seed[str(seed)] = {
                metric: mean_std(
                    [scene_records[scene][metric] for scene in SCENES]
                )
                for metric in METRICS
            }
        per_scene = {}
        for scene in SCENES:
            per_scene[scene] = {
                metric: mean_std(
                    [seed_records[seed][scene][metric] for seed in range(3)]
                )
                for metric in METRICS
            }
        summary["methods"][method] = {
            "per_seed": per_seed,
            "per_scene": per_scene,
            "all_24": {
                metric: mean_std(
                    [
                        seed_records[seed][scene][metric]
                        for seed in range(3)
                        for scene in SCENES
                    ]
                )
                for metric in METRICS
            },
        }

    rng = np.random.default_rng(20260730)
    csv_rows = []
    for metric, direction in METRICS.items():
        paired = []
        scene_means = []
        for scene in SCENES:
            scene_deltas = []
            for seed in range(3):
                baseline = records["baseline"][seed][scene][metric]
                positive = records["positive_gradient_dot"][seed][scene][metric]
                delta = positive - baseline
                paired.append(delta)
                scene_deltas.append(delta)
                csv_rows.append(
                    {
                        "scene": scene,
                        "seed": seed,
                        "metric": metric,
                        "baseline": baseline,
                        "positive_gradient_dot": positive,
                        "delta_positive_minus_baseline": delta,
                    }
                )
            scene_means.append(float(np.mean(scene_deltas)))

        scene_array = np.asarray(scene_means)
        test = stats.ttest_1samp(scene_array, popmean=0.0)
        favorable = scene_array < 0 if direction == "lower" else scene_array > 0
        summary["paired_positive_minus_baseline"][metric] = {
            "desirable_direction": direction,
            "all_24": mean_std(paired),
            "per_scene_seed_aggregate": {
                "scene_mean_deltas": {
                    scene: value for scene, value in zip(SCENES, scene_means)
                },
                "mean": float(scene_array.mean()),
                "std": float(scene_array.std(ddof=1)),
                "bootstrap_95_percent_ci": bootstrap_ci(
                    scene_array, rng, args.bootstrap_repetitions
                ),
                "paired_t_pvalue": float(test.pvalue),
                "favorable_scenes": int(favorable.sum()),
                "total_scenes": len(SCENES),
            },
        }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2) + "\n")

    csv_path = Path(args.csv_output)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_rows[0].keys())
        writer.writeheader()
        writer.writerows(csv_rows)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
