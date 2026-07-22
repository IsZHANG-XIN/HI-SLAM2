#!/usr/bin/env python3
"""Aggregate hard-scheduler ablations produced by multiple HI-SLAM2 runs."""
import argparse
import csv
import json
import os


def find_report(path):
    candidates = [path, os.path.join(path, "hard_scheduler", "ablation_metrics.json")]
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(f"ablation_metrics.json not found under {path}")


def scalar_metrics(report, group="all"):
    row = {}
    for metric, values in report.get("paired_improvement", {}).get(group, {}).items():
        if isinstance(values, dict):
            for name in ("before_mean", "after_mean", "delta_mean", "relative_change_percent", "improved_fraction"):
                if name in values:
                    row[f"{group}_{metric}_{name}"] = values[name]
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="run directories or ablation_metrics.json files")
    parser.add_argument("--output", default="ablation_comparison.csv")
    args = parser.parse_args()
    rows = []
    for run in args.runs:
        report_path = find_report(run)
        with open(report_path) as f:
            report = json.load(f)
        components = report.get("components", {})
        row = {"run": os.path.dirname(os.path.dirname(report_path)),
               "online_hard_replay": components.get("online_hard_replay"),
               "offline_hard_refinement": components.get("offline_hard_refinement"),
               "pose_reliability_gating": components.get("pose_reliability_gating"),
               "pose_prior": components.get("pose_prior")}
        row.update(scalar_metrics(report, "all"))
        row.update(scalar_metrics(report, "uncertainty_low"))
        row.update(scalar_metrics(report, "uncertainty_high"))
        for mode, values in report.get("mode_statistics", {}).items():
            row[f"{mode}_count"] = values.get("count", 0)
            row[f"{mode}_data_loss_mean"] = values.get("data_loss_mean")
            row[f"{mode}_pose_prior_mean"] = values.get("pose_prior_mean")
        rows.append(row)
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    json_path = os.path.splitext(args.output)[0] + ".json"
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"saved {len(rows)} runs to {args.output} and {json_path}")


if __name__ == "__main__":
    main()
