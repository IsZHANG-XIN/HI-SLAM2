# Refinement Budget Sweep Design

## Goal

Measure whether the online quality advantage of COVER over the random HI-SLAM2 baseline decays as global refinement budget increases.

## Experimental contract

- Replay online mapping once per method and capture one immutable online snapshot.
- Evaluate budget 0 from that online snapshot.
- For every positive budget, restore the same online snapshot, reset the same refinement seed, run exactly that many `color_refinement` iterations, then evaluate.
- Budgets are independent branches, not cumulative continuation. Because every branch uses the same seed, shorter random-view sequences are prefixes of longer sequences.
- The default command without `--refinement-budgets` retains the existing single 2000-step `finalize()` behavior.
- Sweep mode writes per-method `refinement_sweep.json`. The comparison root writes `refinement_sweep_comparison.json` with COVER/Joint/RTGuide metric deltas relative to baseline at each budget.
- `mean_l1` is reported as the available GT-depth geometry metric; lower is better. No new evaluation metric or mapping behavior is introduced.

## Scope

Only `scripts/run_full_replay.py` and its CPU tests change. Tracking, online mapping, frame selection, losses, Gaussian densification/pruning, and production finalization remain unchanged.

