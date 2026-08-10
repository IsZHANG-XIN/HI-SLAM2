# Refinement Budget Sweep Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an independent final-refinement budget sweep to strict replay and report per-budget deltas against baseline.

**Architecture:** Online mapping is executed once per selector. Each refinement budget restores the same captured online snapshot and uses the same seed before running `color_refinement`. Existing single-finalization behavior remains the default.

**Tech Stack:** Python, unittest, PyTorch-backed HI-SLAM2 replay runner.

## Global Constraints

- Do not change tracking or online mapping behavior.
- Do not run budgets cumulatively.
- Keep the existing command backward compatible.
- Treat PSNR/SSIM as higher-is-better and LPIPS/depth L1 as lower-is-better only in interpretation; stored deltas remain method minus baseline.

---

### Task 1: Refinement sweep helpers and branch execution

**Files:**
- Modify: `tests/test_full_replay_runner.py`
- Modify: `scripts/run_full_replay.py`

**Interfaces:**
- Produces: `normalize_refinement_budgets(values) -> list[int]`
- Produces: `refinement_metric_deltas(results) -> dict`
- Produces CLI option `--refinement-budgets`.

- [ ] Write failing CPU tests for sorted unique nonnegative budgets, independent snapshot restore, seed reset per branch, budget-zero reuse, and baseline-relative deltas.
- [ ] Run `python -m unittest tests.test_full_replay_runner -v` and verify the tests fail because the interfaces are absent.
- [ ] Add the minimal runner implementation and preserve the old no-sweep path.
- [ ] Run the focused tests and verify they pass.

### Task 2: Verification and command handoff

**Files:**
- Verify: `scripts/run_full_replay.py`
- Verify: `tests/test_full_replay_runner.py`

- [ ] Run the full focused selector/replay test suite.
- [ ] Run `py_compile`, both CLI help commands, and `git diff --check`.
- [ ] Provide room0 smoke and three-scene/multi-seed commands using budgets `0 100 250 500 1000 2000`.

