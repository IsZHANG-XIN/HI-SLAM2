# Stage 1B Selection Replay Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a fixed-budget Stage 1B replay experiment comparing Oracle Top-K, Random-K, current-only, historical-only, mixed, and native HI-SLAM2 selection policies.

**Architecture:** Keep Stage 1A unchanged and add a focused policy/runner module. The runner loads Stage 1A checkpoint snapshots and single-frame gains, restores one identical snapshot per policy branch, executes either a fixed-K set or a 65-render native-budget schedule, and evaluates every branch on the existing fixed held-out views and alignment. A schedule flag marks opacity-reset-sensitive checkpoints; primary runs can exclude them while diagnostic runs include them.

**Tech Stack:** Python 3.10, PyTorch/CUDA, existing HI-SLAM2 Gaussian renderer/backend, CSV/JSON artifacts, `unittest`.

## Global Constraints

- All tests and GPU commands run in the `hislam2` environment.
- Stage 1A replay artifacts and code remain backward compatible.
- Every fixed-budget policy branch reports exact frame-render, backward-pass, and optimizer-step counts.
- The primary budget is 65 frame renders, 5 backward passes, and 5 optimizer steps: 13 render slots per step for 5 steps.
- GT depth is used only for offline evaluation and never for policy selection except the Stage 1A Oracle ranking input explicitly named by the command.
- Checkpoints crossing the 501-step opacity-reset boundary are excluded by default and can be included only with `--include-opacity-reset`.

---

### Task 1: Add selection policy and budget utilities

**Files:**
- Create: `hislam2/selection_experiment.py`
- Test: `tests/test_selection_experiment.py`

**Interfaces:**
- `select_policy_frame_ids(rows, checkpoint, method, k, seed) -> list[int]`
- `round_robin_slots(frame_ids, slot_count) -> list[int]`
- `mapping_budget_for_slots(slot_count, optimizer_steps) -> dict[str, int]`
- `opacity_reset_steps(iteration_before, optimizer_steps, reset_interval=501) -> list[int]`
- `is_opacity_reset_sensitive(iteration_before, optimizer_steps, reset_interval=501) -> bool`

- [ ] **Step 1: Write the failing tests**

Test deterministic Top-K sorting, seeded Random-K selection, current/history/mixed membership, exact round-robin slot count, exact 65-render budget, and detection of iteration 1503 from a 1500 snapshot.

- [ ] **Step 2: Run the tests to verify RED**

Run:

```bash
conda run -n hislam2 python -m unittest tests.test_selection_experiment -v
```

Expected: import failure because `hislam2.selection_experiment` does not exist.

- [ ] **Step 3: Implement the minimal utilities**

Use stable sorting by descending `geometry_gain`, then ascending `frame_id`; use a local `random.Random(seed)` for Random-K; fill slots round-robin without changing input order; compute `frame_renders = slot_count * optimizer_steps`, `backward_passes = optimizer_steps`, and `optimizer_steps`; detect reset iterations using `range(iteration_before + 1, iteration_before + optimizer_steps + 1)`.

- [ ] **Step 4: Run the tests to verify GREEN**

Run the focused unittest command again and require all tests to pass.

- [ ] **Step 5: Commit**

```bash
git add hislam2/selection_experiment.py
git add -f tests/test_selection_experiment.py
git commit -m "feat: add selection policy budget utilities"
```

### Task 2: Implement fixed-budget selection replay runner

**Files:**
- Create: `scripts/run_selection_experiment.py`
- Test: `tests/test_selection_experiment.py`

**Interfaces:**
- `run_policy_branch(backend, snapshot, policy_ids, mode, optimizer_steps, current_window) -> dict`
- `load_stage1a_checkpoints(stage1a_root, percentages) -> dict`
- CLI arguments `--replay-root`, `--stage1a-root`, `--oracle-csv`, `--imagedir`, `--gtdepthdir`, `--config`, `--output`, `--mode`, `--methods`, `--k`, `--random-repeats`, `--optimizer-steps`, `--include-opacity-reset`.

- [ ] **Step 1: Write failing branch-budget tests**

Add a fake backend test that verifies fixed-K mode passes exactly K viewpoint IDs for five iterations and fixed-budget mode passes 13 slots for five iterations; verify policy branches restore the snapshot before every run and reject budget mismatches.

- [ ] **Step 2: Run the focused test to verify RED**

Run:

```bash
conda run -n hislam2 python -m unittest tests.test_selection_experiment -v
```

Expected: branch runner import or attribute failure.

- [ ] **Step 3: Implement checkpoint and policy loading**

Load `checkpoints/<percent>/snapshot.pt`, `alignment.json`, and `heldout_frames.json` from the Stage 1A output. Load Stage 1A CSV rows and build candidate groups from the snapshot's `current_window` and `viewpoints` keys. Use the existing replay reader only for checksum validation and scene metadata.

- [ ] **Step 4: Implement branch execution**

For fixed-K mode, call `backend.map_views(selected_ids, optimizer_steps)` and require `5*K` renders when `optimizer_steps=5`. For fixed-budget mode, call `backend.map_views(round_robin_slots(selected_ids, 13), 5)` and require 65 renders, 5 backward passes, and 5 optimizer steps. For `original`, call the unchanged `backend.map(current_window, 5, audit=...)` so its random historical selection and current-window behavior remain native.

- [ ] **Step 5: Implement evaluation and CSV outputs**

Reuse the Stage 1A fixed alignment and held-out frames. Evaluate before/after `e_geo`, depth MAE, AbsRel, coverage, PSNR, and SSIM. Write `selection_results.csv`, `selection_method_summary.csv`, and `run_manifest.json`. Include selected IDs, current/historical counts, budget fields, update/evaluation time, `opacity_reset_steps`, and `reset_sensitive`.

- [ ] **Step 6: Run focused tests and compile**

Run:

```bash
conda run -n hislam2 python -m unittest tests.test_selection_experiment tests.test_stage1a_selection tests.test_stage1a_smoke -v
conda run -n hislam2 python -m py_compile hislam2/selection_experiment.py scripts/run_selection_experiment.py
```

- [ ] **Step 7: Commit**

```bash
git add scripts/run_selection_experiment.py
git add -f tests/test_selection_experiment.py
git commit -m "feat: add fixed-budget selection replay runner"
```

### Task 3: Add documentation and execute room0 experiments

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Add commands and interpretation notes**

Document fixed-K and 65-render commands, the default reset exclusion, the diagnostic override, and the meaning of `gain_per_render`.

- [ ] **Step 2: Run room0 fixed-K experiment**

Run Top-1/Top-3/Random-3/Current-only-3, then add Historical-only-3 and Mixed-3 with 10 random repeats.

- [ ] **Step 3: Run room0 fixed-budget experiment**

Run native original, current-all, Oracle Top-3, Random-3, Historical-only-3, and Mixed-3 at 65 renders, excluding reset-sensitive checkpoints in the primary run.

- [ ] **Step 4: Verify artifacts and summarize**

Check exact budget fields, method counts, reset flags, finite metrics, and output CSVs. Do not claim selector superiority until Top-3 is compared with Random-3 and native original at the same budget.

- [ ] **Step 5: Commit documentation**

```bash
git add README.md
git commit -m "docs: add Stage 1B selection experiment commands"
```

### Task 4: Final verification

- [ ] **Step 1: Run related CPU tests and compile**

```bash
conda run -n hislam2 python -m unittest tests.test_mapping_budget tests.test_mapping_oracle_utils tests.test_replay_artifacts tests.test_replay_lifecycle tests.test_snapshot_schema tests.test_stage1a_selection tests.test_stage1a_smoke tests.test_selection_experiment -v
conda run -n hislam2 python -m py_compile demo.py hislam2/hi2.py hislam2/gs_backend.py hislam2/selection_experiment.py scripts/run_single_frame_oracle.py scripts/run_selection_experiment.py
git diff --check
```

- [ ] **Step 2: Inspect git status and experiment manifests**

Ensure only intended source/docs/test changes are tracked and report any unrelated pre-existing full-suite failure separately.
