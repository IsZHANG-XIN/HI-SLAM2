# HI-SLAM2 Single-Frame Equal-Budget Oracle Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the approved replay infrastructure and Stage 1A experiment that measures the equal-budget geometry gain of each current-window frame and sampled historical mapping frame.

**Architecture:** Record the causal `Hi2.call_gs()` packet stream and exact Gaussian birth tensors during one normal run. Replay only the GS backend, save complete online-end checkpoints, and run isolated one-frame branches from each checkpoint. Keep metric, candidate selection, serialization, and snapshot logic in focused modules so pure CPU tests cover the fairness-critical behavior.

**Tech Stack:** Python 3.10, PyTorch, NumPy, Open3D, existing HI-SLAM2 CUDA Gaussian renderer, `unittest` for CPU tests, Replica RGB-D data.

## Global Constraints

- The primary map boundary is `online_end`, before `Hi2.terminate()`.
- Replay must consume the exact mapping depth `1 / video.disps_up` and separately preserve `video.disps_prior_up` plus `video.dscales`.
- Replay must reuse recorded Gaussian initialization tensors and must not resample point clouds with Open3D.
- Every Stage 1A candidate receives exactly five frame renders, five backward passes, and five optimizer steps.
- Held-out views are observed-prefix non-KF frames; GT pose/depth is offline-only and one fixed Sim(3) is used per checkpoint.
- The primary geometry error clips depth error at `0.5 m` and assigns the clip distance to missing predictions.
- Formal scenes are `room0`, `office0`, and `room1`; checkpoints are 20%, 40%, 60%, and 80% accepted-KF progress.
- Existing original online mapping behavior must remain unchanged when replay recording is disabled.
- Use `python -m unittest` for the new CPU tests because the environment does not provide pytest.

---

### Task 1: Add pure replay and Oracle evaluation utilities

**Files:**
- Create: `hislam2/mapping_replay.py`
- Create: `hislam2/oracle_eval.py`
- Create: `tests/test_mapping_oracle_utils.py`

**Interfaces:**
- `mapping_replay.capture_rng_state() -> dict`
- `mapping_replay.restore_rng_state(state: dict) -> None`
- `mapping_replay.select_temporal_bin_centers(values: Sequence[int], count: int) -> list[int]`
- `mapping_replay.canonical_state_fingerprint(state: dict) -> str`
- `oracle_eval.coverage_aware_depth_error(pred: np.ndarray, gt: np.ndarray, clip_distance: float = 0.5) -> float`
- `oracle_eval.depth_metrics(pred: np.ndarray, gt: np.ndarray, clip_distance: float = 0.5) -> dict[str, float]`
- `oracle_eval.sim3_from_camera_centers(estimated: np.ndarray, ground_truth: np.ndarray) -> np.ndarray`
- `oracle_eval.bootstrap_median_difference(current: Sequence[float], historical: Sequence[float], samples: int = 10000, seed: int = 0) -> dict[str, float]`

- [ ] **Step 1: Write failing CPU tests**

```python
class MappingOracleUtilityTests(unittest.TestCase):
    def test_temporal_bin_centers_are_deterministic(self):
        self.assertEqual(select_temporal_bin_centers([0, 1, 2, 3, 4, 5], 3), [0, 2, 4])
        self.assertEqual(select_temporal_bin_centers([0, 1], 5), [0, 1])

    def test_missing_prediction_receives_full_geometry_penalty(self):
        pred = np.array([[1.0, 0.0, 3.0]], dtype=np.float32)
        gt = np.array([[1.0, 2.0, 4.0]], dtype=np.float32)
        self.assertAlmostEqual(coverage_aware_depth_error(pred, gt, 0.5), 1.0 / 6.0)

    def test_positive_gain_means_error_decreased(self):
        before = coverage_aware_depth_error(np.array([[0.0]], dtype=np.float32), np.array([[1.0]], dtype=np.float32))
        after = coverage_aware_depth_error(np.array([[1.0]], dtype=np.float32), np.array([[1.0]], dtype=np.float32))
        self.assertGreater(before - after, 0.0)

    def test_fingerprint_changes_when_tensor_changes(self):
        first = canonical_state_fingerprint({"x": torch.tensor([1.0])})
        second = canonical_state_fingerprint({"x": torch.tensor([2.0])})
        self.assertNotEqual(first, second)
```

- [ ] **Step 2: Run tests to verify the expected RED state**

Run: `python -m unittest tests.test_mapping_oracle_utils -v`

Expected: FAIL because the two new modules and their functions do not exist.

- [ ] **Step 3: Implement minimal utility behavior**

Implement deterministic equal-count bin-center selection, NumPy-only coverage-aware depth metrics, Umeyama Sim(3) fitting with positive finite scale validation, bootstrap median statistics with a local seeded generator, and canonical recursive hashing of tensors, NumPy arrays, scalars, lists, and dictionaries. Do not import the CUDA renderer from these modules.

- [ ] **Step 4: Run the focused tests to verify GREEN**

Run: `python -m unittest tests.test_mapping_oracle_utils -v`

Expected: all tests pass with no failures.

- [ ] **Step 5: Commit**

```bash
git add hislam2/mapping_replay.py hislam2/oracle_eval.py tests/test_mapping_oracle_utils.py
git commit -m "feat: add replay and oracle metric utilities"
```

### Task 2: Implement replay artifact recording and loading

**Files:**
- Modify: `hislam2/mapping_replay.py`
- Create: `tests/test_replay_artifacts.py`

**Interfaces:**
- `ReplayRecorder(root: str, manifest: dict)`
- `ReplayRecorder.record_packet(packet: dict, rng_state: dict | None = None) -> int`
- `ReplayRecorder.record_initialization(timestamp: int, tensors: dict) -> None`
- `ReplayRecorder.record_audit(event_id: int, audit: dict) -> None`
- `ReplayRecorder.mark_online_end(event_id: int) -> None`
- `ReplayRecorder.close() -> None`
- `ReplayReader(root: str)`
- `ReplayReader.iter_events() -> Iterator[dict]`
- `ReplayReader.load_initialization(timestamp: int) -> dict`

- [ ] **Step 1: Write failing artifact round-trip tests**

Test that a CPU packet containing repeated timestamps, mapping depth, raw prior, normals, intrinsics, pose updates, and scale updates can be written and read with identical tensor values; test that initialization tensors and audit records round-trip; test that a tampered file is rejected by manifest checksum validation.

- [ ] **Step 2: Run the focused test to verify RED**

Run: `python -m unittest tests.test_replay_artifacts -v`

Expected: FAIL because `ReplayRecorder` and `ReplayReader` are not implemented.

- [ ] **Step 3: Implement recorder and reader**

Store stable per-timestamp frame data once under `frames/`, event-local pose/depth/update tensors under `events/`, exact Gaussian birth tensors under `initialization/`, and JSONL audit records under `audit/`. Store SHA-256 checksums in `manifest.json`. Preserve `mono_inv_depth` and `mono_depth_scale` separately from event `mapping_depth`. Use atomic temporary-file replacement for each artifact.

- [ ] **Step 4: Run the focused test to verify GREEN**

Run: `python -m unittest tests.test_replay_artifacts -v`

Expected: all artifact round-trip and checksum tests pass.

- [ ] **Step 5: Commit**

```bash
git add hislam2/mapping_replay.py tests/test_replay_artifacts.py
git commit -m "feat: add causal mapping replay artifacts"
```

### Task 3: Add exact Gaussian snapshots and explicit mapping-view updates

**Files:**
- Modify: `hislam2/gaussian/scene/gaussian_model.py`
- Modify: `hislam2/gs_backend.py`
- Create: `tests/test_snapshot_schema.py`

**Interfaces:**
- `GaussianModel.capture_training_state() -> dict`
- `GaussianModel.restore_training_state(state: dict) -> None`
- `GSBackEnd.capture_snapshot() -> dict`
- `GSBackEnd.restore_snapshot(snapshot: dict) -> None`
- `GSBackEnd.save_snapshot(path: str) -> None`
- `GSBackEnd.load_snapshot(path: str) -> None`
- `GSBackEnd.map_views(viewpoint_ids: Sequence[int], iters: int, audit: dict | None = None) -> dict`

- [ ] **Step 1: Write failing snapshot and budget tests**

Use a small CPU-only synthetic state helper to test canonical snapshot fields, and add a CUDA-skipped integration test that constructs a backend, captures a snapshot, restores it, and checks the fingerprint. Add a budget test around a fake `map_views` audit sink asserting `iters=5` produces exactly five optimizer-step and frame-render records for one viewpoint.

- [ ] **Step 2: Run the focused test to verify RED**

Run: `python -m unittest tests.test_snapshot_schema -v`

Expected: CPU tests fail with missing snapshot/update interfaces; CUDA tests are skipped only when CUDA is unavailable.

- [ ] **Step 3: Implement Gaussian and backend state capture**

Capture all learnable Gaussian tensors, structural tensors, active SH degree, gradient accumulators, radii, optimizer parameter groups and state, backend iteration count, current window, initialized flag, and serializable camera/viewpoint state. Restore parameters first, rebuild the Adam optimizer against the restored parameters, then load optimizer state onto the active device. Use the canonical fingerprint utility for pre-branch isolation checks.

- [ ] **Step 4: Extract the existing mapping loop without changing baseline behavior**

Move the body of `GSBackEnd.map()` into `map_views()`, retaining the original current-window plus two-history call path and all loss, regularization, densification, pruning, opacity-reset, optimizer-step, and zero-gradient order. Make `map()` a compatibility wrapper. `map_views([candidate_id], 5)` must render only that candidate on each step.

- [ ] **Step 5: Run focused tests and a syntax check**

Run: `python -m unittest tests.test_snapshot_schema -v`

Run: `python -m py_compile hislam2/gaussian/scene/gaussian_model.py hislam2/gs_backend.py`

Expected: tests pass or CUDA cases are explicitly skipped, and compilation exits with status 0.

- [ ] **Step 6: Commit**

```bash
git add hislam2/gaussian/scene/gaussian_model.py hislam2/gs_backend.py tests/test_snapshot_schema.py
git commit -m "feat: add restorable mapping snapshots"
```

### Task 4: Wire recording into normal tracking and implement the Stage 1A runner

**Files:**
- Modify: `hislam2/hi2.py`
- Modify: `demo.py`
- Modify: `hislam2/gs_backend.py`
- Create: `scripts/run_single_frame_oracle.py`
- Create: `tests/test_stage1a_selection.py`

**Interfaces:**
- `Hi2.mark_online_end() -> None`
- `scripts.run_single_frame_oracle.run_scene(args) -> dict`
- `scripts.run_single_frame_oracle.run_candidate_branch(backend, snapshot, candidate_id, iters) -> dict`
- `scripts.run_single_frame_oracle.build_candidate_groups(reader, checkpoint) -> tuple[list[int], list[int]]`

- [ ] **Step 1: Write failing candidate and budget tests**

Test that candidate groups use the exact current-window list and deterministic historical temporal-bin centers, that current timestamps are absent from the historical group, and that a five-step candidate result reports five frame renders, five backward passes, and five optimizer steps.

- [ ] **Step 2: Run the focused test to verify RED**

Run: `python -m unittest tests.test_stage1a_selection -v`

Expected: FAIL because the runner functions and online-end hook do not exist.

- [ ] **Step 3: Add recording flags and exact packet capture**

Add `--replay-record-dir` and `--seed` to `demo.py`. Initialize `ReplayRecorder` in `Hi2` when recording is enabled. Extend `call_gs()` to save event mapping depth, raw monocular prior, prior scale, pose, RGB, normal, intrinsics, pose updates, scale updates, and RNG state before calling the backend. Pass the recorder into `GSBackEnd` so newly created Gaussian initialization tensors and mapping audit data are recorded. Call `hi2.mark_online_end()` after the input reader joins and before `terminate()`.

- [ ] **Step 4: Implement the replay runner**

Add CLI arguments for replay root, scene, config, calibration, image directory, GT depth directory, output directory, history count, held-out count, checkpoint percentages, and single-frame iterations. Replay events through the original GS backend, verify live/replay audit data, save snapshots at the four checkpoint thresholds, load GT poses/depths, select observed-prefix held-out frames, fit one fixed Sim(3), and render the pre/post maps for every current and historical candidate.

- [ ] **Step 5: Implement CSV and plot outputs**

Write `single_frame_gains.csv`, `checkpoint_group_summary.csv`, checkpoint snapshots, fixed alignments, held-out frame manifests, and plots for group distributions, timestamp/age/window position versus gain. Record non-finite metrics, restore fingerprint failures, insufficient held-out views, and budget mismatches as fatal scene errors.

- [ ] **Step 6: Run focused tests and compile all changed Python files**

Run: `python -m unittest tests.test_stage1a_selection -v`

Run: `python -m py_compile demo.py hislam2/hi2.py hislam2/gs_backend.py scripts/run_single_frame_oracle.py`

Expected: tests pass and all files compile.

- [ ] **Step 7: Commit**

```bash
git add demo.py hislam2/hi2.py hislam2/gs_backend.py scripts/run_single_frame_oracle.py tests/test_stage1a_selection.py
git commit -m "feat: add single-frame oracle runner"
```

### Task 5: Run smoke validation and formal Stage 1A experiments

**Files:**
- Modify: `README.md`
- Create: `tests/test_stage1a_smoke.py`

**Interfaces:**
- `tests/test_stage1a_smoke.py` validates the command-line artifact contract without requiring a full scene run.

- [ ] **Step 1: Write the failing smoke-contract test**

Test that a generated run directory contains `manifest.json`, replay events, initialization tensors, four checkpoint directories, `single_frame_gains.csv`, and `checkpoint_group_summary.csv`, and that every candidate row has the required five-step budget fields.

- [ ] **Step 2: Run the test to verify RED**

Run: `python -m unittest tests.test_stage1a_smoke -v`

Expected: FAIL until the runner emits the complete artifact contract.

- [ ] **Step 3: Run the GPU smoke experiment**

Run a normal recording on `room0`, replay only through the 20% checkpoint, and probe two current plus two historical candidates. Verify the live/replay parity tolerances, snapshot fingerprints, fixed alignment, held-out exclusion, and five-step counters before proceeding.

- [ ] **Step 4: Run formal Stage 1A scenes**

Run the recorder and Stage 1A runner for `room0`, `office0`, and `room1` with checkpoints 20/40/60/80, all current-window frames, up to 30 historical frames, 32 held-out views, and five single-frame iterations. Store results under a new output root without overwriting prior experiment outputs.

- [ ] **Step 5: Update usage documentation**

Document the recording command, replay command, artifact paths, parity checks, and interpretation of `geometry_gain` in `README.md`.

- [ ] **Step 6: Run the full CPU test suite and final checks**

Run: `python -m unittest discover -s tests -p 'test_*.py' -v`

Run: `git diff --check`

Run: `git status --short`

Expected: all runnable tests pass, CUDA-dependent tests are explicitly skipped when CUDA is unavailable, whitespace check is clean, and only intended source/docs/output files are present.

- [ ] **Step 7: Commit**

```bash
git add README.md tests/test_stage1a_smoke.py
git commit -m "docs: document single-frame oracle experiment"
```
