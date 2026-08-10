# COVER-Marginal Historical Frame Selection Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add random, existing RT-GuIDE, exact COVER-Marginal, and per-Gaussian RTGuide×COVER historical-frame selection to HI-SLAM2 under an equal mapping budget.

**Architecture:** Add a pure PyTorch `cover_selector.py` that builds a sparse map-start visibility/direction cache and mutates only per-candidate maximum direction similarities during sequential greedy selection. Route modes in `GSBackEnd.map()` while leaving `map_views()` unchanged; random and RT-GuIDE retain their existing samplers, while COVER and Joint consume a paired baseline RNG draw before selecting their deterministic marginal pair.

**Tech Stack:** Python 3.10, PyTorch, HI-SLAM2 `GSBackEnd`, existing `rtguide_selector.py`, `unittest`, YAML configuration, strict mapping replay.

## Global Constraints

- Do not change tracking, keyframe creation, `current_window`, mapping losses, Gaussian optimizer settings, or densification/pruning rules.
- Do not perform RGB/depth rendering while computing COVER or Joint scores.
- Compute center projection and view directions once per `map()` call; recompute marginal frame scores after every selected frame.
- Keep the map-start score cache independent of live Gaussian indexing after densification or pruning.
- Preserve the existing `random` sampler and existing `rtguide` ranking, Top-pool, paired sampling, fallback, and uncertainty definitions.
- When at least two historical frames exist, every iteration must call `map_views(current_window + two_history_frames, iters=1)`.
- Consume the original baseline sampling RNG draw in COVER and Joint before deterministic selection; use that exact pair on fallback.
- Joint uses uncertainty from previous mapping events and never counts pose/scale corrections as uncertainty.
- Unknown uncertainty and Gaussians without local reference directions do not enter score means.
- Sort scores by descending value and then ascending frame ID.
- Preserve unrelated working-tree changes. Before every commit, inspect `git status --short` and stage only task files.

## File Map

- Create `hislam2/cover_selector.py`: projection, sparse cache, marginal score/update, and greedy selection.
- Create `tests/test_cover_selector.py`: CPU tests for geometry, state updates, Joint weights, mode resolution, and logging helpers.
- Modify `hislam2/gs_backend.py`: mode lifecycle, fair RNG consumption, audit, and CSV logging.
- Modify `config/replica_config.yaml`, `hislam2/hi2.py`, and `demo.py`: defaults and CLI compatibility.
- Modify `scripts/run_full_replay.py` and `tests/test_full_replay_runner.py`: four-mode strict replay.

---

### Task 1: Sparse projection and local-reference cache

**Files:**
- Create: `hislam2/cover_selector.py`
- Create: `tests/test_cover_selector.py`

**Interfaces:**
- Produces `FrameProjection(frame_id: int, gaussian_indices: Tensor, directions: Tensor, num_gaussians: int)`.
- Produces `project_gaussian_centers(xyz: Tensor, viewpoint: object, frame_id: int) -> FrameProjection`.
- Produces `compute_view_directions(xyz: Tensor, viewpoints: Mapping[int, object], frame_ids: Sequence[int]) -> dict[int, FrameProjection]`.
- Produces `CoverageCandidate(frame_id: int, gaussian_indices: Tensor, directions: Tensor, rho: Tensor, num_visible: int, num_without_local_reference: int)`.
- Produces `build_local_coverage(num_gaussians: int, local: Sequence[FrameProjection], history: Sequence[FrameProjection]) -> list[CoverageCandidate]`.

- [ ] **Step 1: Write failing visibility and local-reference tests**

Use the camera fixture convention from `tests/test_rtguide_selector.py`:

```python
def test_projection_uses_positive_depth_and_strict_bounds(self):
    xyz = torch.tensor([
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 1.0],
    ])
    result = project_gaussian_centers(xyz, _camera(), frame_id=7)
    self.assertEqual(result.gaussian_indices.tolist(), [0])
    self.assertTrue(torch.allclose(result.directions.norm(dim=1), torch.ones(1)))


def test_local_coverage_ignores_missing_local_reference(self):
    local = FrameProjection(
        1, torch.tensor([0]), torch.tensor([[0.0, 0.0, -1.0]]), 2
    )
    history = FrameProjection(
        2,
        torch.tensor([0, 1]),
        torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]]),
        2,
    )
    candidate = build_local_coverage(2, [local], [history])[0]
    self.assertEqual(candidate.gaussian_indices.tolist(), [0])
    self.assertEqual(candidate.num_visible, 2)
    self.assertEqual(candidate.num_without_local_reference, 1)
    self.assertTrue(torch.allclose(candidate.rho, torch.ones(1)))
```

- [ ] **Step 2: Run the test and verify the missing-module failure**

```bash
/root/miniconda3/envs/hislam2/bin/python -m unittest tests.test_cover_selector -v
```

Expected: FAIL because `hislam2.cover_selector` does not exist.

- [ ] **Step 3: Implement the minimal projection/cache API**

Define the dataclasses above. Projection must use the existing RT-GuIDE camera convention:

```python
xyz_cam = xyz @ R.transpose(0, 1) + T
z = xyz_cam[:, 2]
safe_z = torch.where(z > 0, z, torch.ones_like(z))
u = float(viewpoint.fx) * xyz_cam[:, 0] / safe_z + float(viewpoint.cx)
v = float(viewpoint.fy) * xyz_cam[:, 1] / safe_z + float(viewpoint.cy)
visible = (
    (z > 0)
    & (u >= 0)
    & (u < int(viewpoint.image_width))
    & (v >= 0)
    & (v < int(viewpoint.image_height))
)
directions = torch.nn.functional.normalize(
    camera_center - xyz[visible], dim=1, eps=1e-12
)
```

Build local direction and visibility lookups on `xyz.device`. For each history frame, index only locally referenced Gaussians and compute `rho` as the masked maximum local dot product. Frame/chunk loops are allowed; Gaussian loops are not.

- [ ] **Step 4: Run the selector tests**

```bash
/root/miniconda3/envs/hislam2/bin/python -m unittest tests.test_cover_selector -v
```

Expected: PASS.

- [ ] **Step 5: Commit the cache component**

```bash
git status --short
git add hislam2/cover_selector.py tests/test_cover_selector.py
git commit -m "feat: add sparse COVER direction cache"
```

---

### Task 2: Exact marginal COVER Top-1/update/Top-2

**Files:**
- Modify: `hislam2/cover_selector.py`
- Modify: `tests/test_cover_selector.py`

**Interfaces:**
- Produces `FrameMarginalScore` with `frame_id`, `cover_score`, `rtguide_score`, `joint_score`, `mean_novelty`, and Gaussian counts.
- Produces `CoverageMapState.score(mode: str, exclude: set[int] | None = None) -> list[FrameMarginalScore]`.
- Produces `CoverageMapState.update(frame_id: int) -> None`.
- Produces `select_marginal_history_pair(state: CoverageMapState, mode: str) -> list[FrameMarginalScore]`.

- [ ] **Step 1: Write failing sequential-greedy tests**

Construct explicit candidates whose second-best frame before update is redundant with Top-1, while a third frame becomes second after the update:

```python
def test_second_frame_is_rescored_after_first_update(self):
    state = _three_candidate_state()
    pair = select_marginal_history_pair(state, mode="cover")
    self.assertEqual([item.frame_id for item in pair], [10, 30])


def test_updated_coverage_persists_into_next_iteration(self):
    state = _three_candidate_state()
    first = select_marginal_history_pair(state, mode="cover")
    second = select_marginal_history_pair(state, mode="cover")
    self.assertNotEqual(
        [item.frame_id for item in first],
        [item.frame_id for item in second],
    )


def test_pair_is_distinct_when_two_candidates_exist(self):
    pair = select_marginal_history_pair(_two_candidate_state(), mode="cover")
    self.assertEqual(len(pair), 2)
    self.assertNotEqual(pair[0].frame_id, pair[1].frame_id)
```

The fixtures must use exact axis-aligned unit vectors and non-tied scores.

- [ ] **Step 2: Run the focused tests and verify failure**

```bash
/root/miniconda3/envs/hislam2/bin/python -m unittest \
  tests.test_cover_selector.CoverMarginalTests -v
```

Expected: FAIL because marginal state methods do not exist.

- [ ] **Step 3: Implement scoring and state updates**

Cover scoring is exactly:

```python
novelty = (1.0 - candidate.rho.clamp(-1.0, 1.0)) * 0.5
cover_score = novelty.mean() if novelty.numel() else negative_infinity
```

For `update(frame_id)`, scatter selected directions into temporary dense tensors and update every candidate vectorially:

```python
overlap = selected_visible[candidate.gaussian_indices]
indices = candidate.gaussian_indices[overlap]
dot = (
    candidate.directions[overlap] * selected_directions[indices]
).sum(dim=1)
candidate.rho[overlap] = torch.maximum(candidate.rho[overlap], dot)
```

Sequential selection must score, select Top-1, update, rescore with Top-1 excluded, select Top-2, then update again. Returned scores are snapshots at each selection moment.

- [ ] **Step 4: Verify map-start cache independence**

Add a test that changes the shape of an unrelated live `xyz` tensor after constructing `CoverageMapState` and proves two selections still complete. This verifies the state never indexes live Gaussians after map start.

```bash
/root/miniconda3/envs/hislam2/bin/python -m unittest tests.test_cover_selector -v
```

Expected: PASS.

- [ ] **Step 5: Commit marginal selection**

```bash
git status --short
git add hislam2/cover_selector.py tests/test_cover_selector.py
git commit -m "feat: add greedy COVER marginal selection"
```

---

### Task 3: Joint uncertainty normalization and score

**Files:**
- Modify: `hislam2/cover_selector.py`
- Modify: `tests/test_cover_selector.py`
- Read only: `hislam2/rtguide_selector.py`

**Interfaces:**
- Consumes existing `UncertaintySummary` from `summarize_uncertainty()`.
- Produces `normalize_rtguide_quality(uncertainty: Tensor, summary: UncertaintySummary, eps: float = 1e-12) -> tuple[Tensor, Tensor]`.
- Extends `CoverageMapState.score(mode="joint")`.

- [ ] **Step 1: Write failing Joint tests**

```python
def test_quality_normalization_clamps_valid_and_ignores_unknown(self):
    uncertainty = torch.tensor([0.0, 1.0, 2.0, 100.0])
    valid = torch.tensor([True, True, True, False])
    summary = summarize_uncertainty(uncertainty, valid, alpha=0.5, min_valid=3)
    q_norm, joint_valid = normalize_rtguide_quality(uncertainty, summary)
    self.assertTrue(torch.equal(joint_valid, valid))
    self.assertTrue(torch.all((q_norm[joint_valid] >= 0) & (q_norm[joint_valid] <= 1)))
    self.assertTrue(torch.isnan(q_norm[~joint_valid]).all())


def test_joint_score_is_mean_quality_times_current_novelty(self):
    state = _joint_state(q_norm=torch.tensor([1.0, 0.0]))
    score = state.score("joint")[0]
    self.assertAlmostEqual(score.joint_score, 0.5, places=6)
    self.assertEqual(score.num_joint_valid, 2)
```

- [ ] **Step 2: Run Joint tests and verify failure**

```bash
/root/miniconda3/envs/hislam2/bin/python -m unittest \
  tests.test_cover_selector.JointCoverageTests -v
```

Expected: FAIL because normalization/Joint scoring is absent.

- [ ] **Step 3: Implement the confirmed normalization**

```python
denominator = float(summary.threshold_high - summary.threshold_low)
if not math.isfinite(denominator) or denominator <= eps:
    raise ValueError("invalid RT-GuIDE uncertainty thresholds")
joint_valid = summary.effective_valid.clone()
q_norm = torch.full_like(uncertainty, float("nan"))
q_norm[joint_valid] = torch.clamp(
    (uncertainty[joint_valid] - summary.threshold_low) / (denominator + eps),
    0.0,
    1.0,
)
```

Joint means include only candidate entries whose global indices are `joint_valid`. Populate frame-level RTGuide logging score with unchanged `n_high - lambda_low * n_low` using existing summary masks; do not alter or replace `rank_history_candidates()`.

- [ ] **Step 4: Run Joint and RT-GuIDE regression tests**

```bash
/root/miniconda3/envs/hislam2/bin/python -m unittest \
  tests.test_cover_selector tests.test_rtguide_selector -v
```

Expected: PASS, including current Top-12 and paired-sampling tests.

- [ ] **Step 5: Commit Joint scoring**

```bash
git status --short
git add hislam2/cover_selector.py tests/test_cover_selector.py
git commit -m "feat: combine RT-GuIDE quality with COVER novelty"
```

---

### Task 4: Backend mode routing, fair RNG, and logging

**Files:**
- Modify: `hislam2/gs_backend.py:90-248`
- Modify: `hislam2/gs_backend.py:510-762`
- Modify: `tests/test_cover_selector.py`

**Interfaces:**
- Produces `resolve_history_selection_mode(training: Mapping[str, Any]) -> str`.
- Produces `summarize_history_usage(selected_pairs: Sequence[Sequence[int]], candidate_count: int) -> dict[str, int]`.
- Integrates `CoverageMapState` into `GSBackEnd.map()` only for `cover` and `joint`.
- Produces `history_selection_iterations.csv` and `history_selection_maps.csv`.

- [ ] **Step 1: Write failing mode and accounting tests**

```python
def test_legacy_rtguide_flag_resolves_to_rtguide(self):
    mode = resolve_history_selection_mode({
        "history_selection_mode": "random",
        "rtguide_selection": True,
    })
    self.assertEqual(mode, "rtguide")


def test_unknown_mode_is_rejected(self):
    with self.assertRaisesRegex(ValueError, "history_selection_mode"):
        resolve_history_selection_mode({"history_selection_mode": "bad"})


def test_reuse_accounting(self):
    row = summarize_history_usage([[10, 20], [20, 30], [10, 30]], 8)
    self.assertEqual(row["selected_slots"], 6)
    self.assertEqual(row["unique_history_frames"], 3)
    self.assertEqual(row["history_reuse_count"], 3)
```

Also verify `cover_marginal: false` is rejected only for `cover`/`joint`.

- [ ] **Step 2: Run focused tests and verify failure**

```bash
/root/miniconda3/envs/hislam2/bin/python -m unittest \
  tests.test_cover_selector.HistoryModeTests \
  tests.test_cover_selector.HistoryLoggingTests -v
```

Expected: FAIL because the helpers are absent.

- [ ] **Step 3: Add mode state without changing RT-GuIDE definitions**

In `set_hyperparams()` add:

```python
self.history_selection_mode = resolve_history_selection_mode(training)
self.cover_marginal = bool(training.get("cover_marginal", True))
self.track_gaussian_uncertainty = self.history_selection_mode in {"rtguide", "joint"}
self.history_selection_map_event = 0
```

Change optimizer-step uncertainty guards from `self.rtguide_selection` to `self.track_gaussian_uncertainty`, preserving the exact snapshot → optimizer step → record order. Keep `_select_rtguide_history()` and `rtguide_selector.py` unchanged.

- [ ] **Step 4: Route modes while preserving old blocks**

`random` must execute the current baseline loop without extra scoring or RNG calls. `rtguide` must execute the current `_select_rtguide_history()` and `sample_paired_history()` loop. For `cover`/`joint`, build one map-start state, then each iteration execute:

```python
baseline_history = sample_baseline_history(history_ids, count=2)
pair_scores = select_marginal_history_pair(state, mode=mode)
selected_history = [item.frame_id for item in pair_scores]
if len(selected_history) < min(2, len(history_ids)):
    selected_history = baseline_history
self.map_views(list(current_window) + selected_history, iters=1, audit=step_audit)
```

The baseline draw occurs exactly once before fallback decisions. Joint invalidity uses that pair and records a reason. COVER helpers must not invoke random functions.

- [ ] **Step 5: Add generic iteration/map CSV logging**

Iteration columns:

```text
map_event,mode,iteration,baseline_frame_1,baseline_frame_2,
selected_frame_1,selected_frame_2,cover_score_1,cover_score_2,
rtguide_score_1,rtguide_score_2,joint_score_1,joint_score_2,
mean_novelty_1,mean_novelty_2,num_visible_1,num_visible_2,
num_local_referenced_1,num_local_referenced_2,
num_joint_valid_1,num_joint_valid_2,
num_without_local_reference_1,num_without_local_reference_2,
score_valid_1,score_valid_2,fallback_reason
```

Map columns:

```text
map_event,mode,local_count,candidate_count,requested_iterations,
completed_iterations,selected_slots,unique_history_frames,
history_reuse_count,projection_time_ms,marginal_time_ms,
scoring_time_ms,fallback_iterations
```

Inactive scores are `NaN` with `score_valid=0`. Keep current RTGuide CSV calls intact. Exclude CSV I/O from scoring time.

- [ ] **Step 6: Verify RNG and selector regressions**

Add a pure test showing ten audit-side baseline draws equal ten baseline draws after reseeding:

```python
torch.manual_seed(123)
expected = [sample_baseline_history(history, 2) for _ in range(10)]
torch.manual_seed(123)
actual = [sample_baseline_history(history, 2) for _ in range(10)]
self.assertEqual(actual, expected)
```

Run:

```bash
/root/miniconda3/envs/hislam2/bin/python -m unittest \
  tests.test_cover_selector tests.test_rtguide_selector -v
/root/miniconda3/envs/hislam2/bin/python -m py_compile \
  hislam2/cover_selector.py hislam2/gs_backend.py
```

Expected: all tests PASS and compilation exits 0.

- [ ] **Step 7: Commit backend integration**

```bash
git status --short
git add hislam2/gs_backend.py hislam2/cover_selector.py tests/test_cover_selector.py
git commit -m "feat: select marginal history frames in mapping"
```

---

### Task 5: Configuration, CLI, and strict replay modes

**Files:**
- Modify: `config/replica_config.yaml:46-57`
- Modify: `demo.py:83-99`
- Modify: `hislam2/hi2.py:21-33`
- Modify: `scripts/run_full_replay.py:35-55,145-180,275-295`
- Modify: `tests/test_full_replay_runner.py`
- Modify: `tests/test_cover_selector.py`

**Interfaces:**
- Adds CLI `--history-selection-mode {random,rtguide,cover,joint}`.
- Extends strict replay methods with `cover` and `joint`.
- Retains legacy `--rtguide-selection`, shadow-only, and pool-size behavior.

- [ ] **Step 1: Write failing config and replay-mode tests**

```python
def test_core_method_to_history_mode(self):
    self.assertEqual(history_mode_for_method("baseline"), "random")
    self.assertEqual(history_mode_for_method("rtguide"), "rtguide")
    self.assertEqual(history_mode_for_method("cover"), "cover")
    self.assertEqual(history_mode_for_method("joint"), "joint")


def test_legacy_rtguide_cli_sets_new_mode(self):
    training = {"history_selection_mode": "random"}
    apply_history_selection_args(training, _legacy_rtguide_args())
    self.assertEqual(training["history_selection_mode"], "rtguide")
    self.assertTrue(training["rtguide_selection"])
```

- [ ] **Step 2: Run tests and verify failure**

```bash
/root/miniconda3/envs/hislam2/bin/python -m unittest \
  tests.test_cover_selector.HistoryConfigTests \
  tests.test_full_replay_runner -v
```

Expected: FAIL for missing helpers or unsupported modes.

- [ ] **Step 3: Add defaults and CLI routing**

Add to `Training`:

```yaml
history_selection_mode: random
cover_marginal: true
```

Add to `demo.py`:

```python
parser.add_argument(
    "--history-selection-mode",
    choices=("random", "rtguide", "cover", "joint"),
    default=None,
)
```

An explicit new mode wins. With no explicit mode, legacy `--rtguide-selection` sets both `rtguide_selection=True` and `history_selection_mode="rtguide"`. Do not change shadow-only or pool-size meaning.

- [ ] **Step 4: Extend strict replay configuration**

For core methods set:

```python
training["history_selection_mode"] = history_mode_for_method(method)
training["rtguide_selection"] = method == "rtguide"
training["rtguide_shadow_only"] = False
training["rtguide_include_current_window"] = False
training["rtguide_fixed_top_k"] = 0
training["cover_marginal"] = True
```

Preserve event ordering, `restore_rng_state()` before every packet, and separate online-end/post-refinement evaluation.

- [ ] **Step 5: Verify CLI and runner tests**

```bash
/root/miniconda3/envs/hislam2/bin/python demo.py --help
/root/miniconda3/envs/hislam2/bin/python scripts/run_full_replay.py --help
/root/miniconda3/envs/hislam2/bin/python -m unittest \
  tests.test_cover_selector tests.test_full_replay_runner -v
```

Expected: both help pages list four modes and tests PASS.

- [ ] **Step 6: Commit configuration and replay support**

```bash
git status --short
git add config/replica_config.yaml demo.py hislam2/hi2.py \
  scripts/run_full_replay.py tests/test_full_replay_runner.py \
  tests/test_cover_selector.py
git commit -m "feat: configure COVER replay modes"
```

---

### Task 6: Full regression and fixed-budget replay verification

**Files:**
- Verify all files from Tasks 1-5.
- Modify production code only for a defect exposed by these checks.

**Interfaces:**
- Verifies all four modes under unit, syntax, CLI, and immutable replay checks.

- [ ] **Step 1: Run the complete related unit suite**

```bash
/root/miniconda3/envs/hislam2/bin/python -m unittest \
  tests.test_cover_selector \
  tests.test_rtguide_selector \
  tests.test_full_replay_runner \
  tests.test_selection_experiment \
  tests.test_local_history_validation \
  tests.test_utility_validation -v
```

Expected: all tests PASS.

- [ ] **Step 2: Compile all changed Python files**

```bash
/root/miniconda3/envs/hislam2/bin/python -m py_compile \
  hislam2/cover_selector.py hislam2/gs_backend.py hislam2/hi2.py \
  demo.py scripts/run_full_replay.py
```

Expected: exit code 0 with no output.

- [ ] **Step 3: Run the immutable room0 comparison**

```bash
/root/miniconda3/envs/hislam2/bin/python scripts/run_full_replay.py \
  --replay-root outputs/strict_replay/room0_seed0/replay \
  --config config/replica_config.yaml \
  --output-root outputs/cover_marginal/room0_seed0 \
  --gtdepthdir data/Replica/room0/depths \
  --methods baseline rtguide cover joint \
  --seed 0 \
  --refinement-seed 100000
```

Expected: all four branches complete from the same tracking replay and write online-end and final metrics separately.

- [ ] **Step 4: Audit mapping budgets and selector logs**

For every event with at least two historical candidates, compare branch audits and require equal:

```text
current_window
outer mapping iterations
historical slots per iteration
frame_renders
backward_passes
optimizer_steps
```

Verify COVER/Joint have one iteration-log row per mapping iteration and one map-log row per map. Every selected ID must be in History. Joint must use its recorded baseline pair until previous-event uncertainty is valid. Confirm no selector scoring calls `render()`.

- [ ] **Step 5: Check repository scope and whitespace**

```bash
git status --short
git diff --check
git diff --stat
```

Expected: no whitespace errors and no unrelated files staged by this work.

- [ ] **Step 6: Commit only scoped verification fixes, if any**

If verification required a test-only correction, stage only its exact files and use:

```bash
git commit -m "test: verify COVER replay budgets"
```

If no files changed, do not create an empty commit.
