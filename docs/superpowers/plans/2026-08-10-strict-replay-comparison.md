# Strict Replay Comparison Implementation Plan

**Goal:** Run baseline and RT-GuIDE mapping on one immutable HI-SLAM2 tracking replay and report identical online-end and post-refinement evaluation stages.

**Architecture:** Add an independent `scripts/run_full_replay.py` entry point. It reads the existing `ReplayReader` events, restores each event's recorded RNG state, feeds the exact packet to a fresh `GSBackEnd`, and runs baseline and RT-GuIDE as separate branches. The runner evaluates the fixed replayed keyframes before and after Gaussian color refinement; it does not rerun tracking.

**Tech Stack:** Python, PyTorch, existing HI-SLAM2 `ReplayReader`/`GSBackEnd`, existing Gaussian renderer and evaluation utilities.

## Global Constraints

- Use exactly one `--replay-root` for both branches.
- Restore the recorded event RNG state before every replay event.
- Keep the existing mapping iteration count and frame budget unchanged.
- Do not modify tracking or the existing `demo.py` baseline path.
- Use `--seed` only for branch initialization and a shared post-online refinement seed; replay event RNG states are authoritative during online replay.
- Report online-end metrics separately from post-refinement metrics.

### Task 1: Runner contract tests

**Files:**
- Create: `tests/test_full_replay_runner.py`
- Create: `scripts/run_full_replay.py`

Test the pure event-boundary and method-output helpers without importing CUDA backend code.

### Task 2: Fixed-replay runner

**Files:**
- Modify: `scripts/run_full_replay.py`

Implement the CLI and branch execution. Each branch must consume the same verified replay, stop at `online_end_event`, save an online snapshot/audit, evaluate fixed replayed keyframes, run shared-seed color refinement, and write `comparison.json` plus metric JSON files.

### Task 3: Verification

Run the runner unit tests and Python compilation. Confirm `--help` exposes the strict replay options and that no existing source file outside the new runner/test is modified.
