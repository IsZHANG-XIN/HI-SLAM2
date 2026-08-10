# Task 5 report: configuration, CLI, and strict replay modes

## Scope completed

- Added `Training.history_selection_mode: random` and `Training.cover_marginal: true` defaults.
- Added `demo.py --history-selection-mode {random,rtguide,cover,joint}`.
- Preserved the legacy RTGuide selection, shadow-only, and pool-size flags. The legacy selection flag sets both `rtguide_selection` and the new mode when no explicit mode is supplied; an explicit mode takes precedence.
- Added strict replay mapping: `baseline -> random`, `rtguide -> rtguide`, `cover -> cover`, and `joint -> joint`.
- Strict replay explicitly resets RTGuide shadow/fixed-top-k/current-window settings and enables COVER marginal selection, while retaining per-packet RNG restoration and separate online-end/post-refinement evaluation.
- Added regressions for core replay mode mapping, legacy CLI routing, and explicit-mode precedence.

## Verification

- Red: `/root/miniconda3/envs/hislam2/bin/python -m unittest tests.test_cover_selector.HistoryModeTests tests.test_full_replay_runner -v` failed because `apply_history_selection_args` and `history_mode_for_method` did not exist.
- Green: the same focused command passed (9 tests).
- `/root/miniconda3/envs/hislam2/bin/python -m unittest tests.test_cover_selector tests.test_full_replay_runner -v` passed (25 tests).
- `/root/miniconda3/envs/hislam2/bin/python demo.py --help` lists `--history-selection-mode {random,rtguide,cover,joint}`.
- `/root/miniconda3/envs/hislam2/bin/python scripts/run_full_replay.py --help` lists `--methods {baseline,rtguide,cover,joint}`.
- `python -m py_compile` passed for all modified Python files.
- `git diff --check` passed.

## Scope and concerns

- No tracking, mapping core, or selector definitions were changed.
- The shared worktree has pre-existing unrelated modifications and untracked files; they remain unstaged and uncommitted.

## Review fix

- Wired `args.rtguide_pool_size` into `training["rtguide_history_pool_size"]` in every strict replay branch.
- Added a focused `_run_branch` regression that captures effective training configuration for `rtguide`, `cover`, and `joint`, proving the CLI pool size is applied without changing branch modes.

### Fix verification

- `/root/miniconda3/envs/hislam2/bin/python -m unittest tests.test_cover_selector tests.test_full_replay_runner -v` passed (26 tests).
- `/root/miniconda3/envs/hislam2/bin/python demo.py --help` passed and lists `{random,rtguide,cover,joint}`.
- `/root/miniconda3/envs/hislam2/bin/python scripts/run_full_replay.py --help` passed and lists `{baseline,rtguide,cover,joint}`.
- `/root/miniconda3/envs/hislam2/bin/python -m py_compile scripts/run_full_replay.py tests/test_full_replay_runner.py` passed.
- `git diff --check 40b21f2 -- scripts/run_full_replay.py tests/test_full_replay_runner.py` passed.
