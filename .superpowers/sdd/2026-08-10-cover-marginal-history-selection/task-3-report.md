# Task 3 implementation report

## Scope

Modified only `hislam2/cover_selector.py` and `tests/test_cover_selector.py`
for the Task 3 commit.  `hislam2/rtguide_selector.py` was read only.

## Implementation

- Added `normalize_rtguide_quality()`, reusing `UncertaintySummary` and its
  `effective_valid` mask from `summarize_uncertainty()`.
- The helper returns NaN for unknown entries, clamps valid normalized quality
  to `[0, 1]`, and rejects non-finite or non-positive thresholds.
- Extended `CoverageMapState` with optional cloned map-state quality, valid
  mask, uncertainty summary, and low-uncertainty weight inputs.  These inputs
  are immutable with respect to later marginal `rho` updates.
- Added `joint` scoring: it gathers only candidate Gaussian entries whose
  global indices are joint-valid and computes their mean of normalized quality
  times current COVER novelty.
- Added `num_joint_valid` to frame scores and retained the RT-GuIDE logging
  score as `n_high - lambda_low * n_low` using the existing summary masks.
- Left `rank_history_candidates()` and all RT-GuIDE definitions unchanged.

## Test-first evidence

Added the normalization and joint-quality tests before the production change.
The required focused command then failed because
`normalize_rtguide_quality` could not be imported:

```text
/root/miniconda3/envs/hislam2/bin/python -m unittest tests.test_cover_selector.JointCoverageTests -v
ImportError: cannot import name 'normalize_rtguide_quality'
exit_code=1
```

## Verification

```text
/root/miniconda3/envs/hislam2/bin/python -m unittest tests.test_cover_selector.JointCoverageTests -v
Ran 2 tests in 0.004s
OK

/root/miniconda3/envs/hislam2/bin/python -m unittest tests.test_cover_selector tests.test_rtguide_selector -v
Ran 17 tests in 0.315s
OK

/root/miniconda3/envs/hislam2/bin/python -m py_compile hislam2/cover_selector.py tests/test_cover_selector.py
exit_code=0

git diff --check -- hislam2/cover_selector.py tests/test_cover_selector.py
exit_code=0
```

## Concerns

- The required RT-GuIDE module is an existing untracked workspace file.  It
  was deliberately not staged because Task 3 requires committing only the two
  Task 3 files.
- Backend construction and logging integration are intentionally deferred to
  Task 4; this task supplies its CPU-testable state API only.

---

# Task 3 fix report: round 1

## Review findings resolved

- `CoverageCandidate` now has a backward-compatible optional
  `all_visible_gaussian_indices` field.  `build_local_coverage()` records the
  complete history-frame visible index set before local-reference filtering,
  and `CoverageMapState` clones it with the other map-start state.
- RT-GuIDE logging now counts `summary.high` and `summary.low` using those
  all-visible indices.  COVER novelty and Joint quality continue to use only
  `gaussian_indices`, the locally referenceable subset.  Legacy manually
  constructed candidates with no all-visible field retain the prior fallback
  to their eligible indices.
- `FrameMarginalScore.num_joint_valid` now defaults to zero, preserving every
  Task 2 constructor shape.
- The existing `hislam2/rtguide_selector.py` implementation is included
  unchanged as a tracked prerequisite, so the Task 3 import is present in a
  clean checkout.

## Regression coverage

- Normalization asserts exact `[0.0, 0.5, 1.0]` values for the finite valid
  population and confirms `valid=True` NaN/Inf entries become joint-invalid
  and retain NaN normalized quality.
- Joint scoring verifies those NaN/Inf entries are omitted from the Joint
  denominator.
- Joint selection verifies Top-1, marginal update, rescore, then Top-2 using
  overlapping candidates.
- RT-GuIDE logging verifies a high visible Gaussian without a local reference
  still contributes to the frame-level RT-GuIDE score.
- Constructor compatibility verifies the documented Task 2
  `FrameMarginalScore` arguments still construct successfully.

## Test-first evidence

Before the production fix, the new focused selector tests failed with:

```text
AttributeError: 'CoverageCandidate' object has no attribute
'all_visible_gaussian_indices'
TypeError: FrameMarginalScore.__init__() missing 1 required positional
argument: 'num_joint_valid'
AssertionError: -1.0 != 0.0
```

These respectively reproduced missing full-visible retention, the
backward-incompatible constructor, and filtered RT-GuIDE frame logging.

## Pre-commit verification

```text
/root/miniconda3/envs/hislam2/bin/python -m unittest \
  tests.test_cover_selector tests.test_rtguide_selector -v
Ran 21 tests in 0.309s
OK

/root/miniconda3/envs/hislam2/bin/python -m py_compile \
  hislam2/cover_selector.py hislam2/rtguide_selector.py \
  tests/test_cover_selector.py tests/test_rtguide_selector.py
exit_code=0

git diff --check
exit_code=0
```

## Concern

- Backend integration remains intentionally outside Task 3.  This fix only
  corrects the CPU-testable selector-state API and makes its pre-existing
  RT-GuIDE dependency available in the committed range.

## Clean-checkout verification

The committed fix was exported with `git archive d3fc0c1` to a newly created
temporary directory, rather than importing from the dirty workspace.

```text
/root/miniconda3/envs/hislam2/bin/python -c \
  "import hislam2.rtguide_selector; import hislam2.cover_selector"
exit_code=0

/root/miniconda3/envs/hislam2/bin/python -m unittest \
  tests.test_cover_selector -v
Ran 13 tests in 0.017s
OK
```

`tests/test_rtguide_selector.py` is itself an unrelated untracked workspace
file and is therefore absent from a clean archive.  Its full 8-test suite was
run successfully in the workspace as part of the focused selector verification
above; the clean-checkout command intentionally proves the requested committed
RT-GuIDE import and the committed COVER suite.
