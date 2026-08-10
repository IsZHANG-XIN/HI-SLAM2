# COVER-Marginal Historical Frame Selection Design

## Objective

Add four history-frame selection modes to HI-SLAM2 while leaving tracking,
the current local window, mapping losses, optimizer behavior, and Gaussian
densification/pruning unchanged:

- `random`: original HI-SLAM2 random history selection;
- `rtguide`: the existing RT-GuIDE Top-pool sampler;
- `cover`: exact directional COVER-Marginal greedy selection;
- `joint`: per-Gaussian normalized RT-GuIDE uncertainty multiplied by
  directional COVER novelty.

Each normal mapping iteration continues to optimize the current local window
plus two historical frames. When fewer than two historical viewpoints exist,
all new selector paths use the original baseline shortage result rather than
inventing an additional frame.

## Existing RT-GuIDE Path

`GSBackEnd.process_track_data()` calls `map(current_window, iters=10)`.
The existing RT-GuIDE path calls `_select_rtguide_history()` once per map,
ranks all history candidates with `rank_history_candidates()`, retains the
configured Top pool, and calls `sample_paired_history()` once per mapping
iteration. The existing uncertainty state is measured only around
`gaussians.optimizer.step()` and is published at the end of the map for use
by the next mapping event.

The `rtguide` mode must retain this definition, ranking cadence, pool sampler,
fallback behavior, and random-number consumption.

## COVER Map Cache

At the start of each `map()` call, `cover` and `joint` capture the current
Gaussian centers and project them into every local and historical camera.
Projection uses the same pinhole test as the existing RT-GuIDE selector:
positive camera-space depth and pixel coordinates inside the image bounds.
No RGB/depth rendering is performed for scoring.

Viewing direction is represented as the normalized vector from the Gaussian
center to the camera center. Reversing every direction produces the same
pairwise dot products, but this convention matches common 3DGS usage.

The cache is sparse per frame. It stores visible Gaussian indices and their
view directions rather than a dense `[frames, gaussians, 3]` tensor. Local
frames are converted to a temporary dense lookup because the local window is
small. Each history candidate stores:

- all visible count;
- Gaussian indices that also have at least one local reference direction;
- directions for those eligible indices;
- current maximum directional similarity `rho`;
- ignored visible count without a local reference direction.

Projection is vectorized over Gaussians and chunked over cameras. Python loops
may operate over frames or frame chunks, never individual Gaussians.

## Exact Marginal State

For each eligible Gaussian in candidate frame `F`, initialize:

```text
rho[F,g] = max over local l seeing g dot(d[l,g], d[F,g])
novelty[F,g] = (1 - rho[F,g]) / 2
cover_score[F] = mean over eligible g novelty[F,g]
```

Gaussians with no local reference direction are excluded from both numerator
and denominator and are reported in logs.

Every mapping iteration performs sequential greedy selection:

1. score every candidate using the current `rho` and select `F1`;
2. update every candidate's `rho` with directions supplied by `F1`;
3. rescore and select a different `F2` when at least two candidates exist;
4. update `rho` with `F2`;
5. optimize `current_window + [F1, F2]` for one mapping iteration.

The updated `rho` persists across all iterations in that `map()` call. There
is no permanent cross-iteration blacklist: marginal coverage naturally
suppresses reuse, while still allowing it after coverage saturation. Ties are
resolved deterministically by frame ID.

The cache is bound to the immutable map-start Gaussian snapshot. If
densification or pruning changes the live map during `map_views()`, the cache
is not resized or indexed against the live map. A new cache is built at the
next mapping event. This satisfies map-level projection cadence and prevents
Gaussian-index misalignment.

## Joint Quality

Joint mode reuses `summarize_uncertainty()` and the existing effective-valid,
high, mid, low, `T_low`, and `T_high` definitions. For valid Gaussians:

```text
q_norm[g] = clamp(
    (uncertainty[g] - T_low) / (T_high - T_low + eps),
    0,
    1
)
joint_score[F] = mean over eligible valid g (
    q_norm[g] * novelty[F,g]
)
```

Unknown or non-finite uncertainty values do not enter the joint mean. The
quality weights remain fixed for one map while directional novelty changes
after every greedy choice. If uncertainty is unavailable, insufficient,
constant, mismatched, or non-finite, Joint falls back to the original random
pair. It does not silently become COVER-only.

## Routing and Fairness

`Training.history_selection_mode` is the canonical mode and accepts
`random`, `rtguide`, `cover`, or `joint`. `Training.cover_marginal` defaults
to `true`; the first implementation validates that it is true for `cover` and
`joint` because static COVER is outside this feature.

For backward compatibility, legacy `rtguide_selection: true` with mode left
at `random` resolves to `rtguide`. New launchers set both fields explicitly.

The random branch remains the existing sampler and does no selector scoring.
The RT-GuIDE branch remains the existing ranking and paired-pool sampling
path. COVER and Joint consume one original baseline sampling draw per
iteration before deterministic greedy selection; this baseline pair is logged
and used directly on fallback. Selector scoring therefore does not shift the
PyTorch RNG stream relative to the random baseline.

All paths call unchanged `map_views()` once per outer mapping iteration with
the unchanged local window and selected history list. Existing audit counters
verify equal render, backward, and optimizer-step budgets.

## Logging

`history_selection_iterations.csv` stores one row per mapping iteration:

- map event, mode, iteration;
- baseline and actual selected frame IDs;
- selected-time COVER, RT-GuIDE, Joint, and mean-novelty values;
- visible, local-referenced, joint-valid, and ignored Gaussian counts;
- fallback reason.

Inactive or unavailable scores are `NaN` with an explicit validity column so
random and RT-GuIDE do not pay hidden COVER scoring cost.

`history_selection_maps.csv` stores one row per map:

- candidate and local counts;
- requested and completed iterations;
- selected slots, unique history frames, and reuse count;
- projection/build, marginal-selection, and total scoring time;
- fallback count.

Existing RT-GuIDE CSV files remain available and unchanged in RT-GuIDE mode.

## Files

- Create `hislam2/cover_selector.py` for projection, cache construction,
  uncertainty normalization, marginal scoring, and greedy pair selection.
- Modify `hislam2/gs_backend.py` for mode routing, state lifetime, RNG-paired
  fallback, audit fields, and generic logging.
- Modify `config/replica_config.yaml`, `hislam2/hi2.py`, and `demo.py` for
  configuration and CLI routing.
- Modify `scripts/run_full_replay.py` for four-branch strict replay.
- Create `tests/test_cover_selector.py` and extend relevant routing/replay
  tests without requiring CUDA for pure selector tests.
