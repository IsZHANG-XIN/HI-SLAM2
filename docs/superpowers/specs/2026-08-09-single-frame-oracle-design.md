# HI-SLAM2 Single-Frame Equal-Budget Oracle Design

## Objective

Build the minimum fair mapping-replay infrastructure required to measure how much one mapping update frame changes online Gaussian-map quality. The first experiment compares every frame in the current GS local window with a deterministic sample of historical mapping keyframes under an identical single-frame optimization budget.

The experiment answers two questions before any learned or hand-designed selector is introduced:

1. Do current-window frames and historical mapping frames have materially different real geometry gains?
2. Does the historical group contain a high-value tail that could justify an online historical-frame selector?

## Scope

The implementation covers:

- causal recording of the tracking-to-GS event stream;
- replay of the same tracking result without running the tracking networks;
- exact online-end GS checkpoints and complete state restoration;
- a single-frame, equal-budget Oracle probe;
- geometry and rendering evaluation on fixed observed-prefix held-out views;
- formal Stage 1A runs on Replica `room0`, `office0`, and `room1`.

The implementation does not cover selector features, selector training, ActiveGAMER-style selection, Top-K policy rollouts, final global refinement comparisons, or all eight Replica scenes.

## Existing HI-SLAM2 Boundary

`Hi2.call_gs()` is the causal interface between tracking and Gaussian mapping. Its current packet contains:

- tracking buffer indices and timestamps;
- estimated poses;
- RGB images;
- normals;
- the dense depth actually consumed by mapping, `1 / video.disps_up`;
- intrinsics;
- optional pose and scale updates.

The raw monocular prior is distinct from the mapping depth and is stored in `video.disps_prior_up`. The recorder preserves both fields under different names. Baseline replay consumes only the mapping depth; the raw prior is auxiliary data for future experiments.

The primary map boundary is `online_end`: the state after the last causal `track()` mapping event and before `Hi2.terminate()`. It excludes terminate-time keyframe insertion, global tracking BA, the final all-keyframe GS call, and `GSBackEnd.color_refinement()`.

## Architecture

### 1. Causal tracking recorder

The recorder intercepts packets immediately before `GSBackEnd.process_track_data()` while the original live GS backend continues to run. It writes an immutable replay artifact with the following layout:

```text
<replay_root>/<scene>/
├── manifest.json
├── frames/
│   └── <timestamp>.pt
├── events/
│   └── <event_id>.pt
├── initialization/
│   └── <timestamp>.pt
└── audit/
    └── live_mapping_steps.jsonl
```

`manifest.json` stores the scene, repository commit, config contents and hash, input paths, image size, seeds, software versions, event count, online-end marker, and SHA-256 checksum of every artifact.

Each frame record stores timestamp, RGB, normal, raw monocular inverse-depth prior as `mono_inv_depth`, the corresponding tracking scale as `mono_depth_scale`, and intrinsics. Stable fields are stored once per timestamp.

Each event stores its strict sequence number, timestamps, estimated poses, per-event mapping depths, optional pose updates, optional scale updates, and the Python, NumPy, Torch CPU, and Torch CUDA RNG states captured immediately before live GS processing. Mapping depth remains event-local because tracking optimization can change it for an existing keyframe.

Original keyframe insertion calls Open3D random point-cloud downsampling, whose complete RNG state cannot be portably captured and restored. Therefore, when a keyframe first creates Gaussians, the live backend records the exact post-downsampling initialization tensors: positions, features, scales, rotations, opacities, keyframe ID, and initialization flag. Replay inserts these recorded tensors directly and does not re-run Open3D point sampling. Every mapping method consequently starts from identical Gaussian births.

The live audit records the current-window frame IDs, historical frame IDs selected by the original backend, optimizer-step count, frame-render count, Gaussian count, and iteration count for every mapping step.

### 2. Mapping replay runner

The replay runner instantiates only the GS backend, verifies all manifest checksums, restores each event's RNG state, feeds events in their original order, and consumes the recorded initialization tensors whenever a new keyframe is inserted. It never imports or executes the tracking frontend, tracking backend, motion filter, depth/normal networks, trajectory filler, or Open3D point sampler.

Original replay is accepted only when:

- event count, timestamp order, accepted-KF set, current windows, optimizer steps, and frame-render counts exactly match the live audit;
- online-end held-out depth error differs from the live run by at most 0.1% relative;
- online-end held-out RGB PSNR differs from the live run by at most 0.05 dB;
- two independent replays of each scene satisfy the same tolerances.

A replay-equivalence failure stops checkpoint and Oracle generation for that scene.

### 3. Complete GS snapshot

At each checkpoint, a snapshot stores all state that can affect later updates:

- Gaussian learnable tensors and structural metadata;
- Gaussian IDs, observation counts, maximum projected radii, gradient accumulators, and denominators;
- Adam parameter groups, moments, and step counters;
- learning-rate state and backend iteration count;
- initialized flag, current window, and all mapping viewpoints;
- camera optimization parameters and exposure parameters;
- projection matrix, intrinsics, and background;
- Python, NumPy, Torch CPU, and Torch CUDA random states.

Restoration creates valid optimizer-to-parameter references rather than copying stale optimizer objects. A deterministic snapshot fingerprint is computed as SHA-256 over canonically ordered CPU tensor bytes and scalar metadata, and is checked before every candidate branch. Restoring and re-saving a snapshot without an update must preserve this fingerprint exactly. Its held-out `E_geo` must differ by no more than `1e-6 m`, and RGB PSNR by no more than `1e-6 dB`.

### 4. Single-frame optimizer entry point

The original mapping update is decomposed so that one low-level operation accepts an explicit ordered list of viewpoints and a number of optimizer steps. It retains the existing mapping RGB-D loss, normal loss, isotropic-scale regularization, optimizer order, densification/pruning schedule, opacity-reset schedule, and gradient-zeroing behavior.

The original online path calls this operation with its unchanged current-window plus historical-frame list. The Oracle path calls it with exactly one viewpoint. This boundary makes the budget auditable without changing baseline behavior.

## Checkpoints and Candidate Sets

For each scene, let `N` be the total number of unique keyframes accepted before `online_end`. Checkpoints are the first completed mapping events at which the number of accepted keyframes reaches `ceil(0.2N)`, `ceil(0.4N)`, `ceil(0.6N)`, and `ceil(0.8N)`.

At checkpoint `t`:

- the current group is the exact `GSBackEnd.current_window` after that event;
- the historical pool is every mapping viewpoint already present but absent from the current window;
- if the historical pool has at most 30 frames, all frames are probed;
- otherwise, timestamps are sorted, divided into 30 equal-count temporal bins, and the center item of each bin is selected.

This sampling is deterministic and does not use GT information or map-quality information.

`window_position` is zero for the newest current-window frame and increases with list position. `frame_age` is the checkpoint event's newest input timestamp minus the candidate timestamp, measured in input-frame indices.

## Held-Out Views and Alignment

Held-out views are selected independently at each checkpoint from observed-prefix input frames whose timestamps are not accepted tracking keyframes. Candidate timestamps, current-window timestamps, and future timestamps are therefore excluded by construction.

The eligible timestamps are sorted, divided into 32 equal-count temporal bins, and the center item of each bin is selected. If fewer than 32 eligible frames exist, all eligible frames are used. A checkpoint requires at least 16 held-out views.

Replica GT poses and GT depths are used only by the offline Oracle evaluator. A single Sim(3) transform from replay-map coordinates to GT coordinates is fitted at each checkpoint from all causal accepted-KF camera centers and their corresponding GT camera centers. The fit requires at least three non-collinear centers and a finite positive scale. The transform is fixed for the checkpoint and cannot be re-estimated after a candidate update.

GT held-out cameras are transformed into replay-map coordinates for rendering. Rendered depths are multiplied by the fixed Sim(3) scale before comparison in metric units.

## Oracle Update Protocol

For every current or sampled historical candidate `f_i`:

1. restore the same checkpoint snapshot `M_t`;
2. verify the pre-update snapshot fingerprint;
3. evaluate and reuse the checkpoint's fixed pre-update metrics;
4. optimize only `f_i` for exactly five iterations;
5. verify exactly five frame renders, five backward passes, and five optimizer steps;
6. evaluate the updated map on the same held-out views and fixed alignment;
7. write the result, destroy the branch state, and restore `M_t` before the next candidate.

Candidate-dependent densification, pruning, and Gaussian-count changes are retained because they are part of the real effect of choosing that frame. All candidates begin at the same global iteration count, so they encounter the same scheduled structural-update positions.

## Quality Metrics

The primary metric is a coverage-aware clipped depth error. For every valid GT-depth pixel `p`, with clip distance `tau = 0.5 m`:

```text
pixel_error(p) = min(abs(d_pred(p) - d_gt(p)), tau)  if d_pred(p) > 1e-6
                 tau                                  otherwise
E_geo(M) = mean(pixel_error over all valid GT pixels and held-out views)
gain_i = E_geo(M_t) - E_geo(M'_t,i)
```

A positive gain means the candidate improved held-out geometry. Missing predictions receive the maximum clipped error, preventing a sparse map from appearing accurate by omitting difficult pixels.

The evaluator also records:

- overlap-only depth MAE in meters;
- overlap-only depth AbsRel;
- valid predicted-depth coverage;
- RGB PSNR and SSIM;
- Gaussian count before and after the update;
- wall-clock update and evaluation times.

GT data never enters the mapping loss, candidate set, snapshot, replay event, or candidate update.

## Budget and Determinism

The primary compute budget is the number of differentiable frame renders participating in backpropagation. Every candidate receives exactly five. Backward-pass count and optimizer-step count must also equal five. Wall-clock time is reported but is not the equality constraint.

Formal tracking recording and replay use seed `0`. Event-level RNG restoration prevents tracking-side random-number consumption from changing mapping choices. Candidate order is canonical: checkpoint percentage, group (`current` before `historical`), then timestamp. A different execution order must reproduce the same per-candidate metrics within the replay-equivalence tolerances.

## Outputs

Each formal scene produces:

```text
<oracle_root>/<scene>/
├── run_manifest.json
├── checkpoints/<percentage>/snapshot.pt
├── checkpoints/<percentage>/alignment.json
├── checkpoints/<percentage>/heldout_frames.json
├── single_frame_gains.csv
├── checkpoint_group_summary.csv
└── plots/
```

`single_frame_gains.csv` contains at least:

```text
scene, checkpoint, frame_id, group, window_position, frame_age,
e_geo_before, e_geo_after, geometry_gain,
depth_mae_before, depth_mae_after, absrel_before, absrel_after,
coverage_before, coverage_after, psnr_before, psnr_after,
ssim_before, ssim_after, gaussians_before, gaussians_after,
frame_renders, backward_passes, optimizer_steps,
update_time_seconds, evaluation_time_seconds
```

`checkpoint_group_summary.csv` reports for current and historical groups:

- candidate count, mean, median, standard deviation, interquartile range, minimum, and maximum gain;
- bootstrap 95% confidence interval for the current-minus-historical median gain, using 10,000 resamples with seed `0`;
- the common-language effect size `P(V_current > V_historical)`, with ties contributing `0.5`;
- the fraction of historical candidates whose gain exceeds the current-group median;
- top-1 and top-2 gains for each group.

Plots include per-checkpoint group distributions, timestamp versus gain, frame age versus gain, current-window position versus gain, and a scene-level summary of group effect sizes.

## Validation and Failure Handling

Automated checks cover:

- event serialization and checksum rejection;
- exact causal event ordering;
- distinction between mapping depth and raw monocular prior;
- exact reuse of recorded keyframe initialization tensors without Open3D resampling;
- original live-versus-replay audit equality;
- snapshot round-trip and optimizer-reference integrity;
- branch isolation and pre-state fingerprint equality;
- exclusion of KFs and future frames from held-out views;
- fixed Sim(3) reuse before and after candidate updates;
- exact single-frame budget counters;
- primary metric behavior for accurate, inaccurate, and missing depth;
- deterministic temporal-bin selection;
- CSV schema and complete candidate coverage.

A smoke run uses `room0`, the 20% checkpoint, two current candidates, and two historical candidates. It must pass all invariants before the formal three-scene run begins. A formal scene is invalid if any candidate has a non-finite loss or metric, a budget mismatch, a failed restore fingerprint, or fewer than 16 valid held-out views.

## Interpretation

Stage 1A does not impose a fixed percentage improvement as a continuation gate. The decision is based on the shape and consistency of the measured distributions:

- consistently larger current gains indicate that recency and newly observed geometry dominate under the existing mapper;
- overlapping distributions with a high-value historical tail support selective historical replay;
- uniformly negligible gains in both groups indicate that five single-frame updates or the chosen checkpoints do not expose useful scheduling headroom;
- gains below the live-versus-replay numerical noise floor are treated as zero.

The next experiment is selected from these observations rather than predetermined: historical-tail evidence motivates conditional historical-frame selection, while dominant current-window gains motivate allocating and selecting within the local window first.
