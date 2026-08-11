"""Pure policy, slot-allocation, and schedule helpers for Stage 1B."""

from __future__ import annotations

import random
from typing import Any, Iterable


def _checkpoint_rows(rows: Iterable[dict[str, Any]], checkpoint: int) -> list[dict[str, Any]]:
    return [row for row in rows if int(row["checkpoint"]) == int(checkpoint)]


def _frame_ids(rows: Iterable[dict[str, Any]]) -> list[int]:
    return sorted({int(row["frame_id"]) for row in rows})


def _sample(ids: list[int], count: int, rng: random.Random) -> list[int]:
    if count <= 0:
        return []
    if len(ids) < count:
        raise ValueError(f"cannot select {count} frames from pool of {len(ids)}")
    return sorted(rng.sample(ids, count))


def select_policy_frame_ids(
    rows: Iterable[dict[str, Any]],
    checkpoint: int,
    method: str,
    k: int,
    seed: int = 0,
) -> list[int]:
    """Select a deterministic candidate set from Stage 1A rows.

    ``oracle_topk`` uses the measured single-frame ranking. Other policies use
    a local seeded sampler, so policy selection does not consume the backend's
    mapping RNG state.
    """

    if k <= 0:
        raise ValueError("k must be positive")
    checkpoint_rows = _checkpoint_rows(rows, checkpoint)
    if not checkpoint_rows:
        raise ValueError(f"no Stage 1A rows for checkpoint {checkpoint}")
    rng = random.Random(int(seed))
    current = _frame_ids(row for row in checkpoint_rows if row["group"] == "current")
    historical = _frame_ids(row for row in checkpoint_rows if row["group"] == "historical")
    all_ids = sorted(set(current) | set(historical))

    if method == "oracle_topk":
        ranked = sorted(
            checkpoint_rows,
            key=lambda row: (-float(row["geometry_gain"]), int(row["frame_id"])),
        )
        selected = [int(row["frame_id"]) for row in ranked[:k]]
        if len(selected) != k:
            raise ValueError(f"cannot select {k} Oracle frames from {len(selected)} rows")
        return selected
    if method in {"random_k", "random3"}:
        return _sample(all_ids, k, rng)
    if method in {"current", "current3", "current_only", "current_only_k"}:
        return _sample(current, k, rng)
    if method in {"historical", "historical3", "historical_only", "historical_only_k"}:
        return _sample(historical, k, rng)
    if method in {"mixed", "mixed_k", "mixed3"}:
        current_count = max(1, int(round(k / 3.0)))
        current_count = min(current_count, k - 1) if k > 1 else 1
        historical_count = k - current_count
        return sorted(_sample(current, current_count, rng) + _sample(historical, historical_count, rng))
    raise ValueError(f"unknown selection policy: {method}")


def round_robin_slots(frame_ids: Iterable[int], slot_count: int) -> list[int]:
    """Repeat an ordered selected set until exactly ``slot_count`` slots exist."""

    ids = [int(item) for item in frame_ids]
    if not ids:
        raise ValueError("at least one frame is required for slot allocation")
    if slot_count <= 0:
        raise ValueError("slot_count must be positive")
    return [ids[index % len(ids)] for index in range(int(slot_count))]


def mapping_budget_for_slots(slot_count: int, optimizer_steps: int) -> dict[str, int]:
    """Return auditable render/backward/optimizer counts for a schedule."""

    if slot_count <= 0 or optimizer_steps <= 0:
        raise ValueError("slot_count and optimizer_steps must be positive")
    return {
        "frame_renders": int(slot_count) * int(optimizer_steps),
        "backward_passes": int(optimizer_steps),
        "optimizer_steps": int(optimizer_steps),
    }


def opacity_reset_steps(
    iteration_before: int,
    optimizer_steps: int,
    reset_interval: int = 501,
) -> list[int]:
    """Return mapping iterations that trigger the backend opacity reset."""

    if optimizer_steps < 0 or reset_interval <= 0:
        raise ValueError("optimizer_steps must be non-negative and reset_interval positive")
    return [
        iteration
        for iteration in range(int(iteration_before) + 1, int(iteration_before) + int(optimizer_steps) + 1)
        if iteration % int(reset_interval) == 0
    ]


def is_opacity_reset_sensitive(
    iteration_before: int,
    optimizer_steps: int,
    reset_interval: int = 501,
) -> bool:
    return bool(opacity_reset_steps(iteration_before, optimizer_steps, reset_interval))
