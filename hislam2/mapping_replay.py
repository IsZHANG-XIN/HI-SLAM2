"""CPU-safe helpers shared by mapping replay and Oracle experiments."""

from __future__ import annotations

import hashlib
import random
from typing import Any, Sequence

import numpy as np
import torch


def capture_rng_state() -> dict[str, Any]:
    """Capture process RNG state in a torch-serializable dictionary."""

    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().clone(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = [item.clone() for item in torch.cuda.get_rng_state_all()]
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    """Restore a state produced by :func:`capture_rng_state`."""

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def select_temporal_bin_centers(values: Sequence[int], count: int) -> list[int]:
    """Select deterministic lower-centre representatives from sorted bins.

    When there are fewer values than requested bins, every value is returned.
    The lower centre makes even-sized bins deterministic and keeps the first
    example in the small smoke cases easy to audit.
    """

    items = list(values)
    if count <= 0 or not items:
        return []
    if len(items) <= count:
        return items

    selected: list[int] = []
    edges = np.linspace(0, len(items), count + 1, dtype=int)
    for start, end in zip(edges[:-1], edges[1:]):
        if end <= start:
            continue
        selected.append(items[start + (end - start - 1) // 2])
    return selected


def _update_fingerprint(hasher: "hashlib._Hash", value: Any) -> None:
    if value is None:
        hasher.update(b"none;")
        return
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        _update_fingerprint(hasher, ("torch", str(tensor.dtype), tuple(tensor.shape)))
        hasher.update(tensor.numpy().tobytes(order="C"))
        return
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        _update_fingerprint(hasher, ("numpy", str(array.dtype), tuple(array.shape)))
        hasher.update(array.tobytes(order="C"))
        return
    if isinstance(value, dict):
        hasher.update(b"dict{")
        for key in sorted(value, key=lambda item: str(item)):
            _update_fingerprint(hasher, str(key))
            _update_fingerprint(hasher, value[key])
        hasher.update(b"};")
        return
    if isinstance(value, (list, tuple)):
        hasher.update(b"list[")
        for item in value:
            _update_fingerprint(hasher, item)
        hasher.update(b"];" )
        return
    if isinstance(value, (str, bytes, int, float, bool)):
        hasher.update(type(value).__name__.encode("utf-8"))
        hasher.update(repr(value).encode("utf-8"))
        hasher.update(b";")
        return
    raise TypeError(f"Unsupported fingerprint value: {type(value)!r}")


def canonical_state_fingerprint(state: dict[str, Any]) -> str:
    """Return a stable SHA-256 fingerprint for nested state containers."""

    hasher = hashlib.sha256()
    _update_fingerprint(hasher, state)
    return hasher.hexdigest()


__all__ = [
    "capture_rng_state",
    "restore_rng_state",
    "select_temporal_bin_centers",
    "canonical_state_fingerprint",
]
