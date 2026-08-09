"""CPU-safe helpers shared by mapping replay and Oracle experiments."""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch


def _cpu_clone(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {key: _cpu_clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_clone(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_clone(item) for item in value)
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_torch_save(value: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


class ReplayRecorder:
    """Write a causal tracking-to-mapping replay artifact."""

    def __init__(self, root: str, manifest: dict[str, Any]):
        self.root = Path(root)
        self.frames_dir = self.root / "frames"
        self.events_dir = self.root / "events"
        self.initialization_dir = self.root / "initialization"
        self.audit_dir = self.root / "audit"
        for directory in (
            self.root,
            self.frames_dir,
            self.events_dir,
            self.initialization_dir,
            self.audit_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        self.manifest = dict(manifest)
        self.manifest.setdefault("format_version", 1)
        self.manifest.setdefault("files", {})
        self.manifest.setdefault("event_count", 0)
        self._closed = False
        self._write_manifest()

    def _relative(self, path: Path) -> str:
        return str(path.relative_to(self.root))

    def _track_file(self, path: Path) -> None:
        self.manifest["files"][self._relative(path)] = _sha256(path)

    def _write_manifest(self) -> None:
        temporary = self.root / "manifest.json.tmp"
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(self.manifest, handle, indent=2, sort_keys=True)
        os.replace(temporary, self.root / "manifest.json")

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("replay recorder is already closed")

    def record_packet(self, packet: dict[str, Any], rng_state: dict[str, Any] | None = None) -> int:
        self._ensure_open()
        event_id = int(self.manifest["event_count"])
        timestamps = packet["tstamp"].reshape(-1).detach().cpu()
        stable_fields = {
            "images": packet["images"],
            "normals": packet["normals"],
            "mono_inv_depth": packet.get("mono_depth_priors"),
            "mono_depth_scale": packet.get("mono_depth_scales"),
            "intrinsics": packet["intrinsics"],
        }
        frame_timestamps: list[int] = []
        for index, timestamp_value in enumerate(timestamps.tolist()):
            timestamp = int(round(float(timestamp_value)))
            frame_timestamps.append(timestamp)
            frame_path = self.frames_dir / f"frame_{timestamp:08d}.pt"
            if not frame_path.exists():
                frame = {
                    "timestamp": timestamp,
                    **{
                        name: _cpu_clone(value[index]) if value is not None else None
                        for name, value in stable_fields.items()
                    },
                }
                _atomic_torch_save(frame, frame_path)
                self._track_file(frame_path)

        event = {
            "event_id": event_id,
            "viz_idx": _cpu_clone(packet["viz_idx"]),
            "tstamp": _cpu_clone(packet["tstamp"]),
            "frame_timestamps": frame_timestamps,
            "poses": _cpu_clone(packet["poses"]),
            "mapping_depths": _cpu_clone(packet["depths"]),
            "pose_updates": _cpu_clone(packet.get("pose_updates")),
            "scale_updates": _cpu_clone(packet.get("scale_updates")),
            "rng_state": _cpu_clone(rng_state if rng_state is not None else capture_rng_state()),
        }
        event_path = self.events_dir / f"event_{event_id:06d}.pt"
        _atomic_torch_save(event, event_path)
        self._track_file(event_path)
        self.manifest["event_count"] = event_id + 1
        self._write_manifest()
        return event_id

    def record_initialization(self, timestamp: int, tensors: dict[str, Any]) -> None:
        self._ensure_open()
        path = self.initialization_dir / f"init_{int(timestamp):08d}.pt"
        _atomic_torch_save(_cpu_clone(tensors), path)
        self._track_file(path)
        self._write_manifest()

    def record_audit(self, event_id: int, audit: dict[str, Any]) -> None:
        self._ensure_open()
        path = self.audit_dir / "live_mapping_steps.jsonl"
        record = {"event_id": int(event_id), **_cpu_clone(audit)}
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        self._track_file(path)
        self._write_manifest()

    def mark_online_end(self, event_id: int | None = None) -> None:
        self._ensure_open()
        self.manifest["online_end_event"] = (
            self.manifest["event_count"] - 1 if event_id is None else int(event_id)
        )
        self._write_manifest()

    def close(self) -> None:
        if not self._closed:
            self._write_manifest()
            self._closed = True


class ReplayReader:
    """Read and checksum-validate a replay artifact."""

    def __init__(self, root: str):
        self.root = Path(root)
        manifest_path = self.root / "manifest.json"
        if not manifest_path.exists():
            raise ValueError(f"missing replay manifest: {manifest_path}")
        with manifest_path.open("r", encoding="utf-8") as handle:
            self.manifest = json.load(handle)
        self._verify_files()

    def _verify_files(self) -> None:
        for relative, expected in self.manifest.get("files", {}).items():
            path = self.root / relative
            if not path.exists():
                raise ValueError(f"missing replay artifact: {relative}")
            actual = _sha256(path)
            if actual != expected:
                raise ValueError(f"replay checksum mismatch: {relative}")

    def _load(self, path: Path) -> Any:
        return torch.load(path, map_location="cpu")

    def load_initialization(self, timestamp: int) -> dict[str, Any]:
        path = self.root / "initialization" / f"init_{int(timestamp):08d}.pt"
        if not path.exists():
            raise KeyError(f"missing initialization for timestamp {timestamp}")
        return self._load(path)

    def _load_frame(self, timestamp: int) -> dict[str, Any]:
        path = self.root / "frames" / f"frame_{int(timestamp):08d}.pt"
        if not path.exists():
            raise KeyError(f"missing frame {timestamp}")
        return self._load(path)

    def iter_event_records(self):
        """Yield compact raw event records without expanding frame tensors."""

        event_count = int(self.manifest.get("event_count", 0))
        for event_id in range(event_count):
            path = self.root / "events" / f"event_{event_id:06d}.pt"
            yield self._load(path)

    def load_audit(self) -> list[dict[str, Any]]:
        path = self.root / "audit" / "live_mapping_steps.jsonl"
        if not path.exists():
            return []
        with path.open("r", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    def iter_events(self):
        event_count = int(self.manifest.get("event_count", 0))
        for event_id in range(event_count):
            path = self.root / "events" / f"event_{event_id:06d}.pt"
            event = self._load(path)
            frames = [self._load_frame(timestamp) for timestamp in event["frame_timestamps"]]
            packet = {
                "event_id": event["event_id"],
                "viz_idx": event["viz_idx"],
                "tstamp": event["tstamp"],
                "poses": event["poses"],
                "depths": event["mapping_depths"],
                "pose_updates": event["pose_updates"],
                "scale_updates": event["scale_updates"],
                "rng_state": event["rng_state"],
            }
            for field in ("images", "normals", "mono_inv_depth", "mono_depth_scale", "intrinsics"):
                values = [frame[field] for frame in frames]
                packet[field if field != "mono_inv_depth" else "mono_depth_priors"] = (
                    None if values[0] is None else torch.stack(values)
                )
            packet["mono_depth_scales"] = packet.pop("mono_depth_scale")
            yield packet


__all__ = [
    "capture_rng_state",
    "restore_rng_state",
    "select_temporal_bin_centers",
    "canonical_state_fingerprint",
    "ReplayRecorder",
    "ReplayReader",
]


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


def mapping_iteration_budget(view_count: int, iterations: int) -> dict[str, int]:
    """Return auditable render/backward/optimizer counts for a mapping batch."""

    if view_count < 0 or iterations < 0:
        raise ValueError("view_count and iterations must be non-negative")
    if view_count == 0 or iterations == 0:
        return {"frame_renders": 0, "backward_passes": 0, "optimizer_steps": 0}
    return {
        "frame_renders": int(view_count * iterations),
        "backward_passes": int(iterations),
        "optimizer_steps": int(iterations),
    }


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
    "mapping_iteration_budget",
    "canonical_state_fingerprint",
]
