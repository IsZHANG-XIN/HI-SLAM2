"""Sparse Gaussian projection and local-reference coverage for COVER."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass
class FrameProjection:
    frame_id: int
    gaussian_indices: Tensor
    directions: Tensor
    num_gaussians: int


@dataclass
class CoverageCandidate:
    frame_id: int
    gaussian_indices: Tensor
    directions: Tensor
    rho: Tensor
    num_visible: int
    num_without_local_reference: int


def project_gaussian_centers(
    xyz: Tensor, viewpoint: object, frame_id: int
) -> FrameProjection:
    """Project Gaussian centers and retain only strictly visible centers."""

    R = torch.as_tensor(viewpoint.R, device=xyz.device, dtype=xyz.dtype)
    T = torch.as_tensor(viewpoint.T, device=xyz.device, dtype=xyz.dtype)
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

    camera_center = torch.as_tensor(
        viewpoint.camera_center, device=xyz.device, dtype=xyz.dtype
    )
    directions = F.normalize(camera_center - xyz[visible], dim=1, eps=1e-12)
    return FrameProjection(
        frame_id=int(frame_id),
        gaussian_indices=torch.nonzero(visible, as_tuple=False).flatten(),
        directions=directions,
        num_gaussians=int(xyz.shape[0]),
    )


def compute_view_directions(
    xyz: Tensor, viewpoints: Mapping[int, object], frame_ids: Sequence[int]
) -> dict[int, FrameProjection]:
    """Build sparse projections for the requested frames."""

    return {
        int(frame_id): project_gaussian_centers(xyz, viewpoints[frame_id], frame_id)
        for frame_id in frame_ids
    }


def build_local_coverage(
    num_gaussians: int,
    local: Sequence[FrameProjection],
    history: Sequence[FrameProjection],
) -> list[CoverageCandidate]:
    """Initialize local references and score each history frame's coverage."""

    if local:
        reference = local[0].directions
    elif history:
        reference = history[0].directions
    else:
        return []

    device = reference.device
    dtype = reference.dtype
    local_directions = torch.zeros(
        (int(num_gaussians), len(local), 3), device=device, dtype=dtype
    )
    local_reference = torch.zeros(
        (int(num_gaussians), len(local)), device=device, dtype=torch.bool
    )
    for local_slot, projection in enumerate(local):
        indices = projection.gaussian_indices.to(device=device, dtype=torch.long)
        local_directions[indices, local_slot] = projection.directions.to(
            device=device, dtype=dtype
        )
        local_reference[indices, local_slot] = True

    candidates = []
    for projection in history:
        indices = projection.gaussian_indices.to(device=device, dtype=torch.long)
        directions = projection.directions.to(device=device, dtype=dtype)
        has_reference = local_reference[indices].any(dim=1)
        selected_indices = indices[has_reference]
        selected_directions = directions[has_reference]
        num_visible = int(indices.numel())
        num_without_reference = int((~has_reference).sum().item())

        if selected_indices.numel():
            local_dirs = local_directions[selected_indices]
            local_mask = local_reference[selected_indices]
            dots = torch.einsum("mi,mli->ml", selected_directions, local_dirs)
            rho = torch.where(local_mask, dots, torch.full_like(dots, -torch.inf)).max(
                dim=1
            ).values
        else:
            rho = torch.empty((0,), device=device, dtype=dtype)

        candidates.append(
            CoverageCandidate(
                frame_id=int(projection.frame_id),
                gaussian_indices=selected_indices,
                directions=selected_directions,
                rho=rho,
                num_visible=num_visible,
                num_without_local_reference=num_without_reference,
            )
        )
    return candidates
