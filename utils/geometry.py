"""Image coordinates, four-point homographies and backward sampling."""

import numpy as np
import torch
import torch.nn.functional as F

SIZE = (480, 360)
W, H = SIZE
CORNERS = np.float32([[0, 0], [W, 0], [0, H], [W, H]])


def homographies(offset):
    """Solve both four-point systems from the middle plane to the inputs, Eq. (3)."""
    dtype = offset.dtype
    offset = offset.double()
    corners = offset.new_tensor(CORNERS)
    mid = corners + 0.5 * offset
    targets = torch.stack((corners, corners + offset))
    xy1 = torch.cat((mid, mid.new_ones(4, 1)), dim=1)
    zeros = torch.zeros_like(xy1)
    rows = torch.cat((xy1, zeros, zeros, xy1), dim=1).reshape(8, 6)
    cross = (targets[..., None] * mid[:, None, :]).reshape(2, 8, 2)
    system = torch.cat((rows.expand(2, -1, -1), -cross), dim=2)
    h = torch.linalg.solve(system, targets.reshape(2, 8, 1)).squeeze(-1)
    return torch.cat((h, h.new_ones(2, 1)), dim=1).view(2, 3, 3).to(dtype)


def warp(pair, matrices, points, stride=1):
    """Project output pixels and sample both views with their validity masks."""
    xy1 = torch.cat((points, torch.ones_like(points[..., :1])), dim=-1)
    src = xy1.flatten(1, 2) @ matrices.transpose(1, 2)
    z = src[..., 2:]
    xy = src[..., :2] / torch.where(z.abs() > 1e-6, z, 1.0)
    height, width = pair.shape[-2:]
    extent = pair.new_tensor([width - 1, height - 1]) * stride
    grid = torch.where(z.abs() > 1e-6, xy * (2 / extent) - 1, 2.0)
    packed = torch.cat((pair, torch.ones_like(pair[:, :1])), dim=1)
    sampled = F.grid_sample(packed, grid.reshape(*points.shape), align_corners=True)
    return sampled[:, :-1], sampled[:, -1:]


def coordinates(x, y):
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((xx, yy), dim=-1).float().unsqueeze(0)
