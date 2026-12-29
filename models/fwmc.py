"""Frame-wise motion compensation and rendering (Section III-B)."""

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import resnet18

from utils.geometry import H, W, coordinates, homographies, warp


def correlations(features):
    """Compute the two 7 x 7 local correlation volumes in the same batch."""
    x = F.normalize(features, dim=1)
    other = F.pad(x.flip(0), (3, 3, 3, 3))
    h, w = x.shape[-2:]
    values = [(x * other[:, :, y:y+h, i:i+w]).sum(1)
              for y in range(7) for i in range(7)]
    return torch.stack(values, dim=1).reshape(1, 98, h, w)


class ResidualFlowStage(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv2d(103, 96, 3, padding=1, bias=False), nn.ReLU(),
            nn.Conv2d(96, 64, 3, padding=1, bias=False), nn.ReLU(),
            nn.Conv2d(64, 32, 3, padding=1, bias=False), nn.ReLU(),
        )
        self.delta_head = nn.Conv2d(32, 2, 3, padding=1)
        self.conf_ref_head = nn.Conv2d(32, 1, 3, padding=1)
        self.conf_tgt_head = nn.Conv2d(32, 1, 3, padding=1)

    def forward(self, aligned, masks):
        overlap = masks[:1] * masks[1:]
        band = F.max_pool2d(overlap, 5, stride=1, padding=2) - overlap
        prior = (overlap + 0.35 * band).clamp(0, 1)
        diff = (aligned[:1] - aligned[1:]).abs().mean(1, keepdim=True)
        # Convert Eq. (4) to the channel-average scale used by the weights.
        cost = correlations(aligned) / aligned.shape[1]
        cues = (cost, diff, overlap, band, masks[:1], masks[1:])
        hidden = self.trunk(torch.cat(cues, dim=1))
        delta = 7 * self.delta_head(hidden).tanh()
        a = self.conf_ref_head(hidden).sigmoid()
        b = self.conf_tgt_head(hidden).sigmoid()
        return 0.5 * prior * delta * torch.cat((-a, b), dim=0)


class FWMC(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_extractor_stage1 = nn.Sequential(*list(resnet18(weights=None).children())[:6])
        self.residual_flow_stage = ResidualFlowStage()
        features = coordinates(torch.arange(0, W, 8), torch.arange(0, H, 8))
        canvas = coordinates(torch.arange(-448, 800), torch.arange(-128, 512))
        self.register_buffer("points", features.expand(2, -1, -1, -1), persistent=False)
        self.register_buffer("canvas", canvas, persistent=False)

    def forward(self, images, offset):
        matrices = homographies(offset)
        features = self.feature_extractor_stage1(images / 127.5 - 1)
        aligned, masks = warp(features, matrices, self.points, stride=8)
        flow = self.residual_flow_stage(aligned, masks)
        flow = 8 * F.interpolate(flow, (H, W), mode="bilinear", align_corners=True)
        # Extend the residual by zero outside the model's image plane.
        flow = F.pad(flow, (448, 320, 128, 152))
        points = self.canvas + flow.permute(0, 2, 3, 1)
        colors, masks = warp(images, matrices, points)
        return (colors * masks).sum(0) / (masks.sum(0) + 1e-6)  # Eq. (7)
