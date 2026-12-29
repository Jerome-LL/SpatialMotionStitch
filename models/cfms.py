"""Cross-frame motion stabilization (Section III-A)."""

import torch
from torch import nn


class CFMS(nn.Module):
    """One GRU update per pair. State belongs to one sequence."""

    def __init__(self):
        super().__init__()
        self.grid_encoder = nn.Sequential(
            nn.Conv2d(10, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.in_proj = nn.Sequential(nn.Linear(56, 96), nn.ReLU())
        self.gru = nn.GRUCell(96, 96)
        self.out = nn.Linear(96, 8)

    def forward(self, offset, grid, state=None):
        # Full offsets / 320 equal the checkpoint's half offsets / 160.
        raw = offset.reshape(1, 8) / 320
        if state is None:
            state = (None, None, raw.new_zeros(1, 96))
        older, previous, hidden = state
        smooth = raw
        if older is not None:
            descriptor = self.grid_encoder(grid.permute(2, 0, 1)[None]).flatten(1)
            prior = previous + (previous - older)
            residual = raw - prior
            features = torch.cat((descriptor, raw, prior, residual), dim=1)
            hidden = self.gru(self.in_proj(features), hidden)
            smooth = prior + self.out(hidden).sigmoid() * residual
        return smooth.view(4, 2) * 320, (previous, smooth, hidden)
