"""Cross-frame motion stabilization (Section III-A)."""

import cv2
import numpy as np
import torch
from torch import nn

SIZE = (480, 360)
W, H = SIZE
CORNERS = np.float32([[0, 0], [W, 0], [0, H], [W, H]])


def match_grid(a, b, matrix, inliers):
    """Aggregate ten statistics in each of the 6 x 8 source cells."""
    disp = b - a
    error = b - cv2.perspectiveTransform(a[None], matrix)[0]
    scale = np.float32(SIZE)
    cell = (a / scale * [8, 6]).astype(int)
    ids = cell[:, 1] * 8 + cell[:, 0]
    grid = np.zeros((48, 10), np.float32)
    for i in np.unique(ids):
        keep = ids == i
        d, e = disp[keep], error[keep]
        grid[i] = [
            min(len(d) / 32, 1),
            *(d / scale).mean(0), *(d / scale).std(0),
            *(e / scale).mean(0), np.linalg.norm(e, axis=1).mean() / W,
            inliers[keep].mean(), np.linalg.norm(d, axis=1).mean() / W,
        ]
    return grid.reshape(6, 8, 10)


class Matcher:
    def __init__(self):
        self.orb = cv2.ORB_create(nfeatures=1500)
        self.dense_orb = cv2.ORB_create(nfeatures=6000, fastThreshold=7)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.previous = np.zeros_like(CORNERS)

    def estimate(self, left, right, detector, ratio):
        (ka, da), (kb, db) = [
            detector.detectAndCompute(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None)
            for im in (left, right)
        ]
        if da is None or db is None or min(len(da), len(db)) < 16:
            return None
        pairs = self.matcher.knnMatch(da, db, k=2)
        good = [m for m, n in pairs if m.distance < ratio * n.distance]
        if len(good) < 16:
            return None
        a = np.float32([ka[m.queryIdx].pt for m in good])
        b = np.float32([kb[m.trainIdx].pt for m in good])
        matrix, mask = cv2.findHomography(
            a, b, cv2.USAC_MAGSAC, 3.0, maxIters=10000, confidence=0.999
        )
        if matrix is None or mask is None or mask.sum() < 10 or mask.mean() < 0.08:
            return None
        projected = cv2.perspectiveTransform(CORNERS[None], matrix)[0]
        offset = projected - CORNERS
        if not np.isfinite(offset).all() or np.linalg.norm(offset, axis=1).max() > 1000:
            return None
        quad = projected[[0, 1, 3, 2]]
        area = cv2.contourArea(quad, oriented=True)
        if not cv2.isContourConvex(quad) or not 0.25 * W * H < area < 4 * W * H:
            return None
        return offset, match_grid(a, b, matrix, mask.ravel())

    def __call__(self, left, right):
        observation = self.estimate(left, right, self.orb, 0.85)
        if observation is None:
            # Retry weak or degenerate matches on the same pair only.
            observation = self.estimate(left, right, self.dense_orb, 0.75)
        if observation is None:
            # Hold the last measurement, or identity before the first valid pair.
            return self.previous, np.zeros((6, 8, 10), np.float32)
        self.previous, grid = observation
        return self.previous, grid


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
