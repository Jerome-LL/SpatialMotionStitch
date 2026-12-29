"""Stitch synchronized BGR image pairs in chronological order."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from models.cfms import CFMS
from models.fwmc import FWMC
from utils.geometry import SIZE
from utils.matching import Matcher


def load(module, path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    weights = checkpoint.get("model", checkpoint)
    # Older checkpoints also contain unused homography regression heads.
    needed = {k: weights[k] for k in module.state_dict() if k in weights}
    module.load_state_dict(needed, strict=True)
    return module.to(device).eval()


class Stitcher:
    def __init__(self, cfms, fwmc, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.cfms = load(CFMS(), cfms, self.device)
        self.fwmc = load(FWMC(), fwmc, self.device)
        self.reset()

    def reset(self):
        self.matcher = Matcher()
        self.state = None

    @torch.inference_mode()
    def step(self, left, right):
        images = np.stack([cv2.resize(im, SIZE) for im in (left, right)])
        raw, grid = self.matcher(*images)
        offset, self.state = self.cfms(
            torch.as_tensor(raw, device=self.device),
            torch.as_tensor(grid, device=self.device),
            self.state,
        )
        pair = torch.as_tensor(images, dtype=torch.float32, device=self.device)
        frame = self.fwmc(pair.permute(0, 3, 1, 2), offset)
        return frame.permute(1, 2, 0).round().clamp(0, 255).byte().cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path, help="Folder containing video1/ and video2/")
    parser.add_argument("output", type=Path, help="New folder for stitched PNG frames")
    parser.add_argument("--cfms", type=Path, required=True)
    parser.add_argument("--fwmc", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    args = parser.parse_args()
    views = [args.sequence / name for name in ("video1", "video2")]
    names = [{p.name for p in v.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}}
             for v in views]
    if not names[0] or names[0] != names[1]:
        parser.error("Both views must contain the same nonempty set of frame filenames.")
    if len({Path(n).stem for n in names[0]}) != len(names[0]):
        parser.error("Frame stems must be unique.")
    for path in (args.cfms, args.fwmc):
        if not path.is_file():
            parser.error(f"Provide your own checkpoint. File missing at {path}")
    stitcher = Stitcher(args.cfms, args.fwmc, args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    for name in sorted(names[0]):
        pair = [cv2.imread(str(view / name)) for view in views]
        if any(im is None for im in pair):
            raise ValueError(f"Cannot decode pair {name}")
        frame = stitcher.step(*pair)
        if not cv2.imwrite(str(args.output / (Path(name).stem + ".png")), frame):
            raise OSError(f"Cannot write output for {name}")
    print(f"Wrote {len(names[0])} frames to {args.output}")


if __name__ == "__main__":
    main()
