<h1 align="center">Learning Spatial Motion Alone for Stable and Efficient Unsupervised Online Video Stitching</h1>

<p align="center">
  <a href="#framework">Framework</a> ·
  <a href="#visual-comparison">Visual comparison</a> ·
  <a href="#inference">Inference</a> ·
  <a href="#streaming">Streaming</a>
</p>

**SpatialMotionStitch** stitches two synchronized video streams into a panorama, one frame pair at a time. It stabilizes the motion of four image corners across frames and corrects local parallax within each pair. This keeps the temporal state small and avoids estimating dense optical flow between consecutive frames.

> **Inference only.** This repository contains the model definitions and online inference code. Training scripts and pretrained weights are not included. Running the model requires compatible CFMS and FWMC checkpoints.

## Framework

[![Two synchronized views pass through feature matching, four-corner trajectory stabilization, pixel-wise motion compensation and mask-weighted blending.](assets/framework.png)](assets/framework.png)

*Figure 2 from the manuscript. The blue block stabilizes global motion over time. The yellow block refines alignment within the current frame pair.* [View full size](assets/framework.png)

1. **[Cross-frame motion stabilization (CFMS)](cfms.py)** uses ORB matches and MAGSAC to estimate the displacement of four image corners. Starting with the third pair, a GRU uses match confidence to balance the current observation against a prediction from the two previous stabilized offsets.
2. **[Frame-wise motion compensation (FWMC)](fwmc.py)** projects both views onto a shared intermediate plane. Bidirectional correlations between aligned ResNet-18 features guide local corrections in and around the overlap.
3. **[One-pass rendering](fwmc.py)** combines the global and local transformations before sampling each input image once. Validity masks determine how much each view contributes to the panorama.

## Visual comparison

[![StabStitch, StabStitch++, MViS and our method on regular, low-texture, low-light and fast-moving scenes from StabStitch-D.](assets/comparison.png)](assets/comparison.png)

*Figure 3 from the manuscript. Each column shows one scene from [StabStitch-D](https://github.com/nie-lang/StabStitch#dataset-stabstitch-d).* [View full size](assets/comparison.png)

From top to bottom, the rows show [StabStitch](https://github.com/nie-lang/StabStitch), [StabStitch++](https://github.com/nie-lang/StabStitch2), [MViS](https://github.com/BGU-CS-VIL/MViS), and **SpatialMotionStitch**. Compare the red insets for ghosting around the streetlight, the sign in the snow, the building edge at night, and the signpost against the wall.

## Inference

### Install dependencies

The implementation was tested with Python 3.13, PyTorch 2.8 and OpenCV 4.12. See [requirements.txt](requirements.txt) for the exact package versions.

```bash
git clone https://github.com/Jerome-LL/SpatialMotionStitch.git
cd SpatialMotionStitch
python -m pip install -r requirements.txt
python inference.py --help
```

### Prepare synchronized frames

Place one sequence in two folders. Use identical filenames for corresponding frames and zero-pad the frame numbers so that filename order matches capture order. Both folders must contain the same set of JPG, JPEG or PNG filenames.

```text
sequence/
├── video1/
│   ├── 0001.jpg
│   └── 0002.jpg
└── video2/
    ├── 0001.jpg
    └── 0002.jpg
```

### Run a sequence

Replace the two checkpoint paths with your own files. Each checkpoint can be a PyTorch state dictionary or a dictionary with the weights under `model`. Choose an output directory that does not yet exist.

```bash
python inference.py sequence output --cfms /path/to/cfms.pth --fwmc /path/to/fwmc.pth
```

[The inference script](inference.py) resizes each view to **480 × 360** and writes one **1248 × 640** PNG panorama per pair, preserving the frame stem (e.g. `output/0001.png`). It selects CUDA when available. Add `--device cpu` to run on CPU.

## Streaming

Create one `Stitcher` per synchronized stream pair. Pass OpenCV BGR arrays to `step` in capture order. Each call returns a BGR panorama using only the current pair and the state from previous calls.

```python
from pathlib import Path

import cv2
from inference import Stitcher

stitcher = Stitcher("cfms.pth", "fwmc.pth")
for path in sorted(Path("sequence/video1").glob("*.jpg")):
    left = cv2.imread(str(path))
    right = cv2.imread(f"sequence/video2/{path.name}")
    panorama = stitcher.step(left, right)
    cv2.imwrite(f"panorama_{path.stem}.png", panorama)
```

Call `stitcher.reset()` before starting a different sequence. It clears both the last valid homography observation and the recurrent state.
