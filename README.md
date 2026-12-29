# Learning Spatial Motion Alone for Stable and Efficient Unsupervised Online Video Stitching

Inference code for synchronized two-view video stitching. Training scripts and
pretrained weights are not included. Running the model requires compatible CFMS
and FWMC checkpoints.

## Inference

Install the dependencies with `python -m pip install -r requirements.txt`.
Place matching, zero-padded frames in `sequence/video1/` and `sequence/video2/`,
for example `0001.jpg` in each folder. Use a new output directory.

```bash
python inference.py sequence output --cfms /path/to/cfms.pth --fwmc /path/to/fwmc.pth
```

The script reads frame pairs in filename order, resizes each view to 480 × 360,
and writes one 1248 × 640 PNG panorama per pair. It uses CUDA when available.
Pass `--device cpu` to run on CPU.

For streaming, call `Stitcher.step(left, right)` with two OpenCV BGR frames.
Call `reset()` before a new sequence. Each step uses the current pair and past
state without keyframe interpolation or future frames.

## Method

- [CFMS](cfms.py) estimates a homography with ORB and MAGSAC. The first two
  offsets pass through unchanged. From the third pair, a GRU gates the current
  observation against the extrapolated offset. Failed matches trigger a denser
  ORB pass on the same pair, then reuse the last valid measurement or identity.
- [FWMC](fwmc.py) maps the intermediate plane to both views, aligns shared
  ResNet-18 features, and predicts bidirectional residual offsets. The head
  receives 98 correlation channels, a feature difference, overlap, a boundary
  band, and both validity masks. The overlap prior scales the residuals.
- [Rendering](fwmc.py) combines the offsets with the two homographies before
  sampling the input images and blending them with their validity masks.
