# CBD

**Color Polarization Demosaicking via Two-Focus Equal-Loss Geometry and Multi-Offset Pairing**

This repository contains the inference code, trained weights, evaluation
script and correction-head training code for conservation-based demosaicking
(CBD). The task is color polarization demosaicking at the sensor resolution,
not super-resolution.

Two different polarization fields can produce exactly the same measured
mosaic. CBD starts from a frozen reconstruction (T/free), estimates
corrections from scene statistics and local features, and transfers equal
and opposite amounts between paired sites. Two-focus equal-loss geometry
limits each transfer. Averaging four pairing offsets preserves the sampled
values and the spatial means of Q and U for each color, relative to the
clipped initializer, up to floating-point precision. This does not guarantee
lower error at every site or recovery of the unique true polarization field.

## Quick start

The reference environment uses Python 3.13. Inference and evaluation run on
CPU. The included weights are sufficient for both modes; no training data,
external repositories or network downloads are needed after installation.

```sh
python -m pip install -r requirements.txt
python infer.py --check
python infer.py --check --method local
```

These commands test the geometric interval and its gradients, exact sensor
replay and tiled inference. The CBD check also tests the spatial means.
The initializer is a frozen TorchScript graph. A deprecation warning for
`torch.jit.load` is expected with the reference PyTorch version.

## Inference

For an integer-valued simulated mosaic, store the four RGGB planes in a
NumPy array `[4,H,W]`, ordered 0, 45, 90, 135 degrees. The physical analyzer
tile is `90,45 / 135,0`. Use even H and W of at least 8 and values in
`[0,255]` DN. For example, a 512 x 512 scalar mosaic is packed as 4 x 256 x 256.

```sh
python infer.py --raw data/mosaic.npy --out results/cbd
python infer.py --raw data/mosaic.npy --method local --out results/local
```

For the supported camera export, use one folder containing four 8-bit
color BMPs with a shared prefix and suffixes `_0°`, `_45°`, `_90°`, `_135°`
before the file extension. The reader rejects exports that do not exactly
replay the expected Bayer interpolation. This is not a universal RAW decoder.

```sh
python infer.py --input data/capture --out results/camera
```

Each output directory must be new. It receives a float32 `reconstruction.npy`
of shape `[12,2H,2W]` (BGR per analyzer in the same angle order), four
16-bit PNGs, a green-channel intensity/DoLP/AoLP preview and a JSON summary.
Use the floating-point array for numerical comparisons.

```python
import torch
from twofocus import CBD
from twofocus.geometry import sense

raw = torch.randint(0, 256, (1, 4, 24, 32)).float()
reconstruction = CBD("simulated")(raw)
assert reconstruction.shape == (1, 12, 48, 64)
assert torch.equal(sense(reconstruction), raw)
```

## Evaluation and ablation

Provide dense reference arrays in `[12,H,W]` format, same BGR and angle
conventions, range `[0,255]`, with dimensions divisible by 4 and at least 16.
The script simulates the observation from each reference and evaluates
T/free, CBD and Local using that same observation.

```sh
python evaluate.py data/scene1.npy data/scene2.npy
```

The output reports PSNR, SSIM, QU vector endpoint error, valid-pixel AoLP
MAE, DoLP MAE and missing-channel MAE for each scene and the equal-weight
means. Smaller errors are better. An undefined AoLP MAE is marked `NA`.

**Local** is our independently trained, unpaired control. Both heads have
114,312 parameters and use the same frozen initializer, global context,
training budget and measured-site constraints. Local directly gates a
bounded correction at each site. It has no two-focus step or pairwise
balance constraint. It can outperform CBD on average reconstruction
metrics but need not conserve spatial Stokes means. It is not TCPDNet-local.

## Training and weights

See [TRAINING.md](TRAINING.md) to train either head on your own aligned
references. Use `--head runs/cbd.pt` with `infer.py` for a new CBD checkpoint;
for Local use `--method local --head runs/local.pt`. Model and readout types
are checked at loading time.

| File in `weights/` | Role |
| --- | --- |
| `cbd.pt` | CBD, seed 1049, step 5,200, four inference offsets |
| `local.pt` | Independently trained Local control, seed 1049, step 5,200 |
| `simulated_free_1049.pt` | Frozen initializer for floor-quantized observations |
| `camera_free_1049.pt` | Frozen initializer for compatible camera measurements |

The supplied heads keep their original bytes. The initializer archives
omit source-path debug records; their metadata files contain the release
checksums. Only load checkpoints from trusted sources.
No camera captures, third-party models, datasets or private training caches
are distributed. The training interface fits correction heads; it does not
retrain the initializer or recreate the original augmentation stores.
