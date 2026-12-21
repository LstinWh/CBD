# Training a correction head

`train.py` fits a new CBD head or the matched Local control on top of the
frozen simulated T/free initializer. It starts the head from random weights.
It does not train T/free or require any of the original training caches.

## References

Use only training scenes. Keep related captures of a scene in the same split.
Each directory supplied to `--data` is one group containing either or both:

- One `.npy` file per scene, `[12,H,W]` or `[H,W,12]`. Use analyzer order
  `0,45,90,135` with BGR channels per analyzer. All array types use finite
  intensities in `[0,255]` DN. Multiply normalized arrays by 255 first.
- One subdirectory per scene with aligned `RGB_0.png`, `RGB_45.png`,
  `RGB_90.png`, and `RGB_135.png`. Use matching three-channel 8-bit or
  full-range 16-bit images. OpenCV reads them in BGR order; 16-bit PNG
  samples are divided by 257. A single scene directory also works as a group.

The default `--scale 2` draws 112 x 112 crops and averages each 2 x 2 region.
Use `--scale 1` for references already at the target resolution, with a
minimum size of 56 x 56. The resulting 56 x 56 reference is sampled into
four 28 x 28 RGGB planes, using physical analyzer sites `90,45 / 135,0` and
floor quantization. Camera mosaics and interpolated previews are not dense
ground truth.

## Commands

Run from the repository root after installing `requirements.txt`. For a
short CPU check on your own training references:

```sh
python train.py --data data/train --crops 2 --steps 2 --batch 2 --device cpu --out runs/check.pt
```

For a full run and a matched comparison, use the same data, seed and schedule:

```sh
python train.py --data data/train --out runs/cbd.pt
python train.py --data data/train --method local --out runs/local.pt
```

Without `--mix`, draws are uniform over all cached crops, with replacement.
To draw eight samples from one group and four from another in every batch:

```sh
python train.py --data data/clean data/augmented --mix 8 4 --batch 12 --out runs/mixed.pt
```

`--mix` requires one positive count per group, summing to `--batch`. It
controls sampling only. It does not synthesize new groups, noise, registration
offsets or camera exports. These commands train on your data, not an exact
replay of the original experiments.

## Protocol

The initializer runs on CPU once per crop. The cache stays in host RAM
(about 0.30 MiB per crop, 48 crops per scene by default). Each scene shares
a context derived from the mean of its initial reconstructions' Gram matrices.
Context does not mix scenes. Only the head and current batch use the selected
training device. CUDA is preferred when available, with BF16 autocast where
supported; CPU uses FP32.

Defaults are seed 1049, 5,200 updates, batch 12, AdamW, peak learning rate
0.001, 100-step warmup, cosine decay, weight decay 0.0001 and gradient norm
limit 0.25. The loss combines QU vector error, normalized intensity error,
local center supervision and transverse scale calibration. It excludes a
three-cell border. Training uses the single origin `(0,0)`. The final
checkpoint stores the same learned parameters with readout shifts
`(0,0), (1,1), (2,3), (3,2)`. Local ignores the shifts.

`--out` must be a new file. It contains `method`, `config` and `model`,
not optimizer state, images, paths or training caches. Use `--help` for
options. As with any CUDA training run, the seed alone does not guarantee
bitwise-identical weights across devices.
