"""Train a CBD or local head from aligned reference images. See TRAINING.md."""
import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from twofocus.geometry import sense
from twofocus.inference import CBD
from twofocus.spatial import Local, SpatialCB, context_from_gram, moments, unpack


CONFIG = dict(width=48, depth=4, axes="anchor", bound=20., masks=[1, 16, 42, 51],
              pixel=True, light=True, shrink=.18, detail=True, phase=True, basis=True)
SHIFTS = [(0, 0), (1, 1), (2, 3), (3, 2)]


def scenes(folder):
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    if (folder / "RGB_0.png").is_file():
        return [folder]
    paths = sorted(p for p in folder.iterdir()
                   if (p.is_file() and p.suffix == ".npy") or (p / "RGB_0.png").is_file())
    if not paths:
        raise ValueError(f"No reference scenes in {folder}; see TRAINING.md")
    return paths


def reference(path):
    if path.is_dir():
        planes = []
        for angle in (0, 45, 90, 135):
            file = path / f"RGB_{angle}.png"
            image = cv2.imdecode(np.frombuffer(file.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
            if (image is None or image.shape[2:] != (3,) or
                    planes and (image.shape != planes[0].shape or image.dtype != planes[0].dtype)):
                raise ValueError(f"Expected four matching three-channel PNGs: {file}")
            planes.append(image)
        return np.concatenate(planes, axis=-1)
    x = np.load(path, mmap_mode="r", allow_pickle=False)
    if x.ndim == 3 and x.shape[0] == 12:
        x = np.moveaxis(x, 0, -1)
    if x.ndim != 3 or x.shape[2] != 12 or x.dtype.kind not in "uif" or not x.size:
        raise ValueError(f"Expected a numeric [12,H,W] or [H,W,12] reference: {path}")
    if not (x.min() >= 0 and x.max() <= 255):
        raise ValueError(f"Expected finite reference intensities in [0,255] DN: {path}")
    return x


@torch.no_grad()
def prepare(groups, crops, scale, seed):
    # Cache only the chosen crops in host RAM. The frozen graph accepts one frame at a time.
    origin = CBD("simulated").origin
    rng = np.random.default_rng(seed)
    size = 56 * scale
    paths = [path for group in groups for path in group]
    bank = torch.empty((len(paths), crops, 100, 28, 28), dtype=torch.float32)
    contexts = []
    for i, path in enumerate(paths):
        image = reference(path)
        h, w = image.shape[:2]
        if min(h, w) < size:
            raise ValueError(f"Need at least {size} x {size} pixels: {path}")
        for dst in bank[i]:
            y, x = rng.integers([h-size+1, w-size+1])
            patch = image[y:y+size, x:x+size].astype(np.float32)
            if path.is_dir() and image.dtype == np.uint16:
                patch /= 257.
            ref = torch.from_numpy(patch).permute(2, 0, 1)[None]
            if scale == 2:
                ref = F.avg_pool2d(ref, 2)
            raw = sense(ref)
            dst[:4] = raw[0]
            dst[4:52] = F.pixel_unshuffle(origin(raw), 2)[0]
            dst[52:] = F.pixel_unshuffle(ref, 2)[0]
        gram = moments(bank[i, :, 4:52]).mean(0, keepdim=True)
        contexts.append(context_from_gram(gram))
        print(f"Prepared scene {i+1}/{len(paths)}", flush=True)
    return bank.flatten(0, 1), torch.cat(contexts)


def objective(output, grid, target):
    pred, centers, scale = output
    truth = unpack(target)
    error = truth - pred
    diff = truth - unpack(grid).clamp(0, 255)
    qu = error[:, :, :, :2] - error[:, :, :, 2:]
    y = diff[:, :, :, :2] - diff[:, :, :, 2:]

    def inner(t):
        return t[:, 3:-3, 3:-3]

    def epe(t):
        return (inner(t).square().sum(3) + .0025).sqrt().mean((1, 2, 3, 4))

    variance = inner(diff).square().mean((1, 2, 3, 4, 5)).clamp_min(.4)
    weight = .3 / epe(y).clamp_min(.4) + .7 / 1.5
    fit = epe(qu) * weight
    intensity = inner(error).square().mean((1, 2, 3, 4, 5)) / variance
    local = epe(y - centers[:, :, :, :2]) * weight
    common = (inner(centers[:, :, :, 2]) - inner(diff).mean(3)).abs()
    local = local + .5 * common.mean((1, 2, 3, 4)) / variance.sqrt()
    calib = (inner(scale[:, :, :, :2]) - inner(y).flip(3).abs()).abs().mean((1, 2, 3, 4, 5))
    return (fit + .85 * intensity + .3 * local + .025 * calib).mean()


def train(args):
    groups = [scenes(p) for p in args.data]
    bank, contexts = prepare(groups, args.crops, args.scale, args.seed)
    torch.manual_seed(args.seed)
    cls = Local if args.method == "local" else SpatialCB
    net = cls(**CONFIG).to(args.device, memory_format=torch.channels_last).train()
    cuda = args.device == "cuda"
    amp = cuda and torch.cuda.is_bf16_supported()
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4, fused=cuda)
    if args.mix:
        starts = np.cumsum([0] + [len(group) * args.crops for group in groups])
        draws = torch.cat([torch.randint(int(starts[i]), int(starts[i+1]), (args.steps, count))
                           for i, count in enumerate(args.mix)], dim=1)
    else:
        draws = torch.randint(len(bank), (args.steps, args.batch))
    for step, ids in enumerate(draws, 1):
        raw, grid, ref = bank.index_select(0, ids).to(args.device).split((4, 48, 48), 1)
        context = contexts.index_select(0, ids // args.crops).to(args.device)
        lr = args.lr * min(step / 100, 1.) * (.05 + .95 * math.cos(.5 * math.pi * step / args.steps)**2)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(args.device, dtype=torch.bfloat16, enabled=amp):
            output = net(raw, grid, context)
        loss = objective(output, grid, ref)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), .25, error_if_nonfinite=True)
        optimizer.step()
        if step in (1, args.steps) or step % 500 == 0:
            print(f"{step}/{args.steps} loss={loss.item():.6f}", flush=True)
    # The four readout origins reuse the same single-origin parameters.
    checkpoint = dict(method=args.method, config=dict(CONFIG, shifts=SHIFTS), model=net.cpu().state_dict())
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("xb") as fp:
        torch.save(checkpoint, fp)
    print("Saved", args.out)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, nargs="+", required=True, help="One directory per training group")
    cli.add_argument("--mix", type=int, nargs="+", help="Fixed draws per group per batch, in --data order")
    cli.add_argument("--out", type=Path, required=True, help="New checkpoint file")
    cli.add_argument("--method", choices=("cbd", "local"), default="cbd")
    cli.add_argument("--scale", type=int, choices=(1, 2), default=2, help="Reference downsampling factor")
    cli.add_argument("--crops", type=int, default=48, help="Crops cached per scene")
    cli.add_argument("--seed", type=int, default=1049)
    cli.add_argument("--steps", type=int, default=5200)
    cli.add_argument("--batch", type=int, default=12)
    cli.add_argument("--lr", type=float, default=.001)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Choose a new --out file; existing weights will not be overwritten")
    if min(args.crops, args.steps, args.batch) < 1 or not 0 < args.lr < math.inf or args.seed < 0:
        cli.error("Use positive crops, steps, batch and learning rate, and a nonnegative seed")
    if args.mix and (len(args.mix) != len(args.data) or min(args.mix) < 1 or sum(args.mix) != args.batch):
        cli.error("--mix needs one positive integer per data group, summing to --batch")
    if args.device == "cuda" and not torch.cuda.is_available():
        cli.error("CUDA unavailable; use --device cpu")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    train(args)


if __name__ == "__main__":
    main()
