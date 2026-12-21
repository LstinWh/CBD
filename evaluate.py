"""Evaluate dense references: python evaluate.py scene.npy [more.npy ...]

Each array is [12,H,W], in 0/45/90/135 order with BGR within each angle,
and finite intensities in [0,255] DN. H and W must be multiples of four
and at least 16. No resizing or normalization of input values is performed.
CSV output includes equally weighted scene means. An undefined angular
error is reported as NA and omitted only from the angular mean.
"""
import argparse
import csv
from pathlib import Path
from statistics import mean
import sys

import numpy as np
from skimage.metrics import structural_similarity
import torch

from twofocus.geometry import sense
from twofocus.inference import CBD

METRICS = ("psnr_db", "ssim", "qu_epe_dn", "aolp_mae_deg", "dolp_mae", "missing_mae_dn")


def load_reference(path):
    data = np.load(path, allow_pickle=False)
    if not isinstance(data, np.ndarray):
        data.close()
        raise ValueError("Expected one .npy array, not an archive")
    if data.ndim != 3 or data.shape[0] != 12:
        raise ValueError(f"Expected [12,H,W], got {data.shape}")
    h, w = data.shape[1:]
    if min(h, w) < 16 or h % 4 or w % 4:
        raise ValueError("H and W must be multiples of four and at least 16")
    if (data.dtype.kind not in "uif" or not np.isfinite(data).all()
            or data.min() < 0 or data.max() > 255):
        raise ValueError("Expected finite real intensities in [0,255] DN")
    return torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32))[None]


def polar(image):
    a, b, c, d = (image / 255.).chunk(4, dim=1)
    s0 = (a + b + c + d) / 2
    q, u = a - c, b - d
    degree = (torch.hypot(q, u) / (s0 + 1e-7)).clamp(0, 1)
    return s0 / 2, torch.atan2(u, q) / 2, degree


def score(pred, ref):
    pred = pred.float().clamp(0, 255)
    mse = ((pred.double() - ref.double()) / 255.).square().mean()
    psnr = float(-10 * torch.log10(mse.clamp_min(1e-30)))
    ssim = float(np.mean([structural_similarity(a, b, win_size=7, data_range=255)
                          for a, b in zip(ref[0].numpy(), pred[0].numpy(), strict=True)]))

    delta = pred - ref
    a, b, c, d = delta.chunk(4, dim=1)
    qu = float(torch.hypot(a - c, b - d).double().mean())
    error = delta.abs()
    # Exclude the single measured component at each site, without flooring its error.
    observed = sense(error, quantize=False).sum(dtype=torch.float64)
    missing = float((error.sum(dtype=torch.float64) - observed) / (11 * ref.size(2) * ref.size(3)))

    _, angle, degree = polar(pred)
    level, theta, rho = polar(ref)
    valid = (rho >= .02) & (level >= .02)
    arc = (angle - theta).abs().remainder(torch.pi)
    degrees = torch.minimum(arc, torch.pi - arc) * (180 / torch.pi)
    aolp = float(degrees[valid].double().mean()) if valid.any() else None
    dolp = float((degree - rho).abs().double().mean())
    return psnr, ssim, qu, aolp, dolp, missing


@torch.inference_mode()
def evaluate(ref, cbd, local):
    raw = sense(ref)
    base = cbd.origin(raw)
    clipped = base.clamp(0, 255)
    anchors = sense(clipped, quantize=False)
    yield "T/free", score(clipped, ref)
    for name, model in (("CBD", cbd), ("Local", local)):
        pred = model.apply_head(raw, base)
        if (pred.shape != ref.shape or not torch.isfinite(pred).all()
                or not torch.equal(sense(pred, quantize=False), anchors)):
            raise RuntimeError(f"{name}: invalid prediction or changed measured values")
        yield name, score(pred, ref)


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("references", type=Path, nargs="+", metavar="reference.npy")
    args = cli.parse_args()
    torch.set_num_threads(4)
    cbd = CBD("simulated")
    local = CBD("simulated", method="local")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("scene", "method", *METRICS))
    results = {}
    for path in args.references:
        try:
            ref = load_reference(path)
        except (OSError, ValueError, EOFError) as exc:
            cli.error(f"{path}: {exc}")
        for name, scores in evaluate(ref, cbd, local):
            results.setdefault(name, []).append(scores)
            writer.writerow((path.name, name, *("NA" if x is None else x for x in scores)))
    for name, rows in results.items():
        averages = []
        for column in zip(*rows, strict=True):
            values = [v for v in column if v is not None]
            averages.append(mean(values) if values else "NA")
        writer.writerow(("mean", name, *averages))


if __name__ == "__main__":
    main()
