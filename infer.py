"""Run CBD or Local on one color polarization mosaic, or run self-tests."""
import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

import torch

from twofocus.geometry import sense
from twofocus.inference import CBD
from twofocus.model import check


def self_test(head=None, method="cbd"):
    if not __debug__:
        raise RuntimeError("Run checks without -O")
    print("Geometry and gradients:", check())
    rng = torch.Generator().manual_seed(1049)
    for mode in ("camera", "simulated"):
        model = CBD(mode, core=70, head=head, method=method)
        for h, w in ((8, 12), (78, 86)):
            raw = torch.rand(1, 4, h, w, generator=rng)*255
            raw[..., 0, :2] = torch.tensor([0., 255.])
            if mode == "simulated":
                raw.floor_()
            with torch.inference_mode(), torch.jit.optimized_execution(False):
                base = model.base(raw)
                ref = model.apply_head(raw, base, whole=True)
                pred = model(raw)
            torch.testing.assert_close(pred, ref, atol=.001, rtol=0)
            if torch.equal(ref, base.clamp(0, 255)) or not torch.equal(sense(pred, mode == "simulated"), raw):
                raise RuntimeError("No correction or invalid replay")
            delta = (pred.double() - base.clamp(0, 255)).mean((-2, -1))
            a, b, c, d = delta.chunk(4, 1)
            drift = torch.cat((a-c, b-d), 1).abs().max().item()
            if method == "cbd" and drift > 1e-4:
                raise RuntimeError("Spatial mean of Q or U changed")
            print(f"{model.name} {mode} {h}x{w}: exact replay; max mean drift {drift:.8g} DN; "
                  f"tiled max error {float((pred-ref).abs().max()):.8g} DN")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="Run self-tests without image files")
    group.add_argument("--input", type=Path, help="One folder with four camera BMPs")
    group.add_argument("--raw", type=Path, help="Integer simulated codes [4,H,W] in a .npy file")
    cli.add_argument("--out", type=Path, help="New output folder")
    cli.add_argument("--core", type=int, default=320, help="Even tile size in RGGB cells")
    cli.add_argument("--method", choices=("cbd", "local"), default="cbd")
    cli.add_argument("--head", type=Path, help="Optional checkpoint produced with train.py")
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.check:
        if args.out:
            cli.error("--check writes no images")
        return self_test(args.head, args.method)
    if not args.out or args.out.exists():
        cli.error("Provide --out pointing to a new directory")

    import cv2
    import numpy as np
    from twofocus.capture import export, read_capture

    cv2.setNumThreads(1)
    if args.input:
        raw, frames = read_capture(args.input)
        mode = "camera"
    else:
        codes = np.load(args.raw, allow_pickle=False)
        if codes.ndim != 3 or codes.shape[0] != 4 or codes.dtype.kind not in "iuf":
            cli.error("Expected four numeric planes [4,H,W]")
        if not (np.isfinite(codes) & (codes >= 0) & (codes <= 255) & (codes == np.floor(codes))).all():
            cli.error("Expected integer codes in [0,255]")
        raw, frames = torch.from_numpy(codes.astype(np.float32))[None], []
        mode = "simulated"
    model = CBD(mode, args.core, args.head, args.method)
    dem = model(raw)
    summary = dict(model=model.name, mode=model.mode, core=model.core,
                   weights_sha256=model.hashes, frames=frames, input_hw=list(raw.shape[-2:]),
                   dem_hw=list(dem.shape[-2:]), exact_rggb_replay=torch.equal(sense(dem, mode == "simulated"), raw))
    args.out.mkdir(parents=True, exist_ok=False)
    export(args.out, dem)
    np.save(args.out/"reconstruction.npy", dem[0].numpy(), allow_pickle=False)
    (args.out/"summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(f"Saved {model.name} reconstruction:", args.out)


if __name__ == "__main__":
    main()
