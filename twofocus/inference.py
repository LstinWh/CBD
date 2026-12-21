"""Frozen T/free initializer followed by CBD or its matched Local control."""
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .geometry import sense
from .spatial import Local, SpatialCB, pack

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
HEADS = {
    "cbd": "ba7d787c987ab94da3006a5380d0e4d1cd636be364dfa7cba77ede6def4fa8b6",
    "local": "8cd990a8a398a2f986d251d18d75359c42fe872e5d23a328b4bf0db8455fe32b",
}


def spatial_dem(net, raw, base, core=None):
    """Run SpatialCB on a full DEM or aligned coarse tiles with a shared context."""
    grid = F.pixel_unshuffle(base, 2)
    h, w = raw.shape[-2:]
    global_context = getattr(net, "global_context", False)
    prepare = getattr(net, "prepare", None)

    def render(codes, packed, **kwargs):
        field = net(codes, packed, **kwargs)[0]
        return F.pixel_shuffle(pack(field), 2).clamp(0, 255)

    if (core is None or max(h, w) <= core
            or (global_context and (max(h, w) <= 256 or not callable(prepare)))):
        return render(raw, grid)

    context = {"context": prepare(raw, grid)} if global_context else {}
    # A translation by a full XOR period preserves both partners and CFA phase.
    reach = max(max(mask // 16, mask % 8) for mask in net.masks)
    period = 1 << max(1, reach.bit_length())
    step = max(1, core // period)*period
    halo = ((32 + period - 1) // period)*period
    out = torch.empty_like(base)
    for y in range(0, h, step):
        for x in range(0, w, step):
            top, left = max(0, y-halo), max(0, x-halo)
            bottom, right = min(h, y+step), min(w, x+step)
            rows, cols = slice(top, bottom+halo), slice(left, right+halo)
            tile = render(raw[..., rows, cols], grid[..., rows, cols], **context)
            out[..., 2*y:2*bottom, 2*x:2*right] = tile[
                ..., 2*(y-top):2*(bottom-top), 2*(x-left):2*(right-left)]
    return out


class CBD:
    """One [1,4,H,W] RGGB observation -> [1,12,2H,2W] analyzer BGR planes."""

    def __init__(self, mode="camera", core=320, head=None, method="cbd"):
        if mode not in ("camera", "simulated"):
            raise ValueError("Expected camera or simulated mode")
        if not isinstance(core, int) or core < 2 or core % 2:
            raise ValueError("The camera tile size must be a positive even integer")
        if method not in HEADS:
            raise ValueError("Expected cbd or local")
        self.mode, self.core = mode, core
        graph = WEIGHTS / f"{mode}_free_1049.pt"
        meta = json.loads(graph.with_suffix(".json").read_bytes())
        checkpoint = WEIGHTS / f"{method}.pt" if head is None else Path(head)
        self.hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (graph, checkpoint)}
        if self.hashes[graph.name] != meta["graph_sha256"] or meta["seed"] != 1049:
            raise ValueError(f"Unexpected T/free graph: {graph}")
        if head is None and self.hashes[checkpoint.name] != HEADS[method]:
            raise ValueError(f"Unexpected {method} weights: {checkpoint}")
        with graph.open("rb") as fp:
            self.base = torch.jit.load(fp, map_location="cpu").eval()
        if self.base.halo != 66:
            raise ValueError("Unexpected T/free halo")
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        # Both heads have identical state dict shapes but different readouts.
        known = next((k for k, sha in HEADS.items() if sha == self.hashes[checkpoint.name]), None)
        if weights.get("method", known) != method:
            raise ValueError("Checkpoint method missing or mismatched; use the matching --method")
        cfg = dict(weights["config"])
        cfg.setdefault("shifts", [(0, 0), (1, 1), (2, 3), (3, 2)])
        with torch.random.fork_rng(devices=[]):
            self.head = (SpatialCB if method == "cbd" else Local)(**cfg)
        self.head.load_state_dict(weights["model"])
        self.head.eval().requires_grad_(False)
        self.name = "CBD" if method == "cbd" else "Local"

    @torch.inference_mode()
    def origin(self, raw):
        if (not isinstance(raw, torch.Tensor) or raw.device.type != "cpu" or raw.dtype != torch.float32
                or raw.ndim != 4 or raw.shape[:2] != (1, 4)):
            raise ValueError("Expected one CPU float32 [1,4,H,W] tensor")
        h, w = raw.shape[-2:]
        if min(h, w) < 8 or h % 2 or w % 2 or not ((raw >= 0) & (raw <= 255)).all():
            raise ValueError("Require even H,W >= 8 and finite codes in [0,255]")
        if self.mode == "simulated" and not torch.equal(raw, raw.floor()):
            raise ValueError("Simulated data requires integer codes")
        core, halo = self.core, self.base.halo
        base = raw.new_empty((1, 12, 2*h, 2*w))
        with torch.jit.optimized_execution(False):
            for y in range(0, h, core):
                for x in range(0, w, core):
                    top, left = max(0, y-halo), max(0, x-halo)
                    bottom, right = min(h, y+core), min(w, x+core)
                    tile = raw[..., top:bottom+halo, left:right+halo].contiguous()
                    dem = self.base(tile)
                    base[..., 2*y:2*bottom, 2*x:2*right] = dem[
                        ..., 2*(y-top):2*(bottom-top), 2*(x-left):2*(right-left)]
        if not torch.isfinite(base).all() or not torch.equal(sense(base, self.mode == "simulated"), raw):
            raise RuntimeError("Invalid T/free values or changed readings")
        return base

    @torch.inference_mode()
    def apply_head(self, raw, base, *, whole=False):
        return spatial_dem(self.head, raw, base, None if whole else self.core)

    @torch.inference_mode()
    def __call__(self, raw):
        base = self.origin(raw)
        result = self.apply_head(raw, base)
        anchors = sense(base.clamp(0, 255), quantize=False)
        if not ((result >= 0) & (result <= 255)).all() or not torch.equal(sense(result, False), anchors):
            raise RuntimeError("Invalid reconstruction or changed anchors")
        return result
