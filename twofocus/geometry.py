"""Forward sampling of a dense BGR stack by the color polarization array."""
import torch

SITES = (3, 1, 0, 2)


def sense(dem, quantize=True):
    """BGR per analyzer -> four RGGB scalar readings, in 0/45/90/135 order."""
    n, _, h, w = dem.shape
    phases = torch.stack([dem[:, 3*i:3*i+3, p//2::2, p%2::2]
                          for i, p in enumerate(SITES)], 1)
    rows = torch.arange(h//2, device=dem.device)[:, None] % 2
    cols = torch.arange(w//2, device=dem.device)[None, :] % 2
    idx = (2-rows-cols)[None, None, None].expand(n, 4, 1, -1, -1)
    samples = phases.gather(2, idx).squeeze(2)
    return samples.clamp(0, 255).floor() if quantize else samples
