"""Read camera RGGB BMP exports and write reconstructed BGR analyzer images."""
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch


ANGLES = (0, 45, 90, 135)


def angle_files(folder: Path):
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    names = {f"{a}\N{DEGREE SIGN}": a for a in ANGLES}
    paths = {}
    prefixes = set()
    for path in folder.iterdir():
        if not path.is_file() or path.suffix.lower() != ".bmp":
            continue
        prefix, _, token = path.stem.rpartition("_")
        if token not in names or any(s in prefix.lower() for s in ("aolp", "dolp")):
            continue
        angle = names[token]
        if angle in paths:
            raise ValueError(f"Multiple {angle}-degree BMPs: {paths[angle]} and {path}")
        paths[angle] = path
        prefixes.add(prefix)
    missing = [a for a in ANGLES if a not in paths]
    if missing:
        raise ValueError(f"Missing angle BMPs (degrees): {missing} in {folder}")
    if len(prefixes) != 1:
        raise ValueError("All four angle BMPs must have the same acquisition prefix")
    return [paths[a] for a in ANGLES]


def _extract(image):
    codes = np.empty(image.shape[:2], dtype=np.uint8)
    for index, color in enumerate("RGGB"):
        i, j = divmod(index, 2)
        codes[i::2, j::2] = image[i::2, j::2, "BGR".index(color)]
    return codes


def _replay(codes):
    out = cv2.cvtColor(np.pad(codes, 2, mode="reflect"), cv2.COLOR_BayerRGGB2BGR)[2:-2, 2:-2]
    # The camera interpolates green along the lower-gradient axis at
    # interior R/B sites only. Ties and the two-pixel border stay bilinear.
    x = codes.astype(np.int16)
    dh = np.abs(x[2:-2, :-4] - x[2:-2, 4:])
    dv = np.abs(x[:-4, 2:-2] - x[4:, 2:-2])
    gh = (x[2:-2, 1:-3] + x[2:-2, 3:-1] + 1) // 2
    gv = (x[1:-3, 2:-2] + x[3:-1, 2:-2] + 1) // 2
    green = out[2:-2, 2:-2, 1]
    selected = np.where(dh < dv, gh, np.where(dv < dh, gv, green))
    for i in (0, 1):
        green[i::2, i::2] = selected[i::2, i::2]
    return out


def read_capture(path: Path):
    """Return CPU float32 [1,4,H,W] export codes and ordered BMP file metadata."""
    planes, frames = [], []
    for angle, file in zip(ANGLES, angle_files(path)):
        encoded = file.read_bytes()
        image = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None or image.dtype != np.uint8 or image.shape[2:] != (3,):
            raise ValueError(f"Expected an 8-bit color BMP: {file}")
        h, w = image.shape[:2]
        if min(h, w) < 8 or h % 2 or w % 2 or (planes and planes[0].shape != (h, w)):
            raise ValueError(f"Expected equal even dimensions, at least 8 x 8: {file}")
        codes = _extract(image)
        if not np.array_equal(_replay(codes), image):
            raise ValueError(f"Not an exact match for this camera's RGGB export: {file}")
        planes.append(codes)
        frames.append(dict(degrees=angle, file=file.name, sha256=hashlib.sha256(encoded).hexdigest()))
    return torch.from_numpy(np.stack(planes))[None].float(), frames


def _png(path: Path, image):
    ok, payload = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise ValueError(path)
    path.write_bytes(payload)


def export(path: Path, dem: torch.Tensor) -> None:
    """Write four 16-bit PNGs and a green-channel preview from CPU [1,12,H,W] in DN."""
    path.mkdir(parents=True, exist_ok=True)
    h, w = dem.shape[-2:]
    pack = dem[0].detach().numpy()
    for k, angle in enumerate(ANGLES):
        color = pack[k*3:k*3+3].transpose(1, 2, 0).copy(order="C")
        np.clip(color, 0, 255, out=color)
        np.rint(color * 257, out=color)
        _png(path / f"I{angle:03d}_16bit.png", color.astype(np.uint16))
        del color
    # Map AoLP to hue before resizing so 179/1-degree edges do not average to 90.
    preview = np.empty((h, w, 3), np.uint8)
    panel_size = (612, round(612*h/w))
    panels = []
    for kind in ("level", "degree", "angle"):
        for start in range(0, h, 256):
            rows = slice(start, start + 256)
            a, b, c, d = np.clip(pack[1::3, rows], 0, 255) / 255
            level = (a + b + c + d) / 4
            if kind == "level":
                preview[rows] = np.rint(level[..., None] * 255).astype(np.uint8)
                continue
            degree = np.hypot(a-c, b-d) / (2*level + 1e-7)
            if kind == "degree":
                intensity = np.rint(np.minimum(degree, 1) * 255).astype(np.uint8)
                preview[rows] = cv2.applyColorMap(intensity, cv2.COLORMAP_VIRIDIS)
            else:
                angle = np.mod(.5 * np.arctan2(b-d, a-c), np.pi)
                hsv = np.empty((*angle.shape, 3), np.uint8)
                hsv[..., 0] = np.minimum(angle * (180/np.pi), 179)
                hsv[..., 1:] = (220, 230)
                view = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
                view[(degree < .02) | (level < .02)] = 235
                preview[rows] = view
        panels.append(cv2.resize(preview, panel_size, interpolation=cv2.INTER_AREA))
    _png(path / "preview.png", np.concatenate(panels, axis=1))
