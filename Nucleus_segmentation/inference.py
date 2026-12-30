"""V5 nucleus segmentation from raw 8 nm XY EM, optionally guided by a cell mask."""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from postprocess import compute_em_bad_z, fast_repair_cell_zero_deduction, postproc_v5
from unet import UNet2D_L6, make_hann_window, starts_1d

WEIGHTS = Path(__file__).parent / "weights" / "unet_v5_raw.pt"


def load_model(device, weights=WEIGHTS):
    model = UNet2D_L6()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def probability(model, plane, batch_size=8):
    """Blend overlapping 16 nm tiles and return probabilities on the input grid."""
    h, w = plane.shape
    device = next(model.parameters()).device
    # Average 2x2 pixels and scale uint8 to [0,1]. Replicate the last odd row or column.
    x = torch.as_tensor(plane, device=device, dtype=torch.float32)[None, None]
    if h % 2 or w % 2:
        x = F.pad(x, (0, w % 2, 0, h % 2), mode="replicate")
    x = F.avg_pool2d(x, 2) / 255.
    a, b = x.shape[-2:]
    window, stride = 512, 256
    # Reflect in multiple passes for small fields of view.
    for axis in (-1, -2):
        while x.shape[axis] < window:
            size = x.shape[axis]
            pad = min(size - 1, window - size) if size > 1 else window - 1
            border = (0, pad, 0, 0) if axis == -1 else (0, 0, 0, pad)
            x = F.pad(x, border, mode="reflect" if size > 1 else "replicate")
    hp, wp = x.shape[-2:]
    coords = [(i, j) for i in starts_1d(hp, window, stride)
              for j in starts_1d(wp, window, stride)]
    hann = torch.as_tensor(make_hann_window(window, 0.05), device=device)
    total = torch.zeros_like(x[0, 0])
    weight = torch.zeros_like(total)
    for start in range(0, len(coords), batch_size):
        chunk = coords[start:start + batch_size]
        tiles = torch.cat([x[:, :, i:i+window, j:j+window] for i, j in chunk])
        bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            logits = model(tiles)
        for (i, j), prob in zip(chunk, logits.float().sigmoid()[:, 0]):
            total[i:i+window, j:j+window] += prob * hann
            weight[i:i+window, j:j+window] += hann
    p = (total / weight)[:a, :b]
    full = F.interpolate(p[None, None], size=(2*a, 2*b), mode="bilinear", align_corners=False)
    return full[0, 0, :h, :w].cpu().numpy()


def segment(model, em, cell=None, batch_size=8):
    if em.dtype != np.uint8 or em.ndim not in (2, 3) or not em.size or batch_size < 1:
        raise ValueError("Expected nonempty uint8 YX or ZYX EM and positive batch size")
    vol = em if em.ndim == 3 else em[None]
    bad = np.zeros(len(vol), dtype=bool)
    if cell is not None:
        if (em.ndim != 3 or len(vol) < 7 or cell.shape != vol.shape
                or not np.isin(cell, (0, 1)).all() or not cell.any()):
            raise ValueError("Provide a matching nonempty binary cell volume with at least 7 slices")
        cell = cell.astype(bool)
        bad, _, _ = compute_em_bad_z(vol, cell)
    mask = np.zeros_like(vol, dtype=bool)
    for z in np.flatnonzero(~bad):
        mask[z] = probability(model, vol[z], batch_size) >= 0.5
    if cell is not None:
        mask, _, _ = postproc_v5(mask, bad, fast_repair_cell_zero_deduction(cell))
    return mask.reshape(em.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("em", type=Path)
    parser.add_argument("mask", type=Path)
    parser.add_argument("--cell", type=Path)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    cell = np.load(args.cell, allow_pickle=False) if args.cell else None
    model = load_model(args.device, args.weights)
    mask = segment(model, np.load(args.em, allow_pickle=False), cell, args.batch_size)
    with args.mask.open("xb") as out:
        np.save(out, mask, allow_pickle=False)


if __name__ == "__main__":
    main()
