"""Small helpers for the demo notebooks: loading crops, plotting and metrics."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tifffile
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def load_center_crops(data_dir, file_names, size=256):
    """Load (C, H, W) TIFFs and return their central size x size crops as a float32 (N, C, size, size) tensor."""
    crops = []
    for name in file_names:
        image = tifffile.imread(Path(data_dir) / name)
        h, w = image.shape[-2:]
        top, left = (h - size) // 2, (w - size) // 2
        crops.append(image[:, top:top + size, left:left + size].astype(np.float32))
    return torch.from_numpy(np.stack(crops, axis=0))


def to_rgb(x01, order=(2, 1, 0)):
    """(C, H, W) in [0, 1] -> (H, W, 3) composite. Default: Actin=R, Tubulin=G, DAPI=B."""
    x01 = torch.as_tensor(x01).detach().cpu().float()
    return x01[list(order)].permute(1, 2, 0).clamp(0, 1).numpy()


def show_rows(rows, row_labels, col_labels=None, cmap="gray", size=2.6):
    """Plot a grid of single-channel images in [0, 1]. ``rows`` is a list of lists of (H, W) arrays."""
    n_rows, n_cols = len(rows), len(rows[0])
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(size * n_cols, size * n_rows), squeeze=False)
    for r, row in enumerate(rows):
        for c, image in enumerate(row):
            ax = axes[r, c]
            ax.imshow(torch.as_tensor(image).detach().cpu().numpy(), cmap=cmap, vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(row_labels[r], fontsize=11)
            if r == 0 and col_labels is not None:
                ax.set_title(col_labels[c], fontsize=11)
    plt.tight_layout()
    plt.show()


def channel_metrics(gt01, pred01):
    """Mean PSNR and SSIM over a batch of single-channel images in [0, 1], shape (N, H, W)."""
    gt = torch.as_tensor(gt01).detach().cpu().numpy().astype(np.float64)
    pred = torch.as_tensor(pred01).detach().cpu().numpy().astype(np.float64)
    psnr = [peak_signal_noise_ratio(g, p, data_range=1.0) for g, p in zip(gt, pred)]
    ssim = [structural_similarity(g, p, data_range=1.0) for g, p in zip(gt, pred)]
    return {"PSNR": float(np.mean(psnr)), "SSIM": float(np.mean(ssim))}
