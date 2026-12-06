"""Physics-based degradation model used for the restoration experiments.

optical blur (Gaussian PSF) -> attenuation -> background offset
-> Poisson shot noise -> Gaussian read noise
"""

import torch
import torch.nn.functional as F

DEGRADATION_PRESETS = {
    "mild": dict(blur_sigma=1.0, atten=0.6, background=0.05, photon_scale=200.0, read_noise_std=0.01),
    "severe": dict(blur_sigma=2.2, atten=0.4, background=0.1, photon_scale=40.0, read_noise_std=0.03),
}


def degrade_channel(
    channel,
    blur_sigma=1.2,
    atten=1.0,
    background=0.05,
    photon_scale=100.0,
    read_noise_std=0.02,
    seed=None,
):
    """Degrade one (H, W) channel with values in [0, 1].

    Args:
        blur_sigma: Std of the Gaussian PSF.
        atten: Multiplicative attenuation.
        background: Additive background fluorescence.
        photon_scale: Photon count at full intensity (lower = noisier).
        read_noise_std: Std of the additive detector noise.
        seed: Optional seed for reproducibility.

    Returns:
        (H, W) tensor clipped to [0, 1].
    """
    if seed is not None:
        torch.manual_seed(seed)

    x = channel.clone()

    kernel_size = int(6 * blur_sigma + 1) | 1
    coords = torch.arange(kernel_size, dtype=x.dtype, device=x.device) - kernel_size // 2
    kernel_1d = torch.exp(-coords ** 2 / (2 * blur_sigma ** 2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = (kernel_1d[:, None] * kernel_1d[None, :]).view(1, 1, kernel_size, kernel_size)
    x_blurred = F.conv2d(x[None, None], kernel_2d, padding=kernel_size // 2)[0, 0]

    x_degraded = (x_blurred * atten + background).clamp(0.0, 1.0)
    x_noisy = torch.poisson(x_degraded * photon_scale) / photon_scale
    x_noisy = x_noisy + torch.randn_like(x_noisy) * read_noise_std
    return x_noisy.clamp(0.0, 1.0)


def degrade(x01, channel, level="severe", seed=0):
    """Degrade ``channel`` of every image in a (B, C, H, W) batch in [0, 1].

    Image ``i`` uses seed ``seed + i * C + channel``.
    """
    params = DEGRADATION_PRESETS[level]
    out = x01.clone()
    num_channels = x01.shape[1]
    for i in range(x01.shape[0]):
        out[i, channel] = degrade_channel(
            x01[i, channel], seed=int(seed) + i * num_channels + int(channel), **params
        )
    return out
