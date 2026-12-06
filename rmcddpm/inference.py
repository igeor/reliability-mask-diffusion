"""Inference with RM-DDPM.

One trained reliability-mask-conditioned model performs four tasks:

* :func:`generate`  - unconditional image generation
* :func:`impute`    - missing-channel imputation
* :func:`restore`   - degraded-channel restoration
* :func:`impute_and_restore` - joint imputation and restoration

All sampling functions take and return tensors of shape (B, C, H, W) in the
model range [-1, 1]. The reliability mask has the same shape: 1 marks a
reliable (observed, clean) channel that is kept fixed through data
consistency, 0 marks a channel that the model has to generate.

Use :func:`normalize` / :func:`to_model_range` to go from raw intensities to
the model range, and :func:`from_model_range` / :func:`denormalize` back.
"""

import os

import torch
import yaml
from diffusers import DDIMScheduler, DDPMScheduler

# Normalization window of the BBBC021v1 (Week10_40111, 10% gold split) models.
# Training stores the window it used in the run's config.yaml; it is read from
# there by load_norm_bounds() and these values are only a fallback.
BBBC021_CHANNELS = ["DAPI", "Tubulin", "Actin"]
BBBC021_NORM_LOW = [720.0, 624.0, 728.0]
BBBC021_NORM_HIGH = [5680.0, 4064.0, 11576.0]


# --------------------------------------------------------------------------- #
# Model loading and normalization
# --------------------------------------------------------------------------- #

def load_model(run_dir, conditional=True, use_ema=True, checkpoint_step=None):
    """Load a trained model and its noise scheduler from a training run folder.

    Args:
        run_dir: Folder written by ``rmcddpm/train.py`` (or ``ddpm/train.py``),
            containing ``config.yaml`` and ``ema_model.pth`` / ``model.pth``.
        conditional: True for RM-DDPM (input = [x_t, mask, observed]),
            False for the standard DDPM used in the ablation.
        use_ema: Load the EMA weights.
        checkpoint_step: Load ``checkpoint_step_<N>`` instead of the final weights.

    Returns:
        (model, scheduler)
    """
    from diffusion_utils import load_diffusion_model

    return load_diffusion_model(
        run_dir,
        checkpoint_step=checkpoint_step,
        conditional=conditional,
        use_ema=use_ema,
    )


def load_norm_bounds(run_dir, default_low=BBBC021_NORM_LOW, default_high=BBBC021_NORM_HIGH):
    """Return the (norm_low, norm_high) intensity window saved with a training run."""
    config_path = os.path.join(run_dir, "config.yaml")
    if os.path.isfile(config_path):
        from diffusion_utils import _SafeConfigLoader

        with open(config_path, "r") as f:
            cfg = yaml.load(f, Loader=_SafeConfigLoader) or {}
        norm = cfg.get("normalization", {}) or {}
        low, high = norm.get("computed_norm_low"), norm.get("computed_norm_high")
        if low is not None and high is not None:
            return [float(v) for v in low], [float(v) for v in high]
    return list(default_low), list(default_high)


def _bounds(values, x):
    return torch.as_tensor(values, device=x.device, dtype=x.dtype).view(1, -1, 1, 1)


def normalize(x_raw, norm_low, norm_high):
    """Raw intensities -> [0, 1] with the training percentile window."""
    low, high = _bounds(norm_low, x_raw), _bounds(norm_high, x_raw)
    return ((x_raw - low) / (high - low)).clamp(0.0, 1.0)


def denormalize(x01, norm_low, norm_high):
    """[0, 1] -> raw intensities."""
    low, high = _bounds(norm_low, x01), _bounds(norm_high, x01)
    return x01.clamp(0.0, 1.0) * (high - low) + low


def to_model_range(x01):
    return x01.clamp(0.0, 1.0) * 2.0 - 1.0


def from_model_range(x_model):
    return (x_model.clamp(-1.0, 1.0) + 1.0) / 2.0


# --------------------------------------------------------------------------- #
# Sampling building blocks
# --------------------------------------------------------------------------- #

def _sampling_scheduler(scheduler, use_ddim, steps, device):
    """DDIM with ``steps`` steps, or ancestral DDPM over the full schedule."""
    if use_ddim:
        sampler = DDIMScheduler.from_config(scheduler.config)
        sampler.set_timesteps(int(steps), device=device)
    else:
        sampler = DDPMScheduler.from_config(scheduler.config)
        sampler.set_timesteps(int(sampler.config.num_train_timesteps), device=device)
    return sampler


def _generators(seed, batch_size, device):
    """One generator for the batch (int seed) or one per sample (list of seeds)."""
    if seed is None:
        return None, None
    if isinstance(seed, (list, tuple)):
        if len(seed) != batch_size:
            raise ValueError(f"Expected {batch_size} seeds, got {len(seed)}.")
        return None, [torch.Generator(device=device).manual_seed(int(s)) for s in seed]
    return torch.Generator(device=device).manual_seed(int(seed)), None


def _randn(shape, rng, rngs, like):
    if rngs is None:
        return torch.randn(shape, generator=rng, device=like.device, dtype=like.dtype)
    if shape[0] != len(rngs):
        raise ValueError(f"Batch size {shape[0]} does not match {len(rngs)} generators.")
    return torch.cat(
        [torch.randn((1, *shape[1:]), generator=g, device=like.device, dtype=like.dtype) for g in rngs],
        dim=0,
    )


def _repeat_seed(seed, repeat_idx):
    if seed is None:
        return None
    if isinstance(seed, (list, tuple)):
        return [int(s) + repeat_idx * 1_000_003 for s in seed]
    return int(seed) + repeat_idx


def _timestep_batch(timestep, x):
    return torch.full((x.shape[0],), int(timestep), device=x.device, dtype=torch.long)


def _denoise_step(model, sampler, x_t, timestep, mask, x_cond, conditional, eta, rng, rngs):
    """One reverse step x_t -> x_{t-1}. RM-DDPM sees [x_t, mask, observed]."""
    model_input = torch.cat([x_t, mask, x_cond], dim=1) if conditional else x_t
    model_output = model(model_input, _timestep_batch(timestep, x_t), return_dict=False)[0]

    if isinstance(sampler, DDIMScheduler):
        kwargs = {"eta": float(eta)}
        if float(eta) != 0.0 and rngs is not None:
            kwargs["variance_noise"] = _randn(x_t.shape, rng, rngs, x_t)
        else:
            kwargs["generator"] = rng
        return sampler.step(model_output, timestep, x_t, **kwargs).prev_sample
    return sampler.step(model_output, timestep, x_t, generator=rng).prev_sample


def _data_consistency(x_t, x_0, mask, sampler, next_timestep, noise):
    """Replace the reliable channels by the observation noised to the next timestep."""
    if next_timestep is None:
        target = x_0
    else:
        target = sampler.add_noise(x_0, noise, _timestep_batch(next_timestep, x_0))
    return mask * target + (1.0 - mask) * x_t


def _next(timesteps, idx):
    return timesteps[idx + 1] if idx + 1 < len(timesteps) else None


def _mean_std(samples):
    stack = torch.stack(samples, dim=0)
    std = stack.std(dim=0) if stack.shape[0] > 1 else torch.zeros_like(stack[0])
    return stack.mean(dim=0), std


def _apply_gain(x, channel, gain):
    """Multiply one channel by ``gain`` in [0, 1] space (compensates attenuation)."""
    if gain == 1.0:
        return x
    x = x.clone()
    ch01 = (x[:, channel:channel + 1] + 1.0) / 2.0
    x[:, channel:channel + 1] = (ch01 * gain).clamp(0.0, 1.0) * 2.0 - 1.0
    return x


# --------------------------------------------------------------------------- #
# Tasks
# --------------------------------------------------------------------------- #

@torch.no_grad()
def generate(
    model,
    scheduler,
    num_samples,
    num_channels=3,
    image_size=256,
    conditional=True,
    use_ddim=True,
    steps=50,
    eta=1.0,
    seed=0,
    device=None,
):
    """Unconditional generation: every channel is unreliable (mask = 0).

    Returns:
        (num_samples, num_channels, image_size, image_size) tensor in [-1, 1].
    """
    device = device or next(model.parameters()).device
    shape = (int(num_samples), int(num_channels), int(image_size), int(image_size))
    rng = torch.Generator(device=device).manual_seed(int(seed))
    sampler = _sampling_scheduler(scheduler, use_ddim, steps, device)

    x_t = torch.randn(shape, generator=rng, device=device)
    zeros = torch.zeros_like(x_t)
    for timestep in sampler.timesteps:
        x_t = _denoise_step(model, sampler, x_t, timestep, zeros, zeros, conditional, eta, rng, None)
    return x_t


@torch.no_grad()
def impute(
    model,
    scheduler,
    x,
    target_ch,
    use_ddim=True,
    steps=50,
    eta=1.0,
    seed=0,
    n_repeats=1,
    conditional=True,
):
    """Missing-channel imputation.

    The target channel starts from pure noise and is generated, conditioned on
    the remaining (reliable) channels, which are kept on their forward-noised
    trajectory at every step (data consistency).

    Args:
        x: (B, C, H, W) image in [-1, 1]; the content of ``target_ch`` is ignored.
        target_ch: Index of the missing channel.
        n_repeats: Number of independent samples averaged into the prediction.
        seed: int, or one seed per image for reproducible per-image results.

    Returns:
        (prediction, std): the image with ``target_ch`` imputed, and the
        per-pixel standard deviation of ``target_ch`` across repeats.
    """
    x_0 = x.clone()
    mask = torch.ones_like(x_0)
    mask[:, target_ch:target_ch + 1] = 0.0
    x_cond = x_0 * mask

    samples = []
    for repeat_idx in range(int(n_repeats)):
        rng, rngs = _generators(_repeat_seed(seed, repeat_idx), x.shape[0], x.device)
        sampler = _sampling_scheduler(scheduler, use_ddim, steps, x.device)
        timesteps = sampler.timesteps

        x_t = x_cond.clone()
        x_t[:, target_ch:target_ch + 1] = _randn(x_t[:, target_ch:target_ch + 1].shape, rng, rngs, x_t)
        consistency_noise = _randn(x_0.shape, rng, rngs, x_0)

        for idx, timestep in enumerate(timesteps):
            x_t = _denoise_step(model, sampler, x_t, timestep, mask, x_cond, conditional, eta, rng, rngs)
            x_t = _data_consistency(x_t, x_0, mask, sampler, _next(timesteps, idx), consistency_noise)

        samples.append(x_t[:, target_ch:target_ch + 1])

    mean, std = _mean_std(samples)
    y = x.clone()
    y[:, target_ch:target_ch + 1] = mean
    return y, std


@torch.no_grad()
def restore(
    model,
    scheduler,
    x,
    target_ch,
    t_start=600,
    use_ddim=True,
    steps=50,
    eta=1.0,
    input_gain=1.8,
    add_initial_noise=False,
    consistency=True,
    seed=0,
    n_repeats=10,
    conditional=True,
):
    """Degraded-channel restoration.

    The degraded channel is marked unreliable and refined by the reverse
    process from the intermediate timestep ``t_start``; the clean channels are
    kept fixed through data consistency. Defaults are the settings used in the
    paper for BBBC021v1.

    Args:
        x: (B, C, H, W) image in [-1, 1] whose ``target_ch`` is degraded.
        target_ch: Index of the degraded channel.
        t_start: Timestep the reverse process starts from (restoration strength).
        input_gain: Intensity gain applied to the degraded channel before
            restoration (compensates the attenuation of the degradation).
        add_initial_noise: Forward-noise the input to ``t_start`` before sampling.
        consistency: Keep the clean channels on their noised trajectory.

    Returns:
        (prediction, std) as in :func:`impute`.
    """
    x_0 = _apply_gain(x, target_ch, float(input_gain))
    mask = torch.ones_like(x_0)
    mask[:, target_ch:target_ch + 1] = 0.0
    x_cond = x_0 * mask

    samples = []
    for repeat_idx in range(int(n_repeats)):
        rng, rngs = _generators(_repeat_seed(seed, repeat_idx), x.shape[0], x.device)
        sampler = _sampling_scheduler(scheduler, use_ddim, steps, x.device)
        timesteps = sampler.timesteps[sampler.timesteps <= int(t_start)]
        if len(timesteps) == 0:
            raise ValueError(f"No sampling timesteps <= t_start={t_start}.")

        init_noise = _randn(x_0.shape, rng, rngs, x_0)
        consistency_noise = _randn(x_0.shape, rng, rngs, x_0)

        first_t = _timestep_batch(timesteps[0], x_0)
        x_t = sampler.add_noise(x_0, init_noise, first_t) if add_initial_noise else x_0.clone()
        if consistency:
            x_t = _data_consistency(x_t, x_0, mask, sampler, timesteps[0], consistency_noise)

        for idx, timestep in enumerate(timesteps):
            x_t = _denoise_step(model, sampler, x_t, timestep, mask, x_cond, conditional, eta, rng, rngs)
            if consistency:
                x_t = _data_consistency(x_t, x_0, mask, sampler, _next(timesteps, idx), consistency_noise)

        samples.append(x_t[:, target_ch:target_ch + 1])

    mean, std = _mean_std(samples)
    y = x.clone()
    y[:, target_ch:target_ch + 1] = mean
    return y, std


@torch.no_grad()
def impute_and_restore(
    model,
    scheduler,
    x,
    missing_ch,
    degraded_ch,
    t_split=500,
    use_ddim=True,
    steps=50,
    eta=1.0,
    input_gain=1.8,
    seed=0,
    n_repeats=1,
    conditional=True,
):
    """Joint imputation and restoration in a single reverse pass.

    Only the clean channel(s) are reliable. Two phases:

    1. t > ``t_split``: imputation only. The missing channel is generated from
       noise; the degraded channel is held at its observed value.
    2. t <= ``t_split``: the degraded channel is noised to ``t_split`` and both
       channels are denoised together.

    Args:
        x: (B, C, H, W) image in [-1, 1]; ``missing_ch`` content is ignored,
            ``degraded_ch`` holds the degraded observation.

    Returns:
        (prediction, std_missing, std_degraded)
    """
    x_0 = _apply_gain(x, degraded_ch, float(input_gain))
    mask = torch.ones_like(x_0)
    mask[:, missing_ch:missing_ch + 1] = 0.0
    mask[:, degraded_ch:degraded_ch + 1] = 0.0
    x_cond = x_0 * mask
    degraded = slice(degraded_ch, degraded_ch + 1)

    missing_samples, degraded_samples = [], []
    for repeat_idx in range(int(n_repeats)):
        rng, rngs = _generators(_repeat_seed(seed, repeat_idx), x.shape[0], x.device)
        sampler = _sampling_scheduler(scheduler, use_ddim, steps, x.device)
        phase1 = sampler.timesteps[sampler.timesteps > int(t_split)]
        phase2 = sampler.timesteps[sampler.timesteps <= int(t_split)]
        if len(phase2) == 0:
            raise ValueError(f"No sampling timesteps <= t_split={t_split}.")

        x_t = x_cond.clone()
        x_t[:, missing_ch:missing_ch + 1] = _randn(x_t[:, missing_ch:missing_ch + 1].shape, rng, rngs, x_t)
        x_t[:, degraded] = x_0[:, degraded]
        consistency_noise = _randn(x_0.shape, rng, rngs, x_0)

        # Phase 1: imputation only.
        for idx, timestep in enumerate(phase1):
            x_t = _denoise_step(model, sampler, x_t, timestep, mask, x_cond, conditional, eta, rng, rngs)
            next_t = phase1[idx + 1] if idx + 1 < len(phase1) else phase2[0]
            x_t = _data_consistency(x_t, x_0, mask, sampler, next_t, consistency_noise)
            x_t[:, degraded] = x_0[:, degraded]

        # Transition: bring the degraded channel to the t_split noise level.
        init_noise = _randn(x_0[:, degraded].shape, rng, rngs, x_0)
        x_t[:, degraded] = sampler.add_noise(x_0[:, degraded], init_noise, _timestep_batch(phase2[0], x_0))

        # Phase 2: joint imputation and restoration.
        for idx, timestep in enumerate(phase2):
            x_t = _denoise_step(model, sampler, x_t, timestep, mask, x_cond, conditional, eta, rng, rngs)
            x_t = _data_consistency(x_t, x_0, mask, sampler, _next(phase2, idx), consistency_noise)

        missing_samples.append(x_t[:, missing_ch:missing_ch + 1])
        degraded_samples.append(x_t[:, degraded])

    missing_mean, missing_std = _mean_std(missing_samples)
    degraded_mean, degraded_std = _mean_std(degraded_samples)
    y = x.clone()
    y[:, missing_ch:missing_ch + 1] = missing_mean
    y[:, degraded] = degraded_mean
    return y, missing_std, degraded_std
