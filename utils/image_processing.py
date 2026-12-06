import torch


NORMALIZATION_MODES = {"global_percentile", "local_percentile", "local_minmax"}
METRICS_DATA_RANGE_MODES = {"observed_minmax", "norm_bounds", "fixed"}
METRICS_GT_REFERENCE_MODES = {"clipped_norm_bounds", "raw"}


def _get_config_value(config, key, default):
    if not isinstance(config, dict):
        return default
    if key in config:
        return config[key]
    for section in ("validation", "metrics"):
        section_cfg = config.get(section)
        if isinstance(section_cfg, dict) and key in section_cfg:
            return section_cfg[key]
    return default


def resolve_normalization_mode(config, default="global_percentile"):
    """Resolve normalization.mode from nested configs, with legacy flat fallback."""
    if config is None:
        mode = default
    elif isinstance(config.get("normalization"), dict):
        mode = config["normalization"].get("mode", config.get("normalization_mode", default))
    else:
        mode = config.get("normalization_mode", default)
    return validate_normalization_mode(str(mode).strip())


def resolve_metrics_data_range_mode(config, default="observed_minmax"):
    raw_mode = _get_config_value(config, "metrics_data_range_mode", default)
    mode = str(raw_mode).strip().lower()
    aliases = {
        "observed": "observed_minmax",
        "minmax": "observed_minmax",
        "observed-minmax": "observed_minmax",
        "norm": "norm_bounds",
        "norm-bound": "norm_bounds",
        "norm-bounds": "norm_bounds",
    }
    mode = aliases.get(mode, mode)
    if mode not in METRICS_DATA_RANGE_MODES:
        raise ValueError(
            "metrics_data_range_mode must be one of "
            f"{sorted(METRICS_DATA_RANGE_MODES)}, got {raw_mode!r}."
        )
    return mode


def resolve_metrics_gt_reference(config, default="clipped_norm_bounds"):
    raw_mode = _get_config_value(config, "metrics_gt_reference", default)
    mode = str(raw_mode).strip().lower()
    aliases = {
        "clipped": "clipped_norm_bounds",
        "clip": "clipped_norm_bounds",
        "norm_bounds": "clipped_norm_bounds",
        "norm-bounds": "clipped_norm_bounds",
        "raw_gt": "raw",
    }
    mode = aliases.get(mode, mode)
    if mode not in METRICS_GT_REFERENCE_MODES:
        raise ValueError(
            "metrics_gt_reference must be one of "
            f"{sorted(METRICS_GT_REFERENCE_MODES)}, got {raw_mode!r}."
        )
    return mode


def validate_normalization_mode(normalization_mode):
    if normalization_mode not in NORMALIZATION_MODES:
        raise ValueError(
            f"Invalid normalization_mode '{normalization_mode}'. "
            f"Expected one of {sorted(NORMALIZATION_MODES)}."
        )
    return normalization_mode


def compute_percentile_norm_params(
    data_df,
    num_channels,
    low_p=1,
    high_p=99,
    normalization_mode="global_percentile",
):
    C = num_channels

    validate_normalization_mode(normalization_mode)
    if normalization_mode != "global_percentile":
        return [0.0] * C, [1.0] * C

    low_vals = []
    high_vals = []

    for ch in range(C):
        low_col = f"p{low_p}_ch{ch}"
        high_col = f"p{high_p}_ch{ch}"
        if low_col not in data_df.columns or high_col not in data_df.columns:
            raise ValueError(f"Missing columns: {low_col}, {high_col}")

        low_val = float(data_df[low_col].median())
        high_val = float(data_df[high_col].median())

        if high_val <= low_val:
            raise ValueError(
                f"Invalid percentile range for channel {ch}: "
                f"{low_col}={low_val}, {high_col}={high_val}"
            )

        low_vals.append(low_val)
        high_vals.append(high_val)

    return low_vals, high_vals


def percentile_normalization(image, low, high, eps=1e-6):
    low = torch.tensor(low, device=image.device, dtype=image.dtype).view(-1, 1, 1)
    high = torch.tensor(high, device=image.device, dtype=image.dtype).view(-1, 1, 1)

    img = (image - low) / torch.clamp(high - low, min=eps)
    return torch.clamp(img, 0, 1)


def compute_local_norm_params(image, mode, low_p=1, high_p=99, eps=1e-6):
    validate_normalization_mode(mode)
    if mode == "global_percentile":
        raise ValueError("compute_local_norm_params is only valid for local normalization modes.")

    if image.ndim < 3:
        raise ValueError(f"Expected image with channel dimension, got shape={tuple(image.shape)}")

    channels = image.shape[-3]
    flat = image.reshape(*image.shape[:-2], -1)

    if mode == "local_percentile":
        q = torch.tensor(
            [float(low_p) / 100.0, float(high_p) / 100.0],
            device=image.device,
            dtype=image.dtype,
        )
        bounds = torch.quantile(flat, q, dim=-1)
        low = bounds[0]
        high = bounds[1]
    else:
        low = flat.amin(dim=-1)
        high = flat.amax(dim=-1)

    invalid = (high - low) <= eps
    if invalid.any():
        low = torch.where(invalid, torch.zeros_like(low), low)
        high = torch.where(invalid, torch.ones_like(high), high)

    return low.reshape(*image.shape[:-3], channels), high.reshape(*image.shape[:-3], channels)


def normalize_image(image, mode, norm_low=None, norm_high=None, low_p=1, high_p=99, eps=1e-6):
    validate_normalization_mode(mode)
    if mode == "global_percentile":
        if norm_low is None or norm_high is None:
            raise ValueError("norm_low/norm_high are required for global_percentile normalization.")
        low = torch.tensor(norm_low, device=image.device, dtype=image.dtype)
        high = torch.tensor(norm_high, device=image.device, dtype=image.dtype)
    else:
        low, high = compute_local_norm_params(image, mode, low_p=low_p, high_p=high_p, eps=eps)

    view_shape = (*low.shape, 1, 1)
    img = (image - low.reshape(view_shape)) / torch.clamp(
        high.reshape(view_shape) - low.reshape(view_shape),
        min=eps,
    )
    return torch.clamp(img, 0, 1)
    
    
def scale_to_range(img, option="zero_one"):
    """
    Scale image to a specific range only if not already scaled.
    
    Args:
        img: Tensor - the input image
        option: str - "zero_one" to scale to [0, 1], "minus_one_one" to scale to [-1, 1]
    Returns:
        Scaled image tensor
    """
    img_min, img_max = img.min(), img.max()
    
    if option == "zero_one":
        return torch.clamp((img + 1.0) / 2.0, 0.0, 1.0)
    
    elif option == "minus_one_one":
        return torch.clamp(img, 0.0, 1.0) * 2.0 - 1.0
    else:
        raise ValueError(f"Unknown option: {option}")


def extract_patches(image, patch_size=256, stride=None):
    """
    Extract patches from an image with optional overlap and quality filtering.

    Args:
        image: torch.Tensor of shape (C, H, W) - the input image
        patch_size: int, size of each patch (default: 256)
        stride: int or None, step size for patch extraction. If None, uses patch_size (non-overlapping).
    Returns:
        patches: list of torch.Tensor patches
        metadata: list of dicts with 'y' and 'x' location for each patch
    """
    patches = []
    metadata = []
    C, H, W = image.shape
    stride = patch_size if stride is None else stride

    for y in range(0, H - patch_size + 1, stride):
        for x in range(0, W - patch_size + 1, stride):
            patch = image[:, y:y + patch_size, x:x + patch_size]
            patches.append(patch)
            metadata.append({'y': y, 'x': x})

    return patches, metadata
