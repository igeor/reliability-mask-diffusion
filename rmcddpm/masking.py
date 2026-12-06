import torch


def _normalize_case_probabilities(case_probabilities, device):
    if case_probabilities is None:
        return torch.full((7,), 1.0 / 7.0, device=device, dtype=torch.float32)

    if isinstance(case_probabilities, torch.Tensor):
        probs = case_probabilities.to(device=device, dtype=torch.float32)
    else:
        probs = torch.tensor(case_probabilities, device=device, dtype=torch.float32)
    if probs.numel() != 7:
        raise ValueError(
            "case_probabilities must have length 7 ordered as [b, c, d, e, f, g, h]."
        )

    probs = torch.clamp(probs, min=0.0)
    total = float(probs.sum().item())
    if total <= 0.0:
        raise ValueError("Sum of case_probabilities must be > 0.")
    return probs / total


def compute_curriculum_lambda(
    current_step,
    curriculum_warmup_steps=0,
    curriculum_full_steps=0,
    schedule="linear",
):
    if schedule != "linear":
        raise ValueError(f"Unsupported curriculum schedule: {schedule}")

    start = int(curriculum_warmup_steps)
    end = int(curriculum_full_steps)
    step = int(current_step)

    if end <= start:
        return 1.0 if step > start else 0.0
    if step <= start:
        return 0.0
    if step >= end:
        return 1.0
    return float(step - start) / float(end - start)


def get_active_mask_case_probabilities(
    current_step,
    device,
    masking_strategy="direct",
    direct_case_probabilities=None,
    easy_case_probabilities=None,
    curriculum_warmup_steps=0,
    curriculum_full_steps=0,
    curriculum_schedule="linear",
):
    p_target = _normalize_case_probabilities(direct_case_probabilities, device=device)

    if masking_strategy == "direct":
        return p_target, 1.0

    if masking_strategy != "curriculum":
        raise ValueError(
            "masking_strategy must be either 'direct' or 'curriculum'."
        )

    if easy_case_probabilities is None:
        raise ValueError(
            "mask_easy_case_probabilities must be provided when masking_strategy='curriculum'."
        )

    p_easy = _normalize_case_probabilities(easy_case_probabilities, device=device)
    lambda_e = compute_curriculum_lambda(
        current_step=current_step,
        curriculum_warmup_steps=curriculum_warmup_steps,
        curriculum_full_steps=curriculum_full_steps,
        schedule=curriculum_schedule,
    )
    probs = (1.0 - lambda_e) * p_easy + lambda_e * p_target
    return probs / probs.sum(), lambda_e


def _sample_num_masked_channels(num_channels, mode, device):
    if num_channels <= 1:
        return 1

    if mode == "single":
        return 1

    if mode == "multiple":
        if num_channels >= 3:
            return int(torch.randint(2, num_channels, (1,), device=device).item())
        # With C=2 there is no valid 2..C-1 set, so fallback to single.
        return 1

    if mode == "all":
        return num_channels

    raise ValueError(f"Unknown channel sampling mode: {mode}")


def _sample_rect_size(height, width, area_ratio_range, device):
    area_ratio = float(
        torch.empty(1, device=device).uniform_(
            float(area_ratio_range[0]), float(area_ratio_range[1])
        )
    )
    target_area = max(1, int(round(area_ratio * height * width)))

    # Random aspect ratio in [0.5, 2.0] to avoid degenerate strips.
    aspect = float(torch.empty(1, device=device).uniform_(0.5, 2.0))

    rect_h = int(round((target_area / max(aspect, 1e-8)) ** 0.5))
    rect_w = int(round((target_area * max(aspect, 1e-8)) ** 0.5))

    rect_h = max(1, min(rect_h, height))
    rect_w = max(1, min(rect_w, width))
    return rect_h, rect_w


def _mask_spatial_rectangle(mask_b, channel_indices, area_ratio_range, device):
    _, height, width = mask_b.shape
    rect_h, rect_w = _sample_rect_size(height, width, area_ratio_range, device=device)

    top_max = max(height - rect_h, 0)
    left_max = max(width - rect_w, 0)
    top = int(torch.randint(0, top_max + 1, (1,), device=device).item())
    left = int(torch.randint(0, left_max + 1, (1,), device=device).item())

    mask_b[channel_indices, top : top + rect_h, left : left + rect_w] = 0.0


def get_random_training_mask(
    x_0,
    small_area_ratio_range=(0.02, 0.10),
    large_area_ratio_range=(0.25, 0.60),
    case_probabilities=None,
):
    """
    Create binary conditioning masks with uniform sampling across cases b-h:
      b) small spatial area in 1 channel
      c) small spatial area in multiple channels
      d) large spatial area in 1 channel
      e) large spatial area in multiple channels
      f) full channel masking in 1 channel
      g) full channel masking in multiple channels
      h) full channel masking in all channels
    Case a (identity/no masking) is intentionally excluded.
    """
    batch_size, num_channels, _, _ = x_0.shape
    device = x_0.device
    mask = torch.ones_like(x_0, device=device)

    # Cases are ordered as: b, c, d, e, f, g, h.
    probs = _normalize_case_probabilities(case_probabilities, device=device)

    cases = torch.multinomial(probs, num_samples=batch_size, replacement=True)

    for b in range(batch_size):
        case_id = int(cases[b].item())

        if case_id in (0, 1, 2, 3):
            # Spatial masking in single or multiple channels.
            ch_mode = "single" if case_id in (0, 2) else "multiple"
            area_range = (
                small_area_ratio_range if case_id in (0, 1) else large_area_ratio_range
            )
            n_mask = _sample_num_masked_channels(num_channels, ch_mode, device=device)
            ch_indices = torch.randperm(num_channels, device=device)[:n_mask]
            _mask_spatial_rectangle(mask[b], ch_indices, area_range, device=device)
            continue

        if case_id == 4:
            # Single fully masked channel.
            n_mask = _sample_num_masked_channels(num_channels, "single", device=device)
        elif case_id == 5:
            # Multiple fully masked channels.
            n_mask = _sample_num_masked_channels(num_channels, "multiple", device=device)
        else:
            # All channels fully masked (extreme/unconditional).
            n_mask = _sample_num_masked_channels(num_channels, "all", device=device)

        ch_indices = torch.randperm(num_channels, device=device)[:n_mask]
        mask[b, ch_indices, :, :] = 0.0

    return mask
