from pathlib import Path

import torch
from diffusers import DDPMScheduler, UNet2DModel

OPENAI_256_UNCOND_REPO_ID = "ydshieh/256x256_diffusion_uncond_from_blended_diffusion"
OPENAI_256_UNCOND_FILENAME = "256x256_diffusion_uncond.pt"


def build_unet(args):
    return UNet2DModel(
        sample_size=args.image_size,
        in_channels=3 * args.num_channels,
        out_channels=args.num_channels,
        block_out_channels=args.block_out_channels,
        down_block_types=args.down_block_types,
        up_block_types=args.up_block_types,
        layers_per_block=args.layers_per_block,
        attention_head_dim=args.attention_head_dim,
    )


def _resolve_local_checkpoint(pretrained_path):
    pretrained_path = Path(pretrained_path).expanduser()
    candidates = [pretrained_path]
    if pretrained_path.is_dir():
        candidates = [
            pretrained_path / "model.pth",
            pretrained_path / "ema_model.pth",
            pretrained_path / OPENAI_256_UNCOND_FILENAME,
        ]

    for checkpoint_file in candidates:
        if checkpoint_file.exists():
            return str(checkpoint_file)

    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Pretrained checkpoint not found. Searched: {searched}")


def _resolve_hf_checkpoint(pretrained):
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "Loading pretrained checkpoints from Hugging Face requires "
            "`huggingface_hub`. It is usually installed with diffusers; "
            "otherwise install it with `pip install huggingface_hub`."
        ) from exc

    repo_id = OPENAI_256_UNCOND_REPO_ID
    filename = OPENAI_256_UNCOND_FILENAME

    if isinstance(pretrained, dict):
        repo_id = pretrained.get("repo_id", repo_id)
        filename = pretrained.get("filename", filename)
    elif isinstance(pretrained, str) and pretrained not in {
        "hf",
        "huggingface",
        "openai-256",
        "openai_256",
        OPENAI_256_UNCOND_FILENAME,
    }:
        if "::" in pretrained:
            repo_id, filename = pretrained.split("::", 1)
        elif "/" in pretrained:
            repo_id = pretrained
        else:
            filename = pretrained

    print(f"Downloading pretrained checkpoint from Hugging Face: {repo_id}/{filename}")
    return hf_hub_download(repo_id=repo_id, filename=filename)


def _resolve_pretrained_checkpoint(pretrained):
    if pretrained is None:
        return None

    if isinstance(pretrained, dict):
        source = str(pretrained.get("source", "local")).lower()
        if source in {"hf", "huggingface", "hub"}:
            return _resolve_hf_checkpoint(pretrained)
        if source == "local":
            path = pretrained.get("path") or pretrained.get("checkpoint")
            if path is None:
                raise ValueError("Local pretrained config requires `path` or `checkpoint`.")
            return _resolve_local_checkpoint(path)
        raise ValueError("pretrained.source must be one of: local, hf, huggingface, hub")

    pretrained = str(pretrained)
    if pretrained.lower() in {
        "hf",
        "huggingface",
        "openai-256",
        "openai_256",
        OPENAI_256_UNCOND_FILENAME,
    }:
        return _resolve_hf_checkpoint(pretrained.lower())

    if pretrained.startswith("hf://"):
        return _resolve_hf_checkpoint(pretrained[len("hf://") :])

    return _resolve_local_checkpoint(pretrained)


def _extract_state_dict(checkpoint):
    if not isinstance(checkpoint, dict):
        return checkpoint

    for key in ("state_dict", "model_state_dict", "model", "ema", "ema_state_dict"):
        value = checkpoint.get(key)
        if isinstance(value, dict):
            return value

    return checkpoint


def _strip_known_prefixes(key):
    for prefix in ("module.", "model.", "unet."):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


_LEGACY_ATTENTION_RENAMES = {
    ".query.": ".to_q.",
    ".key.": ".to_k.",
    ".value.": ".to_v.",
    ".proj_attn.": ".to_out.0.",
}


def _remap_legacy_attention_key(key):
    for old, new in _LEGACY_ATTENTION_RENAMES.items():
        if old in key:
            return key.replace(old, new)
    return key


def _adapt_conv_in_weight(pretrained_weight, model_weight):
    """Tile pretrained conv_in weights into the first input-channel group and
    zero-init the rest, so extra conditioning channels start as no-ops."""
    out_c, in_c, kh, kw = pretrained_weight.shape
    model_out_c, model_in_c, model_kh, model_kw = model_weight.shape
    if (out_c, kh, kw) != (model_out_c, model_kh, model_kw):
        return None
    if model_in_c % in_c != 0:
        return None

    adapted = torch.zeros_like(model_weight)
    adapted[:, :in_c] = pretrained_weight
    return adapted


def load_pretrained(model, pretrained):
    checkpoint_file = _resolve_pretrained_checkpoint(pretrained)
    if checkpoint_file is None:
        return model

    print(f"Loading pretrained model from {checkpoint_file}")
    checkpoint = torch.load(checkpoint_file, map_location="cpu")
    pretrained_state = _extract_state_dict(checkpoint)
    model_state = model.state_dict()
    loaded_keys = []
    skipped_keys = []
    missing_keys = []

    for checkpoint_key, value in pretrained_state.items():
        model_key = _strip_known_prefixes(checkpoint_key)
        if model_key not in model_state:
            model_key = _remap_legacy_attention_key(model_key)
        if model_key in model_state:
            if hasattr(value, "shape") and value.shape == model_state[model_key].shape:
                model_state[model_key] = value
                loaded_keys.append(model_key)
            elif model_key == "conv_in.weight" and hasattr(value, "shape"):
                adapted = _adapt_conv_in_weight(value, model_state[model_key])
                if adapted is not None:
                    model_state[model_key] = adapted
                    loaded_keys.append(model_key)
                else:
                    skipped_keys.append((checkpoint_key, model_key))
            else:
                skipped_keys.append((checkpoint_key, model_key))
        else:
            missing_keys.append(checkpoint_key)

    model.load_state_dict(model_state)
    print(f"Loaded {len(loaded_keys)} keys from pretrained checkpoint.")
    if skipped_keys:
        print("Skipped keys due to shape mismatch:")
        for checkpoint_key, model_key in skipped_keys:
            print(
                f"  {model_key}: pretrained {pretrained_state[checkpoint_key].shape} "
                f"-> model {model_state[model_key].shape}"
            )
    if missing_keys:
        print(f"Skipped {len(missing_keys)} keys not present in this model.")
    if len(loaded_keys) == 0:
        print(
            "Warning: no checkpoint keys matched this model. "
            "OpenAI guided-diffusion checkpoints are not architecture-compatible "
            "with diffusers.UNet2DModel without a key/architecture conversion."
        )

    return model


def maybe_load_pretrained(model, pretrained):
    return load_pretrained(model, pretrained)


def build_noise_scheduler(args):
    return DDPMScheduler(
        num_train_timesteps=args.num_train_timesteps,
        beta_schedule=args.beta_schedule,
        prediction_type=args.prediction_type,
    )


def ema_update(model, ema_model, decay):
    model_params = dict(model.named_parameters())
    ema_params = dict(ema_model.named_parameters())
    for name in model_params.keys():
        ema_params[name].data.mul_(decay).add_(model_params[name].data, alpha=1.0 - decay)


def compute_target(noise_scheduler, x_0, noise, timesteps, pred_type="sample"):
    if pred_type == "epsilon":
        return noise
    if pred_type == "sample":
        return x_0
    if pred_type == "v_prediction":
        alpha_t = noise_scheduler.alphas_cumprod[timesteps].view(-1, 1, 1, 1)
        return torch.sqrt(alpha_t) * noise - torch.sqrt(1 - alpha_t) * x_0
    raise ValueError(pred_type)
