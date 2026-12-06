"""Loading of trained diffusion models (RM-DDPM and standard DDPM)."""
import os
import yaml
from diffusers import DDPMScheduler, DDIMScheduler, UNet2DModel
import torch


class _SafeConfigLoader(yaml.SafeLoader):
    """Safe YAML loader extended to support legacy python tuple tags."""


def _construct_python_tuple(loader, node):
    return tuple(loader.construct_sequence(node))


_SafeConfigLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple", _construct_python_tuple
)


def _resolve_diffusion_paths(model_path, checkpoint_step=None):
    model_path = os.path.abspath(os.fspath(model_path))

    if os.path.isfile(os.path.join(model_path, "config.yaml")):
        run_dir = model_path
        checkpoint_dir = (
            os.path.join(run_dir, f"checkpoint_step_{checkpoint_step}")
            if checkpoint_step is not None
            else run_dir
        )
        return run_dir, checkpoint_dir

    if os.path.isfile(os.path.join(model_path, "model.pth")) or os.path.isfile(
        os.path.join(model_path, "ema_model.pth")
    ):
        checkpoint_dir = model_path
        search_dir = model_path
        while True:
            parent = os.path.dirname(search_dir)
            if parent == search_dir:
                break
            search_dir = parent
            if os.path.isfile(os.path.join(search_dir, "config.yaml")):
                return search_dir, checkpoint_dir

    raise FileNotFoundError(
        "Could not resolve diffusion run config/checkpoint paths from "
        f"model_path={model_path!r}. Expected either a run directory containing "
        "config.yaml, or a checkpoint directory containing model.pth/ema_model.pth "
        "under a run directory with config.yaml."
    )


def load_diffusion_model(model_path, checkpoint_step=None, conditional=False, use_ema=True):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    run_dir, checkpoint_dir = _resolve_diffusion_paths(model_path, checkpoint_step=checkpoint_step)

    # Load config.yaml robustly
    config_path = os.path.join(run_dir, 'config.yaml')
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Config file not found at {config_path}")
    with open(config_path, 'r') as f:
        model_config = yaml.load(f, Loader=_SafeConfigLoader)

    num_channels = int(model_config["model"]["num_channels"])
    in_channels = 3 * num_channels if conditional else num_channels
    model = UNet2DModel(
        sample_size=model_config["model"]["image_size"],
        in_channels=in_channels,
        out_channels=num_channels,
        block_out_channels=tuple(model_config["model"]["block_out_channels"]),
        down_block_types=tuple(model_config["model"]["down_block_types"]),
        up_block_types=tuple(model_config["model"]["up_block_types"]),
        layers_per_block=model_config["model"]["layers_per_block"],
        attention_head_dim=model_config["model"]["attention_head_dim"],
    ).to(device)
    

    model_weights_path = os.path.join(checkpoint_dir, 'model.pth')
    if use_ema:
        model_weights_path = os.path.join(checkpoint_dir, 'ema_model.pth')
    if not os.path.isfile(model_weights_path):
        raise FileNotFoundError(f"Model weights not found at {model_weights_path}")
    state_dict = torch.load(model_weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    # Define base noise scheduler for inference.
    scheduler = DDPMScheduler(
        num_train_timesteps=model_config["diffusion"]["num_train_timesteps"],
        beta_schedule=model_config["diffusion"]["beta_schedule"],
        prediction_type=model_config["diffusion"]["prediction_type"],
    )

    return model, scheduler

