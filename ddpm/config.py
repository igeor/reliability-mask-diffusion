import argparse
from pathlib import Path
from types import SimpleNamespace

import yaml

import utils


def parse_args():
    default_config = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "train"
        / "ddpm"
        / "training_config_bbbc021_sp10.yaml"
    )
    parser = argparse.ArgumentParser(description="Train baseline DDPM with YAML config.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(default_config),
        help=f"Path to training config yaml. Default: {default_config}",
    )
    return parser.parse_args()


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8-sig") as f:
        return yaml.safe_load(f)


def build_args_from_config(cfg):
    defaults = {
        "gold_col": "is_gold",
        "normalization_mode": "global_percentile",
        "cache_images": False,
        "max_crop_attempts": 10,
        "use_ddim": True,
        "pretrained": None,
        "effective_batch_size": None,
        "total_steps": None,
        "lambda_x0": 0.0,
    }
    flat = dict(defaults)

    required_sections = [
        "data",
        "model",
        "diffusion",
        "training",
        "optimizer",
        "augmentation",
        "checkpoint",
    ]

    for section in required_sections:
        if section not in cfg:
            raise ValueError(f"Missing required config section: '{section}'")
        flat.update(cfg[section])

    sampling_cfg = cfg.get("sampling", {})
    if isinstance(sampling_cfg, dict):
        flat.update(sampling_cfg)

    validation_cfg = cfg.get("validation", {})
    if isinstance(validation_cfg, dict):
        flat["validation"] = validation_cfg
        for key, value in validation_cfg.items():
            flat[f"validation_{key}"] = value

    flat["normalization_mode"] = utils.image_processing.resolve_normalization_mode(
        cfg,
        default=flat["normalization_mode"],
    )
    if isinstance(validation_cfg, dict):
        metrics_data_range_mode = utils.image_processing.resolve_metrics_data_range_mode(
            cfg
        )
        flat["validation_metrics_data_range_mode"] = metrics_data_range_mode
        flat["validation"]["metrics_data_range_mode"] = metrics_data_range_mode
        metrics_gt_reference = utils.image_processing.resolve_metrics_gt_reference(cfg)
        flat["validation_metrics_gt_reference"] = metrics_gt_reference
        flat["validation"]["metrics_gt_reference"] = metrics_gt_reference

    args = SimpleNamespace(**flat)

    if hasattr(args, "lr"):
        args.lr = float(args.lr)
    if not hasattr(args, "lr_scheduler"):
        raise ValueError(
            "Missing required config value: optimizer.lr_scheduler "
            "(choose one of: constant, linear, cosine)."
        )
    args.lr_scheduler = str(args.lr_scheduler).lower()
    if args.lr_scheduler not in {"constant", "linear", "cosine"}:
        raise ValueError(
            "optimizer.lr_scheduler must be one of: constant, linear, cosine. "
            f"Got: {args.lr_scheduler!r}"
        )
    if hasattr(args, "ema_decay"):
        args.ema_decay = float(args.ema_decay)
    if hasattr(args, "batch_size"):
        args.batch_size = int(args.batch_size)
    if hasattr(args, "lambda_x0"):
        args.lambda_x0 = float(args.lambda_x0)
    if args.total_steps is not None:
        args.total_steps = int(args.total_steps)
        if args.total_steps < 1:
            raise ValueError("training.total_steps must be >= 1 or null")
    if args.total_steps is None:
        raise ValueError(
            "Set training.total_steps to the number of optimizer steps to run"
        )
    if hasattr(args, "effective_batch_size") and args.effective_batch_size is not None:
        args.effective_batch_size = int(args.effective_batch_size)
    else:
        args.effective_batch_size = args.batch_size

    if args.effective_batch_size < args.batch_size:
        raise ValueError(
            "effective_batch_size must be greater than or equal to batch_size"
        )
    if args.effective_batch_size % args.batch_size != 0:
        raise ValueError(
            "effective_batch_size must be an exact multiple of batch_size "
            "so gradient_accumulation_steps can be computed automatically"
        )
    args.gradient_accumulation_steps = args.effective_batch_size // args.batch_size

    if hasattr(args, "scale_range"):
        args.scale_range = tuple(args.scale_range)
    if hasattr(args, "block_out_channels"):
        args.block_out_channels = tuple(args.block_out_channels)
    if hasattr(args, "down_block_types"):
        args.down_block_types = tuple(args.down_block_types)
    if hasattr(args, "up_block_types"):
        args.up_block_types = tuple(args.up_block_types)

    return args
