import copy
import os
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import yaml
from accelerate import Accelerator
from diffusers.optimization import (
    get_constant_schedule_with_warmup,
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)
from tqdm import tqdm

from data import FluoroTiffDataset, get_transforms
from masking import get_active_mask_case_probabilities, get_random_training_mask
from model import (
    build_noise_scheduler,
    build_unet,
    compute_target,
    ema_update,
    load_pretrained,
    maybe_load_pretrained,
)
import utils


def _build_lr_scheduler(optimizer, args):
    scheduler_name = args.lr_scheduler
    if scheduler_name == "constant":
        return get_constant_schedule_with_warmup(
            optimizer,
            num_warmup_steps=args.warmup_steps,
        )
    if scheduler_name == "linear":
        return get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=args.warmup_steps,
            num_training_steps=args.planned_train_steps,
        )
    if scheduler_name == "cosine":
        return get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=args.warmup_steps,
            num_training_steps=args.planned_train_steps,
        )
    raise ValueError(
        "optimizer.lr_scheduler must be one of: constant, linear, cosine. "
        f"Got: {scheduler_name!r}"
    )


def _setup_output_dirs(args):
    output_dir = os.path.join(args.output_dir, args.alias)
    if os.path.exists(output_dir):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(args.output_dir, f"{args.alias}_{timestamp}")

    os.makedirs(output_dir, exist_ok=True)
    losses_file = os.path.join(output_dir, "losses.txt")
    with open(losses_file, "w") as f:
        f.write("step,loss,loss_diffusion,loss_x0,lambda_x0,mask_lambda,mask_probs\n")
    return output_dir, losses_file


def _predict_x0_from_model_output(noise_scheduler, x_t, model_output, timesteps, pred_type):
    alpha_t = noise_scheduler.alphas_cumprod[timesteps].to(
        device=x_t.device,
        dtype=x_t.dtype,
    ).view(-1, 1, 1, 1)
    sqrt_alpha_t = torch.sqrt(alpha_t)
    sqrt_one_minus_alpha_t = torch.sqrt(1.0 - alpha_t)

    if pred_type == "epsilon":
        return (x_t - sqrt_one_minus_alpha_t * model_output) / sqrt_alpha_t
    if pred_type == "v_prediction":
        return sqrt_alpha_t * x_t - sqrt_one_minus_alpha_t * model_output
    if pred_type == "sample":
        return model_output
    raise ValueError(pred_type)


def _save_config_snapshot(output_dir, cfg, norm_low, norm_high):
    cfg_to_save = copy.deepcopy(cfg)
    cfg_to_save.setdefault("normalization", {})
    cfg_to_save["normalization"]["computed_norm_low"] = np.asarray(norm_low).tolist()
    cfg_to_save["normalization"]["computed_norm_high"] = np.asarray(norm_high).tolist()

    config_file = os.path.join(output_dir, "config.yaml")
    with open(config_file, "w") as f:
        yaml.safe_dump(cfg_to_save, f, sort_keys=False)


def _save_checkpoint(checkpoint_dir, model, ema_model, accelerator):
    os.makedirs(checkpoint_dir, exist_ok=True)
    torch.save(accelerator.unwrap_model(model).state_dict(), os.path.join(checkpoint_dir, "model.pth"))
    torch.save(ema_model.state_dict(), os.path.join(checkpoint_dir, "ema_model.pth"))



def _hold_out_validation_samples(train_df, args):
    """Drop the validation.val_samples images that were held out during training."""
    train_df = train_df.reset_index(drop=True)
    enabled = bool(getattr(args, "validation_enabled", False))
    val_samples = int(getattr(args, "validation_val_samples", 0) or 0) if enabled else 0
    if val_samples <= 0:
        return train_df
    if val_samples >= len(train_df):
        raise ValueError(
            f"validation.val_samples={val_samples} must be smaller than the number of gold images ({len(train_df)})."
        )
    indices = np.random.default_rng(int(args.seed)).permutation(len(train_df))
    return train_df.iloc[indices[val_samples:]].reset_index(drop=True)


def train_rmcddpm(args, cfg):
    utils.seed.set_manual_seed(args.seed)
    gradient_accumulation_steps = int(getattr(args, "gradient_accumulation_steps", 1))
    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be >= 1")
    accelerator = Accelerator(
        mixed_precision="fp16",
        gradient_accumulation_steps=gradient_accumulation_steps,
    )
    device = accelerator.device

    data_df = pd.read_csv(args.metadata)
    train_df = data_df[data_df[args.gold_col] == True]
    # Hold out the same images as the original runs (validation.val_samples), so the
    # training set matches the one used in the paper.
    train_df = _hold_out_validation_samples(train_df, args)

    output_dir, losses_file = _setup_output_dirs(args)

    train_transform, _, (norm_low, norm_high) = get_transforms(args, train_df)
    print(f"Normalization mode: {args.normalization_mode}")
    print(f"Normalization parameters: low={norm_low}, high={norm_high}")
    _save_config_snapshot(output_dir, cfg, norm_low, norm_high)
    print(
        "Training batch sizes: "
        f"batch_size={args.batch_size}, "
        f"effective_batch_size={args.effective_batch_size}, "
        f"gradient_accumulation_steps={gradient_accumulation_steps}, "
        f"effective_batch_global="
        f"{args.effective_batch_size * accelerator.num_processes}"
    )

    train_dataset = FluoroTiffDataset(
        data_dir=args.data_dir,
        data_df=train_df,
        transform=train_transform,
        cache_images=args.cache_images,
    )
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
    )
    total_steps_limit = int(args.total_steps)
    args.planned_train_steps = total_steps_limit
    print(f"Training stop limit: total_steps={total_steps_limit}")
    model = build_unet(args)
    model = load_pretrained(model, args.pretrained)
    noise_scheduler = build_noise_scheduler(args)
    model.to(device)

    ema_model = copy.deepcopy(model)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ema_model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    lr_scheduler = _build_lr_scheduler(optimizer, args)

    model, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, lr_scheduler
    )

    global_step = 0
    model.train()
    train_dataloader_cycle = iter(train_dataloader)
    pbar = tqdm(total=args.planned_train_steps, desc="Training", position=1, leave=False, dynamic_ncols=True)

    while global_step < total_steps_limit:
        try:
            batch = next(train_dataloader_cycle)
        except StopIteration:
            train_dataloader_cycle = iter(train_dataloader)
            batch = next(train_dataloader_cycle)

        x_0 = batch.to(device)
        batch_size = x_0.shape[0]
        case_probabilities, curriculum_lambda = get_active_mask_case_probabilities(
            current_step=global_step,
            device=device,
            masking_strategy=getattr(args, "masking_strategy", "direct"),
            direct_case_probabilities=getattr(args, "mask_case_probabilities", None),
            easy_case_probabilities=getattr(args, "mask_easy_case_probabilities", None),
            curriculum_warmup_steps=getattr(args, "mask_curriculum_warmup_steps", 0),
            curriculum_full_steps=getattr(args, "mask_curriculum_full_steps", 0),
            curriculum_schedule=getattr(args, "mask_curriculum_schedule", "linear"),
        )
        mask = get_random_training_mask(
            x_0,
            small_area_ratio_range=getattr(args, "mask_small_area_ratio_range", (0.02, 0.10)),
            large_area_ratio_range=getattr(args, "mask_large_area_ratio_range", (0.25, 0.60)),
            case_probabilities=case_probabilities,
        )
        noise = torch.randn_like(x_0)
        timesteps = torch.randint(
            0,
            noise_scheduler.config.num_train_timesteps,
            (batch_size,),
            device=device,
            dtype=torch.int64,
        )
        noisy = noise_scheduler.add_noise(x_0, noise, timesteps)
        mask_x0 = mask * x_0
        model_input = torch.cat([noisy, mask, mask_x0], dim=1)
        

        did_optimizer_step = False
        with accelerator.accumulate(model):
            model_output = model(model_input, timesteps, return_dict=False)[0]
            target = compute_target(
                noise_scheduler,
                x_0,
                noise,
                timesteps,
                pred_type=args.prediction_type,
            )
            region = 1.0 - mask
            mse = (model_output - target) ** 2
            loss_diffusion = (mse * region).sum() / (region.sum() + 1e-8)
            x0_pred = _predict_x0_from_model_output(
                noise_scheduler,
                noisy,
                model_output,
                timesteps,
                pred_type=args.prediction_type,
            )
            loss_x0 = (torch.abs(x0_pred - x_0) * region).sum() / (region.sum() + 1e-8)
            lambda_x0 = float(getattr(args, "lambda_x0", 0.0))
            loss = loss_diffusion + lambda_x0 * loss_x0
            accelerator.backward(loss)

            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()

            if accelerator.sync_gradients:
                ema_update(model, ema_model, args.ema_decay)
                global_step += 1
                did_optimizer_step = True
                pbar.update(1)

                with open(losses_file, "a") as f:
                    probs_str = "|".join(
                        f"{float(p):.6f}" for p in case_probabilities.detach().cpu().tolist()
                    )
                    f.write(
                        f"{global_step},{loss.item():.6f},"
                        f"{loss_diffusion.item():.6f},{loss_x0.item():.6f},"
                        f"{lambda_x0:.6f},"
                        f"{curriculum_lambda:.6f},\"{probs_str}\"\n"
                    )


    pbar.close()
    torch.save(accelerator.unwrap_model(model).state_dict(), os.path.join(output_dir, "model.pth"))
    torch.save(ema_model.state_dict(), os.path.join(output_dir, "ema_model.pth"))
