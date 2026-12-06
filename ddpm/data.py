import os

import torch
import torchvision
import torch.nn.functional as F
from torch.utils.data import Dataset
import tifffile as tiff

import utils


class InputNormalization:
    def __init__(self, mode, norm_low=None, norm_high=None):
        self.mode = mode
        self.norm_low = norm_low
        self.norm_high = norm_high

    def __call__(self, image):
        return utils.image_processing.normalize_image(
            image,
            mode=self.mode,
            norm_low=self.norm_low,
            norm_high=self.norm_high,
        )


class InversePercentileNormalization:
    def __init__(self, norm_low, norm_high):
        self.norm_low = norm_low
        self.norm_high = norm_high

    def __call__(self, image):
        low = torch.tensor(self.norm_low, device=image.device, dtype=image.dtype).view(
            -1, 1, 1
        )
        high = torch.tensor(
            self.norm_high, device=image.device, dtype=image.dtype
        ).view(-1, 1, 1)
        img = image * torch.clamp(high - low, min=1e-6) + low
        return img


class ValidRandomScaleCrop:
    def __init__(self, size, scale_range=(0.5, 1.5), min_mean_intensity=0.01, max_attempts=10):
        self.size = size if isinstance(size, tuple) else (size, size)
        self.scale_range = scale_range
        self.min_mean_intensity = min_mean_intensity
        self.max_attempts = max_attempts

    def __call__(self, img):
        _, h, w = img.shape
        crop_h, crop_w = self.size

        for _ in range(self.max_attempts):
            scale = torch.empty(1).uniform_(*self.scale_range).item()
            target_h = int(h * scale)
            target_w = int(w * scale)

            if target_h < crop_h or target_w < crop_w:
                scale = max(crop_h / h, crop_w / w)
                target_h = int(h * scale)
                target_w = int(w * scale)

            resized = F.interpolate(
                img.unsqueeze(0),
                size=(target_h, target_w),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)

            top = torch.randint(0, target_h - crop_h + 1, (1,)).item()
            left = torch.randint(0, target_w - crop_w + 1, (1,)).item()
            crop = resized[:, top : top + crop_h, left : left + crop_w]

            if crop.mean().item() > self.min_mean_intensity:
                return crop

        return crop


class CenterCrop:
    def __init__(self, size):
        self.size = size if isinstance(size, tuple) else (size, size)

    def __call__(self, img):
        _, h, w = img.shape
        crop_h, crop_w = self.size
        if h < crop_h or w < crop_w:
            raise ValueError(
                "Cannot center-crop validation image to a size larger than the image. "
                f"Got image (H,W)=({h},{w}), requested crop=({crop_h},{crop_w})."
            )
        top = (h - crop_h) // 2
        left = (w - crop_w) // 2
        return img[:, top : top + crop_h, left : left + crop_w]


class ScaleToRange:
    def __init__(self, option="minus_one_one"):
        self.option = option

    def __call__(self, img):
        return utils.image_processing.scale_to_range(img, self.option)


def get_train_transform(
    crop_size,
    scale_range,
    min_mean_intensity,
    normalization_mode,
    norm_low,
    norm_high,
    max_attempts=10,
):
    return torchvision.transforms.Compose(
        [
            ValidRandomScaleCrop(crop_size, scale_range, min_mean_intensity, max_attempts),
            torchvision.transforms.RandomHorizontalFlip(),
            torchvision.transforms.RandomVerticalFlip(),
            InputNormalization(normalization_mode, norm_low, norm_high),
            ScaleToRange(option="minus_one_one"),
        ]
    )


def get_validation_transform(crop_size, normalization_mode, norm_low, norm_high):
    return torchvision.transforms.Compose(
        [
            InputNormalization(normalization_mode, norm_low, norm_high),
            CenterCrop(crop_size),
            ScaleToRange(option="minus_one_one"),
        ]
    )


def get_eval_transform(norm_low, norm_high, option="zero_one"):
    return torchvision.transforms.Compose(
        [
            InversePercentileNormalization(norm_low, norm_high),
            ScaleToRange(option=option),
        ]
    )


def get_transforms(args, train_df):
    norm_low, norm_high = utils.image_processing.compute_percentile_norm_params(
        train_df,
        num_channels=args.num_channels,
        low_p=1,
        high_p=99,
        normalization_mode=args.normalization_mode,
    )

    train_transform = get_train_transform(
        crop_size=args.image_size,
        scale_range=args.scale_range,
        min_mean_intensity=args.min_crop_intensity,
        normalization_mode=args.normalization_mode,
        norm_low=norm_low,
        norm_high=norm_high,
        max_attempts=args.max_crop_attempts,
    )
    eval_transform = get_eval_transform(norm_low, norm_high)
    return train_transform, eval_transform, (norm_low, norm_high)


class FluoroTiffDataset(Dataset):
    def __init__(self, data_dir, data_df, transform=None, cache_images=False):
        self.data_dir = data_dir
        self.data_df = data_df
        self.transform = transform
        self.cache_images = bool(cache_images)
        self.cached_images = (
            [self._load_image(idx) for idx in range(len(self))]
            if self.cache_images
            else None
        )

    def __len__(self):
        return self.data_df.shape[0]

    def _load_image(self, idx):
        img_path = os.path.join(self.data_dir, self.data_df.iloc[idx]["file_name"])
        image = tiff.imread(img_path)
        image = torch.from_numpy(image).float()

        if image.ndim == 2:
            image = image.unsqueeze(0)
        elif image.ndim == 3:
            if image.shape[0] not in (1, 3, 4) and image.shape[-1] in (1, 3, 4):
                image = image.permute(2, 0, 1)
        return image

    def __getitem__(self, idx):
        image = (
            self.cached_images[idx].clone()
            if self.cached_images is not None
            else self._load_image(idx)
        )

        if self.transform:
            image = self.transform(image)
        return image
