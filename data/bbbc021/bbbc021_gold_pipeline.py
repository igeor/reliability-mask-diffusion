import argparse
import os

import numpy as np
import pandas as pd
import tifffile as tiff
import yaml
from tqdm import tqdm


def sbr(channel: np.ndarray, bg_q: float = 0.1) -> float:
    bg = np.quantile(channel, bg_q)
    sig = np.mean(channel)
    return float((sig + 1e-8) / (bg + 1e-8))


def saturation_rate(channel: np.ndarray, sat_q: float = 0.999) -> float:
    thr = np.quantile(channel, sat_q)
    return float(np.mean(channel >= thr))


def low_signal_rate(channel: np.ndarray, low_q: float = 0.05) -> float:
    thr = np.quantile(channel, low_q)
    return float(np.mean(channel <= thr))


def sharpness_lap_var(channel: np.ndarray) -> float:
    x = channel.astype(np.float32)
    lap = (
        -4 * x
        + np.roll(x, 1, 0)
        + np.roll(x, -1, 0)
        + np.roll(x, 1, 1)
        + np.roll(x, -1, 1)
    )
    return float(np.var(lap))


def snr_proxy(channel: np.ndarray, bg_q: float = 0.1) -> float:
    x = channel.astype(np.float32)
    bg = x[x <= np.quantile(x, bg_q)]
    if bg.size < 10:
        return 0.0
    signal_mean = float(np.mean(x))
    bg_std = float(np.std(bg))
    return signal_mean / (bg_std + 1e-8)


def skewness(channel: np.ndarray) -> float:
    x = channel.astype(np.float32)
    n = x.size
    mean = np.mean(x)
    std = np.std(x) + 1e-8
    return float(np.sum((x - mean) ** 3) / (n * (std ** 3)))


def var_coeff(channel: np.ndarray) -> float:
    x = channel.astype(np.float32)
    mean = np.mean(x) + 1e-8
    std = np.std(x)
    return float(std / mean)


def percentile_spread(channel: np.ndarray, p_low: float = 1, p_high: float = 99) -> float:
    x = channel.astype(np.float32)
    return float(np.percentile(x, p_high) - np.percentile(x, p_low))


def median_intensity(channel: np.ndarray) -> float:
    x = channel.astype(np.float32)
    return float(np.median(x))


def iqr(channel: np.ndarray) -> float:
    x = channel.astype(np.float32)
    q75, q25 = np.percentile(x, [75, 25])
    return float(q75 - q25)


def robust_cv(channel: np.ndarray) -> float:
    x = channel.astype(np.float32)
    med = np.median(x) + 1e-8
    q75, q25 = np.percentile(x, [75, 25])
    return float((q75 - q25) / med)


def kurtosis(channel: np.ndarray) -> float:
    x = channel.astype(np.float32)
    mean = np.mean(x)
    std = np.std(x) + 1e-8
    return float(np.mean(((x - mean) / std) ** 4))


def zero_fraction(channel: np.ndarray, eps: float = 0) -> float:
    x = channel.astype(np.float32)
    return float(np.mean(x <= eps))


def max_fraction(channel: np.ndarray) -> float:
    x = channel.astype(np.float32)
    mx = np.max(x)
    return float(np.mean(x >= mx))


def dynamic_range_usage(channel: np.ndarray) -> float:
    x = channel.astype(np.float32)
    return float(np.percentile(x, 99.9) - np.percentile(x, 0.1))


def tenengrad(channel: np.ndarray) -> float:
    x = channel.astype(np.float32)
    gx = np.roll(x, -1, axis=1) - np.roll(x, 1, axis=1)
    gy = np.roll(x, -1, axis=0) - np.roll(x, 1, axis=0)
    return float(np.mean(gx * gx + gy * gy))


def brenner_focus(channel: np.ndarray) -> float:
    x = channel.astype(np.float32)
    diff = x[:, 2:] - x[:, :-2]
    return float(np.mean(diff * diff))


def compute_qc_metrics(channel: np.ndarray) -> dict:
    return {
        "sbr": sbr(channel),
        "saturation_rate": round(saturation_rate(channel), 4),
        "low_signal_rate": round(low_signal_rate(channel), 4),
        "sharpness_lap_var": round(sharpness_lap_var(channel), 4),
        "snr_proxy": round(snr_proxy(channel), 4),
        "skewness": round(skewness(channel), 4),
        "var_coeff": round(var_coeff(channel), 4),
        "percentile_spread": round(percentile_spread(channel), 4),
        "median_intensity": round(median_intensity(channel), 4),
        "iqr": round(iqr(channel), 4),
        "robust_cv": round(robust_cv(channel), 4),
        "kurtosis": round(kurtosis(channel), 4),
        "zero_fraction": round(zero_fraction(channel), 4),
        "max_fraction": round(max_fraction(channel), 4),
        "dynamic_range_usage": round(dynamic_range_usage(channel), 4),
        "tenengrad": round(tenengrad(channel), 4),
        "brenner_focus": round(brenner_focus(channel), 4),
    }


def build_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute channel stats + QC metrics."
    )
    parser.add_argument(
        "--dataset_config",
        type=str,
        default=r"data/col6/info.yaml",
        help="Path to dataset config YAML file.",
    )
    parser.add_argument(
        "--max_rows",
        type=int,
        default=None,
        help="Optional cap on number of metadata rows to process.",
    )
    return parser.parse_args()


def read_tiff(image_path: str) -> np.ndarray:
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image file not found at {image_path}")
    return tiff.imread(image_path)


def standardize_to_hwc(img: np.ndarray) -> np.ndarray:
    """Standardize image layout to HWC.

    Supports:
    - HW -> HWC (single channel)
    - HWC (kept as-is)
    - CHW -> HWC
    """
    arr = np.asarray(img)
    arr = np.squeeze(arr)

    if arr.ndim == 2:
        return arr[..., None]

    if arr.ndim != 3:
        raise ValueError(f"Unsupported image shape: {arr.shape}. Expected 2D or 3D TIFF.")

    # CHW -> HWC
    if arr.shape[0] <= 4 and arr.shape[1] > 4 and arr.shape[2] > 4:
        return np.transpose(arr, (1, 2, 0))

    # HWC
    if arr.shape[2] <= 4 and arr.shape[0] > 4 and arr.shape[1] > 4:
        return arr

    # Ambiguous: default to HWC to preserve current behavior.
    return arr


def compute_stats_and_metrics(meta_df: pd.DataFrame, data_dir: str):
    sample_img = standardize_to_hwc(read_tiff(os.path.join(data_dir, meta_df.iloc[0]["file_name"])))
    n_channels = sample_img.shape[-1]
    metric_names = list(compute_qc_metrics(sample_img[..., 0]).keys())

    means = [[] for _ in range(n_channels)]
    stds = [[] for _ in range(n_channels)]
    p1s = [[] for _ in range(n_channels)]
    p5s = [[] for _ in range(n_channels)]
    p95s = [[] for _ in range(n_channels)]
    p99s = [[] for _ in range(n_channels)]
    metrics = {name: [[] for _ in range(n_channels)] for name in metric_names}

    for fname in tqdm(meta_df["file_name"], total=len(meta_df)):
        img = standardize_to_hwc(read_tiff(os.path.join(data_dir, fname)))
        if img.shape[-1] != n_channels:
            raise ValueError(f"Image {fname} has {img.shape[-1]} channels, expected {n_channels}.")

        img_f = img.astype(np.float64, copy=False)
        flat = img_f.reshape(-1, n_channels)
        for c in range(n_channels):
            ch_pixels = flat[:, c]
            means[c].append(float(np.mean(ch_pixels)))
            stds[c].append(float(np.std(ch_pixels)))
            p1s[c].append(float(np.percentile(ch_pixels, 1)))
            p5s[c].append(float(np.percentile(ch_pixels, 5)))
            p95s[c].append(float(np.percentile(ch_pixels, 95)))
            p99s[c].append(float(np.percentile(ch_pixels, 99)))

            ch_metrics = compute_qc_metrics(img[..., c])
            for metric_name in metric_names:
                metrics[metric_name][c].append(float(ch_metrics[metric_name]))

    extra_cols = {}
    for c in range(n_channels):
        extra_cols[f"mean_ch{c}"] = means[c]
        extra_cols[f"std_ch{c}"] = stds[c]
        extra_cols[f"p1_ch{c}"] = p1s[c]
        extra_cols[f"p5_ch{c}"] = p5s[c]
        extra_cols[f"p95_ch{c}"] = p95s[c]
        extra_cols[f"p99_ch{c}"] = p99s[c]

    for metric_name in metric_names:
        for c in range(n_channels):
            extra_cols[f"{metric_name}_ch{c}"] = metrics[metric_name][c]

    # Add all computed columns in one batch to avoid DataFrame fragmentation.
    meta_df = pd.concat([meta_df, pd.DataFrame(extra_cols, index=meta_df.index)], axis=1)

    return meta_df, n_channels


def main() -> None:
    args = build_args()

    if not os.path.isfile(args.dataset_config):
        raise FileNotFoundError(f"Dataset config file not found: {args.dataset_config}")
    with open(args.dataset_config, "r") as f:
        config = yaml.safe_load(f)

    data_dir = config.get("data_dir")
    metadata_csv = config.get("metadata")
    if not data_dir or not os.path.isdir(data_dir):
        raise ValueError(f"Data directory not found or not specified in config: {data_dir}")
    if not metadata_csv or not os.path.isfile(metadata_csv):
        raise ValueError(f"Metadata CSV file not found or not specified in config: {metadata_csv}")

    meta_df = pd.read_csv(metadata_csv)
    if meta_df.empty:
        raise ValueError("Metadata CSV is empty.")
    if args.max_rows is not None:
        if args.max_rows <= 0:
            raise ValueError("max_rows must be > 0 when provided")
        meta_df = meta_df.head(args.max_rows)

    meta_df, n_channels = compute_stats_and_metrics(meta_df, data_dir)

    metadata_norm = config.get("metadata_norm") or os.path.splitext(metadata_csv)[0] + "_stats.csv"
    meta_df.to_csv(metadata_norm, index=False)
    print(f"Saved channel mean/std metadata to: {metadata_norm}")

    metadata_qc = config.get("metadata_qc") or os.path.splitext(metadata_norm)[0] + "_qmetrics.csv"
    meta_df.to_csv(metadata_qc, index=False)
    print(f"Saved channel quality metrics metadata to: {metadata_qc}")


if __name__ == "__main__":
    main()
