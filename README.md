# Reliability-Mask Diffusion

Code for **"Diffusion-Based Inference for Heterogeneous Multichannel Fluorescence Imaging"** (I. Georvasilis et al.).

The repository implements **RM-DDPM**, a reliability-mask-conditioned denoising diffusion model for multichannel fluorescence microscopy. A single model trained on a gold-standard subset is used, at inference time, for four tasks:

1. Unconditional image generation
2. Missing-channel imputation
3. Degraded-channel restoration
4. Joint channel imputation and restoration

It also contains the standard DDPM used in the ablation study.

## Repository structure

```
rmcddpm/          RM-DDPM (proposed): model, reliability masking, training, inference
ddpm/             Standard DDPM (ablation without reliability-mask conditioning)
diffusion_utils.py  Model loading helpers

configs/train/    YAML training configs per method and dataset
data/             Gold-standard subset definition (QC metrics) and data splits
notebooks/        Demo notebooks, one per task (BBBC021v1)
utils/            Normalization, degradation model, data preparation and demo helpers
```

## Installation

```bash
git clone https://github.com/igeor/reliability-mask-diffusion.git
cd reliability-mask-diffusion
python -m venv env
# Windows: env\Scripts\activate    Linux/macOS: source env/bin/activate

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

## Data

All paths in the configs and notebooks are relative to the repository root:

| Folder      | Content                                                |
|-------------|--------------------------------------------------------|
| `datasets/` | Input images and metadata (place the datasets here)    |
| `output/`   | Training runs and model checkpoints                    |
| `results/`  | Outputs saved by the demo notebooks                    |

These folders are not tracked by git.

**BBBC021v1** (public). Download the Week10_40111 plate from the [Broad Bioimage Benchmark Collection](https://bbbc.broadinstitute.org/BBBC021) into `datasets/BBBC021/Week10_40111`, then:

```bash
python utils/merge_channels_to_merged_v2.py                                 # merge DAPI/Tubulin/Actin into multichannel TIFFs
python data/bbbc021/bbbc021_gold_pipeline.py --dataset_config <info.yaml>   # channel statistics + QC metrics
python data/bbbc021/bbbc021_splits.py --metadata <metadata.csv> --output <metadata_splits.csv>
```

The configs expect `datasets/BBBC021/Week10_40111_Merged_V2/metadata_splits_stats_qmetrics.csv`. The 10% split (`sp10`) is the one used in the paper.

***Col6a1*-Ki and Dnm1L-Mito** were acquired at the Institut de Recerca Sant Joan de Déu and cannot be shared publicly. Their configs are included so that the exact training settings are documented.

## Training

Models are trained from the repository root with a YAML config:

```bash
# RM-DDPM with curriculum masking (model used in the demo notebooks)
python rmcddpm/train.py --config configs/train/rmcddpm/training_config_bbbc021_sp10_curriculum.yaml

# RM-DDPM with direct masking (curriculum-masking ablation)
python rmcddpm/train.py --config configs/train/rmcddpm/training_config_bbbc021_sp10.yaml

# Standard DDPM (reliability-mask-conditioning ablation)
python ddpm/train.py --config configs/train/ddpm/training_config_bbbc021_sp10.yaml
```

Each run is written to `output/<alias>/` (the `alias` in the config) with its `config.yaml`, the normalization window and the `model.pth` / `ema_model.pth` weights.

## Inference

`rmcddpm/inference.py` implements the four tasks with one trained model:

```python
from rmcddpm import inference as rm

model, scheduler = rm.load_model("output/bbbc021/sp10/rmcddpm_vpred_curriculum")
norm_low, norm_high = rm.load_norm_bounds("output/bbbc021/sp10/rmcddpm_vpred_curriculum")
x = rm.to_model_range(rm.normalize(x_raw, norm_low, norm_high))       # (B, C, H, W) in [-1, 1]

samples = rm.generate(model, scheduler, num_samples=8)                # unconditional generation
y, std = rm.impute(model, scheduler, x, target_ch=1)                  # missing-channel imputation
y, std = rm.restore(model, scheduler, x, target_ch=2, t_start=600)    # degraded-channel restoration
y, s_m, s_d = rm.impute_and_restore(model, scheduler, x, missing_ch=1, degraded_ch=2)
```

For the standard DDPM of the ablation, load it with `rm.load_model(run_dir, conditional=False)` and pass `conditional=False` to the sampling functions.

## Demo notebooks

Run them from the `notebooks/` folder after training:

| Notebook | Task |
|----------|------|
| `01_unconditional_generation.ipynb`     | Generate new multichannel images |
| `02_missing_channel_imputation.ipynb`   | Reconstruct a withheld channel from the others |
| `03_degraded_channel_restoration.ipynb` | Restore a synthetically degraded channel (mild or severe) |
| `04_joint_imputation_restoration.ipynb` | Impute one channel and restore another in a single pass |

The degradation model used in the paper (optical blur, attenuation, background offset, Poisson–Gaussian noise) is in `utils/degradation.py`.
