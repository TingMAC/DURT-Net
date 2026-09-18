# DURT-Net

**Memory-augmented Decoupled Unrolling for Misaligned Multi-modal MRI Reconstruction**

Tingting Wang, Yi Du, Jun Wang, Ziyi Wang, Faming Fang, and Guixu Zhang

[中文说明](README_zh.md) · [Release changes](docs/RELEASE_NOTES.md) · [Validation status](docs/VALIDATION.md)

DURT-Net reconstructs an undersampled target MR image with a fully sampled reference modality. It combines decoupled Target Modality Reconstruction and Reference Modality Translation, Modality-Adaptive Spatial Alignment, and intra-task/inter-task memory.

## Release scope

This repository packages the **4.73M main model** from the supplied research implementation. The architecture file and its residual-block helper are unchanged; experimental model branches and machine-specific paths are excluded. Training uses the original training wrapper, optimizer, loss, and scheduling logic, with explicit paired-image loading and a configuration-based evaluation entry point.

**This is a source-code release.** Model checkpoints, original sampling masks, subject splits, and raw-data preprocessing are not included. CUDA compilation, training, and benchmark reproduction have not been verified during packaging. Paper results below are not newly reproduced results.

## Model identity

| Setting | Value |
|---|---|
| Architecture | `models/modules/MR_final.py` |
| Class / configuration selector | `MR_INA` / `MR_final` |
| Feature channels | `nf=32` |
| Latent channels | `k=16` |
| Unrolling stages | `stages=6` |
| Dictionary kernel | 9 × 9 |
| Total registered parameters, static accounting | 4,731,469 (4.73M) |
| Trainable parameters, static accounting | 4,159,437 (4.16M) |

Total parameters include the frozen VGG encoder. The original `get_model_total_params()` helper counts only trainable parameters. Use `scripts.check_model` below to verify both numbers in your environment.

The iteration scalars `mu_x1`, `mu_x2`, `mu_C`, and `beta` remain in ordinary Python lists, as in the original architecture. They are not registered in `model.parameters()` or the standard `state_dict`, and the original optimizer does not update them. Converting them to `ParameterList` would change the model's training behavior and checkpoint keys; this packaging does not make that change.

## Repository layout

```text
configs/                 4× / 8× training and evaluation configurations
data/paired_mri.py       Explicit target/reference/mask paths
models/modules/         Original main architecture and DCNv2 source
models/                  Original training wrapper and schedules
options/                 Training configuration parser
utils/                   Original metrics and logging utilities
scripts/                 Parameter and source-integrity checks
docs/                    Changes, validation status, source hashes
masks/                   Instructions for supplying experimental masks
train_ours.py             Training entry point
evaluate.py               Evaluation entry point
```

Run all commands from the repository root. Configuration paths are relative to the current working directory. Configuration files use JSON formatting, which is also valid YAML.

## Installation

The source's historical environment records Python 3.8, PyTorch 1.7.1+cu110, and torchvision 0.8.2+cu110. This record is **not a validated installation recipe**: the implementation also requires the `torch.fft` APIs listed below. Use a mutually compatible PyTorch/torchvision/CUDA toolchain with those APIs and a working build of the bundled DCNv2 extension. No newer framework stack has been certified for this release.

The implementation requires a CUDA GPU; this release supports **one GPU**. The extension build script uses `g++`, so Linux is the intended build environment. Native Windows and CPU inference are not established.

After installing your framework/toolchain:

```bash
python -m pip install -r requirements.txt
python -c "import torch; from torchvision.models import vgg19; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); assert all(hasattr(torch.fft, x) for x in ['fftn', 'ifftn', 'fftshift'])"
cd models/modules/DCNv2
bash make.sh
cd ../../..
python -m scripts.check_model
python -m scripts.check_model --forward
```

DCNv2 is built from the included C++/CUDA source, not from a platform-specific binary. Its original license is retained. Build tooling such as a compatible CUDA toolkit, compiler, and setuptools must be available.

Model construction calls `vgg19(pretrained=True)` and may download torchvision's VGG19 weights. For offline use, populate the appropriate torchvision weight cache first, including when constructing a model before loading a full checkpoint. The synthetic forward check verifies shape and finite values, not reconstruction quality.

## Prepare paired data and masks

The loader accepts **8-bit single-channel PNG images** already normalized/preprocessed for the experiment. It divides intensities by 255. It does not read raw MRI volumes or multi-coil k-space, generate misalignment, or perform resizing/augmentation.

Example for aligned IXI:

```text
datasets/IXI_aligned/
  T2_train/subject001_slice001.png
  PD_train/subject001_slice001.png
  T2_val/subject101_slice001.png
  PD_val/subject101_slice001.png
  T2_test/subject201_slice001.png
  PD_test/subject201_slice001.png
```

Target and reference filenames must match. The configuration independently specifies `target_root` and `reference_root`. The original active IXI loader uses T2 as target and PD as reference; the original active fastMRI loader uses T2 as target and T1 as reference. The examples preserve those mappings.

For misaligned IXI, place the actual preprocessed misaligned reference images in the configured reference directory. No artificial displacement is added automatically. Use subject-level splits to avoid overlap between training and test subjects; the paper's exact split manifests and preprocessing protocol are not supplied here.

Set `mask_path` to the **original experimental mask**, encoded as a binary grayscale PNG with values 0/255. Image and mask dimensions must match `image_size`: the provided IXI examples use 256 × 256 and fastMRI examples use 320 × 320. Undersampling follows the original centered-FFT and magnitude-reconstruction convention. The supplied configurations do not generate or substitute masks.

This packaging requires full-sized preprocessed inputs. It rejects mismatched sizes instead of applying the old random crop without updating the sampling mask. The original IXI loader also read an aligned-reference image that was unused by the main training wrapper; that unused read is removed.

## Training

Edit the dataset and mask paths in the desired configuration, then run:

```bash
python train_ours.py -opt configs/train_ixi_x4.yaml
python train_ours.py -opt configs/train_ixi_misaligned_x4.yaml
python train_ours.py -opt configs/train_fastmri_x4.yaml
```

Equivalent `x8` configurations are included. Set `gpu_ids: [0]` to your selected single GPU. These are release configuration templates based on the supplied main configuration, not verified per-experiment records of the paper's training runs.

Defaults follow the supplied configuration: batch size 1, Adam, learning rate 1e-4, betas (0.9, 0.99), L1 loss, 500,000 iterations, and seed 0. The inherited cosine schedule has `eta_min` equal to the initial learning rate; do not assume it produces learning-rate decay.

Outputs are written to `experiments/<name>/` when `path.root` is null. The wrapper saves an iteration checkpoint when validation PSNR improves, an `Iter_best.pth` copy, and `Iter_latest.pth` at completion. The inherited `save_checkpoint_freq` field does not trigger periodic saving in this loop. For a new run, use a new experiment name. For fine-tuning, set `path.pretrain_model_G` to a trusted matching state dictionary.

The inherited resume mechanism accepts `path.resume_state` and restores optimizer/scheduler state. It starts at the next epoch and does not restore the data iterator or all random-number states; it is not an exact mid-epoch replay.

## Evaluation

Provide a matching trusted state-dictionary checkpoint and edit the test data/mask paths:

```bash
python evaluate.py --config configs/test_ixi_x4.yaml --checkpoint checkpoints/ixi_x4.pth --output results/ixi_x4 --gpu 0 --save-images
python evaluate.py --config configs/test_ixi_misaligned_x4.yaml --checkpoint checkpoints/ixi_misaligned_x4.pth --output results/ixi_misaligned_x4 --gpu 0
python evaluate.py --config configs/test_fastmri_x4.yaml --checkpoint checkpoints/fastmri_x4.pth --output results/fastmri_x4 --gpu 0
```

Checkpoint paths above are examples; those files are not included. Only the `module.` prefix is removed when loading; all remaining keys are loaded strictly. Never substitute a `k=32` or revised-architecture checkpoint.

Each run writes `metrics.csv` (per image), `summary.json` (means and parameter counts), and `evaluation_config.yaml`. Optional PNG visualizations are clipped/rounded for saving; metrics are computed beforehand from floating-point predictions.

Metrics preserve the original functions: predictions and targets are multiplied by 255; PSNR and RMSE use the full image; SSIM uses an 11 × 11 Gaussian window and valid interior. Results are averaged over images/slices, not over subjects or volumes. Predictions are not clipped for metric computation.

## Paper-reported results

The supplied manuscript's Table I reports these 4× results:

| Dataset | PSNR ↑ | SSIM ↑ | RMSE ↓ |
|---|---:|---:|---:|
| Aligned IXI | 47.04 | 0.9919 | 1.21 |
| Misaligned IXI | 46.76 | 0.9915 | 1.25 |
| fastMRI | 44.20 | 0.9857 | 1.71 |

Exact numerical reproduction requires the corresponding checkpoint, preprocessing, subject split, and sampling mask. Those assets are not part of this source release.

## Citation and licensing

Please cite **Memory-augmented Decoupled Unrolling for Misaligned Multi-modal MRI Reconstruction**, by Tingting Wang, Yi Du, Jun Wang, Ziyi Wang, Faming Fang, and Guixu Zhang. Verified publication metadata and a paper URL are not supplied with this packaging; no venue, year, DOI, or acceptance status is asserted here.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for retained third-party attributions and [LICENSE_STATUS.md](LICENSE_STATUS.md) for licensing status. The original DCNv2 BSD license is included. A project-wide license for the authors' original code has not been specified; publication of source alone should not be interpreted as an additional license grant.
