# DURT-Net: Memory-augmented Decoupled Unrolling for Misaligned Multi-modal MRI Reconstruction

Official PyTorch implementation of **DURT-Net** (*Memory-augmented Decoupled Unrolling for Misaligned Multi-modal MRI Reconstruction*).

## Environment Setup

1. Create a conda environment and install dependencies:
```bash
conda create -n durt python=3.8 -y
conda activate durt
pip install torch==1.7.1+cu110 torchvision==0.8.2+cu110 -f https://download.pytorch.org/whl/torch_stable.html
pip install -r requirements.txt
```

2. Build the `DCNv2` CUDA extension:
```bash
cd models/modules/DCNv2
bash make.sh
cd ../../..
```

## Dataset Preparation

Organize the 2D magnitude PNG slices (e.g., `00000001.png`, ...) into paired target and reference folders:

```text
datasets/
├── fastMRI/
│   ├── T2_train/   T1_train/
│   ├── T2_val/     T1_val/
│   └── T2_test/    T1_test/
└── IXI/
    ├── T2_train/   PD_train/
    ├── T2_val/     PD_val/
    └── T2_test/    PD_test/
```

Update `dataroot_GT`, `dataroot_Ref`, `mask_path`, and `path.root` in the corresponding YAML file under `configs/` to match your local paths. Retrospective 4× and 8× Cartesian sampling masks are provided in `masks/`.

## Training

```bash
# FastMRI 4x / 8x
python train.py -opt configs/fastmri_x4.yaml
python train.py -opt configs/fastmri_x8.yaml

# IXI 4x / 8x
python train.py -opt configs/ixi_x4.yaml
python train.py -opt configs/ixi_x8.yaml
```

Checkpoints and logs are saved automatically under `<path.root>/experiments/<name>/`. Validation is performed every `val_freq` iterations and the best-PSNR checkpoint is saved.

## Evaluation

```bash
python test.py \
  -opt configs/fastmri_x4.yaml \
  --checkpoint ./outputs/experiments/DURT_Net_fastMRI_x4/models/Iter_400000.pth \
  --output_dir ./results/fastmri_x4 \
  --save_images
```

Optional overrides: `--test_gt`, `--test_ref`, `--mask_path`.
