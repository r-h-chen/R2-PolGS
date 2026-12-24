<div align="center">

<h2>R<sup>2</sup>-PolGS: High-Fidelity Polarimetric Splatting via<br>
Roughness-Guided Illumination and Residual-Progressive Densification</h2>

Ruihao Chen · Jiahao Luo · Zhou Liu · Xiaoli Liu · Zhangji Lu

<h4 align="center"><a href="https://aaai.org/conference/aaai/aaai-27/">AAAI 2027</a></h4>

<p align="center">
  <a href="https://arxiv.org/abs/2612.31838">
    <img src="https://img.shields.io/badge/arXiv-Paper-981E32?style=for-the-badge" alt="arXiv Paper">
  </a>
</p>

[Datasets](#data-preparation) · [Citation](#bibtex)

</div>

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="R²-PolGS compared with NeRSP, PANDORA, and PolGS.">
</p>


### Introduction

Official implementation of **R²-PolGS** for reflective surface reconstruction from multi-view polarimetric images.

Built upon [PolGS](https://github.com/PRIS-CV/PolGS).



## Environment Setup

We tested R²-PolGS on Ubuntu 20.04 with CUDA 11.8 and Python 3.7.13. We ran our experiments on an NVIDIA RTX 4090 GPU (24 GB).

### 1. Clone the Repository

```shell
git clone https://github.com/r-h-chen/R2-PolGS.git
cd R2-PolGS
```

### 2. Create Conda Environment

```shell
conda create -n r2-polgs python=3.7.13 -y
conda activate r2-polgs
```

### 3. Install Dependencies

Install PyTorch with CUDA support:

```shell
pip install torch==1.12.1+cu116 torchvision==0.13.1+cu116 torchaudio==0.12.1 --extra-index-url https://download.pytorch.org/whl/cu116
```

Install the other [Python dependencies](requirements.txt):

```shell
pip install -r requirements.txt
```

Build the custom submodules:

```shell
pip install submodules/diff-gaussian-rasterization
pip install submodules/simple-knn
pip install submodules/cubemapencoder
```

### 4. Install PyTorch3D

Please install PyTorch3D following the [official installation guide](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md).

## Data Preparation

Using the same data format as [PolGS](https://github.com/PRIS-CV/PolGS#data-preparation), we validate R²-PolGS on the RMVP3D and SMVP3D subsets from [PolGS](https://github.com/PRIS-CV/PolGS#dataset-configuration) and [NeRSP](https://github.com/PRIS-CV/NeRSP#dataset). The PANDORA dataset is available from [PANDORA](https://github.com/akshatdave/pandora#downloading-datasets).

### Dataset Configuration

We use all views for training and testing.

- **SMVP3D** — 36 views per scene (12 × 3).
- **RMVP3D** — 31 views for `shisa` and 34 views for `frog`.
- **PANDORA** — All 35 views per scene.

### Directory Structure

The following examples show one scene per dataset.

```text
data/
├── SMVP3D/
│   └── snail/
│       ├── train/                     # RGB images
│       ├── s0/                        # Stokes S0 images
│       ├── s1/                        # Stokes S1 images
│       ├── s2/                        # Stokes S2 images
│       ├── train_input_azimuth_maps/  # Object masks
│       └── cameras.npz                # Camera parameters
├── RMVP3D/
│   └── frog/                          # Same layout as snail/
└── PANDORA/
    └── owl/
        ├── train/
        ├── train_images_stokes/
        │   ├── 01_s0.hdr
        │   ├── 01_s0p1.hdr
        │   ├── 01_s0p2.hdr
        │   └── ...
        ├── train_input_azimuth_maps/
        └── cameras.npz
```

### Using Your Own Data

Prepare your own polarimetric data:

1. Follow the directory structure above.
2. Save camera parameters in `cameras.npz`.
3. Create object mask files.

## Training

We provide the script to train each scene of datasets. Just execute:

```shell
bash train.bash
```

You may need to update the data paths in `train.bash`.

## Acknowledgments

We sincerely thank the authors of the following projects for releasing their code and inspiring this work:

- [PolGS: Polarimetric Gaussian Splatting for Fast Reflective Surface Reconstruction](https://github.com/PRIS-CV/PolGS)
- [ResGS: Residual Densification of 3D Gaussian for Efficient Detail Recovery](https://github.com/yanzhelyu/ResGS)
- [High-quality Surface Reconstruction using Gaussian Surfels](https://github.com/turandai/gaussian_surfels)
- [3D Gaussian Splatting with Deferred Reflection](https://github.com/gapszju/3DGS-DR)

## BibTeX

```bibtex
@misc{chen2026r2polgs,
  title={R2-PolGS: High-Fidelity Polarimetric Splatting via Roughness-Guided Illumination and Residual-Progressive Densification},
  author={Ruihao Chen and Jiahao Luo and Zhou Liu and Xiaoli Liu and Zhangji Lu},
  year={2026},
  archivePrefix={arXiv},
  url={https://arxiv.org/abs/2612.31838},
}
```
