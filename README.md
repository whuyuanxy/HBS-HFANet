<h1 align="center">Robust Multi-Exposure HDR Reconstruction via Hierarchical Bracket Synthesis and Feature Adaptation (AAAI 2027)</h1>

<p align="center">
  Official PyTorch implementation, pretrained weights, inference/evaluation scripts, and Hierarchical Bracket Synthesis (HBS) module.
</p>

## Overview

Multi-exposure HDR reconstruction faces severe ghosting, saturation, occlusion, noise, and motion blur across dynamic exposure brackets. We introduce a unified hierarchical framework at both the data and model levels:

- **Hierarchical Bracket Synthesis (HBS)**: An imaging-inspired online data synthesis pipeline that conditionally models capture variations across **bracket-level** (ISP gamma response, white balance, dynamic acquisition regime), **frame-level** (exposure deviations, handheld camera motion, motion blur), and **spatial-level** (foreground motion/occlusion, anisotropic local radiance variation, signal-dependent sensor noise) scopes while preserving HDR target consistency across three construction routes (original captures, bracket re-rendering, and HDR-to-bracket rendering).
- **Hierarchical Feature Adaptation Network (HFANet)**: A lightweight ($0.889\text{M}$ parameters) alignment-free HDR reconstruction network whose **Hierarchical Feature Adaptation Module (HFAM)** routes shallow exposure features over learnable frame-specific adaptive dictionaries conditioned on spatial brightness/content cues, frame-relative deviations, and bracket-shared context, followed by alternating shifted **Local W-MHSA** and **Global Linear MHSA** blocks with a reference skip connection.

<p align="center">
  <img src="assets/teaser_and_hbs.png" alt="Qualitative comparison and overview of HBS" width="100%">
</p>

<p align="center">
  <img src="assets/network_structure.png" alt="Overview of HFANet" width="100%">
</p>

---

## Main Benchmark Results

In the standard block, the **1st** (red), **2nd** (orange), and **3rd** (yellow) results per metric are highlighted; in the HBS block, the **1st** (red) and **2nd** (orange) results are highlighted.

### Kalantari's Dataset ([Project Page](https://cseweb.ucsd.edu/~viscomp/projects/SIG17HDR/))

<p align="center">
  <img src="assets/table_kalantari.png" alt="Quantitative comparison on Kalantari's dataset" width="64%">
</p>

### Tel's Dataset ([GitHub](https://github.com/Zongwei97/SCTNet))

<p align="center">
  <img src="assets/table_tel.png" alt="Quantitative comparison on Tel's dataset" width="64%">
</p>

### Hu's Dataset ([GitHub](https://github.com/nadir-zeeshan/sensor-realistic-synthetic-data))

<p align="center">
  <img src="assets/table_hu.png" alt="Quantitative comparison on Hu's dataset" width="64%">
</p>

---

## Repository Structure

```text
HBS-HFANet/
├── README.md
├── LICENSE
├── environment.yml
├── requirements.txt
├── assets/
│   ├── teaser_and_hbs.png
│   ├── network_structure.png
│   ├── table_kalantari.png
│   ├── table_tel.png
│   └── table_hu.png
├── models/
│   ├── __init__.py
│   └── HFANet.py                       # HFANet, HFAM, RLAG, LGA Block
├── hbs/
│   ├── __init__.py
│   ├── config.py                       # Hierarchical HBS configuration dataclasses & YAML loader
│   ├── hbs_kalantari.yaml              # HBS configuration for Kalantari's dataset
│   ├── image_formation.py              # Discrete radiometric, motion, illumination, and noise operators
│   ├── synthesis.py                    # HBSSynthesizer and ForegroundRadianceLibrary
│   ├── demo_hbs.py                     # Standalone HBS inspection and visual synthesis demo
│   └── foreground_banks/
│       └── README.md                   # HDF5 foreground bank schema and download directory
├── inference/
│   ├── infer.py                        # Whole-image inference and PSNR/SSIM evaluation
│   └── verify_environment.py           # Environment, weight loading, HDR I/O, and HBS self-check
└── weights/
    ├── HFANet_Kalantari.pth
    ├── HBS-HFANet_Kalantari.pth
    ├── HFANet_Tel.pth
    ├── HBS-HFANet_Tel.pth
    ├── HFANet_Hu.pth
    └── HBS-HFANet_Hu.pth
```

---

## Environment Setup

Create the minimal inference environment using Conda:

```bash
conda env create -f environment.yml
conda activate hbs_hfanet
```

Or install via `pip` (with a compatible PyTorch CUDA build):

```bash
pip install -r requirements.txt
```

Verify package imports, strict checkpoint loading, a $128 \times 128$ forward pass, Radiance HDR I/O, and the HBS module:

```bash
python inference/verify_environment.py \
  --weights weights/HBS-HFANet_Kalantari.pth \
  --precision amp \
  --device cuda
```

Use `--precision fp32` for full FP32 verification or `--device cpu --precision fp32` when CUDA is unavailable.

---

## Inference and Evaluation

### Input Directory Format

The inference script accepts either a single scene directory or a parent directory containing multiple scenes:

```text
<test-root>/
└── <scene>/
    ├── input_1.tif          # or .tiff / .png (short, reference, long in sorted order)
    ├── input_2.tif
    ├── input_3.tif
    ├── exposure.txt         # three EV values, one per line
    └── HDRImg.hdr           # optional for inference; required for quantitative evaluation
```

### Running Inference

Single-scene inference with mixed precision (`amp`):

```bash
python inference/infer.py \
  --input /path/to/test/scene \
  --weights weights/HBS-HFANet_Kalantari.pth \
  --output results/one_scene \
  --precision amp \
  --device cuda
```

Full test-split evaluation on a benchmark (e.g., Kalantari's, Tel's, or Hu's test set):

```bash
python inference/infer.py \
  --input /path/to/dataset/Test \
  --weights weights/HBS-HFANet_Kalantari.pth \
  --output results/Kalantari/HBS-HFANet \
  --precision fp32 \
  --device cuda
```

Whole-image inference runs with batch size 1 and reflection padding to a multiple of 128 (configurable via `--pad-multiple`). Outputs are saved as:

```text
<output>/
├── hdr/<scene>.hdr          # reconstructed linear HDR image
├── tonemapped/<scene>.png   # mu-law tone-mapped preview (mu = 5000)
├── metrics.csv              # per-scene PSNR/SSIM (linear and mu-law)
└── summary.json             # protocol metadata and average metrics
```

---

## Pretrained Weights

Six pretrained checkpoints are provided under `weights/`:

| Dataset | Standard Training | Trained with HBS |
| :--- | :--- | :--- |
| Kalantari's | `weights/HFANet_Kalantari.pth` | `weights/HBS-HFANet_Kalantari.pth` |
| Tel's | `weights/HFANet_Tel.pth` | `weights/HBS-HFANet_Tel.pth` |
| Hu's | `weights/HFANet_Hu.pth` | `weights/HBS-HFANet_Hu.pth` |

---

## Hierarchical Bracket Synthesis (HBS)

### Pre-Built Offline Foreground Banks

Download the three pre-extracted HDF5 foreground banks (2,000 $160 \times 160$ linear-HDR crops per benchmark, strictly from training splits) from **[Google Drive](https://drive.google.com/drive/folders/1qnZ1CnQ3bUXOZ-JaTH9eyTajnL_uczBU?usp=sharing)** and place them under `hbs/foreground_banks/`. See [hbs/foreground_banks/README.md](hbs/foreground_banks/README.md) for the complete HDF5 schema, provenance metadata fields, and SHA-256 checksums.

| Dataset | File | Size |
| :--- | :--- | :---: |
| Kalantari's | `Kalantari_FGSubPatches_160.h5` | 183.6 MB |
| Tel's | `Tel_FGSubPatches_160.h5` | 185.9 MB |
| Hu's | `Hu_FGSubPatches_160.h5` | 162.0 MB |

### Demo Script

Inspect a downloaded HDF5 foreground bank and generate visual previews using the Kalantari configuration:

```bash
python hbs/demo_hbs.py \
  --fg-bank hbs/foreground_banks/Kalantari_FGSubPatches_160.h5 \
  --config hbs/hbs_kalantari.yaml \
  --scene /path/to/Kalantari/Training/001 \
  --output results/hbs_demo
```

Omitting `--scene` runs the same pipeline on a synthetic background patch for quick verification.

### Plug-and-Play Dataset Integration

`HBSSynthesizer` operates online on cropped training patches and integrates directly into any multi-exposure HDR `Dataset`:

```python
from hbs import ForegroundRadianceLibrary, HBSConfig, HBSSynthesizer

# Initialize once in Dataset.__init__
cfg = HBSConfig.from_yaml("hbs/hbs_kalantari.yaml")
fg_library = ForegroundRadianceLibrary(
    "hbs/foreground_banks/Kalantari_FGSubPatches_160.h5",
    patch_size=128,
)
hbs = HBSSynthesizer(patch_size=128, config=cfg)

# Call inside Dataset.__getitem__:
#   ldr_patch:    uint16, shape (9, 128, 128), 3 RGB frames in [0, 65535]
#   target_patch: float32, shape (3, 128, 128), linear HDR in [0, 1]
#   exposures:    float32, shape (3,), linear exposure scales (2**EV)
sample = hbs.synthesize(
    ldr_patch=ldr_patch,
    target_patch=target_patch,
    exposures=exposures,
    foreground_library=fg_library,
)
syn_ldr = sample["ldr"]         # uint16 (9, 128, 128)
syn_hdr = sample["target"]      # float32 (3, 128, 128)
exposures = sample["exposures"] # float32 (3,)
```

---

## Benchmark Datasets

Our experiments evaluate on the following public HDR datasets:

1. N. K. Kalantari and R. Ramamoorthi, *Deep High Dynamic Range Imaging of Dynamic Scenes*, ACM TOG, 2017. [[Project Page]](https://cseweb.ucsd.edu/~viscomp/projects/SIG17HDR/)
2. S. Tel et al., *Alignment-Free HDR Deghosting with Semantics Consistent Transformer*, ICCV, 2023. [[GitHub]](https://github.com/Zongwei97/SCTNet)
3. J. Hu et al., *Sensor-Realistic Synthetic Data Engine for Multi-Frame High Dynamic Range Photography*, CVPRW, 2020. [[GitHub]](https://github.com/nadir-zeeshan/sensor-realistic-synthetic-data)
4. P. Sen et al., *Robust Patch-Based HDR Reconstruction of Dynamic Scenes*, ACM TOG, 2012. [[Project Page]](https://web.ece.ucsb.edu/~psen/HDR_stuff/)
5. O. T. Tursun et al., *An Objective Deghosting Quality Metric for HDR Images*, Computer Graphics Forum, 2016. [[Project Page]](https://user.ceng.metu.edu.tr/~akyuz/files/eg2016/index.html)

---

## License

This repository is released for non-commercial academic research purposes only (no patent license is granted). See [LICENSE](LICENSE) for details.
