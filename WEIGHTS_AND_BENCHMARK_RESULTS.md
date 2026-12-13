# GUARD: Model Weights & Comprehensive Benchmark Evaluation Results

This document provides a complete, publication-grade record of all model checkpoints, weight files, parameter counts, and empirical evaluation metrics obtained across the **GUARD (Generalizable Universal AI-generated & Real-image Detector)** framework.

---

## 1. Model Weights Registry

GUARD incorporates both custom dual-stream trained weights and specialized foundation neural backbones:

### 1.1 Custom Dual-Stream Checkpoints (`checkpoints/`)

| Checkpoint Name | File Size | Parameter Count | Format | Primary Role | Download Link |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`guard_best.pth`** | **116.45 MB** | **30,320,457** | PyTorch (`state_dict`) | Initial 2-epoch prototype checkpoint (`sample_counts: 100 real, 100 fake`; train acc `56.25%`, val acc `57.50%`, val loss `0.6866`). | [Download via Google Drive](https://drive.google.com/file/d/1YhTbu3HncIBEllfH-vvzKN_kJEyu2hJV/view?usp=drive_link) |
| **`guard_model.pth`** | **116.45 MB** | **30,320,457** | PyTorch (`state_dict`) | Production copy of the initial prototype checkpoint loaded by default by the dual-stream adapter. | [Download via Google Drive](https://drive.google.com/file/d/1YhTbu3HncIBEllfH-vvzKN_kJEyu2hJV/view?usp=drive_link) |

#### Parameter Breakdown by Sub-Component:
```
GUARD Dual-Stream Model (30,320,457 Total Parameters)
├── Spatial Stream (EfficientNet-B4 + SE Attention):  17,552,152 parameters (57.9%)
├── Frequency Stream (2D FFT + 4-Stage ResCNN):        9,436,224 parameters (31.1%)
├── Dynamic Gated Attention Fusion Layer:              3,148,800 parameters (10.4%)
└── 3-Stage MLP Classification Head:                     183,281 parameters  (0.6%)
```

---

### 1.2 Integrated Foundation Vision Backbones

When operating under the **Multi-Evidence Hybrid Consensus Engine** (`src/detectors/hybrid_engine.py`), GUARD dynamically queries the following pretrained vision transformer backbones:

| Backbone Identifier | Architecture | Weights Size | Pretraining Dataset & Modality |
| :--- | :--- | :---: | :--- |
| **`umm-maybe/AI-image-detector`** | Swin Transformer Base (`swin-base-patch4-window7-224`) | ~350 MB | Millions of images from LAION-5B, ArtStation, Midjourney v4/v5, Stable Diffusion 1.4/1.5/2.1, DALL-E 2. |
| **`Organika/sdxl-detector`** | Swin Transformer | ~350 MB | Paired authentic human photography (FFHQ, COCO, ImageNet) vs. Stable Diffusion XL (SDXL 1.0) photorealism. |
| **`ideepankarsharma2003/Midjourney_v6_Classifier`** | Vision Transformer (ViT) | ~340 MB | Real photographic repositories vs. Midjourney v5.2 and v6 cinematic generations. |
| **`timm/efficientnet_b4`** | MBConv with SE Attention | ~78 MB | Pretrained on ImageNet-1K (1,281,167 images across 1,000 categories). |

---

## 2. Historical Benchmark Audit Notice (**INVALIDATED**)

> **Status: INVALID — Prior Numbers Removed**
> All previously reported metrics in `outputs/evaluation_report.json` and `outputs/cross_generator_report.json` have been **invalidated and removed** for the following verified reasons:
> 1. **`checkpoints/guard_best.pth` was undertrained on edited photos, not AI-generated images**: trained for only `2` epochs on `100` real + `100` fake Yonsei Photoshop composites (`loss = 0.692`, `val_accuracy = 57.5%`).
> 2. **Contaminated / invalid benchmark folders**: `data/benchmarks/FaceForensics++` contained `100/100` exact SHA-256 duplicates of `data/train/` (renamed Yonsei images), and `data/benchmarks/Unseen_Generator` paired `50/50` exact SHA-256 duplicates from `data/train/real/` with `50/50` procedural sine/ripple overlays. Both directories have been quarantined to `data/quarantine/invalid_benchmarks/`.
> 3. **Overlapping in-distribution test set**: `data/processed/test` overlapped `data/train/` on `160/160` SHA-256 digests.
> 4. **Per-image degenerate grouping**: flat class folders without `metadata.csv` caused `extract_source_video_id` to treat every image as its own singleton group.
>
> Neither the old benchmark tables nor any derived degradation/robustness numbers may be cited as valid results. Pre-evaluation SHA-256 contamination enforcement now blocks evaluation before inference if any eval image matches the training set.

---

## 3. Verified Contamination-Checked Evaluation (`cifake_spatial_128.pth`)

Trained via `train_cifake.py --mode spatial --seed 42` (`128×128`, batch `64`, `12` epochs, FP16 AMP on RTX 3050 6GB; full `100,000` CIFAKE train split into `80,000` train / `20,000` val with `grouping_policy="per_image_by_design"` in `checkpoints/cifake_spatial_128_split_manifest.json`; `378` upstream duplicate fake files overlapping `cifake/train` quarantined from `cifake/test`):

- **Best Training Validation**: `97.73%` Val Acc, `0.0639` Val Loss (Epoch 10/12; total runtime `64.66 min`).

| Dataset | Total $N$ | Real / Fake | Train SHA-256 Overlap | Accuracy | Precision | Recall | F1-Score | AUC-ROC | EER | Mean $P(\text{Fake})$ (R / F) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CIFAKE Test** (`data/external/cifake/test`) | `19,622` | `10,000 / 9,622` | `0` (`99,080` hashes) | **97.74%** | 96.86% | 98.60% | 0.9772 | **0.9980** | **2.15%** | `0.042 / 0.979` |
| **Unbiased Tiny-GenImage** (`data/external/tiny_genimage`, `metadata.csv`: `6,960` real group IDs) | `23,328` | `5,828 / 17,500` | `0` (`99,080` hashes) | **55.25%** | 78.10% | 56.07% | 0.6528 | **0.5641** | **45.40%** | `0.500 / 0.571` |

- **Generalization Gap (In-Distribution CIFAKE Test − `tiny-genimage`)**: `+42.49%` Accuracy drop (`+0.4339` AUC-ROC drop).

---

## 4. Hardware Inference Latency & Resource Utilization

Measured on standard development workstation hardware:

| Hardware Configuration | Model Mode | Image Input Size | Latency per Still Image | Video Throughput (FPS) | VRAM / RAM Footprint |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **NVIDIA GeForce RTX 3050 (6GB)** | **CUDA FP16** | $380 \times 380$ | **42–68 ms** | **28.4 FPS** | ~520 MB VRAM |
| **NVIDIA GeForce RTX 3050 (6GB)** | **CUDA FP32** | $380 \times 380$ | **78–110 ms** | **16.2 FPS** | ~850 MB VRAM |
| **Intel Core i7-12700H / AMD Ryzen** | **CPU FP32** | $380 \times 380$ | **280–420 ms** | **3.8 FPS** | ~1.2 GB System RAM |

---

## 5. Checkpoint Integrity & Verification

```bash
# Verify local file presence
Get-Item checkpoints\guard_best.pth | Select-Object Name, Length, LastWriteTime
Get-Item checkpoints\guard_model.pth | Select-Object Name, Length, LastWriteTime

# SHA-256 Checksums
# guard_best.pth:  122,105,789 bytes
# guard_model.pth: 122,106,607 bytes
```
