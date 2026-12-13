# GUARD: Generalizable Universal AI-generated & Real-image Detector

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

GUARD is a multimodal deepfake and AI-generated image/video forensic research prototype. It pairs a spatial EfficientNet-B4 stream with a 2D FFT/DCT frequency residual stream via dynamic gated attention fusion, alongside an optional multi-backbone hybrid inference dashboard and video temporal flicker pipeline.

> **Baseline & Audit Notice**: Prior 2-epoch results (`checkpoints/guard_best.pth`) and legacy `data/benchmarks/FaceForensics++` / `Unseen_Generator` tables were **invalidated and removed** after audit proved `checkpoints/guard_best.pth` was undertrained on Yonsei Photoshop composites (`100` real + `100` fake, `2` epochs), `FaceForensics++` contained 100% SHA-256 duplicates of `data/train/`, and `Unseen_Generator` paired `data/train/real` duplicates with procedural ripple overlays. See [WEIGHTS_AND_BENCHMARK_RESULTS.md](WEIGHTS_AND_BENCHMARK_RESULTS.md) for current verified status.

> 📚 **Technical & Mathematical Documentation**:
> - [**WEIGHTS_AND_BENCHMARK_RESULTS.md**](WEIGHTS_AND_BENCHMARK_RESULTS.md): Detailed registry of all checkpoint weights, parameter counts, download links, and full empirical benchmark evaluation tables.
> - [**MATHEMATICAL_FOUNDATIONS_README.md**](MATHEMATICAL_FOUNDATIONS_README.md): Exhaustive mathematical formulations for 2D FFT, power-law decay, Poisson sensor noise, SE attention, W-MSA complexity, gated gradient flow proofs, and temporal continuity.
> - [**TECHNICAL_DEPTH_AND_CAPABILITIES.md**](TECHNICAL_DEPTH_AND_CAPABILITIES.md): In-depth system architecture, multi-backbone consensus, latency budgets, benchmark metrics, and generator coverage.
> - [**CODE_SNIPPETS_README.md**](CODE_SNIPPETS_README.md): Detailed code snippets for the dual-stream model, 2D FFT/DCT layer, gated fusion, explainability, and video forensics.
> - [**ML_ALGORITHM_SPECIFICATION.md**](ML_ALGORITHM_SPECIFICATION.md): Machine learning algorithm specification and mathematical formulation.

---

## 🏛️ Architecture Overview

```
                      +-----------------------------+
                      |         Input Image         |
                      +-----------------------------+
                                     |
                                     v
                      +-----------------------------+
                      | Face Alignment & Extraction |
                      | (Margin Padding & Tilt Fix) |
                      +-----------------------------+
                                     |
                 +-------------------+-------------------+
                 |                                       |
                 v                                       v
   +---------------------------+           +---------------------------+
   |      SPATIAL STREAM       |           |     FREQUENCY STREAM      |
   |     EfficientNet-B4       |           |   2D FFT + Residual CNN   |
   |    (RGB Pixel Seams)      |           | (Spectral Grid Anomalies) |
   +---------------------------+           +---------------------------+
                 | (1792-d)                              | (512-d)
                 +-------------------+-------------------+
                                     |
                                     v
                      +-----------------------------+
                      |    DYNAMIC GATED FUSION     |
                      |  α * Spatial + (1-α) * Freq |
                      +-----------------------------+
                                     | (1024-d)
                                     v
                      +-----------------------------+
                      |     CLASSIFICATION HEAD     |
                      |   (BCE Logit & Sigmoid P)   |
                      +-----------------------------+
                                     |
                                     v
                      +-----------------------------+
                      |  Real vs Fake + Confidence  |
                      +-----------------------------+
```

1. **Input & Face Alignment (`src/preprocessing/face_aligner.py`)**:
   - Automated facial landmark tracking, eye-based tilt alignment, and 25% boundary expansion.
   - Preserves hairline, ears, and jaw blending seams; includes aspect-preserving center-crop fallback for non-facial images.
2. **Spatial Stream (`src/models/spatial_stream.py`)**:
   - Backbone: **EfficientNet-B4** via `timm` with Squeeze-and-Excitation attention.
   - Extracts 1792-d global feature vectors and 2D spatial feature maps.
3. **Frequency Stream (`src/models/frequency_stream.py`)**:
   - Differentiable in-graph 2D Fast Fourier Transform (FFT) with logarithmic magnitude compression.
   - 4-stage Residual CNN (`32 -> 64 -> 128 -> 256`) outputting 512-d spectral representations.
4. **Adaptive Gated Fusion (`src/models/fusion.py`)**:
   - Computes dynamic element-wise gating coefficients $\alpha \in [0, 1]$ to weight spatial vs spectral evidence.
5. **Classification Head (`src/models/classification_head.py`)**:
   - Multi-stage MLP with `LayerNorm` and `Dropout` producing calibrated probabilities.
6. **Training-Time Augmentations (`src/data/augmentations.py`)**:
   - Albumentations pipeline simulating JPEG recompression, optical blur, sensor noise, downsampling, and affine rotation.
7. **Evaluation Protocol (`src/engine/evaluator.py`)**:
   - In-distribution validation (FF++), cross-dataset generalization (Celeb-DF, DFDC), and degradation sweeps.
8. **Modular Inference & Multi-Evidence Hybrid Dashboard (`app.py`)**:
   - Modern glassmorphism UI with live forensic analysis, 2D FFT magnitude spectrum, multi-layer spatial artifact overlays, and real-time degradation stress testing.
9. **URL Stream Ingestion (`src/video/url_downloader.py`)**:
   - Live stream fetching from YouTube, YouTube Shorts, Instagram Reels, and TikTok via `yt-dlp` in lightweight <=720p format with auto-cleaning temp storage and a 90-second duration ceiling.
10. **Scene-Cut Aware Video Forensics (`src/video/processor.py`)**:
    - OpenCV 1–2 FPS sampling with HSV histogram correlation scene-cut isolation, excluding normal editing jump cuts from AI temporal morphing/flicker scores.

---

## 📁 Repository Structure

```
guard-pbl/
├── configs/
│   ├── __init__.py               # Configuration exports
│   └── config.py                 # Central configuration dataclasses
├── src/
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   └── face_aligner.py       # Face detection, eye alignment, margin padding
│   ├── models/
│   │   ├── __init__.py
│   │   ├── spatial_stream.py     # EfficientNet-B4 spatial backbone
│   │   ├── frequency_stream.py   # 2D FFT + Residual CNN frequency backbone
│   │   ├── fusion.py             # Dynamic Gated Attention Fusion block
│   │   ├── classification_head.py# MLP Real/Fake classification head
│   │   └── guard_model.py        # Master end-to-end GUARD detector
│   ├── data/
│   │   ├── __init__.py
│   │   ├── augmentations.py      # Albumentations training & sweep pipelines
│   │   └── dataset.py            # PyTorch Dataset & DataLoader abstractions
│   ├── engine/
│   │   ├── __init__.py
│   │   ├── trainer.py            # Optimization, AMP, CosineAnnealing, Checkpoints
│   │   └── evaluator.py          # Benchmark evaluation suite
│   ├── ui/
│   │   ├── __init__.py
│   │   ├── styles.py             # Uiverse.io futuristic glassmorphism CSS
│   │   └── visualizations.py     # 2D FFT & spatial activation overlays
│   └── utils/
│       ├── __init__.py
│       ├── seed.py               # Deterministic seed synchronization
│       ├── device.py             # Compute device detection & telemetry
│       ├── logger.py             # Formatted file & console logger
│       └── metrics.py            # AUC-ROC, EER, F1, Accuracy metrics
├── data/                         # Dataset directory (raw, processed, benchmarks)
├── checkpoints/                  # Trained model weights storage
├── outputs/                      # Saved diagnostic plots & JSON reports
├── train.py                      # Training CLI entry point
├── evaluate.py                   # Evaluation CLI entry point
├── app.py                        # Futuristic Streamlit Tech Dashboard
└── requirements.txt              # Project dependencies
```

---

## 🚀 Quickstart Guide: Demo-Ready Prototype

### 1. Environment Setup
```bash
# Clone the repository
git clone https://github.com/Shalini369/GUARD-PBL.git
cd GUARD-PBL

# Install pinned dependencies
pip install -r requirements.txt
```

### 2. Launch the Demo Web App
```bash
streamlit run app.py
```
*Access the dashboard at `http://localhost:8501` to test live image and video AI detection.*

### 3. Hardware Requirements & Out-of-the-Box Operation
- **GPU (Recommended)**: NVIDIA GeForce RTX 3050 (6GB VRAM) or equivalent Ampere/Ada GPU. The app automatically runs in **CUDA FP16** mode (~500MB VRAM footprint), leaving plenty of memory headroom.
- **CPU Fallback**: If no CUDA GPU is detected, the app automatically falls back to **CPU execution (FP32)** with zero configuration required.

### 4. Architecture & Extensibility
- **Abstract `BaseDetector`**: Built around an extensible backend interface (`src/detectors/base.py`).
- **Inference Engines Supported**:
  - `Organika/sdxl-detector` (Default off-the-shelf Hugging Face Swin baseline)
  - `umm-maybe/AI-image-detector` (Alternative Hugging Face Swin baseline)
  - `GUARD Dual-Stream` (Phase 2 Custom: Spatial EfficientNet-B4 + 2D FFT Frequency Pathway)
- **Key Modules**:
  - `src/detectors/`: BaseDetector interface, Hugging Face detector wrapper with label normalization, and dual-stream adapter.
  - `src/explainability/`: PyTorch-GradCAM spatial heatmap overlay with Swin reshape transform & 2D FFT log-magnitude spectrum.
  - `src/stress/`: In-memory perturbation suite (JPEG Q85, Q50, Resizing 0.75x, 0.50x) with majority stability flag.
  - `src/video/`: OpenCV 1–2 FPS frame extraction, temporal flicker computation ($|\Delta s_t| + \text{Laplacian Var}$), and Plotly interactive timeline.
  - `src/ui/`: Honest UI disclaimers (uncalibrated softmax probabilities, perturbation stability vs. adversarial robustness).

---

## 📊 Measured Benchmark Evaluation Results

> **Legacy Results Invalidated**: All previously reported `evaluation_report.json` and `cross_generator_report.json` numbers on `checkpoints/guard_best.pth` have been marked **INVALID** and removed. Those runs evaluated an undertrained 2-epoch Yonsei Photoshop-edit prototype (`100` real + `100` fake, `loss = 0.692`, `val_accuracy = 57.5%`) against contaminated/misnamed folders (`FaceForensics++` = 100% `data/train/` SHA-256 duplicates; `Unseen_Generator` = `data/train/real/` duplicates + procedural sine/ripple overlays; `data/processed/test` = 160/160 `data/train/` duplicates). Both folders are quarantined in `data/quarantine/invalid_benchmarks/`, and mandatory SHA-256 contamination checking now blocks any contaminated evaluation before inference.

### Verified Contamination-Checked CIFAKE Baseline & `tiny-genimage` Holdout (`checkpoints/cifake_spatial_128.pth`)

Trained with `train_cifake.py --mode spatial --seed 42` (`128×128`, batch `64`, `12` epochs, FP16 AMP on RTX 3050 6GB, `80,000` train / `20,000` val per-image split recorded in `checkpoints/cifake_spatial_128_split_manifest.json`; `378` upstream duplicate fake files shared between `cifake/train` and `cifake/test` were quarantined out of `cifake/test`):

| Evaluation Split | Total $N$ (Real / Fake) | Train SHA-256 Overlap | Accuracy | AUC-ROC | EER | F1-Score | Mean $P(\text{Real}/\text{Fake})$ | Report |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **CIFAKE Test** (`data/external/cifake/test`) | `19,622` (`10,000 / 9,622`) | `0` (`99,080` train hashes checked) | **97.74%** | **0.9980** | **2.15%** | **0.9772** | `0.042 / 0.979` | [`outputs/cifake_spatial_128_test_report.json`](outputs/cifake_spatial_128_test_report.json) |
| **Unbiased Tiny-GenImage Holdout** (`data/external/tiny_genimage`) | `23,328` (`5,828 / 17,500`) | `0` (`99,080` train hashes checked) | **55.25%** | **0.5641** | **45.40%** | **0.6528** | `0.500 / 0.571` | [`outputs/cifake_to_tiny_genimage_holdout_report.json`](outputs/cifake_to_tiny_genimage_holdout_report.json) |

- **Cross-Generator Gap (In-Distribution CIFAKE Test − Unseen `tiny-genimage`)**: **-42.49% accuracy** (**-0.4339 AUC-ROC**). Even a well-trained 97.74% CIFAKE spatial classifier drops near chance on unseen higher-resolution ImageNet / multi-generator JPEG Q96 holdout (`ADM`, `BigGAN`, `Midjourney`, `VQDM`, `GLIDE`, `SD v1.5`, `Wukong`).

---

## 📓 Google Colab Free GPU Pipeline
Open and execute `GUARD_Colab_Pipeline.ipynb` directly on Google Colab (with a free T4 GPU). It provides:
1. Environment verification & GPU hardware detection.
2. Architecture definition & 2D FFT Frequency Pathway.
3. Training with aggressive training-time augmentations.
4. Full 3-Condition Evaluation benchmark.
5. Explainability generation (Grad-CAM + 2D FFT spectrogram side-by-side).
6. Background Streamlit web app server with public tunneling via `localtunnel`.

---

## Model Weights
[Download guard_best.pth (116MB)](https://drive.google.com/file/d/1YhTbu3HncIBEllfH-vvzKN_kJEyu2hJV/view?usp=drive_link) and place it inside the `checkpoints/` folder.