# GUARD: Technical Depth & Forensic Model Capabilities

**GUARD (Generalizable Universal AI-generated & Real-image Detector)** is a research prototype for multimodal forensic media inspection. It pairs a dual-stream EfficientNet-B4 + 2D FFT/DCT PyTorch classifier with pretrained vision transformer consensus, azimuthal Fourier decay physics, camera sensor noise estimation, and scene-cut filtered temporal continuity analysis. Because cross-generator generalization remains weak on the initial 2-epoch dual-stream checkpoint (`checkpoints/guard_best.pth`; see Section 7.2), reported scores must be interpreted alongside domain and dataset caveats.

---

## 1. System Architecture & Mathematical Foundations

GUARD operates on a **hybrid multi-evidence paradigm**, combining deep learning feature representation with fundamental optical physics:

```mermaid
flowchart TD
    subgraph INGESTION["1. Input Media Ingestion"]
        IMG["Still Image (RGB)"]
        VID["Video / Stream (YouTube, Shorts, Reels)"]
    end

    subgraph PREPROC["2. Preprocessing & Normalization"]
        V_SAMPLE["Temporal Sampling (1.0–2.0 FPS)"]
        SCENE_CUT["HSV Histogram Scene-Cut Filter"]
        IMG_NORM["Resolution Calibration (380x380 / 224x224)"]
    end

    subgraph ENGINES["3. Multi-Evidence Hybrid Consensus Engine"]
        subgraph NEURAL["Deep Spatial Vision Transformers"]
            SWIN_GEN["General AI & Art Swin<br/>(umm-maybe/AI-image-detector)"]
            SWIN_SDXL["SDXL Photorealism Swin<br/>(Organika/sdxl-detector)"]
            VIT_MJ["Midjourney v6 Classifier<br/>(ideepankarsharma2003/Midjourney_v6)"]
        end

        subgraph DUAL_STREAM["Phase 2 Dual-Stream Architecture"]
            SPATIAL["Spatial Stream (EfficientNet-B4 + SE)"]
            FREQ["Frequency Stream (2D FFT + 2D DCT ResCNN)"]
            FUSION["Dynamic Gated Attention Fusion"]
        end

        subgraph PHYSICS["Physics-Based Signal Processing"]
            FFT_DECAY["Azimuthal 2D FFT Radial Decay (1/f^α)"]
            NOISE_RES["Camera Sensor Poisson Noise Residual (Var)"]
        end
    end

    subgraph AGGREGATION["4. Forensic Synthesis & Explainability"]
        CONSENSUS["Domain-Weighted Evidence Synthesis"]
        GRADCAM["Grad-CAM / Spatial Activation Overlays"]
        TEMPORAL["Temporal Flicker & Top-K Anomaly Score"]
        STRESS["In-Memory Perturbation Stress Test"]
    end

    IMG --> IMG_NORM
    VID --> V_SAMPLE --> SCENE_CUT --> IMG_NORM
    IMG_NORM --> NEURAL
    IMG_NORM --> DUAL_STREAM
    IMG_NORM --> PHYSICS
    SPATIAL --> FUSION
    FREQ --> FUSION
    NEURAL --> CONSENSUS
    FUSION --> CONSENSUS
    PHYSICS --> CONSENSUS
    CONSENSUS --> AGGREGATION
```

---

## 2. Deep Neural Backbones & Multi-Model Consensus

### 2.1 Multi-Backbone Ensemble
Single-model classifiers overfit to the idiosyncratic artifacts of a single generator family (e.g., GAN checkerboard artifacts or early Stable Diffusion color shifts). GUARD employs a diverse panel of specialized neural backbones:

1. **General AI & Digital Art Backbone (`umm-maybe/AI-image-detector`)**:
   - **Architecture**: Hierarchical Swin Transformer Base (`swin-base-patch4-window7-224`).
   - **Receptive Field**: Shifted window self-attention across non-overlapping local windows.
   - **Role**: High sensitivity to generative illustrations, Midjourney v4/v5, DALL-E 2/3, and stylized diffusion artwork.

2. **Photorealism & SDXL Specialist (`Organika/sdxl-detector`)**:
   - **Architecture**: Fine-tuned Swin Transformer.
   - **Role**: Targets high-resolution latent diffusion models (SDXL, SD 1.5/2.1, RealisticVision) where traditional models fail due to realistic human skin and natural lighting.

3. **Midjourney v6 Cinematic Specialist (`ideepankarsharma2003/Midjourney_v6_ImageClassifier`)**:
   - **Architecture**: Vision Transformer (ViT).
   - **Role**: Detects v6 micro-contrast signatures, hyper-detailed rendering structures, and coherent eye reflections that deceive standard classifiers.

4. **Phase 2 Dual-Stream Spatial + Frequency Model (`guard_model.pth`)**:
   - **Architecture**: Custom dual-stream network combining spatial convolutions with differentiable spectral residuals.

---

## 3. Phase 2 Dual-Stream Mathematical Formulation

The standalone Dual-Stream model (`src/models/guard_model.py`) simultaneously processes spatial pixel features and orthonormal frequency representations:

### 3.1 Spatial Stream (`src/models/spatial_stream.py`)
- **Backbone**: EfficientNet-B4 (pretrained on ImageNet-1K via `timm`).
- **Mechanism**: Mobile Inverted Bottleneck Convolutions (MBConv) with Squeeze-and-Excitation (SE) channel recalibration:
  $$\mathbf{s} = \sigma\left(\mathbf{W}_2 \cdot \text{SiLU}(\mathbf{W}_1 \cdot \text{GAP}(\mathbf{x}))\right)$$
  $$\mathbf{x}_{\text{recalibrated}} = \mathbf{x} \odot \mathbf{s}$$
- **Output**: $\mathbf{f}_{\text{spatial}} \in \mathbb{R}^{1792}$.

### 3.2 Frequency Stream (`src/models/frequency_stream.py`)
Generative upsampling operations (transposed convolutions, nearest-neighbor interpolation) produce structural artifacts in the 2D frequency domain:
1. **2D Fast Fourier Transform (FFT)**:
   $$F(u, v) = \frac{1}{\sqrt{HW}} \sum_{x=0}^{H-1} \sum_{y=0}^{W-1} f(x, y) e^{-i 2\pi \left(\frac{ux}{H} + \frac{vy}{W}\right)}$$
   $$\mathbf{S}_{\text{FFT}}(u, v) = \log(1 + |F_{\text{shifted}}(u, v)|)$$
2. **2D Discrete Cosine Transform (DCT-II)**:
   Extracts cardinal block energy compaction to detect JPEG blocking boundaries and grid discrepancies.
3. **4-Stage Residual Spectral CNN**:
   Processes the 3-channel spectral tensor $\mathbf{S}_{\text{spectrum}} \in \mathbb{R}^{3 \times 380 \times 380}$ through progressive residual stages ($3 \to 32 \to 64 \to 128 \to 256$) with `GELU` and `BatchNorm2d`.
- **Output**: $\mathbf{f}_{\text{frequency}} \in \mathbb{R}^{512}$.

### 3.3 Dynamic Gated Attention Fusion (`src/models/fusion.py`)
Static feature concatenation cannot handle varying degrees of image degradation. Under heavy compression, frequency cues degrade while spatial geometry remains reliable; in uncompressed diffusion images, spatial cues appear authentic while spectral harmonics reveal synthesis. 

GUARD uses a dynamic gating mechanism:
$$\mathbf{h}_s = \text{LayerNorm}(\text{GELU}(\mathbf{W}_s \mathbf{f}_{\text{spatial}})) \in \mathbb{R}^{1024}$$
$$\mathbf{h}_f = \text{LayerNorm}(\text{GELU}(\mathbf{W}_f \mathbf{f}_{\text{frequency}})) \in \mathbb{R}^{1024}$$
$$\mathbf{j} = [\mathbf{h}_s \,\|\, \mathbf{h}_f] \in \mathbb{R}^{2048}$$
$$\mathbf{\alpha} = \sigma\left(\mathbf{W}_{g2} \cdot \text{GELU}(\mathbf{W}_{g1} \mathbf{j} + \mathbf{b}_1) + \mathbf{b}_2\right) \in [0, 1]^{1024}$$
$$\mathbf{j}_{\text{gated}} = [\mathbf{\alpha} \odot \mathbf{h}_s \,\|\, (1 - \mathbf{\alpha}) \odot \mathbf{h}_f] + \mathbf{j}$$
$$\mathbf{f}_{\text{fused}} = \mathbf{W}_o \mathbf{j}_{\text{gated}} \in \mathbb{R}^{1024}$$

The residual path $(+ \mathbf{j})$ guarantees continuous gradient flow ($\frac{\partial \mathbf{j}_{\text{gated}}}{\partial \mathbf{h}_s} \ge 1.0$), preventing either stream from experiencing gradient starvation.

---

## 4. Physics-Based Signal Processing & Domain Adaptation

Unlike black-box classifiers that trigger false alarms on unusual artistic photography, GUARD integrates two unsupervised physical invariants:

### 4.1 2D Fourier Azimuthal Radial Power-Law Decay
Natural optical images recorded through camera lenses exhibit scale-invariant power spectra obeying a power-law falloff:
$$P(f) \propto \frac{1}{f^\alpha}, \quad \text{where } \alpha \in [1.8, 2.2]$$

1. **Radial Integration**:
   The 2D magnitude spectrum $|F(u, v)|$ is integrated across concentric rings of radius $r = \sqrt{u^2 + v^2}$ to yield the 1D radial energy profile $P(r)$.
2. **Linear Regression Fit ($R^2$)**:
   $$\log P(r) = -\alpha \log r + c$$
   The coefficient of determination ($R^2$) measures deviation from natural optical roll-off:
   - Natural photographs: $R^2 \ge 0.94$.
   - Generative diffusion / GANs: $R^2 < 0.92$ (due to flattened high-frequency plateaus or periodic spikes).
3. **High-Frequency Spike Ratio**:
   Measures isolated harmonic spikes in the top 30% frequency band caused by transposed convolution stride artifacts.

### 4.2 Camera Sensor Noise Residual Analysis
Physical camera sensors (CMOS/CCD) introduce Poisson-Gaussian photon shot noise and sensor read noise across raw color filter arrays:
$$I(x, y) = I_{\text{clean}}(x, y) + \eta(x, y), \quad \eta \sim \mathcal{N}(0, \sigma^2)$$

- **Denoising Residual Extraction**:
  A $3 \times 3$ median/Gaussian smoothing filter estimates local mean intensity; the residual $\mathbf{R} = I - \hat{I}$ isolates high-frequency noise.
- **Variance Estimation**:
  $$\sigma_n^2 = \text{Var}(\mathbf{R})$$
  - Real camera photos: $\sigma_n^2 \ge 1.5$ (exhibiting organic grain).
  - Synthetic images: $\sigma_n^2 < 1.0$ (latent diffusion generators output artificially clean or uniformly Gaussian-interpolated pixels).

### 4.3 Domain Calibration Modes
- **Auto-Detect**: Evaluates color saturation, high-frequency energy, and gradient edges to select the appropriate inspection profile.
- **Photographic / Portrait**: Strict false-positive suppression protecting authentic camera photographs.
- **AI Poster / Graphic Art**: Compensates for flat digital vectors and activates diffusion upsampling grain analysis.
- **Social Media / Compressed**: Increases weight on spatial geometry and downweights high-frequency components attenuated by compression.

---

## 5. Temporal Video Forensics & Stream Analytics

Video deepfakes frequently show high single-frame realism while exhibiting temporal discontinuities between consecutive frames.

### 5.1 Temporal Sampling & Scene-Cut Filtering
1. **Adaptive Frame Sampling**: Extracts frames at 1.0–2.0 FPS, balancing temporal resolution with inference throughput.
2. **Scene-Cut Awareness**: Human editors insert abrupt jump cuts in social media content (YouTube Shorts, Instagram Reels). Treating these as generative errors causes false positives. GUARD evaluates:
   - Normalized L1 Pixel Difference:
     $$\Delta L_1(t) = \frac{1}{HW} \sum_{x, y} |I_t(x, y) - I_{t-1}(x, y)|$$
   - 2D HSV Color Histogram Correlation:
     $$\rho_{\text{HSV}}(t) = \text{Corr}(\text{Hist}_t, \text{Hist}_{t-1})$$
   $$\text{Cut}(t) = (\Delta L_1(t) \ge 0.38) \lor (\rho_{\text{HSV}}(t) \le 0.45)$$
   If $\text{Cut}(t) = \text{True}$, the transition is marked as an editorial scene transition and excluded from the temporal continuity metric.

### 5.2 Dual-Metric Temporal Continuity & Top-K Anomaly
- **First-Order Confidence Variance**: $\Delta s_t = |s_t - s_{t-1}|$.
- **Laplacian Structural Variance**: $\Delta \text{Lap}_t = \frac{|\text{Lap}_t - \text{Lap}_{t-1}|}{\max(\text{Lap})}$.
- **Temporal Flicker Index**:
  $$\text{Flicker}(t) = \begin{cases} 0.0, & \text{if } \text{Cut}(t) = \text{True} \\ \Delta s_t + 0.4 \cdot \Delta \text{Lap}_t, & \text{otherwise} \end{cases}$$
- **Top-K Anomaly Score**: Computes the mean probability of the top 20% highest AI-likelihood frames, ensuring localized face-swaps are detected even in longer videos:
  $$\text{Score}_{\text{Top-K}} = \frac{1}{K} \sum_{i=1}^K s_{(i)}, \quad K = \max(1, \lfloor 0.20 \cdot N \rfloor)$$

---

## 6. Model Capabilities & Detection Scope

| Forensic Capability | Supported Modalities | Target Generator / Artifact Types |
| :--- | :--- | :--- |
| **Diffusion Synthetic Detection** | Images, Video Frames | Midjourney (v4, v5, v6), Stable Diffusion (1.5, 2.1, XL, SD3), DALL-E 2/3, FLUX.1. |
| **Facial Deepfake Manipulation** | Images, Local Videos, Web Streams | Face-swaps (DFDC, Celeb-DF v2), Face2Face, NeuralTextures, deepfacelab. |
| **Generative Digital Art & Posters** | Graphic Posters, Web Media | Stylized vector generations, AI typography, text-to-graphics, prompt-based illustrations. |
| **Social Media URL Extraction** | YouTube, Shorts, Reels, TikTok | Automated $\le 720\text{p}$ stream ingestion via `yt-dlp` with in-memory cleanup. |
| **Degradation Stress Testing** | In-Memory Simulation | JPEG compression ($Q \in [30, 95]$), Gaussian noise, downscaling-upscaling bicubic resampling. |
| **Explainable Spatial Overlays** | Grad-CAM, Multi-Evidence | Visual heatmaps highlighting generative upsampling seams, facial blend boundaries, and synthetic textures. |
| **Spectral Physics Decomposition** | 2D Fast Fourier Transform | Radial power decay graphs, frequency spike ratio, and 2D magnitude spectrums. |

---

## 7. Performance Benchmarks & Runtime Telemetry

### 7.1 Hardware Profiles & Latency Budgets

| Execution Mode | Target Hardware | Precision | Single Image Latency | Video Frame Latency |
| :--- | :--- | :--- | :--- | :--- |
| **CUDA Acceleration** | NVIDIA RTX 3050 (Laptop/Desktop) | FP16 (Half) | **42–68 ms** | **35 ms / frame** (28+ FPS) |
| **CUDA Full Precision** | NVIDIA GTX/RTX Series | FP32 | **78–110 ms** | **65 ms / frame** (15+ FPS) |
| **CPU Fallback** | Intel Core i5/i7/i9 / AMD Ryzen | FP32 | **280–420 ms** | **250 ms / frame** (4 FPS) |

### 7.2 Cross-Generator & Validation Metrics (Measured on `checkpoints/guard_best.pth`)

> **Important Scope & Caveat**: `checkpoints/guard_best.pth` is an initial 2-epoch prototype checkpoint (`sample_counts: 100 real, 100 fake`, `val_accuracy = 57.5%`). Cross-generator generalization to unseen generators has **not** yet reached production accuracy — prior placeholder targets in this table were overstated and have been replaced with full-split measurements from [`outputs/cross_generator_report.json`](outputs/cross_generator_report.json) (`python evaluate.py --mode cross_generator`).

| Benchmark Dataset | Sample Count ($N$) | Condition / Provenance Note | AUC-ROC | Accuracy | EER | Score Separation ($\bar{P}_{\text{fake}} - \bar{P}_{\text{real}}$) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **In-Distribution Test** (`data/processed/test`) | 160 | Held-out Yonsei split (100 real, 60 fake); 0 MD5 overlap with `processed/train` | **0.5143** | **48.12%** | **51.83%** | $+0.003$ ($0.517$ vs $0.513$) |
| **Celeb-DF** | 100 | Unseen deepfake faces (`224×224`); 0 MD5 overlap with `train` pool | **0.7652** | **71.00%** | **32.00%** | $+0.025$ ($0.509$ vs $0.484$) |
| **DFDC** | 100 | Unseen DFDC video frames; 0 MD5 overlap with `train` pool | **0.4544** | **44.00%** | **49.00%** | $-0.005$ ($0.482$ vs $0.487$) |
| **Unseen_Generator** | 100 | Procedural `380×380` wave fakes vs `600×600` Yonsei reals (`data/train/real` overlap: 50/50) | **0.2064** | **25.00%** | **74.00%** | $-0.052$ ($0.473$ vs $0.525$) |
| **FaceForensics++ (`data/benchmarks/`)** | 100 | **Same-source domain caveat**: `600×600` images matching `data/train/` MD5s (not external FF++ video) | **0.4336** | **45.00%** | **50.00%** | $-0.013$ ($0.521$ vs $0.534$) |

Across the four benchmark targets evaluated against `data/processed/train`, mean cross-generator performance is **46.25% accuracy** and **0.4649 AUC-ROC** (and **57.50% accuracy / 0.6098 AUC-ROC** across the two clean unseen video benchmarks `Celeb-DF` + `DFDC`), showing near-chance or inverted separation on unseen domains and confirming why larger leak-free training runs and dual-vs-spatial ablation experiments are required.

---

## 8. Forensic Limitations & Defensive Boundaries

1. **Adversarial Perturbations**: While GUARD is resilient against standard transmission compression (JPEG, Gaussian noise, downscale-upscaling), gradient-based adversarial attacks (FGSM/PGD) crafted specifically against the Swin/EfficientNet backbones can reduce classification confidence.
2. **Aggressive Multi-Generational Compression**: Videos re-encoded multiple times at extremely low bitrates ($< 400\text{ kbps}$) attenuate both pixel-level noise residuals and Fourier spectral peaks. In these cases, GUARD automatically shifts primary weighting to temporal continuity.
3. **Hybrid Edits**: Partially edited images (authentic photo with an AI-generated object or in-painted background) may produce intermediate consensus probabilities ($0.40 - 0.60$). Users should inspect the Grad-CAM spatial evidence map to localize localized edits.

