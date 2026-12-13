# GUARD Run Artifacts Package

> **Important Notice**: Only one trained baseline run exists on disk (`step0-freeze` / `checkpoints/guard_best.pth`). No new `~25 GPU hour` validation-matrix runs have executed yet because (1) no validation matrix file exists in the repository, (2) active PyTorch is CPU-only (`torch 2.14.0+cpu`), and (3) `data/train/` holds `2,041` standalone face images. This file provides the complete verified artifacts on disk for `step0-freeze`.

---

## Run 1: `step0-freeze` (Pre-Matrix Baseline — `checkpoints/guard_best.pth`)

### 1.1 Training Log Status (`logs/` absent pre-freeze)
```text
BASELINE RUN (step0-freeze / checkpoints/guard_best.pth) TRAINING LOG STATUS:
- No separate .log file was written by train.py when checkpoints/guard_best.pth was originally trained.
- Metadata embedded inside checkpoints/guard_best.pth:
{
  "epoch": 2,
  "loss": 0.6919927060604095,
  "accuracy": 56.25,
  "val_loss": 0.6865516424179077,
  "val_accuracy": 57.49999999999999,
  "sample_counts": {
    "real": 100,
    "fake": 100
  }
}

MATRIX RUNS (~25 GPU HOURS) STATUS:
- Blocked and NOT yet started:
  1. No validation plan / experiment matrix document exists in GUARD-PBL specifying the run list.
  2. Active Python (3.13) has torch 2.14.0+cpu (torch.cuda.is_available() == False) despite local RTX 3050 6GB GPU.
  3. Local data/train/ has 2,041 standalone images (not multi-video datasets for a 25 GPU-hour sweep).
- Once unblocked, train.py now automatically writes per run:
  * checkpoints/<run_id>.pth
  * checkpoints/<run_id>_config.json
  * checkpoints/<run_id>_split_manifest.json
  * logs/<run_id>_train.log
  * outputs/<run_id>_evaluation_report.json (via evaluate.py)
```

### 1.2 Config (`configs/runs/step0-freeze.json`)
```json
{
  "run_id": "step0-freeze",
  "git_tag": "step0-freeze",
  "description": "Baseline repository freeze prior to experimental runs (GUARD dual-stream + hybrid consensus + Apple HIG frontend)",
  "guard_config": {
    "paths": {
      "root_dir": ".",
      "data_dir": "data",
      "checkpoints_dir": "checkpoints",
      "logs_dir": "logs",
      "outputs_dir": "outputs"
    },
    "face_alignment": {
      "enable_face_crop": true,
      "detector_backend": "retinaface",
      "confidence_threshold": 0.9,
      "crop_margin": 0.25,
      "target_face_size": [
        380,
        380
      ]
    },
    "spatial": {
      "backbone_name": "efficientnet_b4",
      "pretrained": true,
      "image_size": [
        380,
        380
      ],
      "mean": [
        0.485,
        0.456,
        0.406
      ],
      "std": [
        0.229,
        0.224,
        0.225
      ],
      "feature_dim": 1792,
      "dropout_rate": 0.3
    },
    "frequency": {
      "input_size": [
        380,
        380
      ],
      "channel_mode": "rgb",
      "in_channels": 3,
      "feature_dim": 512,
      "conv_channels": [
        32,
        64,
        128,
        256
      ],
      "eps": 1e-08
    },
    "fusion": {
      "fusion_type": "gated",
      "hidden_dim": 1024,
      "num_heads": 4,
      "dropout_rate": 0.3
    },
    "head": {
      "num_classes": 1,
      "labels": [
        "Real",
        "AI-Generated / Manipulated"
      ],
      "decision_threshold": 0.5
    },
    "augmentation": {
      "jpeg_compression_prob": 0.5,
      "jpeg_quality_range": [
        30,
        95
      ],
      "blur_prob": 0.3,
      "blur_limit": [
        3,
        7
      ],
      "noise_prob": 0.3,
      "noise_var_limit": [
        10.0,
        50.0
      ],
      "downscale_prob": 0.3,
      "downscale_scale_range": [
        0.5,
        0.95
      ],
      "horizontal_flip_prob": 0.5,
      "random_rotate_prob": 0.3,
      "rotate_limit": 15
    },
    "training": {
      "seed": 42,
      "batch_size": 16,
      "num_workers": 4,
      "epochs": 50,
      "learning_rate": 0.0001,
      "weight_decay": 0.0001,
      "scheduler_type": "cosine",
      "min_lr": 1e-06,
      "warmup_epochs": 3,
      "max_grad_norm": 1.0,
      "mixed_precision": true,
      "save_frequency": 5
    },
    "evaluation": {
      "benchmarks": [
        "FaceForensics++",
        "Celeb-DF-v2",
        "DFDC",
        "DiffusionForensics"
      ],
      "jpeg_sweep_qualities": [
        90,
        70,
        50,
        30
      ],
      "blur_sweep_sigmas": [
        0.5,
        1.0,
        1.5,
        2.0
      ]
    },
    "ui": {
      "host": "127.0.0.1",
      "port": 8501,
      "app_title": "GUARD // AI-Generated & Real Image Detector",
      "max_upload_size_mb": 25
    }
  },
  "default_detector_engine": "GUARD Multi-Evidence Hybrid (Swin + SDXL + Midjourney + Physics) [RECOMMENDED]",
  "local_checkpoints_sha256": {
    "guard_best.pth": {
      "size_bytes": 122105789,
      "sha256": "9579efa472ca25d567e55d01d557904cac1e0806245f0e0c4459b4a905d2a5e7"
    },
    "guard_model.pth": {
      "size_bytes": 122106607,
      "sha256": "9f32a222871cba7c3fb7afa28cd382b9a22fd9183df8d7edf17e9840c42ba667"
    }
  }
}
```

> **Status**: Benchmark tables below (`evaluation_report.json` and `cross_generator_report.json`) have been **INVALIDATED AND REMOVED** because forensic auditing showed `data/benchmarks/FaceForensics++` was 100% SHA-256 duplicates of `data/train/`, `data/benchmarks/Unseen_Generator` paired `data/train/real` duplicates with procedural sine/ripple overlays, `data/processed/test` overlapped `data/train/` (`160/160`), and `checkpoints/guard_best.pth` was a 2-epoch prototype on `100` real + `100` fake Yonsei Photoshop images. Both invalid benchmark directories were moved to `data/quarantine/invalid_benchmarks/`.

### 1.3 `evaluation_report.json` (`outputs/evaluation_report.json`)
- **Status**: `INVALID` (all prior metric tables removed).

### 1.4 Cross-Generator Audit (`outputs/cross_generator_report.json`)
- **Status**: `INVALID` (all prior metric tables removed).

---

## Run 2: `cifake_spatial_128` (`train_cifake.py --mode spatial --seed 42`)

- **Checkpoint / Artifacts**:
  - `checkpoints/cifake_spatial_128.pth` (`Epoch 10/12`, Best Val Acc `97.73%`, Best Val Loss `0.0639`)
  - `checkpoints/cifake_spatial_128_config.json` (`128×128`, batch `64`, `12` epochs, `seed=42`, `AMP=True`, `trainer=train_cifake.py`, zero `configs/config.py`)
  - `checkpoints/cifake_spatial_128_split_manifest.json` (`80,000` train / `20,000` val, `grouping_policy="per_image_by_design"`)
  - `checkpoints/cifake_spatial_128_train.log` (`64.66 min` total training log)
- **Clean CIFAKE Test Evaluation (`outputs/cifake_spatial_128_test_report.json`)**:
  - `N = 19,622` (`10,000` real, `9,622` fake; `378` upstream byte-identical `train/test` fake duplicates quarantined to `data/quarantine/cifake_test_duplicates/`)
  - SHA-256 Overlap vs `data/external/cifake/train` (`99,080` unique hashes): `0`
  - Accuracy: `97.74%` (`0.9774`), AUC-ROC: `0.9980`, F1: `0.9772`, EER: `2.15%`, Confusion (`TN=9,692`, `FP=308`, `FN=135`, `TP=9,487`)
- **Cross-Generator Holdout (`outputs/cifake_to_tiny_genimage_holdout_report.json`)**:
  - Dataset: `data/external/tiny_genimage` (`cartografia/unbiased-tiny-genimage`, `metadata.csv` with `6,960` real group IDs / `5,248` multi-image groups across ImageNet synsets & GenImage generator class IDs)
  - `N = 23,328` (`5,828` real, `17,500` fake across ADM, BigGAN, Midjourney, VQDM, GLIDE, SD v1.5, Wukong)
  - SHA-256 Overlap vs `data/external/cifake/train`: `0`
  - Accuracy: `55.25%` (`0.5525`), AUC-ROC: `0.5641`, F1: `0.6528`, EER: `45.40%`, Cross-Generator Gap: `+42.49%` Acc / `+0.4339` AUC-ROC
