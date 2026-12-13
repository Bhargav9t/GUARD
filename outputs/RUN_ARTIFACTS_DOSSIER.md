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

### 1.3 `evaluation_report.json` (`outputs/evaluation_report.json`, $N=40$ 3-condition subset)
```json
{
    "condition_1_clean": {
        "FaceForensics++": {
            "accuracy": 0.55,
            "precision": 0.625,
            "recall": 0.25,
            "f1_score": 0.35714285714285715,
            "auc_roc": 0.7725,
            "average_precision": 0.7577884100838065,
            "eer": 0.325,
            "eer_threshold": 0.4116416871547699,
            "true_negatives": 17,
            "false_positives": 3,
            "false_negatives": 15,
            "true_positives": 5,
            "dataset_name": "Clean-FaceForensics++",
            "total_samples": 40
        },
        "Celeb-DF": {
            "accuracy": 0.5,
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0,
            "auc_roc": 0.31499999999999995,
            "average_precision": 0.500092916509508,
            "eer": 0.65,
            "eer_threshold": 0.3539220988750458,
            "true_negatives": 20,
            "false_positives": 0,
            "false_negatives": 20,
            "true_positives": 0,
            "dataset_name": "Clean-Celeb-DF",
            "total_samples": 40
        },
        "DFDC": {
            "accuracy": 0.5,
            "precision": 0.5,
            "recall": 0.05,
            "f1_score": 0.09090909090909091,
            "auc_roc": 0.2675,
            "average_precision": 0.43216238279327707,
            "eer": 0.75,
            "eer_threshold": 0.3979164958000183,
            "true_negatives": 19,
            "false_positives": 1,
            "false_negatives": 19,
            "true_positives": 1,
            "dataset_name": "Clean-DFDC",
            "total_samples": 40
        },
        "In-Distribution-Test": {
            "accuracy": 0.675,
            "precision": 1.0,
            "recall": 0.35,
            "f1_score": 0.5185185185185185,
            "auc_roc": 0.785,
            "average_precision": 0.8149242661578188,
            "eer": 0.25,
            "eer_threshold": 0.4213911294937134,
            "true_negatives": 20,
            "false_positives": 0,
            "false_negatives": 13,
            "true_positives": 7,
            "dataset_name": "Clean-In-Distribution-Test",
            "total_samples": 40
        },
        "_aggregate": {
            "average_accuracy": 0.55625,
            "average_auc_roc": 0.535
        }
    },
    "condition_2_degraded": {
        "JPEG_Q85_Mild": {
            "accuracy": 0.675,
            "precision": 1.0,
            "recall": 0.35,
            "f1_score": 0.5185185185185185,
            "auc_roc": 0.7725,
            "average_precision": 0.8321210935856245,
            "eer": 0.275,
            "eer_threshold": 0.44690218567848206,
            "true_negatives": 20,
            "false_positives": 0,
            "false_negatives": 13,
            "true_positives": 7,
            "dataset_name": "Degraded-JPEG_Q85_Mild",
            "total_samples": 40
        },
        "JPEG_Q60_Medium": {
            "accuracy": 0.675,
            "precision": 0.8888888888888888,
            "recall": 0.4,
            "f1_score": 0.5517241379310345,
            "auc_roc": 0.755,
            "average_precision": 0.8194145233713311,
            "eer": 0.3,
            "eer_threshold": 0.45630887150764465,
            "true_negatives": 19,
            "false_positives": 1,
            "false_negatives": 12,
            "true_positives": 8,
            "dataset_name": "Degraded-JPEG_Q60_Medium",
            "total_samples": 40
        },
        "JPEG_Q35_Heavy": {
            "accuracy": 0.7,
            "precision": 0.8333333333333334,
            "recall": 0.5,
            "f1_score": 0.625,
            "auc_roc": 0.76,
            "average_precision": 0.809039328451093,
            "eer": 0.30000000000000004,
            "eer_threshold": 0.4606771171092987,
            "true_negatives": 18,
            "false_positives": 2,
            "false_negatives": 10,
            "true_positives": 10,
            "dataset_name": "Degraded-JPEG_Q35_Heavy",
            "total_samples": 40
        },
        "Resizing_0.75x": {
            "accuracy": 0.65,
            "precision": 0.875,
            "recall": 0.35,
            "f1_score": 0.5,
            "auc_roc": 0.7549999999999999,
            "average_precision": 0.7862949263831602,
            "eer": 0.375,
            "eer_threshold": 0.44810959696769714,
            "true_negatives": 19,
            "false_positives": 1,
            "false_negatives": 13,
            "true_positives": 7,
            "dataset_name": "Degraded-Resizing_0.75x",
            "total_samples": 40
        },
        "Resizing_0.50x": {
            "accuracy": 0.625,
            "precision": 0.8571428571428571,
            "recall": 0.3,
            "f1_score": 0.4444444444444444,
            "auc_roc": 0.7550000000000001,
            "average_precision": 0.7893237027391078,
            "eer": 0.30000000000000004,
            "eer_threshold": 0.43011003732681274,
            "true_negatives": 19,
            "false_positives": 1,
            "false_negatives": 14,
            "true_positives": 6,
            "dataset_name": "Degraded-Resizing_0.50x",
            "total_samples": 40
        },
        "Blur_Kernel_5": {
            "accuracy": 0.575,
            "precision": 1.0,
            "recall": 0.15,
            "f1_score": 0.2608695652173913,
            "auc_roc": 0.745,
            "average_precision": 0.8220861314611314,
            "eer": 0.325,
            "eer_threshold": 0.3840721547603607,
            "true_negatives": 20,
            "false_positives": 0,
            "false_negatives": 17,
            "true_positives": 3,
            "dataset_name": "Degraded-Blur_Kernel_5",
            "total_samples": 40
        },
        "Compound_JPEG50_Resize0.7x": {
            "accuracy": 0.675,
            "precision": 1.0,
            "recall": 0.35,
            "f1_score": 0.5185185185185185,
            "auc_roc": 0.77,
            "average_precision": 0.8259506261193206,
            "eer": 0.225,
            "eer_threshold": 0.4342646300792694,
            "true_negatives": 20,
            "false_positives": 0,
            "false_negatives": 13,
            "true_positives": 7,
            "dataset_name": "Compound_JPEG50_Resize0.7x",
            "total_samples": 40
        },
        "_aggregate": {
            "average_accuracy": 0.6535714285714285,
            "degradation_drop": -0.09732142857142845
        }
    },
    "condition_3_unseen_generator": {
        "Unseen_Generator": {
            "accuracy": 0.425,
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0,
            "auc_roc": 0.275,
            "average_precision": 0.3828968401082702,
            "eer": 0.6,
            "eer_threshold": 0.35445424914360046,
            "true_negatives": 17,
            "false_positives": 3,
            "false_negatives": 20,
            "true_positives": 0,
            "dataset_name": "Unseen-Generator-Benchmark",
            "total_samples": 40
        }
    },
    "summary_comparison": {
        "condition_1_clean_accuracy": 0.55625,
        "condition_1_clean_auc": 0.535,
        "condition_2_degraded_accuracy": 0.6535714285714285,
        "condition_2_degradation_drop": -0.09732142857142845,
        "condition_3_unseen_generator_accuracy": 0.425,
        "condition_3_unseen_generator_auc": 0.275,
        "generalization_gap": 0.13125000000000003
    }
}
```

### 1.4 Cross-Generator Audit (`outputs/cross_generator_report.json`, full $N=100/160$ splits)
```json
{
    "in_distribution": {
        "accuracy": 0.48125,
        "precision": 0.3883495145631068,
        "recall": 0.6666666666666666,
        "f1_score": 0.49079754601226994,
        "auc_roc": 0.5143333333333333,
        "average_precision": 0.40424803439767326,
        "eer": 0.5183333333333333,
        "eer_threshold": 0.5118554830551147,
        "true_negatives": 37,
        "false_positives": 63,
        "false_negatives": 20,
        "true_positives": 40,
        "dataset_name": "In-Distribution-Test",
        "total_samples": 160,
        "mean_prob_real": 0.5134462118148804,
        "mean_prob_fake": 0.5168064832687378,
        "score_separation": 0.003360271453857422,
        "real_count": 100,
        "fake_count": 60,
        "train_overlap_real": 0,
        "train_overlap_fake": 0,
        "train_overlap_total": 0,
        "is_disjoint_from_train": true
    },
    "cross_generator_targets": {
        "Celeb-DF": {
            "accuracy": 0.71,
            "precision": 0.7333333333333333,
            "recall": 0.66,
            "f1_score": 0.6947368421052632,
            "auc_roc": 0.7652,
            "average_precision": 0.8138402067367854,
            "eer": 0.31999999999999995,
            "eer_threshold": 0.4970017969608307,
            "true_negatives": 38,
            "false_positives": 12,
            "false_negatives": 17,
            "true_positives": 33,
            "dataset_name": "Celeb-DF",
            "total_samples": 100,
            "mean_prob_real": 0.4837322533130646,
            "mean_prob_fake": 0.5090417265892029,
            "score_separation": 0.025309473276138306,
            "real_count": 50,
            "fake_count": 50,
            "train_overlap_real": 0,
            "train_overlap_fake": 0,
            "train_overlap_total": 0,
            "is_disjoint_from_train": true,
            "acc_gap_vs_in_dist": -0.22874999999999995,
            "auc_gap_vs_in_dist": -0.2508666666666667
        },
        "DFDC": {
            "accuracy": 0.44,
            "precision": 0.38461538461538464,
            "recall": 0.2,
            "f1_score": 0.2631578947368421,
            "auc_roc": 0.45439999999999997,
            "average_precision": 0.47148563140689664,
            "eer": 0.49,
            "eer_threshold": 0.4871651530265808,
            "true_negatives": 34,
            "false_positives": 16,
            "false_negatives": 40,
            "true_positives": 10,
            "dataset_name": "DFDC",
            "total_samples": 100,
            "mean_prob_real": 0.48671695590019226,
            "mean_prob_fake": 0.4819759726524353,
            "score_separation": -0.004740983247756958,
            "real_count": 50,
            "fake_count": 50,
            "train_overlap_real": 0,
            "train_overlap_fake": 0,
            "train_overlap_total": 0,
            "is_disjoint_from_train": true,
            "acc_gap_vs_in_dist": 0.04125000000000001,
            "auc_gap_vs_in_dist": 0.05993333333333334
        },
        "Unseen_Generator": {
            "accuracy": 0.25,
            "precision": 0.2222222222222222,
            "recall": 0.2,
            "f1_score": 0.21052631578947367,
            "auc_roc": 0.20639999999999997,
            "average_precision": 0.3519135112591836,
            "eer": 0.74,
            "eer_threshold": 0.49292075634002686,
            "true_negatives": 15,
            "false_positives": 35,
            "false_negatives": 40,
            "true_positives": 10,
            "dataset_name": "Unseen_Generator",
            "total_samples": 100,
            "mean_prob_real": 0.5247856378555298,
            "mean_prob_fake": 0.47255799174308777,
            "score_separation": -0.05222764611244202,
            "real_count": 50,
            "fake_count": 50,
            "train_overlap_real": 0,
            "train_overlap_fake": 0,
            "train_overlap_total": 0,
            "is_disjoint_from_train": true,
            "acc_gap_vs_in_dist": 0.23125,
            "auc_gap_vs_in_dist": 0.30793333333333334
        },
        "FaceForensics++": {
            "accuracy": 0.45,
            "precision": 0.463768115942029,
            "recall": 0.64,
            "f1_score": 0.5378151260504201,
            "auc_roc": 0.4336,
            "average_precision": 0.44145219881591014,
            "eer": 0.5,
            "eer_threshold": 0.5292519330978394,
            "true_negatives": 13,
            "false_positives": 37,
            "false_negatives": 18,
            "true_positives": 32,
            "dataset_name": "FaceForensics++",
            "total_samples": 100,
            "mean_prob_real": 0.5335372090339661,
            "mean_prob_fake": 0.5206239223480225,
            "score_separation": -0.012913286685943604,
            "real_count": 50,
            "fake_count": 50,
            "train_overlap_real": 0,
            "train_overlap_fake": 0,
            "train_overlap_total": 0,
            "is_disjoint_from_train": true,
            "acc_gap_vs_in_dist": 0.03125,
            "auc_gap_vs_in_dist": 0.08073333333333332
        }
    },
    "summary": {
        "ablation_mode": "dual_stream",
        "train_source": "data\\processed\\train",
        "train_unique_hashes": 1400,
        "in_dist_accuracy": 0.48125,
        "in_dist_auc_roc": 0.5143333333333333,
        "disjoint_targets_evaluated": [
            "Celeb-DF",
            "DFDC",
            "Unseen_Generator",
            "FaceForensics++"
        ],
        "mean_disjoint_cross_gen_accuracy": 0.46249999999999997,
        "mean_disjoint_cross_gen_auc_roc": 0.4649,
        "mean_cross_gen_acc_gap": 0.018750000000000044,
        "mean_cross_gen_auc_gap": 0.04943333333333333
    }
}
```
