# GUARD CIFAKE Ablation: Dual-Stream vs. Spatial-Only (`128px`, Seed `42`)

Controlled comparison of `use_frequency=False` (spatial-only baseline) vs. `use_frequency=True` (dual-stream: spatial + frequency branch) on CIFAKE (`birdy654/cifake-real-and-ai-generated-synthetic-images`). All training, split, augmentation, optimization, and evaluation settings are held identical except `use_frequency`.

## Plain Verdict

**On CIFAKE 128px in-distribution (`N=19,622`), adding the frequency stream did not hurt, and nudged every test metric slightly higher (`+0.24 pp` accuracy, `-0.13 pp` EER, `+0.00015` AUC-ROC, `47` fewer errors out of `443`), but the gain is too small on a single seed (`42`) near ceiling (`0.9980` vs `0.9981` AUC) to claim a decisive improvement beyond run-to-run noise.**  
Achieving those `47` fewer errors (`-36` false positives, `-11` false negatives) costs **`+7,125,248` parameters (`+30.72%`)** and **`+29.83 min` training time (`+46.13%`)** on the RTX 3050 6GB. Cross-generator utility of the frequency branch on unseen generators is outside this in-distribution CIFAKE experiment.

---

## 1. Split Parity & Contamination Proof

Both arms used identical `data/external/cifake/train` (`80,000` train / `20,000` val, `grouping_policy: per_image_by_design`) and evaluated on the entire `data/external/cifake/test` split (`N=19,622`: `10,000` Real, `9,622` Fake).

| Check | Spatial-Only (`mode=spatial`) | Dual-Stream (`mode=dual`) |
| --- | --- | --- |
| `split_fingerprint_sha256` | `1fc21ba166ed4fa4f5fae26af8874d20215254bd8c328e9d212779a29f58779d` | `1fc21ba166ed4fa4f5fae26af8874d20215254bd8c328e9d212779a29f58779d` |
| Train / Val array parity | Exact bit-for-bit match (`80,000` / `20,000`) | Exact bit-for-bit match (`80,000` / `20,000`) |
| `train_hashes_checked` (SHA-256) | `99,080` | `99,080` |
| `train_overlap_total` vs. test (`N=19,622`) | **`0`** (`is_disjoint_from_train: true`) | **`0`** (`is_disjoint_from_train: true`) |

> **Internal Train/Val Note:** Raw `data/external/cifake/train` contains `99,080` unique SHA-256 hashes across `100,000` files, so the deterministic `80/20` train/val split (`79,422` unique train hashes, `19,959` unique val hashes) shares `301` identical SHA-256 image hashes internally across train and val. This caveat is **identical** across both arms because both share the exact same split manifest. Zero (`0`) test images appear in `cifake/train`.

---

## 2. Controlled Configuration & Hardware Verification

- **Python / CUDA Environment (verified on `.venv\Scripts\python.exe`):** `torch 2.14.0+cu130`, `torch.cuda.is_available() == True`, device `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (observed live during dual-stream training at `86%` GPU utilization and `4,650 / 6,144 MiB` VRAM, no OOM). Global system Python has CPU-only PyTorch and was not used.
- **Identical Hyperparameters & Pipeline (`use_frequency` is the only functional difference):**
  `data_dir=data/external/cifake/train`, `image_size=128`, `batch_size=64`, `epochs=12`, `seed=42`, `lr=0.0001`, `weight_decay=0.0001`, `val_split=0.2`, `warmup_epochs=2`, `max_grad_norm=1.0`, `num_workers=4`, `mixed_precision_active=true` (AMP FP16), `freeze_backbone=false`.

| Run Property | Spatial-Only (`cifake_spatial_128`) | Dual-Stream (`cifake_dual_128`) | Delta (Dual - Spatial) |
| --- | --- | --- | --- |
| `ablation_mode` / `use_frequency` | `spatial_only` / `false` | `dual_stream` / `true` | Frequency stream enabled |
| Total Parameters | `23,195,209` | `30,320,457` | `+7,125,248` (`+30.72%`) |
| Training Time (12 epochs) | `64.66 min` | `94.49 min` | `+29.83 min` (`+46.13%`) |
| Best Validation Epoch | Epoch `10 / 12` | Epoch `10 / 12` | Identical peak epoch |
| Best Validation Accuracy / Loss | `97.73%` / `0.0639` | `97.83%` / `0.0607` | `+0.10 pp` / `-0.0032` |
| Recorded `git_commit` | `98481cc1a89846b53ba700db249e2b6bf1d4e87c` | `2bbda759121476ae863235417d57b4342a6bd408` | — |

---

## 3. Side-by-Side Test Results (`data/external/cifake/test`, `N=19,622`)

Evaluated cleanly on `10,000` Real + `9,622` Fake images (`TrainOverlap=0`):

| Metric | Spatial-Only (`use_frequency=false`) | Dual-Stream (`use_frequency=true`) | Delta (Dual - Spatial) |
| --- | --- | --- | --- |
| **Accuracy** | `0.9774` (`97.7423%`) | `0.9798` (`97.9819%`) | **`+0.2395 pp`** |
| **AUC-ROC** | `0.9980` (`0.997956`) | `0.9981` (`0.998107`) | **`+0.000152`** |
| **Average Precision** | `0.9979` (`0.997919`) | `0.9980` (`0.998001`) | `+0.000082` |
| **EER** | `0.0215` (`2.1507%`) | `0.0202` (`2.0181%`) | **`-0.1326 pp`** (lower is better) |
| **EER Threshold** | `0.6921` | `0.7233` | `+0.0312` |
| **Precision** | `0.9686` (`0.968555`) | `0.9722` (`0.972160`) | `+0.3604 pp` |
| **Recall** | `0.9860` (`0.985970`) | `0.9871` (`0.987113`) | `+0.1143 pp` |
| **F1 Score** | `0.9772` (`0.977185`) | `0.9796` (`0.979579`) | `+0.002394` |
| **Mean $P(\text{Fake})$ — Real / Fake** | `0.0422` / `0.9785` | `0.0370` / `0.9809` | `-0.0053` / `+0.0024` |
| **Score Separation** | `0.9363` | `0.9440` | `+0.0077` |
| **Total Errors (`FP + FN`)** | `443` / `19,622` | `396` / `19,622` | **`-47` errors (`-10.61%`)** |

### Confusion Matrices (`Real = 0`, `Fake = 1`)

| Arm | True Negative (`Real -> Real`) | False Positive (`Real -> Fake`) | False Negative (`Fake -> Real`) | True Positive (`Fake -> Fake`) |
| --- | --- | --- | --- | --- |
| **Spatial-Only** | `9,692` | `308` | `135` | `9,487` |
| **Dual-Stream** | `9,728` | `272` | `124` | `9,498` |
| **Delta (Dual - Spatial)** | `+36` | `-36` | `-11` | `+11` |

---

## 4. Interpretation

1. **No degradation:** Dual-stream performed strictly no worse than spatial-only across validation (`97.83%` vs `97.73%`), overall accuracy (`97.98%` vs `97.74%`), AUC-ROC (`0.9981` vs `0.9980`), EER (`2.02%` vs `2.15%`), false positives (`272` vs `308`), and false negatives (`124` vs `135`).
2. **Ceiling & single-seed noise caveat:** At `~97.8%–98.0%` accuracy and `0.998` AUC-ROC, both models already solve CIFAKE near saturation. Single-sample binomial standard error on `N=19,622` at this accuracy is `~0.10 pp` (`unpaired z = 1.64`, below `1.96`), and validation accuracy differs by only `+0.10 pp` across a single random seed (`42`). Therefore, the `+0.24 pp` / `+0.00015` AUC difference is consistent with a **tiny edge or within single-seed variance** rather than strong proof of an architectural advantage on CIFAKE.
3. **Compute tradeoff:** Enabling the frequency branch increased parameter count by `+30.72%` (`23.20M -> 30.32M`) and training wall-clock time by `+46.13%` (`64.66 -> 94.49 min`) for a `0.24 pp` test accuracy / `0.00015` AUC delta on this dataset.

---

## 5. Exact Reproduction Commands & Artifact Paths

### Spatial-Only Baseline
```powershell
.\.venv\Scripts\python.exe -u train_cifake.py --mode spatial --seed 42
.\.venv\Scripts\python.exe -u evaluate.py --mode in_distribution --checkpoint checkpoints/cifake_spatial_128.pth --data-dir data/external/cifake/test --train-dir data/external/cifake/train --batch-size 64 --output-report outputs/cifake_spatial_128_test_report.json
```
- Checkpoint: `checkpoints/cifake_spatial_128.pth`
- Config: `checkpoints/cifake_spatial_128_config.json`
- Split manifest: `checkpoints/cifake_spatial_128_split_manifest.json`
- Training log: `checkpoints/cifake_spatial_128_train.log`
- Test report: `outputs/cifake_spatial_128_test_report.json`

### Dual-Stream Arm
```powershell
.\.venv\Scripts\python.exe -u train_cifake.py --mode dual --seed 42
.\.venv\Scripts\python.exe -u evaluate.py --mode in_distribution --checkpoint checkpoints/cifake_dual_128.pth --data-dir data/external/cifake/test --train-dir data/external/cifake/train --batch-size 64 --output-report outputs/cifake_dual_128_test_report.json
```
- Checkpoint: `checkpoints/cifake_dual_128.pth`
- Config: `checkpoints/cifake_dual_128_config.json`
- Split manifest: `checkpoints/cifake_dual_128_split_manifest.json`
- Training log: `checkpoints/cifake_dual_128_train.log`
- Test report: `outputs/cifake_dual_128_test_report.json`
