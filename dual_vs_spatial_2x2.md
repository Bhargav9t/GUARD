# GUARD 2x2 Ablation: Spatial-Only vs. Dual-Stream Across In-Distribution (CIFAKE) & Holdout (`tiny-genimage`)

Head-to-head `2x2` evaluation of [cifake_spatial_128.pth](checkpoints/cifake_spatial_128.pth) (`use_frequency=False`) and [cifake_dual_128.pth](checkpoints/cifake_dual_128.pth) (`use_frequency=True`) using identical training (`train_cifake.py`, `128px`, batch `64`, `12` epochs, `seed=42`, identical split fingerprint `1fc21ba166ed4fa4f5fae26af8874d20215254bd8c328e9d212779a29f58779d`), identical evaluation code (`evaluate.py --mode cross_generator` / `GUARDEvaluator.run_cross_generator_test`), and identical evaluation files (`data/external/cifake/test` and `data/external/tiny_genimage`).

## Plain Verdict: Did the Spectral Branch Change Cross-Generator AUC?

**Yes — it made cross-generator discrimination worse (`-0.0782` AUC-ROC, `+4.98 pp` EER).**  
Adding the spectral/frequency branch dropped `tiny-genimage` AUC-ROC from **`0.5641`** (spatial-only) to **`0.4859`** (dual-stream, below `0.500` random guessing) and pushed EER from **`45.40%`** up to **`50.37%`**. Rather than learning generator-invariant artifacts, the dual-stream model shifted predicted fake probabilities upward across both real (`0.6953`) and fake (`0.6800`) out-of-distribution inputs, producing an inverted mean score separation (`-0.0153`) and a `69.78%` false-positive rate on real photos.

> **Important Domain-Shift Caveat (`tiny-genimage` Real Class):** `tiny-genimage`'s `5,828` real images (`Nature`, `ILSVRC2012_val_*.JPEG`) are **ImageNet-derived rather than CIFAR-10** (unlike CIFAKE's real split), and its `17,500` synthetic images span seven unseen generators (`ADM`, `BigGAN`, `Midjourney`, `VQDM`, `glide`, `stable_diffusion_v_1_5`, `wukong`, `2,500` each). Therefore, moving from CIFAKE to `tiny-genimage` is **a generator shift plus a change in what "real" looks like, not a pure generator shift**.  
> Additionally, `tiny-genimage` is **`75.02%` fake** (`17,500 / 23,328`), so a trivial all-fake classifier scores **`75.02%` accuracy**. Accuracy on `tiny-genimage` is not a usable comparison metric here; **AUC-ROC and EER** are the valid headline metrics.

---

## 1. 2x2 Comparison Table (AUC-ROC Headline + EER, F1, Accuracy Alongside)

| Model Arm | CIFAKE Test AUC-ROC (`N=19,622`, 50.96% Real / 49.04% Fake) | EER | F1 | Acc | `tiny-genimage` AUC-ROC (`N=23,328`, 24.98% Real / 75.02% Fake) | EER | F1 | Acc* |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Spatial-Only** (`use_frequency=false`) | **`0.9980`** (`0.997956`) | `2.15%` | `0.9772` | `97.74%` | **`0.5641`** (`0.564079`) | `45.40%` | `0.6528` | `55.25%` |
| **Dual-Stream** (`use_frequency=true`) | **`0.9981`** (`0.998107`) | `2.02%` | `0.9796` | `97.98%` | **`0.4859`** (`0.485907`) | `50.37%` | `0.7149` | `58.98%` |
| **Delta (`Dual - Spatial`)** | `+0.000152` | `-0.13 pp` | `+0.0024` | `+0.24 pp` | **`-0.0782`** (worse) | **`+4.98 pp`** (worse) | `+0.0621` | `+3.73 pp` |

*\*Note on `Acc*` and `F1` on `tiny-genimage`: Both arms sit well below the `75.02%` majority-class (all-fake) baseline accuracy. Dual-stream's higher unweighted accuracy (`58.98%` vs `55.25%`) and F1 (`0.7149` vs `0.6528`) occur solely because dual-stream predicts "Fake" more frequently on both classes (`FPR = 69.78%` vs `47.20%`; `TPR = 68.55%` vs `56.07%`), while its ranking AUC collapses below `0.500`.*

### Compact 2x2 AUC-ROC View

| Arm | CIFAKE Test AUC-ROC | `tiny-genimage` AUC-ROC | Cross-Dataset AUC Drop |
| --- | :---: | :---: | :---: |
| **Spatial-Only** | `0.9980` | **`0.5641`** | `-0.4339` |
| **Dual-Stream** | `0.9981` | **`0.4859`** | `-0.5122` |

---

## 2. Detailed Cross-Generator Breakdown (`data/external/tiny_genimage`, `N=23,328`)

`tiny-genimage` composition: `5,828` Real (`Nature` / ImageNet `ILSVRC2012_val`) and `17,500` Fake (`2,500` each from `ADM`, `BigGAN`, `Midjourney`, `VQDM`, `glide`, `stable_diffusion_v_1_5`, `wukong`).

| Metric | Spatial-Only | Dual-Stream | Delta (`Dual - Spatial`) |
| --- | :---: | :---: | :---: |
| **AUC-ROC** | `0.5641` (`0.564079`) | `0.4859` (`0.485907`) | **`-0.0782`** |
| **Average Precision** | `0.8113` | `0.7390` | `-0.0723` |
| **EER / EER Threshold** | `45.40%` / `0.5242` | `50.37%` / `0.8573` | **`+4.98 pp`** / `+0.3331` |
| **Precision / Recall** | `78.10%` / `56.07%` | `74.68%` / `68.55%` | `-3.42 pp` / `+12.49 pp` |
| **Real Specificity (TNR) / FPR** | `52.80%` / `47.20%` (`TN=3,077`, `FP=2,751`) | `30.22%` / `69.78%` (`TN=1,761`, `FP=4,067`) | `-22.58 pp` / `+22.58 pp` |
| **Fake Counts (`TP / FN`)** | `9,812 / 7,688` | `11,997 / 5,503` | `+2,185 / -2,185` |
| **Mean $P(\text{Fake})$ — Real / Fake** | `0.5000` / `0.5706` | `0.6953` / `0.6800` | `+0.1953` / `+0.1094` |
| **Score Separation (`Fake - Real`)** | `+0.0706` | **`-0.0153`** (inverted) | `-0.0859` |

---

## 3. SHA-256 Contamination Check & Artifact Audit

Both evaluations verified zero overlap against the `99,080` unique SHA-256 hashes in `data/external/cifake/train`:

| Evaluation Run | Eval Samples Hashed | Train Unique Hashes Checked | Overlaps (`train_overlap_total`) | Code Path | Report File |
| --- | :---: | :---: | :---: | --- | --- |
| **Spatial-Only** (CIFAKE + `tiny-genimage`) | `19,622` + `23,328` | `99,080` | **`0`** / **`0`** | `evaluate.py --mode cross_generator` | `outputs/cifake_to_tiny_genimage_holdout_report.json` |
| **Dual-Stream** (CIFAKE + `tiny-genimage`) | `19,622` + `23,328` | `99,080` | **`0`** / **`0`** | `evaluate.py --mode cross_generator` | `outputs/cifake_dual_128_metrics.json` (and `outputs/cifake_dual_to_tiny_genimage_holdout_report.json`) |

- **Schema note:** Both JSON reports share the identical schema (`in_distribution`, `cross_generator_targets.tiny_genimage`, `summary`). The spatial baseline did not have a file literally named `metrics.json`; its cross-generator report in that schema is `outputs/cifake_to_tiny_genimage_holdout_report.json`, and the dual evaluation result has been written in that exact schema to `outputs/cifake_dual_128_metrics.json` (identical copy of `outputs/cifake_dual_to_tiny_genimage_holdout_report.json`).

### Reproduction Command (Dual-Stream)
```powershell
.\.venv\Scripts\python.exe -u evaluate.py --mode cross_generator --checkpoint checkpoints/cifake_dual_128.pth --data-dir data/external/cifake/test --benchmarks-dir data/external --targets tiny_genimage --train-dir data/external/cifake/train --batch-size 64 --output-report outputs/cifake_dual_to_tiny_genimage_holdout_report.json
```
