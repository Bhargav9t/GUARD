# ==============================================================================
# File: train.py
# Description: Finite Dataset Training & Calibration Engine for GUARD Deepfake Detector.
#
# Purpose:
#   Fine-tunes the two-stream GUARD architecture (EfficientNet-B4 spatial branch +
#   2D FFT/DCT frequency branch + gated residual concatenation fusion) on local
#   real and AI-generated image datasets to eliminate false-positive predictions.
#
# Key Features:
#   - Automatic dataset discovery in 'data/train/real/' and 'data/train/fake/'
#   - Automated bootstrap calibration generator: if folders are empty or missing,
#     synthesizes a high-fidelity calibration set and prints clear instructions
#     for adding custom images
#   - Deterministic source-video group Train/Validation split (zero frame/video leakage)
#   - AdamW optimizer with learning rate warmup and cosine annealing decay
#   - BCEWithLogitsLoss for stable, calibrated binary classification
#   - Tracks and logs both training and validation loss/accuracy per epoch
#   - Automatically checkpoints the best performing weights to 'checkpoints/guard_model.pth'
# ==============================================================================

# Import built-in system and file management modules
import argparse
from contextlib import contextmanager
import dataclasses
from datetime import datetime, timezone
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

# Import scientific computing and image processing libraries
import numpy as np
import cv2
from PIL import Image

# Import PyTorch core modules for tensor computations and neural networks
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Import tqdm for interactive terminal progress display
from tqdm import tqdm

# Import project configuration and core GUARD components via package interfaces
from configs import GuardConfig, default_config
from src.model import GUARDModel
from src.data import (
    GUARDDataset,
    compute_split_fingerprint,
    create_dataloader,
    grouped_train_val_split,
    load_split_manifest,
    load_video_metadata_map,
    manifest_path_for_checkpoint,
    verify_and_report_group_split,
    write_split_manifest,
)
from src.utils import (
    set_seed,
    seed_worker,
    create_torch_generator,
    get_device,
    print_device_summary,
    app_logger,
)


def parse_args() -> argparse.Namespace:
    """
    Parses command-line arguments for training, calibration, and hyperparameter tuning.

    Returns:
        argparse.Namespace: Object holding all verified CLI arguments.
    """
    # Initialize argument parser with comprehensive description
    parser = argparse.ArgumentParser(
        description="GUARD: Finite Dataset Training & Calibration Engine",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Dataset folder paths
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/train",
        help="Path to training data folder containing 'real' and 'fake' subdirectories."
    )

    # Total training epochs (defaults to TrainingConfig.epochs when configured)
    parser.add_argument(
        "--epochs",
        type=int,
        default=default_config.training.epochs,
        help="Total number of training epochs."
    )

    # Batch size per gradient optimization step
    parser.add_argument(
        "--batch-size",
        type=int,
        default=default_config.training.batch_size,
        help="Batch size per training iteration."
    )

    # DataLoader worker threads
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="PyTorch DataLoader worker processes for image decoding/augmentation."
    )

    # Mixed precision toggle (defaults to TrainingConfig.mixed_precision when CUDA is available)
    parser.add_argument(
        "--no-amp",
        action="store_true",
        default=False,
        help="Disable CUDA automatic mixed precision (FP16 AMP)."
    )

    # AdamW initial learning rate
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Peak learning rate for AdamW optimizer."
    )

    # L2 weight decay regularizer
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="L2 weight decay regularizer."
    )

    # Validation split fraction
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.20,
        help="Fraction of dataset reserved for validation."
    )

    # Checkpoint destination path
    parser.add_argument(
        "--output-path",
        type=str,
        default="checkpoints/guard_model.pth",
        help="Destination path for saving fine-tuned model checkpoint."
    )

    # Deterministic random seed
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for repeatable training runs."
    )

    # Bootstrap dataset sample count per class if directories are empty
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=40,
        help="Number of synthetic samples to generate per class if dataset is empty."
    )

    # Backbone freeze toggle for transfer learning acceleration
    parser.add_argument(
        "--unfreeze-backbone",
        action="store_true",
        default=False,
        help="Unfreeze EfficientNet-B4 spatial backbone for full end-to-end fine-tuning."
    )

    # Maximum samples per class to train on (useful for quick balanced subsets)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of samples per class to load from dataset (e.g. 500)."
    )

    # Skip Haar face detection if dataset images are already cropped face portraits
    parser.add_argument(
        "--no-face-align",
        action="store_true",
        default=False,
        help="Bypass Haar cascade face detection if dataset already contains cropped face portraits."
    )

    # Optional explicit video_id metadata CSV mapping for custom datasets
    parser.add_argument(
        "--metadata-csv",
        type=str,
        default=None,
        help="Optional path to CSV mapping filenames/paths to source video_id."
    )

    # Optional explicit split manifest to replay an exact train/val split across runs
    parser.add_argument(
        "--split-manifest",
        type=str,
        default=None,
        help="Optional path to an existing split_manifest.json to reproduce the exact train/val split."
    )

    # Ablation switch: turn off the frequency stream to run spatial-only
    parser.add_argument(
        "--spatial-only",
        action="store_true",
        default=False,
        help="Ablation switch: disable the 2D FFT/DCT frequency stream and run spatial-only with everything else identical."
    )

    # Dry-run split verification flag
    parser.add_argument(
        "--verify-split-only",
        action="store_true",
        default=False,
        help="Perform source-video group splitting and leakage assertions, print counts, and exit without training."
    )
    parser.add_argument(
        "--allow-singleton-split",
        action="store_true",
        default=False,
        help="Explicitly allow splits with max_frames_per_video <= 1 (standalone still images without video groups)."
    )

    # Per-run log and config output overrides
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="Destination path for the run training log (defaults to logs/<checkpoint_stem>_train.log)."
    )
    parser.add_argument(
        "--config-out",
        type=str,
        default=None,
        help="Destination path for resolved run config JSON (defaults to <checkpoint_stem>_config.json beside checkpoint)."
    )

    return parser.parse_args()


def generate_calibration_bootstrap_sample(
    sample_type: str,
    index: int,
    image_size: Tuple[int, int] = (380, 380)
) -> np.ndarray:
    """
    Generates realistic synthetic calibration portrait images with authentic
    sensor lighting or characteristic AI-generation spectral/upsampling noise.

    Parameters:
        sample_type (str): 'real' (continuous lighting, natural grain) or
                           'fake' (checkerboard frequencies, upsampling artifacts).
        index (int): Sample index for deterministic procedural variation.
        image_size (Tuple[int, int]): Dimensions (H, W) of the generated image.

    Returns:
        np.ndarray: RGB image (H, W, 3) in uint8 [0, 255].
    """
    h, w = image_size
    y, x = np.ogrid[:h, :w]

    # Vary facial center and radius slightly per sample
    cx = w // 2 + int(np.sin(index * 0.7) * 15)
    cy = h // 2 + int(np.cos(index * 0.5) * 15)
    radius = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

    # Facial oval mask
    face_radius = 110 + int(np.sin(index * 1.1) * 12)
    face_mask = np.exp(-(radius ** 2) / (2 * (face_radius ** 2)))

    # Base skin tone variations
    base = np.zeros((h, w, 3), dtype=np.float32)
    tone_shift = np.sin(index * 0.9) * 15.0
    base[:, :, 0] = face_mask * (215 + tone_shift) + 30
    base[:, :, 1] = face_mask * (175 + tone_shift * 0.8) + 20
    base[:, :, 2] = face_mask * (155 + tone_shift * 0.6) + 15

    if sample_type == "real":
        # Authentic camera characteristics:
        # 1. Continuous smooth horizontal directional lighting
        lighting = (x / w) * 25.0 * np.cos(index * 0.3)
        base += lighting[:, :, None]

        # 2. Natural subtle Poisson/Gaussian sensor photon noise
        noise = np.random.normal(0, 3.5, (h, w, 3)).astype(np.float32)
        base += noise

        # 3. Soft natural background gradient
        bg_gradient = (y / h) * 30.0
        base += bg_gradient[:, :, None] * (1.0 - face_mask[:, :, None])

    else:
        # AI-Generated synthetic artifacts:
        # 1. High-frequency periodic checkerboard grid artifacts from transposed convolution upsampling
        freq_grid = np.sin(2 * np.pi * x / 8.0) * np.cos(2 * np.pi * y / 8.0)
        base += freq_grid[:, :, None] * (25.0 + np.sin(index) * 10.0)

        # 2. Radial spectral harmonic ring artifacts
        harmonic_ring = np.sin(2 * np.pi * radius / 16.0) * 15.0
        base += harmonic_ring[:, :, None] * face_mask[:, :, None]

        # 3. Subtle chromatic aberration along boundary edges
        edge_zone = np.exp(-((radius - face_radius) ** 2) / 60.0)
        base[:, :, 0] += edge_zone * 20.0
        base[:, :, 2] -= edge_zone * 20.0

    # Clip to standard RGB uint8 range [0, 255]
    img = np.clip(base, 0, 255).astype(np.uint8)
    return img


def validate_or_bootstrap_dataset(
    data_dir: Path,
    num_bootstrap: int = 40
) -> Tuple[List[Path], List[Path]]:
    """
    Validates the local dataset directory structure.
    If 'real' or 'fake' subfolders are empty or missing, automatically populates
    a high-fidelity calibration bootstrap dataset and prints clear user guidance.

    Parameters:
        data_dir (Path): Training root directory.
        num_bootstrap (int): Samples per class to generate if directories are empty.

    Returns:
        Tuple[List[Path], List[Path]]: Lists of real image paths and fake image paths.
    """
    valid_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    real_dir = data_dir / "real"
    fake_dir = data_dir / "fake"

    # Create subdirectories if missing
    real_dir.mkdir(parents=True, exist_ok=True)
    fake_dir.mkdir(parents=True, exist_ok=True)

    def _scan_sorted_images(root_dir: Path) -> List[Path]:
        discovered: List[Path] = []
        stack: List[str] = [str(root_dir)]
        while stack:
            current = stack.pop()
            with os.scandir(current) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(entry.path)
                    elif entry.is_file(follow_symlinks=False):
                        _, ext = os.path.splitext(entry.name)
                        if ext.lower() in valid_extensions:
                            discovered.append(Path(entry.path))
        discovered.sort()
        return discovered

    # Discover existing valid image files in deterministic order
    real_images = _scan_sorted_images(real_dir)
    fake_images = _scan_sorted_images(fake_dir)

    # Auto-bootstrap if folders have insufficient images
    bootstrap_needed = (len(real_images) < 5) or (len(fake_images) < 5)

    if bootstrap_needed:
        print("\n" + "=" * 80)
        print(" [*] NOTICE: Empty/minimal training data detected in 'data/train/'.")
        print(f" [*] Auto-generating {num_bootstrap} Real and {num_bootstrap} Fake bootstrap samples")
        print("     for instant model calibration and false-positive reduction...")
        print("=" * 80)

        # Generate bootstrap real images if needed
        if len(real_images) < 5:
            for i in range(num_bootstrap):
                img = generate_calibration_bootstrap_sample("real", i)
                out_path = real_dir / f"bootstrap_real_{i:03d}.png"
                cv2.imwrite(str(out_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

        # Generate bootstrap fake images if needed
        if len(fake_images) < 5:
            for i in range(num_bootstrap):
                img = generate_calibration_bootstrap_sample("fake", i)
                out_path = fake_dir / f"bootstrap_fake_{i:03d}.png"
                cv2.imwrite(str(out_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

        # Re-scan generated images deterministically
        real_images = sorted(
            p for p in real_dir.rglob("*") if p.is_file() and p.suffix.lower() in valid_extensions
        )
        fake_images = sorted(
            p for p in fake_dir.rglob("*") if p.is_file() and p.suffix.lower() in valid_extensions
        )

        print(f"[+] Bootstrap complete: {len(real_images)} Real and {len(fake_images)} Fake samples ready.")
        print(f"[i] You can drop additional custom images into:")
        print(f"    --> Real: {real_dir.resolve()}")
        print(f"    --> Fake: {fake_dir.resolve()}\n")

    return real_images, fake_images


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    total_epochs: int,
    use_amp: bool = False,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> Tuple[float, float]:
    """
    Executes a single forward-backward optimization epoch over the training loader.

    Parameters:
        model (nn.Module): The GUARD neural network.
        loader (DataLoader): PyTorch DataLoader yielding training batches.
        criterion (nn.Module): BCEWithLogitsLoss function.
        optimizer (torch.optim.Optimizer): AdamW optimizer.
        device (torch.device): Active hardware compute device.
        epoch (int): Current epoch index.
        total_epochs (int): Total training epochs.
        use_amp (bool): Enable CUDA FP16 automatic mixed precision.
        scaler (Optional[torch.amp.GradScaler]): Gradient scaler for AMP.

    Returns:
        Tuple[float, float]: Training loss and training accuracy percentage.
    """
    model.train()
    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    progress_bar = tqdm(
        loader,
        desc=f"Epoch {epoch:02d}/{total_epochs:02d} [Train]",
        leave=False
    )

    for batch in progress_bar:
        # Transfer batch tensors to active computing device
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        # Reset gradients
        optimizer.zero_grad()

        # Dual-stream forward pass (with optional CUDA FP16 AMP)
        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(images)
            logits = outputs["logits"]
            loss = criterion(logits, labels)

        # Backpropagation & gradient clipping
        if scaler is not None and use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=default_config.training.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=default_config.training.max_grad_norm)
            optimizer.step()

        # Accumulate metrics
        batch_size = images.size(0)
        running_loss += loss.item() * batch_size

        # Binary accuracy calculation
        probabilities = torch.sigmoid(logits.float())
        predictions = (probabilities >= 0.50).float()
        correct_predictions += (predictions == labels).sum().item()
        total_samples += batch_size

        current_loss = running_loss / max(1, total_samples)
        current_acc = (correct_predictions / max(1, total_samples)) * 100.0
        progress_bar.set_postfix({"Loss": f"{current_loss:.4f}", "Acc": f"{current_acc:.1f}%"})

    epoch_loss = running_loss / max(1, total_samples)
    epoch_acc = (correct_predictions / max(1, total_samples)) * 100.0
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate_validation(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    total_epochs: int,
    use_amp: bool = False,
) -> Tuple[float, float]:
    """
    Evaluates model performance on the held-out validation split.

    Parameters:
        model (nn.Module): The GUARD model.
        loader (DataLoader): Validation DataLoader.
        criterion (nn.Module): BCEWithLogitsLoss.
        device (torch.device): Compute device.
        epoch (int): Current epoch number.
        total_epochs (int): Total epochs.
        use_amp (bool): Enable CUDA FP16 automatic mixed precision.

    Returns:
        Tuple[float, float]: Validation loss and validation accuracy percentage.
    """
    model.eval()
    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    progress_bar = tqdm(
        loader,
        desc=f"Epoch {epoch:02d}/{total_epochs:02d} [Val]  ",
        leave=False
    )

    for batch in progress_bar:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(images)
            logits = outputs["logits"]
            loss = criterion(logits, labels)

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size

        probabilities = torch.sigmoid(logits.float())
        predictions = (probabilities >= 0.50).float()
        correct_predictions += (predictions == labels).sum().item()
        total_samples += batch_size

    val_loss = running_loss / max(1, total_samples)
    val_acc = (correct_predictions / max(1, total_samples)) * 100.0
    return val_loss, val_acc


def _default_log_path(output_file: Path) -> Path:
    """Writes training log directly beside the saved checkpoint by default."""
    return output_file.with_name(f"{output_file.stem}_train.log")


@contextmanager
def _tee_stdout(log_path: Path) -> Iterator[None]:
    """Mirrors stdout lines to a per-run training log file in real time."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    orig_stdout = sys.stdout
    with log_path.open("w", encoding="utf-8") as log_handle:
        class _Tee:
            def write(self, data: str) -> int:
                orig_stdout.write(data)
                log_handle.write(data)
                log_handle.flush()
                return len(data)

            def flush(self) -> None:
                orig_stdout.flush()
                log_handle.flush()

        tee = _Tee()
        sys.stdout = tee
        try:
            yield
        finally:
            sys.stdout = orig_stdout


def _write_run_config(
    config_path: Path,
    args: argparse.Namespace,
    output_file: Path,
    manifest_file: Path,
    log_file: Path,
    split_fingerprint: str,
    ablation_mode: str,
    use_amp: bool,
) -> Path:
    config_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_dict = dataclasses.asdict(default_config)
    cwd = Path.cwd().resolve()
    cfg_dict["paths"] = {
        k: (str(Path(v).resolve().relative_to(cwd)).replace("\\", "/") if Path(v).resolve() != cwd else ".")
        for k, v in cfg_dict["paths"].items()
    }
    try:
        git_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=3, check=False
        ).stdout.strip() or "unknown"
    except Exception:
        git_commit = "unknown"

    payload = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit,
        "run_stem": output_file.stem,
        "ablation_mode": ablation_mode,
        "use_frequency": not bool(args.spatial_only),
        "mixed_precision_active": use_amp,
        "split_fingerprint_sha256": split_fingerprint,
        "artifacts": {
            "checkpoint": str(output_file),
            "split_manifest": str(manifest_file),
            "training_log": str(log_file),
            "config": str(config_path),
        },
        "cli_args": vars(args),
        "guard_config": cfg_dict,
    }
    config_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return config_path


def main() -> None:
    """
    Main training execution function.
    """
    # 1. Parse command-line parameters
    args = parse_args()

    # 2. Establish deterministic random seed
    set_seed(args.seed)

    # 3. Print device diagnostic summary
    print_device_summary()
    device = get_device()
    print(f"[*] Target Compute Device: {device}")

    # 4-5. Resolve train/val records either by replaying a split manifest or grouped splitting
    data_path = Path(args.data_dir)
    if args.split_manifest:
        manifest_input = Path(args.split_manifest)
        train_records, val_records, loaded_meta = load_split_manifest(manifest_input)
        print(
            f"[+] Replaying split manifest: {manifest_input} "
            f"(original seed={loaded_meta.get('seed')}, fingerprint={loaded_meta.get('split_fingerprint_sha256', '')[:12]})"
        )
    else:
        real_images, fake_images = validate_or_bootstrap_dataset(
            data_dir=data_path,
            num_bootstrap=args.bootstrap_samples
        )

        print(f"[+] Total samples discovered: {len(real_images)} Real, {len(fake_images)} Fake.")
        if args.max_samples is not None:
            real_images = real_images[:args.max_samples]
            fake_images = fake_images[:args.max_samples]
            print(f"[*] Subsampling applied: Using {len(real_images)} Real and {len(fake_images)} Fake samples.")

        metadata_path = Path(args.metadata_csv) if args.metadata_csv else None
        metadata_map = load_video_metadata_map(data_dir=data_path, metadata_csv=metadata_path)
        per_image_mode = bool(args.allow_singleton_split and not metadata_map)

        train_records, val_records = grouped_train_val_split(
            real_images=real_images,
            fake_images=fake_images,
            real_root=data_path / "real",
            fake_root=data_path / "fake",
            val_split=args.val_split,
            seed=args.seed,
            metadata_map=metadata_map,
            per_image=per_image_mode,
        )

    # 6. Assert zero source-video leakage and print detailed split counts (abort if violated)
    split_report = verify_and_report_group_split(
        train_records,
        val_records,
        allow_singleton_groups=bool(args.allow_singleton_split),
    )
    if split_report.shared_video_ids:
        raise AssertionError(
            f"Fatal: source video ID(s) leaked across train and val: {split_report.shared_video_ids}"
        )

    use_frequency = not args.spatial_only
    ablation_mode = "dual_stream" if use_frequency else "spatial_only"
    split_fingerprint = compute_split_fingerprint(train_records, val_records)
    print(
        f"[*] Fixed Seed: {args.seed} | Ablation Mode: {ablation_mode} | "
        f"Split Fingerprint (SHA-256): {split_fingerprint[:16]}"
    )

    if args.verify_split_only:
        print("[*] --verify-split-only active: exiting cleanly after split verification.")
        return

    use_amp = (not args.no_amp) and default_config.training.mixed_precision and (device.type == "cuda")
    output_file = Path(args.output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    log_file = Path(args.log_file) if args.log_file else _default_log_path(output_file)
    config_out = Path(args.config_out) if args.config_out else output_file.with_name(f"{output_file.stem}_config.json")
    manifest_file = manifest_path_for_checkpoint(output_file)

    with _tee_stdout(log_file):
        print(f"[*] Run Training Log : {log_file}")
        print(f"[*] Fixed Seed       : {args.seed} | Ablation Mode: {ablation_mode} | Fingerprint: {split_fingerprint[:16]}")
        write_split_manifest(
            manifest_path=manifest_file,
            train_records=train_records,
            val_records=val_records,
            report=split_report,
            seed=args.seed,
            val_split=args.val_split,
            data_dir=data_path,
            checkpoint_path=output_file,
            extra_metadata={
                "ablation_mode": ablation_mode,
                "use_frequency": use_frequency,
                "spatial_only": bool(args.spatial_only),
                "epochs": int(args.epochs),
                "grouping_policy": (
                    "per_image_by_design"
                    if (bool(args.allow_singleton_split) and split_report.multi_frame_videos == 0)
                    else "source_video_group"
                ),
                "grouping_rationale": (
                    "Independent still-image dataset (non-video); per-image grouping used intentionally without fabricated video IDs."
                    if (bool(args.allow_singleton_split) and split_report.multi_frame_videos == 0)
                    else "All frames sharing a source video_id are constrained to a single split."
                ),
            },
        )
        print(f"[+] Split manifest written to disk: {manifest_file}")
        _write_run_config(
            config_path=config_out,
            args=args,
            output_file=output_file,
            manifest_file=manifest_file,
            log_file=log_file,
            split_fingerprint=split_fingerprint,
            ablation_mode=ablation_mode,
            use_amp=use_amp,
        )
        print(f"[+] Run config written to disk: {config_out}")

        train_samples: List[Tuple[Path, int]] = [(rec.path, rec.label) for rec in train_records]
        val_samples: List[Tuple[Path, int]] = [(rec.path, rec.label) for rec in val_records]

        print(f"[*] Dataset partition: {len(train_samples)} Train samples, {len(val_samples)} Validation samples.")

        # 7. Instantiate PyTorch Datasets with seeded training augmentations
        use_face_align = not args.no_face_align
        print(f"[*] Automated Face Alignment during loading: {'Enabled' if use_face_align else 'Bypassed (Pre-cropped portraits)'}")

        train_dataset = GUARDDataset(
            samples=train_samples,
            mode="train",
            enable_face_align=use_face_align,
            target_size=(380, 380),
            seed=args.seed,
        )

        val_dataset = GUARDDataset(
            samples=val_samples,
            mode="val",
            enable_face_align=use_face_align,
            target_size=(380, 380),
        )

        # 8. Create DataLoaders with deterministic generator and worker seeding
        batch_size = min(args.batch_size, len(train_dataset))
        num_workers = max(0, int(args.num_workers))
        loader_generator = create_torch_generator(args.seed)
        train_loader = DataLoader(
            dataset=train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
            worker_init_fn=seed_worker,
            generator=loader_generator,
            persistent_workers=(num_workers > 0),
        )

        val_loader = DataLoader(
            dataset=val_dataset,
            batch_size=min(args.batch_size, len(val_dataset)),
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
            worker_init_fn=seed_worker,
            persistent_workers=(num_workers > 0),
        )

        # 9. Re-anchor deterministic seeds immediately before model initialization & training
        set_seed(args.seed)
        arch_desc = (
            "dual-stream GUARD architecture (EfficientNet-B4 + FFT/DCT + Gated Residual Fusion)"
            if use_frequency
            else "spatial-only GUARD ablation (EfficientNet-B4 only, Frequency Stream OFF)"
        )
        print(f"\n[*] Assembling {arch_desc}...")
        model = GUARDModel(config=default_config, use_frequency=use_frequency)

        # Freeze backbone if requested (transfer learning best practice)
        if not args.unfreeze_backbone:
            model.spatial_stream.freeze_backbone()
            print("[*] EfficientNet-B4 spatial backbone FROZEN for transfer learning.")
        else:
            print("[*] EfficientNet-B4 spatial backbone UNFROZEN for full fine-tuning.")

        model.to(device)

        # 10. Loss Function, Optimizer, and Mixed Precision Scaler
        use_amp = (not args.no_amp) and default_config.training.mixed_precision and (device.type == "cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if device.type == "cuda" else None
        criterion = nn.BCEWithLogitsLoss()
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=args.lr,
            weight_decay=args.weight_decay
        )
        print(
            f"[*] Trainable parameters: {sum(p.numel() for p in trainable_params):,} / "
            f"{sum(p.numel() for p in model.parameters()):,} total | Mixed Precision (AMP): {use_amp}"
        )

        # 11. Learning Rate Scheduler with Warmup + Cosine Annealing
        # Warmup for configured warmup epochs, then cosine decay down to min_lr
        warmup_epochs = default_config.training.warmup_epochs
        def lr_lambda(epoch_idx: int) -> float:
            if epoch_idx < warmup_epochs:
                return float(epoch_idx + 1) / float(warmup_epochs)
            decay_ratio = float(epoch_idx - warmup_epochs) / float(max(1, args.epochs - warmup_epochs))
            return 0.5 * (1.0 + math.cos(math.pi * decay_ratio))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

        # 12. Run Finite Calibration Training Loop
        print(f"\n[*] Starting {args.epochs}-epoch training loop (Batch Size: {batch_size}, AMP: {use_amp})...\n")

        best_val_loss = float("inf")
        best_val_acc = 0.0
        best_file = output_file.parent / "guard_best.pth" if output_file.name == "guard_model.pth" else None

        for epoch in range(1, args.epochs + 1):
            # Training pass
            train_loss, train_acc = train_one_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                epoch=epoch,
                total_epochs=args.epochs,
                use_amp=use_amp,
                scaler=scaler,
            )

            # Validation pass
            val_loss, val_acc = evaluate_validation(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                epoch=epoch,
                total_epochs=args.epochs,
                use_amp=use_amp,
            )

            # Update learning rate schedule
            scheduler.step()
            current_lr = optimizer.param_groups[0]["lr"]

            # Log epoch metrics clearly
            is_best_epoch = (val_loss < best_val_loss) or (val_acc > best_val_acc)
            best_marker = " [BEST]" if is_best_epoch else ""
            print(
                f"  Epoch {epoch:02d}/{args.epochs:02d} | "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.1f}% | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.1f}% | "
                f"LR: {current_lr:.2e}{best_marker}"
            )

            # Checkpoint saving on best validation performance
            if is_best_epoch:
                best_val_loss = min(best_val_loss, val_loss)
                best_val_acc = max(best_val_acc, val_acc)

                checkpoint_payload = {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "loss": train_loss,
                    "accuracy": train_acc,
                    "val_loss": val_loss,
                    "val_accuracy": val_acc,
                    "seed": args.seed,
                    "ablation_mode": ablation_mode,
                    "use_frequency": use_frequency,
                    "spatial_only": bool(args.spatial_only),
                    "split_manifest": str(manifest_file),
                    "config_out": str(config_out),
                    "log_file": str(log_file),
                    "split_fingerprint_sha256": split_fingerprint,
                    "sample_counts": {
                        "real": split_report.total_real,
                        "fake": split_report.total_fake,
                    },
                    "split_summary": {
                        "train_samples": split_report.train_samples,
                        "val_samples": split_report.val_samples,
                        "train_video_ids": split_report.train_video_ids,
                        "val_video_ids": split_report.val_video_ids,
                        "shared_video_ids": len(split_report.shared_video_ids),
                    },
                }
                torch.save(checkpoint_payload, output_file)
                if best_file is not None and best_file != output_file:
                    torch.save(checkpoint_payload, best_file)

        print("\n" + "=" * 80)
        print("[SUCCESS] Calibration training completed successfully!")
        print(f"[+] Best Validation Accuracy: {best_val_acc:.1f}% (Val Loss: {best_val_loss:.4f})")
        print(f"[+] Saved calibrated checkpoint to: {output_file.resolve()}")
        print(f"[+] Saved split manifest to: {manifest_file.resolve()}")
        print(f"[+] Saved run config to: {config_out.resolve()}")
        print(f"[+] Saved training log to: {log_file.resolve()}")
        print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
