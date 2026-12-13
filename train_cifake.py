"""Standalone CIFAKE baseline training script for GUARD (128px, independent of configs/config.py)."""

import argparse
from contextlib import contextmanager
import dataclasses
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import GUARDDataset
from src.data.split import (
    compute_split_fingerprint,
    grouped_train_val_split,
    load_split_manifest,
    manifest_path_for_checkpoint,
    verify_and_report_group_split,
    write_split_manifest,
)
from src.models.guard_model import GUARDModel
from src.utils.device import get_device, print_device_summary
from src.utils.seed import create_torch_generator, seed_worker, set_seed

VALID_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})


@dataclasses.dataclass
class CifakeSpatialConfig:
    backbone_name: str = "efficientnet_b4"
    pretrained: bool = True
    image_size: Tuple[int, int] = (128, 128)
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    feature_dim: int = 1792
    dropout_rate: float = 0.30


@dataclasses.dataclass
class CifakeFrequencyConfig:
    input_size: Tuple[int, int] = (128, 128)
    channel_mode: str = "rgb"
    in_channels: int = 3
    feature_dim: int = 512
    conv_channels: List[int] = dataclasses.field(default_factory=lambda: [32, 64, 128, 256])
    eps: float = 1e-8


@dataclasses.dataclass
class CifakeFusionConfig:
    fusion_type: str = "gated"
    hidden_dim: int = 1024
    num_heads: int = 4
    dropout_rate: float = 0.30


@dataclasses.dataclass
class CifakeHeadConfig:
    num_classes: int = 1
    labels: Tuple[str, str] = ("Real", "AI-Generated / Synthetic")
    decision_threshold: float = 0.50


@dataclasses.dataclass
class CifakeAugmentationConfig:
    jpeg_compression_prob: float = 0.50
    jpeg_quality_range: Tuple[int, int] = (30, 95)
    blur_prob: float = 0.30
    blur_limit: Tuple[int, int] = (3, 7)
    noise_prob: float = 0.30
    noise_var_limit: Tuple[float, float] = (10.0, 50.0)
    downscale_prob: float = 0.30
    downscale_scale_range: Tuple[float, float] = (0.5, 0.95)
    horizontal_flip_prob: float = 0.50
    random_rotate_prob: float = 0.30
    rotate_limit: int = 15


@dataclasses.dataclass
class CifakeRunConfig:
    spatial: CifakeSpatialConfig
    frequency: CifakeFrequencyConfig
    fusion: CifakeFusionConfig
    head: CifakeHeadConfig
    augmentation: CifakeAugmentationConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GUARD: Standalone CIFAKE Baseline Trainer (128px, independent of configs/config.py)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mode", type=str, default="spatial", choices=["spatial", "dual"], help="Model stream mode.")
    parser.add_argument("--data-dir", type=str, default="data/external/cifake/train", help="CIFAKE train folder containing real/ and fake/.")
    parser.add_argument("--image-size", type=int, default=128, help="Square training/validation input resolution.")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size.")
    parser.add_argument("--epochs", type=int, default=12, help="Number of training epochs.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--lr", type=float, default=1e-4, help="AdamW peak learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW decoupled weight decay.")
    parser.add_argument("--val-split", type=float, default=0.20, help="Fraction of CIFAKE train reserved for validation.")
    parser.add_argument("--warmup-epochs", type=int, default=2, help="Linear warmup epoch count.")
    parser.add_argument("--max-grad-norm", type=float, default=1.0, help="Gradient clipping norm.")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader worker processes.")
    parser.add_argument("--no-amp", action="store_true", default=False, help="Disable CUDA FP16 automatic mixed precision.")
    parser.add_argument("--freeze-backbone", action="store_true", default=False, help="Freeze EfficientNet-B4 spatial backbone.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional per-class cap for smoke tests.")
    parser.add_argument("--split-manifest", type=str, default=None, help="Optional split manifest to replay exactly.")
    parser.add_argument("--output-path", type=str, default=None, help="Checkpoint output path (defaults to checkpoints/cifake_<mode>_<size>.pth).")
    return parser.parse_args()


def _scan_sorted_images(root_dir: Path) -> List[Path]:
    if not root_dir.is_dir():
        raise FileNotFoundError(f"Expected image directory not found: {root_dir}")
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
                    if ext.lower() in VALID_IMAGE_EXTENSIONS:
                        discovered.append(Path(entry.path))
    discovered.sort()
    return discovered


@contextmanager
def _tee_stdout(log_path: Path) -> Iterator[None]:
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

        sys.stdout = _Tee()
        try:
            yield
        finally:
            sys.stdout = orig_stdout


def _resolve_git_commit() -> str:
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=3, check=False)
        return res.stdout.strip() if res.returncode == 0 and res.stdout.strip() else "unknown"
    except Exception:
        return "unknown"


def _write_run_config(
    config_path: Path,
    args: argparse.Namespace,
    cfg: CifakeRunConfig,
    output_file: Path,
    manifest_file: Path,
    log_file: Path,
    split_fingerprint: str,
    use_frequency: bool,
    use_amp: bool,
) -> None:
    payload = {
        "schema_version": 1,
        "trainer": "train_cifake.py",
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": _resolve_git_commit(),
        "run_stem": output_file.stem,
        "mode": args.mode,
        "ablation_mode": "dual_stream" if use_frequency else "spatial_only",
        "use_frequency": use_frequency,
        "image_size": int(args.image_size),
        "batch_size": int(args.batch_size),
        "epochs": int(args.epochs),
        "seed": int(args.seed),
        "mixed_precision_active": use_amp,
        "freeze_backbone": bool(args.freeze_backbone),
        "split_fingerprint_sha256": split_fingerprint,
        "grouping_policy": "per_image_by_design",
        "artifacts": {
            "checkpoint": str(output_file),
            "split_manifest": str(manifest_file),
            "training_log": str(log_file),
            "config": str(config_path),
        },
        "cli_args": vars(args),
        "model_and_aug_config": dataclasses.asdict(cfg),
    }
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    total_epochs: int,
    max_grad_norm: float,
    use_amp: bool,
    scaler: Optional[torch.amp.GradScaler],
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    progress_bar = tqdm(loader, desc=f"Epoch {epoch:02d}/{total_epochs:02d} [Train]", leave=False)
    for batch in progress_bar:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(images)
            logits = outputs["logits"]
            loss = criterion(logits, labels)

        if scaler is not None and use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
            optimizer.step()

        bs = images.size(0)
        running_loss += float(loss.item()) * bs
        probs = torch.sigmoid(logits.float())
        preds = (probs >= 0.50).float()
        correct += int((preds == labels).sum().item())
        total += bs
        progress_bar.set_postfix({"Loss": f"{running_loss / max(1, total):.4f}", "Acc": f"{(correct / max(1, total)) * 100:.1f}%"})

    return running_loss / max(1, total), (correct / max(1, total)) * 100.0


@torch.no_grad()
def evaluate_validation(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    total_epochs: int,
    use_amp: bool,
) -> Tuple[float, float]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    progress_bar = tqdm(loader, desc=f"Epoch {epoch:02d}/{total_epochs:02d} [Val]  ", leave=False)
    for batch in progress_bar:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(images)
            logits = outputs["logits"]
            loss = criterion(logits, labels)

        bs = images.size(0)
        running_loss += float(loss.item()) * bs
        probs = torch.sigmoid(logits.float())
        preds = (probs >= 0.50).float()
        correct += int((preds == labels).sum().item())
        total += bs

    return running_loss / max(1, total), (correct / max(1, total)) * 100.0


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    size_hw = (int(args.image_size), int(args.image_size))
    use_frequency = args.mode == "dual"
    ablation_mode = "dual_stream" if use_frequency else "spatial_only"

    default_ckpt = f"checkpoints/cifake_{args.mode}_{args.image_size}.pth"
    output_file = Path(args.output_path) if args.output_path else Path(default_ckpt)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    log_file = output_file.with_name(f"{output_file.stem}_train.log")
    config_out = output_file.with_name(f"{output_file.stem}_config.json")
    manifest_file = manifest_path_for_checkpoint(output_file)
    pid_file = output_file.with_name(f"{output_file.stem}.pid")
    pid_file.write_text(str(os.getpid()), encoding="utf-8")

    try:
        with _tee_stdout(log_file):
            print_device_summary()
            device = get_device()
            use_amp = (not args.no_amp) and (device.type == "cuda")
            print(
                f"[*] CIFAKE Trainer | PID={os.getpid()} | Mode={args.mode} ({ablation_mode}) | "
                f"ImageSize={size_hw} | BatchSize={args.batch_size} | Epochs={args.epochs} | Seed={args.seed} | AMP={use_amp}"
            )

            data_path = Path(args.data_dir)
            if args.split_manifest:
                train_records, val_records, loaded_meta = load_split_manifest(Path(args.split_manifest))
                print(f"[+] Replayed split manifest: {args.split_manifest} (seed={loaded_meta.get('seed')})")
            else:
                real_images = _scan_sorted_images(data_path / "real")
                fake_images = _scan_sorted_images(data_path / "fake")
                print(f"[+] Discovered {len(real_images)} Real and {len(fake_images)} Fake images in {data_path}.")
                if args.max_samples is not None:
                    real_images = real_images[:args.max_samples]
                    fake_images = fake_images[:args.max_samples]
                    print(f"[*] Capped to {len(real_images)} Real and {len(fake_images)} Fake images (--max-samples).")

                train_records, val_records = grouped_train_val_split(
                    real_images=real_images,
                    fake_images=fake_images,
                    real_root=data_path / "real",
                    fake_root=data_path / "fake",
                    val_split=args.val_split,
                    seed=args.seed,
                    metadata_map=None,
                    per_image=True,
                )

            split_report = verify_and_report_group_split(
                train_records,
                val_records,
                allow_singleton_groups=True,
            )
            split_fingerprint = compute_split_fingerprint(train_records, val_records)
            print(f"[*] Split Fingerprint (SHA-256): {split_fingerprint[:16]} | Policy: per_image_by_design")

            cfg = CifakeRunConfig(
                spatial=CifakeSpatialConfig(image_size=size_hw),
                frequency=CifakeFrequencyConfig(input_size=size_hw),
                fusion=CifakeFusionConfig(),
                head=CifakeHeadConfig(),
                augmentation=CifakeAugmentationConfig(),
            )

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
                    "trainer": "train_cifake.py",
                    "mode": args.mode,
                    "ablation_mode": ablation_mode,
                    "use_frequency": use_frequency,
                    "image_size": int(args.image_size),
                    "batch_size": int(args.batch_size),
                    "epochs": int(args.epochs),
                    "grouping_policy": "per_image_by_design",
                    "grouping_rationale": (
                        "CIFAKE images are independent still photographs and SD 1.4 generations (not video frames); "
                        "per-image class-relative splitting is used by design without fabricated group IDs."
                    ),
                },
            )
            _write_run_config(
                config_path=config_out,
                args=args,
                cfg=cfg,
                output_file=output_file,
                manifest_file=manifest_file,
                log_file=log_file,
                split_fingerprint=split_fingerprint,
                use_frequency=use_frequency,
                use_amp=use_amp,
            )
            print(f"[+] Split manifest written: {manifest_file}")
            print(f"[+] Run config written    : {config_out}")
            print(f"[+] Training log path     : {log_file}")

            train_samples = [(rec.path, rec.label) for rec in train_records]
            val_samples = [(rec.path, rec.label) for rec in val_records]

            train_dataset = GUARDDataset(
                samples=train_samples,
                mode="train",
                enable_face_align=False,
                target_size=size_hw,
                seed=args.seed,
                augmentation_config=cfg.augmentation,
            )
            val_dataset = GUARDDataset(
                samples=val_samples,
                mode="val",
                enable_face_align=False,
                target_size=size_hw,
                augmentation_config=cfg.augmentation,
            )

            num_workers = max(0, int(args.num_workers))
            loader_gen = create_torch_generator(args.seed)
            train_loader = DataLoader(
                dataset=train_dataset,
                batch_size=min(args.batch_size, len(train_dataset)),
                shuffle=True,
                num_workers=num_workers,
                pin_memory=(device.type == "cuda"),
                drop_last=False,
                worker_init_fn=seed_worker,
                generator=loader_gen,
                persistent_workers=(num_workers > 0),
                prefetch_factor=(2 if num_workers > 0 else None),
            )
            val_loader = DataLoader(
                dataset=val_dataset,
                batch_size=min(args.batch_size, len(val_dataset)),
                shuffle=False,
                num_workers=num_workers,
                pin_memory=(device.type == "cuda"),
                drop_last=False,
                worker_init_fn=seed_worker,
                persistent_workers=(num_workers > 0),
                prefetch_factor=(2 if num_workers > 0 else None),
            )

            set_seed(args.seed)
            model = GUARDModel(config=cfg, use_frequency=use_frequency)
            if args.freeze_backbone:
                model.spatial_stream.freeze_backbone()
                print("[*] Spatial backbone FROZEN.")
            else:
                model.spatial_stream.unfreeze_backbone()
                print("[*] Spatial backbone UNFROZEN (end-to-end training).")
            model.to(device)

            criterion = nn.BCEWithLogitsLoss()
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if device.type == "cuda" else None

            warmup = max(1, int(args.warmup_epochs))
            def lr_lambda(epoch_idx: int) -> float:
                if epoch_idx < warmup:
                    return float(epoch_idx + 1) / float(warmup)
                ratio = float(epoch_idx - warmup) / float(max(1, args.epochs - warmup))
                return 0.5 * (1.0 + math.cos(math.pi * ratio))

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
            print(
                f"[*] Trainable params: {sum(p.numel() for p in trainable_params):,} / "
                f"{sum(p.numel() for p in model.parameters()):,} total"
            )
            print(f"[*] Starting {args.epochs}-epoch CIFAKE training...\n")

            best_val_loss = float("inf")
            best_val_acc = 0.0
            t_start = time.perf_counter()

            for epoch in range(1, args.epochs + 1):
                ep_t0 = time.perf_counter()
                train_loss, train_acc = train_one_epoch(
                    model=model,
                    loader=train_loader,
                    criterion=criterion,
                    optimizer=optimizer,
                    device=device,
                    epoch=epoch,
                    total_epochs=args.epochs,
                    max_grad_norm=args.max_grad_norm,
                    use_amp=use_amp,
                    scaler=scaler,
                )
                val_loss, val_acc = evaluate_validation(
                    model=model,
                    loader=val_loader,
                    criterion=criterion,
                    device=device,
                    epoch=epoch,
                    total_epochs=args.epochs,
                    use_amp=use_amp,
                )
                scheduler.step()
                ep_sec = time.perf_counter() - ep_t0
                current_lr = optimizer.param_groups[0]["lr"]

                is_best = (val_loss < best_val_loss) or (val_acc > best_val_acc)
                marker = " [BEST]" if is_best else ""
                print(
                    f"  Epoch {epoch:02d}/{args.epochs:02d} | "
                    f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
                    f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
                    f"LR: {current_lr:.2e} | Time: {ep_sec:.1f}s{marker}"
                )

                if is_best:
                    best_val_loss = min(best_val_loss, val_loss)
                    best_val_acc = max(best_val_acc, val_acc)
                    torch.save(
                        {
                            "model_state_dict": model.state_dict(),
                            "epoch": epoch,
                            "loss": train_loss,
                            "accuracy": train_acc,
                            "val_loss": val_loss,
                            "val_accuracy": val_acc,
                            "seed": args.seed,
                            "mode": args.mode,
                            "ablation_mode": ablation_mode,
                            "use_frequency": use_frequency,
                            "spatial_only": not use_frequency,
                            "image_size": int(args.image_size),
                            "batch_size": int(args.batch_size),
                            "epochs": int(args.epochs),
                            "mixed_precision": use_amp,
                            "split_manifest": str(manifest_file),
                            "config_out": str(config_out),
                            "log_file": str(log_file),
                            "split_fingerprint_sha256": split_fingerprint,
                            "grouping_policy": "per_image_by_design",
                            "sample_counts": {"real": split_report.total_real, "fake": split_report.total_fake},
                        },
                        output_file,
                    )

            total_min = (time.perf_counter() - t_start) / 60.0
            print(f"\n[SUCCESS] CIFAKE training finished in {total_min:.2f} min.")
            print(f"[+] Best Val Acc: {best_val_acc:.2f}% | Best Val Loss: {best_val_loss:.4f}")
            print(f"[+] Checkpoint: {output_file.resolve()}")
    finally:
        pid_file.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
