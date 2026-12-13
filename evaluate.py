# ==============================================================================
# File: evaluate.py
# Description: Command-Line Evaluation Protocol Entry Point for GUARD.
#
# Protocols:
#   1. In-Distribution Evaluation (FF++ test set).
#   2. Cross-Dataset Generalization (Celeb-DF-v2, DFDC, DiffusionForensics).
#   3. Degradation Sweeps (JPEG compression and blur robustness curves).
#
# Usage Example:
#   python evaluate.py --mode in_distribution --data-dir data/processed/test
#   python evaluate.py --mode degradation_sweep --data-dir data/processed/test
# ==============================================================================

import argparse
import sys
from pathlib import Path
import torch

from configs.config import default_config
from src.models.guard_model import GUARDModel, checkpoint_uses_frequency
from src.data.dataset import GUARDDataset, create_dataloader
from src.engine.evaluator import GUARDEvaluator
from src.utils.device import get_device, print_device_summary
from src.utils.logger import app_logger


def parse_args() -> argparse.Namespace:
    """
    Parses command-line execution flags for evaluation protocols.
    """
    parser = argparse.ArgumentParser(
        description="GUARD: Standardized Evaluation and Robustness Benchmark Protocol",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "--mode",
        type=str,
        default="three_conditions",
        choices=[
            "three_conditions",
            "cross_generator",
            "in_distribution",
            "cross_dataset",
            "degradation_sweep",
        ],
        help="Evaluation protocol mode to execute."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/guard_model.pth",
        help="Path to saved model checkpoint weights (.pth)."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/processed/test",
        help="Path to evaluation dataset directory."
    )
    parser.add_argument(
        "--benchmarks-dir",
        type=str,
        default="data/benchmarks",
        help="Directory containing benchmark subfolders for cross-dataset evaluation."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for evaluation."
    )
    parser.add_argument(
        "--output-report",
        type=str,
        default="outputs/evaluation_report.json",
        help="Destination path for JSON metrics report."
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum balanced samples per benchmark evaluated (e.g. 40 = 20 real + 20 fake)."
    )
    parser.add_argument(
        "--spatial-only",
        action="store_true",
        default=False,
        help="Force Spatial-Only ablation model initialization when evaluating without frequency stream."
    )
    parser.add_argument(
        "--train-dir",
        nargs="+",
        default=None,
        help="Training dataset folder(s) used for mandatory SHA-256 contamination verification (defaults to checkpoint manifest or data/train + data/processed/train)."
    )
    parser.add_argument(
        "--split-manifest",
        type=str,
        default=None,
        help="Optional split_manifest.json used for mandatory SHA-256 contamination verification."
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        default=None,
        help="Optional benchmark folder names under --benchmarks-dir for cross_generator mode."
    )
    parser.add_argument(
        "--face-align",
        action="store_true",
        default=False,
        help="Enable Haar face alignment during evaluation (disabled by default for deterministic full-frame / non-face eval)."
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=None,
        help="Evaluation input square resolution (auto-detected from checkpoint 'image_size' if omitted, else 380)."
    )

    return parser.parse_args()


def print_formatted_results(report: dict) -> None:
    """
    Renders an ASCII summary table for the three forensic evaluation conditions.
    """
    print("\n" + "=" * 82)
    print(" GUARD FORENSIC EVALUATION BENCHMARK REPORT (MEASURED RESULTS)")
    print("=" * 82)

    # Condition 1
    c1 = report.get("condition_1_clean", {})
    print("\n [CONDITION 1: CLEAN IMAGES (UNCORRUPTED)]")
    print(f" {'Benchmark / Dataset':<28} | {'Accuracy':<10} | {'AUC-ROC':<10} | {'EER':<10} | {'F1-Score':<10}")
    print(" " + "-" * 80)
    for name, metrics in c1.items():
        if name.startswith("_"):
            continue
        print(f" {name:<28} | {metrics['accuracy']*100:6.2f}%    | {metrics['auc_roc']:8.4f}   | {metrics['eer']*100:6.2f}%    | {metrics['f1_score']:8.4f}")
    c1_agg = c1.get("_aggregate", {})
    if c1_agg:
        print(" " + "-" * 80)
        print(f" {'Average Clean Aggregate':<28} | {c1_agg['average_accuracy']*100:6.2f}%    | {c1_agg['average_auc_roc']:8.4f}   | {'--':<10} | {'--':<10}")

    # Condition 2
    c2 = report.get("condition_2_degraded", {})
    print("\n [CONDITION 2: DEGRADED IMAGES (REAL-WORLD CORRUPTIONS)]")
    print(f" {'Degradation Perturbation':<28} | {'Accuracy':<10} | {'AUC-ROC':<10} | {'EER':<10} | {'F1-Score':<10}")
    print(" " + "-" * 80)
    for name, metrics in c2.items():
        if name.startswith("_"):
            continue
        print(f" {name:<28} | {metrics['accuracy']*100:6.2f}%    | {metrics['auc_roc']:8.4f}   | {metrics['eer']*100:6.2f}%    | {metrics['f1_score']:8.4f}")
    c2_agg = c2.get("_aggregate", {})
    if c2_agg:
        print(" " + "-" * 80)
        print(f" {'Average Degraded Accuracy':<28} | {c2_agg['average_accuracy']*100:6.2f}%    | {'Drop:':<8} {c2_agg['degradation_drop']*100:5.2f}%")

    # Condition 3
    c3 = report.get("condition_3_unseen_generator", {})
    summary = report.get("summary_comparison", {})
    print("\n [CONDITION 3: UNSEEN GENERATOR & GENERALIZATION GAP]")
    print(f" {'Generator Architecture':<28} | {'Accuracy':<10} | {'AUC-ROC':<10} | {'EER':<10} | {'F1-Score':<10}")
    print(" " + "-" * 80)
    for name, metrics in c3.items():
        if name.startswith("_"):
            continue
        print(f" {name:<28} | {metrics['accuracy']*100:6.2f}%    | {metrics['auc_roc']:8.4f}   | {metrics['eer']*100:6.2f}%    | {metrics['f1_score']:8.4f}")
    print(" " + "-" * 80)
    print(f" Generalization Gap (Clean In-Dist vs Unseen Gen): {summary.get('generalization_gap', 0.0)*100:+.2f}%")
    print("=" * 82 + "\n")


def print_cross_generator_results(report: dict) -> None:
    """Renders a reviewer-facing summary table for cross-generator evaluation."""
    summary = report.get("summary", {})
    in_dist = report.get("in_distribution")
    targets = report.get("cross_generator_targets", {})

    print("\n" + "=" * 96)
    print(f" GUARD CROSS-GENERATOR EVALUATION REPORT ({summary.get('ablation_mode', 'unknown')})")
    print(f" Train Reference: {summary.get('train_source')} ({summary.get('train_unique_hashes', 0)} unique hashes)")
    print("=" * 96)
    print(f" {'Dataset / Generator':<22} | {'N':>4} | {'Acc':>7} | {'AUC-ROC':>7} | {'EER':>7} | {'F1':>6} | {'MeanP(R/F)':>11} | {'Overlap':>7}")
    print(" " + "-" * 94)

    def _row(label: str, m: dict) -> None:
        mp = f"{m.get('mean_prob_real', 0.0):.3f}/{m.get('mean_prob_fake', 0.0):.3f}"
        ov = m.get("train_overlap_total", 0)
        print(
            f" {label:<22} | {m['total_samples']:>4d} | {m['accuracy']*100:6.2f}% | "
            f"{m['auc_roc']:7.4f} | {m['eer']*100:6.2f}% | {m['f1_score']:6.4f} | {mp:>11} | {ov:>7d}"
        )

    if in_dist is not None:
        _row("In-Distribution-Test", in_dist)
        print(" " + "-" * 94)

    for name, m in targets.items():
        _row(name, m)

    print(" " + "-" * 94)
    print(
        f" Disjoint Unseen Mean ({len(summary.get('disjoint_targets_evaluated', []))} targets): "
        f"Acc={summary.get('mean_disjoint_cross_gen_accuracy', 0.0)*100:.2f}% | "
        f"AUC={summary.get('mean_disjoint_cross_gen_auc_roc', 0.0):.4f}"
    )
    if summary.get("mean_cross_gen_auc_gap") is not None:
        print(
            f" Cross-Generator Gap (In-Dist - Disjoint Mean): "
            f"Acc={summary['mean_cross_gen_acc_gap']*100:+.2f}% | "
            f"AUC={summary['mean_cross_gen_auc_gap']:+.4f}"
        )
    print("=" * 96 + "\n")


def main() -> None:
    """
    Main evaluation routine.
    """
    args = parse_args()
    print_device_summary()
    device = get_device()

    # Checkpoint fallback handling
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        fallback_best = Path("checkpoints/guard_best.pth")
        if fallback_best.exists():
            ckpt_path = fallback_best
        else:
            app_logger.warning(f"No checkpoint found at {ckpt_path}. Model will evaluate with initialized weights.")

    # 1. Initialize master GUARD architecture (auto-detecting spatial-only & input image_size)
    use_frequency = not args.spatial_only
    eval_image_size = int(args.image_size) if args.image_size is not None else 380
    if ckpt_path.exists():
        raw_ckpt = torch.load(ckpt_path, map_location=device)
        if not args.spatial_only:
            use_frequency = checkpoint_uses_frequency(raw_ckpt)
        if args.image_size is None and isinstance(raw_ckpt, dict) and raw_ckpt.get("image_size"):
            eval_image_size = int(raw_ckpt["image_size"])
    target_size = (eval_image_size, eval_image_size)
    app_logger.info(
        f"Evaluating GUARD architecture in {'Dual-Stream (Spatial + FFT/DCT)' if use_frequency else 'Spatial-Only'} "
        f"mode at {eval_image_size}x{eval_image_size}."
    )

    model = GUARDModel(use_frequency=use_frequency)
    evaluator = GUARDEvaluator(
        model=model,
        checkpoint_path=ckpt_path if ckpt_path.exists() else None,
        device=device,
        train_dir=args.train_dir,
        split_manifest_path=args.split_manifest,
    )

    out_path = Path(args.output_report)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 2. Execute selected evaluation protocol
    if args.mode == "three_conditions":
        results = evaluator.run_three_condition_evaluation(
            benchmarks_dir=args.benchmarks_dir,
            test_dir=args.data_dir,
            batch_size=args.batch_size,
            max_samples=args.max_samples,
        )
        evaluator.save_report(results, out_path)
        print_formatted_results(results)

    elif args.mode == "cross_generator":
        bench_path = Path(args.benchmarks_dir)
        if args.targets:
            targets = {name: bench_path / name for name in args.targets}
        else:
            targets = {
                p.name: p
                for p in sorted(bench_path.iterdir())
                if p.is_dir() and (p / "real").is_dir() and (p / "fake").is_dir()
            } if bench_path.is_dir() else {}
        results = evaluator.run_cross_generator_test(
            target_datasets=targets,
            in_dist_dir=args.data_dir,
            train_dir=args.train_dir,
            split_manifest_path=args.split_manifest,
            batch_size=args.batch_size,
            max_samples=args.max_samples,
            enable_face_align=args.face_align,
            target_size=target_size,
        )
        evaluator.save_report(results, out_path)
        print_cross_generator_results(results)

    elif args.mode == "in_distribution":
        data_path = Path(args.data_dir)
        if not data_path.exists():
            app_logger.warning(
                f"Evaluation dataset directory not found at: {data_path}. "
                f"Please populate images in 'real/' and 'fake/'."
            )
            sys.exit(1)

        dataset = GUARDDataset(
            data_dir=data_path,
            mode="val",
            enable_face_align=args.face_align,
            target_size=target_size,
        )
        if len(dataset) == 0:
            app_logger.warning(f"No valid images discovered in: {data_path}")
            sys.exit(1)

        loader = create_dataloader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
        results = evaluator.evaluate_dataloader(loader, dataset_name=f"In-Distribution ({data_path})")
        evaluator.save_report(results, out_path)
        print(
            f"\n[EVAL SUMMARY] Dataset={data_path} | ImageSize={eval_image_size}px | Total N={results['total_samples']} "
            f"(Real={results['real_count']}, Fake={results['fake_count']}) | "
            f"Accuracy={results['accuracy']*100:.2f}% | AUC-ROC={results['auc_roc']:.4f} | "
            f"TrainOverlap={results['train_overlap_total']}\n"
        )

    elif args.mode == "cross_dataset":
        bench_path = Path(args.benchmarks_dir)
        benchmarks = {
            p.name: p
            for p in sorted(bench_path.iterdir())
            if p.is_dir() and (p / "real").is_dir() and (p / "fake").is_dir()
        } if bench_path.is_dir() else {}
        results = evaluator.run_cross_dataset_evaluation(benchmarks, batch_size=args.batch_size)
        evaluator.save_report(results, out_path)

    elif args.mode == "degradation_sweep":
        data_path = Path(args.data_dir)
        if not data_path.exists():
            app_logger.warning(f"Dataset path for degradation sweep not found: {data_path}")
            sys.exit(0)

        dataset = GUARDDataset(data_dir=data_path, mode="test", target_size=(380, 380))
        if len(dataset) == 0:
            app_logger.warning(f"No images found for sweep in: {data_path}")
            sys.exit(0)

        results = evaluator.run_degradation_sweep(dataset, batch_size=args.batch_size)
        evaluator.save_report(results, out_path)

    app_logger.info(f"Evaluation complete. Full report written to: {out_path}")


if __name__ == "__main__":
    main()
