# ==============================================================================
# File: src/data/__init__.py
# Description: Data management and augmentation package initialization for GUARD.
# Exposes dataset loaders, augmentation pipelines, and degradation sweep builders.
# ==============================================================================

from src.data.augmentations import (
    get_training_augmentations,
    get_validation_augmentations,
    get_degradation_sweep_pipeline,
    AugmentationPipeline,
)
from src.data.dataset import GUARDDataset, create_dataloader
from src.data.contamination import (
    DEFAULT_TRAIN_DIRS,
    assert_no_contamination,
    collect_train_hashes,
    sha256_file,
)
from src.data.split import (
    SampleRecord,
    SplitReport,
    compute_split_fingerprint,
    extract_source_video_id,
    grouped_train_val_split,
    load_split_manifest,
    load_video_metadata_map,
    manifest_path_for_checkpoint,
    verify_and_report_group_split,
    write_split_manifest,
)

__all__ = [
    "get_training_augmentations",
    "get_validation_augmentations",
    "get_degradation_sweep_pipeline",
    "AugmentationPipeline",
    "GUARDDataset",
    "create_dataloader",
    "DEFAULT_TRAIN_DIRS",
    "assert_no_contamination",
    "collect_train_hashes",
    "sha256_file",
    "SampleRecord",
    "SplitReport",
    "compute_split_fingerprint",
    "extract_source_video_id",
    "grouped_train_val_split",
    "load_split_manifest",
    "load_video_metadata_map",
    "manifest_path_for_checkpoint",
    "verify_and_report_group_split",
    "write_split_manifest",
]
