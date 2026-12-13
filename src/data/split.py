# ==============================================================================
# File: src/data/split.py
# Description: Source-Video Group Splitting and Leakage Assertion Utilities.
#
# Purpose:
#   Prevents frame-level data leakage where correlated frames from the same
#   source video (or same subject clip) land in both train and validation splits.
# ==============================================================================

import csv
import hashlib
import json
import random
import re
import subprocess
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# Folder names that represent structural/method buckets rather than a video ID.
GENERIC_CONTAINER_DIRS = frozenset({
    "real", "fake", "train", "val", "valid", "validation", "test",
    "frames", "frame", "imgs", "img", "images", "image", "faces", "face",
    "crops", "crop", "aligned", "deepfakes", "deepfake", "face2face",
    "faceswap", "neuraltextures", "faceshifter", "celebdf", "celeb-df",
    "celeb-df-v2", "dfdc", "ffpp", "faceforensics", "faceforensics++",
    "diffusion", "gan", "stylegan", "stylegan2", "progan", "sdxl",
    "midjourney", "dalle", "stable_diffusion",
})

# Filename prefixes that denote standalone image collections rather than a shared video ID.
GENERIC_IMAGE_PREFIXES = frozenset({
    "real", "fake", "ai", "synthetic", "authentic", "bootstrap_real",
    "bootstrap_fake", "img", "image", "photo", "sample", "pic", "picture",
    "frame", "crop", "face", "ffpp_real", "ffpp_fake", "celebdf_real",
    "celebdf_fake", "dfdc_real", "dfdc_fake", "unseen_real",
    "unseen_gen_fake", "stylegan", "stylegan2", "progan", "biggan",
    "sdxl", "sd15", "sd21", "stable_diffusion", "midjourney", "dalle",
    "dalle2", "dalle3", "diffusion", "flux", "deepfake", "face2face",
    "faceswap", "neuraltextures",
})

# Matches explicit frame/timestamp tokens such as vid01_frame_0012 or vid01_f05_crop.
_EXPLICIT_FRAME_RE = re.compile(
    r"^(.+?)[_-](?:frame|frm|fr|idx|f|ts|sec|t)[_-]?\d+(?:\.\d+)?(?:[_-](?:face|crop|aligned))?$",
    re.IGNORECASE,
)

# Matches trailing frame indices such as 000_003_0012 or abarnvbtwb_0004.
_TRAILING_INDEX_RE = re.compile(r"^(.+?)[_-](\d+)$")


@dataclass(frozen=True)
class SampleRecord:
    """Represents a labeled dataset image bound to its source video group ID."""

    path: Path
    label: int
    video_id: str


@dataclass(frozen=True)
class SplitReport:
    """Summary counts and verified disjointness metrics for a train/val split."""

    total_samples: int
    total_real: int
    total_fake: int
    total_video_ids: int
    multi_frame_videos: int
    max_frames_per_video: int
    train_samples: int
    train_real: int
    train_fake: int
    train_video_ids: int
    val_samples: int
    val_real: int
    val_fake: int
    val_video_ids: int
    shared_video_ids: Tuple[str, ...]
    shared_paths: Tuple[str, ...]


def load_video_metadata_map(
    data_dir: Path,
    metadata_csv: Optional[Path] = None,
) -> Dict[str, str]:
    """
    Loads an optional filename/relative-path -> video_id mapping from CSV.

    Supports columns named (path|filepath|file|filename) and
    (video_id|source_video|source_id|group_id|group).
    """
    candidate = metadata_csv
    if candidate is None:
        for default_name in ("metadata.csv", "video_manifest.csv", "groups.csv"):
            probe = data_dir / default_name
            if probe.is_file():
                candidate = probe
                break

    if candidate is None:
        return {}
    if not candidate.is_file():
        raise FileNotFoundError(f"Metadata CSV not found at: {candidate}")

    mapping: Dict[str, str] = {}
    with candidate.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            return mapping

        fields = {name.strip().lower(): name for name in reader.fieldnames if name}
        key_col = next(
            (fields[c] for c in ("path", "filepath", "rel_path", "file", "filename") if c in fields),
            None,
        )
        vid_col = next(
            (fields[c] for c in ("video_id", "source_video", "source_id", "group_id", "group") if c in fields),
            None,
        )
        if not key_col or not vid_col:
            return mapping

        for row in reader:
            raw_key = (row.get(key_col) or "").strip()
            raw_vid = (row.get(vid_col) or "").strip()
            if raw_key and raw_vid:
                norm_key = raw_key.replace("\\", "/").lstrip("./")
                mapping[norm_key] = raw_vid
                mapping.setdefault(Path(norm_key).name, raw_vid)

    return mapping


def extract_source_video_id(
    image_path: Path,
    class_root: Path,
    metadata_map: Optional[Dict[str, str]] = None,
) -> str:
    """
    Infers the source video group ID for an image sample.

    Precedence:
      1. Explicit metadata CSV mapping (relative path or filename).
      2. Non-generic parent directory beneath `class_root` (e.g. `real/<video_id>/0001.jpg`).
      3. Structured video/frame filename prefix (e.g. `000_003_frame_01.jpg`, `id0_0000_0012.jpg`).
      4. Full image stem fallback for standalone portrait/image collections (`real_00001.jpg`).
    """
    rel_path = image_path.relative_to(class_root)
    rel_posix = rel_path.as_posix()
    class_rel_posix = f"{class_root.name}/{rel_posix}"

    if metadata_map:
        for lookup_key in (class_rel_posix, rel_posix, image_path.name, image_path.stem):
            if lookup_key in metadata_map:
                return metadata_map[lookup_key]

    # Check subdirectories from leaf upward, skipping generic bucket names.
    for part in reversed(rel_path.parent.parts):
        if part and part.lower() not in GENERIC_CONTAINER_DIRS:
            return part

    stem = image_path.stem
    explicit_match = _EXPLICIT_FRAME_RE.match(stem)
    if explicit_match:
        prefix = explicit_match.group(1)
        if prefix and prefix.lower() not in GENERIC_IMAGE_PREFIXES:
            return prefix
        return stem

    trailing_match = _TRAILING_INDEX_RE.match(stem)
    if trailing_match:
        prefix = trailing_match.group(1)
        if prefix and prefix.lower() not in GENERIC_IMAGE_PREFIXES:
            return prefix

    return stem


def _bucket_for_group(records: Sequence[SampleRecord]) -> str:
    labels = {r.label for r in records}
    if labels == {0}:
        return "real"
    if labels == {1}:
        return "fake"
    return "mixed"


def _select_val_groups_for_bucket(
    bucket_group_ids: Sequence[str],
    groups: Dict[str, List[SampleRecord]],
    val_split: float,
) -> Tuple[List[str], List[str]]:
    """Selects whole groups for validation closest to the target frame ratio."""
    n_groups = len(bucket_group_ids)
    if n_groups < 2:
        return list(bucket_group_ids), []

    total_frames = sum(len(groups[gid]) for gid in bucket_group_ids)
    target_val_frames = max(1, round(total_frames * val_split))
    max_val_groups = n_groups - 1

    val_ids: List[str] = []
    chosen_frames = 0

    for gid in bucket_group_ids:
        if len(val_ids) >= max_val_groups:
            break
        group_size = len(groups[gid])
        if not val_ids:
            val_ids.append(gid)
            chosen_frames += group_size
            continue

        # Add next group only if it moves validation size closer to target (favoring under-target fill).
        curr_gap = abs(chosen_frames - target_val_frames)
        next_gap = abs((chosen_frames + group_size) - target_val_frames)
        if chosen_frames < target_val_frames and next_gap <= curr_gap:
            val_ids.append(gid)
            chosen_frames += group_size
        elif next_gap < curr_gap:
            val_ids.append(gid)
            chosen_frames += group_size
        else:
            break

    val_set = set(val_ids)
    train_ids = [gid for gid in bucket_group_ids if gid not in val_set]
    return train_ids, val_ids


def grouped_train_val_split(
    real_images: Iterable[Path],
    fake_images: Iterable[Path],
    real_root: Path,
    fake_root: Path,
    val_split: float = 0.20,
    seed: int = 42,
    metadata_map: Optional[Dict[str, str]] = None,
    per_image: bool = False,
) -> Tuple[List[SampleRecord], List[SampleRecord]]:
    """
    Groups real and fake frames by source video ID and performs a deterministic
    stratified group-level split so all frames of a video stay on one side only.
    When `per_image=True` (for independent still-image datasets such as CIFAKE),
    assigns each image its class-relative path without cross-class stem collisions
    or fabricated group IDs.
    """
    if not (0.0 < val_split < 1.0):
        raise ValueError(f"val_split must be strictly between 0 and 1, got {val_split}.")

    all_records: List[SampleRecord] = []
    for p in sorted(real_images):
        vid = (
            f"{real_root.name}/{p.relative_to(real_root).as_posix()}"
            if per_image
            else extract_source_video_id(p, real_root, metadata_map=metadata_map)
        )
        all_records.append(SampleRecord(path=p, label=0, video_id=vid))
    for p in sorted(fake_images):
        vid = (
            f"{fake_root.name}/{p.relative_to(fake_root).as_posix()}"
            if per_image
            else extract_source_video_id(p, fake_root, metadata_map=metadata_map)
        )
        all_records.append(SampleRecord(path=p, label=1, video_id=vid))

    groups: Dict[str, List[SampleRecord]] = defaultdict(list)
    for rec in all_records:
        groups[rec.video_id].append(rec)

    if len(groups) < 2:
        raise ValueError(
            f"Cannot perform group-level split with fewer than 2 distinct source video IDs "
            f"(found {len(groups)} group across {len(all_records)} images)."
        )

    buckets: Dict[str, List[str]] = {"real": [], "fake": [], "mixed": []}
    for gid in sorted(groups.keys()):
        buckets[_bucket_for_group(groups[gid])].append(gid)

    rng = random.Random(seed)
    train_group_ids: List[str] = []
    val_group_ids: List[str] = []

    for bucket_name in ("real", "fake", "mixed"):
        bucket_ids = buckets[bucket_name]
        if not bucket_ids:
            continue
        rng.shuffle(bucket_ids)
        b_train, b_val = _select_val_groups_for_bucket(bucket_ids, groups, val_split)
        train_group_ids.extend(b_train)
        val_group_ids.extend(b_val)

    # Edge fallback if each non-empty class only had a single group (e.g. 1 real video + 1 fake video).
    if not val_group_ids and len(train_group_ids) >= 2:
        val_group_ids.append(train_group_ids.pop())
    if not train_group_ids and len(val_group_ids) >= 2:
        train_group_ids.append(val_group_ids.pop())

    train_records = [rec for gid in train_group_ids for rec in groups[gid]]
    val_records = [rec for gid in val_group_ids for rec in groups[gid]]

    # Shuffle frame order inside each split without ever crossing group boundaries.
    rng.shuffle(train_records)
    rng.shuffle(val_records)

    return train_records, val_records


def verify_and_report_group_split(
    train_records: Sequence[SampleRecord],
    val_records: Sequence[SampleRecord],
    allow_singleton_groups: bool = False,
) -> SplitReport:
    """
    Prints detailed sample and source-video counts for train and validation splits,
    and aborts immediately with AssertionError if any source video ID overlaps or if
    the split degenerates into per-image singletons (unless allow_singleton_groups=True).
    """
    all_records = list(train_records) + list(val_records)
    group_sizes: Dict[str, int] = defaultdict(int)
    for rec in all_records:
        group_sizes[rec.video_id] += 1

    train_video_ids = {rec.video_id for rec in train_records}
    val_video_ids = {rec.video_id for rec in val_records}
    shared_video_ids = tuple(sorted(train_video_ids & val_video_ids))

    train_paths = {str(rec.path.resolve()) for rec in train_records}
    val_paths = {str(rec.path.resolve()) for rec in val_records}
    shared_paths = tuple(sorted(train_paths & val_paths))

    train_real = sum(1 for r in train_records if r.label == 0)
    train_fake = sum(1 for r in train_records if r.label == 1)
    val_real = sum(1 for r in val_records if r.label == 0)
    val_fake = sum(1 for r in val_records if r.label == 1)

    report = SplitReport(
        total_samples=len(all_records),
        total_real=train_real + val_real,
        total_fake=train_fake + val_fake,
        total_video_ids=len(group_sizes),
        multi_frame_videos=sum(1 for sz in group_sizes.values() if sz > 1),
        max_frames_per_video=max(group_sizes.values()) if group_sizes else 0,
        train_samples=len(train_records),
        train_real=train_real,
        train_fake=train_fake,
        train_video_ids=len(train_video_ids),
        val_samples=len(val_records),
        val_real=val_real,
        val_fake=val_fake,
        val_video_ids=len(val_video_ids),
        shared_video_ids=shared_video_ids,
        shared_paths=shared_paths,
    )

    print("[*] Source-Video Group Split Verification:")
    print(
        f"    - Total Dataset       : {report.total_samples} frames "
        f"({report.total_real} Real, {report.total_fake} Fake) across "
        f"{report.total_video_ids} source video IDs "
        f"({report.multi_frame_videos} multi-frame groups, max {report.max_frames_per_video} frames/video)"
    )
    print(
        f"    - Train Split         : {report.train_samples} frames "
        f"({report.train_real} Real, {report.train_fake} Fake) across "
        f"{report.train_video_ids} source video IDs"
    )
    print(
        f"    - Validation Split    : {report.val_samples} frames "
        f"({report.val_real} Real, {report.val_fake} Fake) across "
        f"{report.val_video_ids} source video IDs"
    )
    print(
        f"    - Overlap Check       : {len(report.shared_video_ids)} shared source video IDs, "
        f"{len(report.shared_paths)} shared file paths"
    )

    if report.train_samples == 0 or report.val_samples == 0:
        raise AssertionError(
            f"Invalid split: train ({report.train_samples}) and val ({report.val_samples}) must both be non-empty."
        )
    if report.shared_video_ids:
        preview = ", ".join(report.shared_video_ids[:10])
        raise AssertionError(
            f"DATA LEAKAGE DETECTED: {len(report.shared_video_ids)} source video ID(s) appear in both "
            f"train and validation splits: [{preview}]"
        )
    if report.shared_paths:
        raise AssertionError(
            f"DATA LEAKAGE DETECTED: {len(report.shared_paths)} file path(s) appear in both train and validation splits."
        )

    assert len(report.shared_video_ids) == 0
    assert len(report.shared_paths) == 0

    if report.max_frames_per_video <= 1 or report.multi_frame_videos == 0:
        msg = (
            f"DEGENERATE GROUP SPLIT: max_frames_per_video={report.max_frames_per_video} "
            f"({report.total_video_ids} unique IDs across {report.total_samples} images, "
            f"{report.multi_frame_videos} multi-frame groups). Every image became its own video ID, "
            "so grouping did nothing (this is still a per-image split). Supply a metadata.csv mapping each "
            "image to its source video or organize frames into per-video folders; if working intentionally "
            "with standalone still images, pass --allow-singleton-split (allow_singleton_groups=True)."
        )
        if not allow_singleton_groups:
            print(f"[ASSERTION FAILED] {msg}")
            raise AssertionError(msg)
        print(f"[WARNING] {msg}")
        print("[ASSERTION PASSED (SINGLETON MODE)] 0 overlapping video IDs or file paths across per-image split.")
    else:
        print("[ASSERTION PASSED] Zero source-video leakage: no video ID appears in both train and validation splits.")

    return report


def _normalize_portable_path(path: Path, base_dir: Optional[Path] = None) -> str:
    """Normalizes a path as a POSIX string relative to base_dir when possible."""
    root = (base_dir or Path.cwd()).resolve()
    resolved = path.resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _serialize_records(records: Sequence[SampleRecord], base_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    return [
        {
            "path": _normalize_portable_path(rec.path, base_dir=base_dir),
            "label": int(rec.label),
            "video_id": rec.video_id,
        }
        for rec in records
    ]


def compute_split_fingerprint(
    train_records: Sequence[SampleRecord],
    val_records: Sequence[SampleRecord],
    base_dir: Optional[Path] = None,
) -> str:
    """Computes a deterministic SHA-256 digest of train/val membership and video IDs."""
    payload = {
        "train": sorted(
            _serialize_records(train_records, base_dir=base_dir),
            key=lambda item: (item["path"], item["label"], item["video_id"]),
        ),
        "val": sorted(
            _serialize_records(val_records, base_dir=base_dir),
            key=lambda item: (item["path"], item["label"], item["video_id"]),
        ),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def manifest_path_for_checkpoint(checkpoint_path: Path) -> Path:
    """Returns the canonical split manifest path written alongside a checkpoint."""
    return checkpoint_path.with_name(f"{checkpoint_path.stem}_split_manifest.json")


def _resolve_git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        return res.stdout.strip() if res.returncode == 0 and res.stdout.strip() else "unknown"
    except Exception:
        return "unknown"


def write_split_manifest(
    manifest_path: Path,
    train_records: Sequence[SampleRecord],
    val_records: Sequence[SampleRecord],
    report: SplitReport,
    seed: int,
    val_split: float,
    data_dir: Path,
    checkpoint_path: Path,
    base_dir: Optional[Path] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Persists the exact train/val split, source video IDs, seed, and summary
    counts as JSON next to the checkpoint for reproducibility and auditability.
    """
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    summary = asdict(report)
    summary["shared_video_ids"] = len(report.shared_video_ids)
    summary["shared_paths"] = len(report.shared_paths)

    fingerprint = compute_split_fingerprint(train_records, val_records, base_dir=base_dir)
    payload: Dict[str, Any] = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": _resolve_git_commit(),
        "seed": int(seed),
        "val_split": float(val_split),
        "data_dir": _normalize_portable_path(data_dir, base_dir=base_dir),
        "checkpoint_path": _normalize_portable_path(checkpoint_path, base_dir=base_dir),
        "split_fingerprint_sha256": fingerprint,
        "summary": summary,
        "train_video_ids": sorted({rec.video_id for rec in train_records}),
        "val_video_ids": sorted({rec.video_id for rec in val_records}),
        "train": _serialize_records(train_records, base_dir=base_dir),
        "val": _serialize_records(val_records, base_dir=base_dir),
    }
    if extra_metadata:
        payload.update(extra_metadata)

    manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def load_split_manifest(
    manifest_path: Path,
    base_dir: Optional[Path] = None,
) -> Tuple[List[SampleRecord], List[SampleRecord], Dict[str, Any]]:
    """
    Loads a previously saved split manifest and reconstructs SampleRecord lists.
    Raises FileNotFoundError or ValueError if the manifest or referenced images are invalid.
    """
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Split manifest not found at: {manifest_path}")

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if "train" not in payload or "val" not in payload:
        raise ValueError(f"Invalid split manifest schema in: {manifest_path}")

    root = (base_dir or Path.cwd()).resolve()

    def _deserialize(items: Sequence[Dict[str, Any]]) -> List[SampleRecord]:
        records: List[SampleRecord] = []
        for entry in items:
            raw_path = Path(entry["path"])
            resolved = raw_path if raw_path.is_absolute() else (root / raw_path)
            if not resolved.is_file():
                raise FileNotFoundError(f"Manifest image missing on disk: {resolved}")
            records.append(
                SampleRecord(
                    path=resolved,
                    label=int(entry["label"]),
                    video_id=str(entry["video_id"]),
                )
            )
        return records

    train_records = _deserialize(payload["train"])
    val_records = _deserialize(payload["val"])
    return train_records, val_records, payload
