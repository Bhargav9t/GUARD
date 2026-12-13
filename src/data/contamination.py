"""Pre-evaluation SHA-256 dataset contamination verification for GUARD."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from src.utils.logger import app_logger

VALID_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})
DEFAULT_TRAIN_DIRS: Tuple[Path, ...] = (Path("data/train"), Path("data/processed/train"))


def _scan_image_paths(root: Path) -> List[Path]:
    """Recursively collects valid image files using fast os.scandir directory entries."""
    collected: List[Path] = []
    stack: List[str] = [str(root)]
    while stack:
        current = stack.pop()
        with os.scandir(current) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    stack.append(entry.path)
                elif entry.is_file(follow_symlinks=False):
                    _, ext = os.path.splitext(entry.name)
                    if ext.lower() in VALID_IMAGE_EXTENSIONS:
                        collected.append(Path(entry.path))
    collected.sort()
    return collected


def sha256_file(path: Path) -> str:
    """Computes the lowercase SHA-256 hex digest of a file using 64 KiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _hash_paths_batch(paths: Sequence[Path], max_workers: int = 16) -> List[Tuple[Path, str]]:
    if not paths:
        return []
    if len(paths) < 64:
        return [(p, sha256_file(p)) for p in paths]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        digests = list(pool.map(sha256_file, paths, chunksize=256))
    return list(zip(paths, digests))


def _resolve_manifest_image_path(raw_path: str, manifest_path: Path) -> Path:
    candidate = Path(raw_path)
    if candidate.is_file():
        return candidate
    for base in (Path.cwd(), manifest_path.parent, manifest_path.parent.parent):
        anchored = base / candidate
        if anchored.is_file():
            return anchored
    raise FileNotFoundError(
        f"Training image referenced in split manifest '{manifest_path}' was not found on disk: {raw_path}"
    )


def _hash_directory_images(train_dir: Path, hashes: Dict[str, str]) -> int:
    """Hashes all image files under train_dir (preferring real/ and fake/ subtrees)."""
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Training directory not found for contamination check: {train_dir}")

    roots: List[Path] = [sub for sub in (train_dir / "real", train_dir / "fake") if sub.is_dir()]
    if not roots:
        roots = [train_dir]

    all_files: List[Path] = []
    for root in roots:
        all_files.extend(_scan_image_paths(root))

    for file_path, digest in _hash_paths_batch(all_files):
        hashes.setdefault(digest, str(file_path))
    return len(all_files)


def _auto_manifest_for_checkpoint(checkpoint_path: Optional[Path]) -> Optional[Path]:
    """Resolves a split_manifest.json associated with a checkpoint, if present."""
    if checkpoint_path is None or not checkpoint_path.is_file():
        return None

    sibling = checkpoint_path.with_name(f"{checkpoint_path.stem}_split_manifest.json")
    if sibling.is_file():
        return sibling

    try:
        import torch

        payload = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(payload, dict) and payload.get("split_manifest"):
            recorded = Path(str(payload["split_manifest"]))
            if recorded.is_file():
                return recorded
    except Exception:
        pass
    return None


def collect_train_hashes(
    train_dirs: Optional[Union[Path, str, Sequence[Union[Path, str]]]] = None,
    split_manifest_path: Optional[Union[Path, str]] = None,
    checkpoint_path: Optional[Union[Path, str]] = None,
) -> Tuple[Dict[str, str], str]:
    """
    Collects SHA-256 -> representative_path hashes for all training reference images.

    Resolution order:
      1. Explicit `split_manifest_path` (hashes `train` entries) and/or explicit `train_dirs`.
      2. If neither is provided, check for a split manifest recorded on/next to `checkpoint_path`.
      3. If still unresolved, check existing default training trees (`data/train`, `data/processed/train`).

    Raises AssertionError if no training images can be resolved (cannot pass silently with 0 hashes).
    """
    hashes: Dict[str, str] = {}
    sources: List[str] = []

    resolved_manifest: Optional[Path] = Path(split_manifest_path) if split_manifest_path is not None else None
    resolved_dirs: List[Path] = []
    if train_dirs is not None:
        if isinstance(train_dirs, (str, Path)):
            resolved_dirs = [Path(train_dirs)]
        else:
            resolved_dirs = [Path(p) for p in train_dirs]

    if resolved_manifest is None and not resolved_dirs and checkpoint_path is not None:
        resolved_manifest = _auto_manifest_for_checkpoint(Path(checkpoint_path))

    if resolved_manifest is not None:
        if not resolved_manifest.is_file():
            raise FileNotFoundError(f"Split manifest not found for contamination check: {resolved_manifest}")
        payload = json.loads(resolved_manifest.read_text(encoding="utf-8"))
        train_entries = payload.get("train", [])
        manifest_paths = [
            _resolve_manifest_image_path(str(entry["path"]), resolved_manifest)
            for entry in train_entries
        ]
        for img_path, digest in _hash_paths_batch(manifest_paths):
            hashes.setdefault(digest, str(img_path))
        sources.append(f"manifest:{resolved_manifest}")

    if resolved_dirs:
        for train_dir in resolved_dirs:
            _hash_directory_images(train_dir, hashes)
            sources.append(f"dir:{train_dir}")
    elif resolved_manifest is None:
        for default_dir in DEFAULT_TRAIN_DIRS:
            if default_dir.is_dir():
                count = _hash_directory_images(default_dir, hashes)
                if count > 0:
                    sources.append(f"default_dir:{default_dir}")

    if not hashes:
        raise AssertionError(
            "CONTAMINATION CHECK ABORTED: resolved 0 training-set image hashes. "
            "Evaluation cannot run without a verified training set reference (--split-manifest or --train-dir)."
        )

    return hashes, ", ".join(sources)


def assert_no_contamination(
    eval_paths: Iterable[Union[str, Path]],
    train_hashes: Dict[str, str],
    dataset_name: str,
    train_source_desc: str = "training reference",
) -> Dict[str, Any]:
    """
    Hashes every evaluation image with SHA-256 and raises AssertionError immediately
    if any digest matches the training set. Must execute before model inference.
    """
    if not train_hashes:
        raise AssertionError(
            f"CONTAMINATION CHECK ABORTED for '{dataset_name}': training reference hashes are empty."
        )

    paths_list = [Path(p) for p in eval_paths]
    if not paths_list:
        raise ValueError(f"Contamination check received 0 evaluation files for '{dataset_name}'.")

    overlaps: List[Tuple[str, str, str]] = []
    for eval_path in paths_list:
        if not eval_path.is_file():
            raise FileNotFoundError(f"Evaluation image missing during contamination check: {eval_path}")

    for eval_path, digest in _hash_paths_batch(paths_list):
        train_match = train_hashes.get(digest)
        if train_match is not None:
            overlaps.append((str(eval_path), train_match, digest))

    if overlaps:
        preview_lines = [
            f"  - eval={ev} == train={tr} (sha256={dg[:16]}...)"
            for ev, tr, dg in overlaps[:5]
        ]
        msg = (
            f"CONTAMINATION DETECTED in '{dataset_name}': {len(overlaps)}/{len(paths_list)} "
            f"evaluation image(s) share exact SHA-256 hashes with the training set ({train_source_desc}). "
            f"Aborting evaluation before inference.\n" + "\n".join(preview_lines)
        )
        app_logger.error(msg)
        raise AssertionError(msg)

    app_logger.info(
        f"[CONTAMINATION CHECK PASSED] '{dataset_name}': hashed {len(paths_list)} eval image(s) "
        f"against {len(train_hashes)} training SHA-256 hashes ({train_source_desc}) -> 0 overlaps."
    )
    return {
        "hash_algorithm": "sha256",
        "dataset_name": dataset_name,
        "eval_files_hashed": len(paths_list),
        "train_hashes_checked": len(train_hashes),
        "train_source": train_source_desc,
        "train_overlap_total": 0,
        "is_disjoint_from_train": True,
    }
