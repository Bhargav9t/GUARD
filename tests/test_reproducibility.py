import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data.augmentations import AugmentationPipeline
from src.data.dataset import GUARDDataset
from src.data.split import (
    SampleRecord,
    compute_split_fingerprint,
    grouped_train_val_split,
    load_split_manifest,
    manifest_path_for_checkpoint,
    verify_and_report_group_split,
    write_split_manifest,
)
from src.utils.seed import create_torch_generator, seed_worker, set_seed


class ReproducibilityTests(unittest.TestCase):
    """Tests deterministic seeding (including Albumentations 2.x), DataLoader order, and split manifests."""

    def test_seeded_augmentation_pipeline_is_bitwise_deterministic(self):
        rng = np.random.default_rng(123)
        img = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)

        set_seed(42)
        pipe_a = AugmentationPipeline(mode="train", target_size=(64, 64), seed=42)
        seq_a = [pipe_a(img) for _ in range(5)]

        set_seed(42)
        pipe_b = AugmentationPipeline(mode="train", target_size=(64, 64), seed=42)
        seq_b = [pipe_b(img) for _ in range(5)]

        for ta, tb in zip(seq_a, seq_b):
            self.assertTrue(torch.equal(ta, tb))

        # Verify different seed produces distinct stochastic output
        set_seed(99)
        pipe_c = AugmentationPipeline(mode="train", target_size=(64, 64), seed=99)
        seq_c = [pipe_c(img) for _ in range(5)]
        self.assertTrue(any(not torch.equal(ta, tc) for ta, tc in zip(seq_a, seq_c)))

    def test_seeded_dataset_and_dataloader_batches_match_exactly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            samples = []
            for idx in range(8):
                p = root / f"img_{idx:02d}.png"
                arr = np.full((64, 64, 3), idx * 25, dtype=np.uint8)
                Image.fromarray(arr).save(p)
                samples.append((p, idx % 2))

            def run_epoch(seed: int):
                set_seed(seed)
                ds = GUARDDataset(
                    samples=samples,
                    mode="train",
                    enable_face_align=False,
                    target_size=(64, 64),
                    seed=seed,
                )
                loader = DataLoader(
                    ds,
                    batch_size=4,
                    shuffle=True,
                    num_workers=0,
                    worker_init_fn=seed_worker,
                    generator=create_torch_generator(seed),
                )
                return [(b["image"], b["label"], b["path"]) for b in loader]

            batches_a = run_epoch(42)
            batches_b = run_epoch(42)
            self.assertEqual(len(batches_a), len(batches_b))
            for (ia, la, pa), (ib, lb, pb) in zip(batches_a, batches_b):
                self.assertEqual(pa, pb)
                self.assertTrue(torch.equal(la, lb))
                self.assertTrue(torch.equal(ia, ib))

    def test_split_manifest_written_next_to_checkpoint_and_replayable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_root = root / "data" / "real"
            fake_root = root / "data" / "fake"
            real_images = []
            fake_images = []

            for vid in range(5):
                for fr in range(3):
                    pr = real_root / f"real_vid_{vid}" / f"f_{fr}.png"
                    pf = fake_root / f"fake_vid_{vid}" / f"f_{fr}.png"
                    pr.parent.mkdir(parents=True, exist_ok=True)
                    pf.parent.mkdir(parents=True, exist_ok=True)
                    Image.new("RGB", (32, 32), (10, 20, 30)).save(pr)
                    Image.new("RGB", (32, 32), (40, 50, 60)).save(pf)
                    real_images.append(pr)
                    fake_images.append(pf)

            train_rec, val_rec = grouped_train_val_split(
                real_images=real_images,
                fake_images=fake_images,
                real_root=real_root,
                fake_root=fake_root,
                val_split=0.20,
                seed=42,
            )
            report = verify_and_report_group_split(train_rec, val_rec)

            ckpt_path = root / "checkpoints" / "exp_run1.pth"
            manifest_path = manifest_path_for_checkpoint(ckpt_path)
            self.assertEqual(manifest_path, root / "checkpoints" / "exp_run1_split_manifest.json")

            write_split_manifest(
                manifest_path=manifest_path,
                train_records=train_rec,
                val_records=val_rec,
                report=report,
                seed=42,
                val_split=0.20,
                data_dir=root / "data",
                checkpoint_path=ckpt_path,
                base_dir=root,
            )
            self.assertTrue(manifest_path.is_file())

            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(raw["seed"], 42)
            self.assertEqual(raw["summary"]["shared_video_ids"], 0)
            self.assertEqual(raw["checkpoint_path"], "checkpoints/exp_run1.pth")
            self.assertTrue(all("/" in item["path"] for item in raw["train"]))

            replayed_train, replayed_val, meta = load_split_manifest(manifest_path, base_dir=root)
            replayed_report = verify_and_report_group_split(replayed_train, replayed_val)

            fp_orig = compute_split_fingerprint(train_rec, val_rec, base_dir=root)
            fp_replay = compute_split_fingerprint(replayed_train, replayed_val, base_dir=root)
            self.assertEqual(fp_orig, meta["split_fingerprint_sha256"])
            self.assertEqual(fp_orig, fp_replay)
            self.assertEqual(replayed_report.train_samples, report.train_samples)
            self.assertEqual(replayed_report.val_samples, report.val_samples)


if __name__ == "__main__":
    unittest.main()
