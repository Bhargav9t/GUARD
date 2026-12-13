import csv
import tempfile
import unittest
from pathlib import Path

from src.data.split import (
    SampleRecord,
    extract_source_video_id,
    grouped_train_val_split,
    load_video_metadata_map,
    verify_and_report_group_split,
)


class GroupSplitTests(unittest.TestCase):
    """Tests source-video extraction, atomic group splitting, and leakage assertions."""

    def test_video_subdirectory_and_paired_real_fake_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_root = root / "real"
            fake_root = root / "fake"
            real_images = []
            fake_images = []

            # Multi-frame videos inside subdirectories (including intermediate 'frames' folder)
            for vid_idx in range(10):
                for frame_idx in range(5):
                    p_r = real_root / f"real_vid_{vid_idx:02d}" / "frames" / f"frame_{frame_idx:03d}.jpg"
                    p_r.parent.mkdir(parents=True, exist_ok=True)
                    p_r.touch()
                    real_images.append(p_r)

                    p_f = fake_root / "Deepfakes" / f"fake_vid_{vid_idx:02d}" / f"{frame_idx:04d}.png"
                    p_f.parent.mkdir(parents=True, exist_ok=True)
                    p_f.touch()
                    fake_images.append(p_f)

            # Paired video ID appearing under both real/ and fake/ must never split across sets
            for frame_idx in range(4):
                p_sr = real_root / "shared_person_01" / f"00{frame_idx}.jpg"
                p_sf = fake_root / "shared_person_01" / f"00{frame_idx}.jpg"
                p_sr.parent.mkdir(parents=True, exist_ok=True)
                p_sf.parent.mkdir(parents=True, exist_ok=True)
                p_sr.touch()
                p_sf.touch()
                real_images.append(p_sr)
                fake_images.append(p_sf)

            train_rec, val_rec = grouped_train_val_split(
                real_images=real_images,
                fake_images=fake_images,
                real_root=real_root,
                fake_root=fake_root,
                val_split=0.20,
                seed=42,
            )
            report = verify_and_report_group_split(train_rec, val_rec)

            self.assertEqual(report.shared_video_ids, ())
            self.assertEqual(report.shared_paths, ())
            self.assertEqual(report.total_video_ids, 21)
            self.assertEqual(report.multi_frame_videos, 21)
            self.assertGreater(report.val_real, 0)
            self.assertGreater(report.val_fake, 0)

            train_vids = {r.video_id for r in train_rec}
            val_vids = {r.video_id for r in val_rec}
            self.assertTrue(("shared_person_01" in train_vids) ^ ("shared_person_01" in val_vids))

    def test_flat_video_frame_naming_and_standalone_collections(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_root = root / "real"
            fake_root = root / "fake"
            real_root.mkdir()
            fake_root.mkdir()

            real_images = []
            fake_images = []

            # Flat video frame naming styles (Celeb-DF, FF++, DFDC, generic)
            video_patterns = [
                ("id0_0000_0001.jpg", "id0_0000"),
                ("id0_0000_0002.jpg", "id0_0000"),
                ("000_0001.png", "000"),
                ("000_0002.png", "000"),
                ("abarnvbtwb_frame_001.jpg", "abarnvbtwb"),
                ("abarnvbtwb_frame_002.jpg", "abarnvbtwb"),
                ("clip9_f04_crop.jpg", "clip9"),
            ]
            for fname, expected_vid in video_patterns:
                p = real_root / fname
                p.touch()
                self.assertEqual(extract_source_video_id(p, real_root), expected_vid)
                real_images.append(p)

            for idx in range(1, 11):
                for frame_idx in range(3):
                    pf = fake_root / f"000_{idx:03d}_frame_{frame_idx:02d}.png"
                    pf.touch()
                    self.assertEqual(extract_source_video_id(pf, fake_root), f"000_{idx:03d}")
                    fake_images.append(pf)

            # Ensure standalone image naming does NOT collapse into one giant group
            for idx in range(1, 11):
                pr = real_root / f"real_{idx:05d}.jpg"
                pr.touch()
                self.assertEqual(extract_source_video_id(pr, real_root), f"real_{idx:05d}")
                real_images.append(pr)

                ps = fake_root / f"stylegan_{idx:04d}.jpg"
                ps.touch()
                self.assertEqual(extract_source_video_id(ps, fake_root), f"stylegan_{idx:04d}")
                fake_images.append(ps)

            train_rec, val_rec = grouped_train_val_split(
                real_images=real_images,
                fake_images=fake_images,
                real_root=real_root,
                fake_root=fake_root,
                val_split=0.20,
                seed=7,
            )
            report = verify_and_report_group_split(train_rec, val_rec)
            self.assertEqual(report.shared_video_ids, ())
            self.assertGreater(report.val_real, 0)
            self.assertGreater(report.val_fake, 0)

    def test_metadata_csv_override_and_determinism(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_root = root / "real"
            fake_root = root / "fake"
            real_root.mkdir()
            fake_root.mkdir()

            meta_path = root / "metadata.csv"
            rows = []
            real_images = []
            fake_images = []
            for v in range(6):
                for k in range(3):
                    fr = real_root / f"img_{v}_{k}.jpg"
                    fr.touch()
                    real_images.append(fr)
                    rows.append((f"real/{fr.name}", f"source_real_vid_{v}"))

                    ff = fake_root / f"synth_{v}_{k}.jpg"
                    ff.touch()
                    fake_images.append(ff)
                    rows.append((f"fake/{ff.name}", f"source_fake_vid_{v}"))

            with meta_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["path", "video_id"])
                writer.writerows(rows)

            meta_map = load_video_metadata_map(root)
            tr1, va1 = grouped_train_val_split(
                real_images, fake_images, real_root, fake_root, val_split=0.25, seed=123, metadata_map=meta_map
            )
            tr2, va2 = grouped_train_val_split(
                real_images, fake_images, real_root, fake_root, val_split=0.25, seed=123, metadata_map=meta_map
            )
            self.assertEqual([(r.path, r.video_id) for r in tr1], [(r.path, r.video_id) for r in tr2])
            self.assertEqual([(r.path, r.video_id) for r in va1], [(r.path, r.video_id) for r in va2])
            report = verify_and_report_group_split(tr1, va1)
            self.assertEqual(report.total_video_ids, 12)
            self.assertEqual(report.shared_video_ids, ())

    def test_leakage_assertion_raises_immediately(self):
        train_rec = [
            SampleRecord(path=Path("real/v1/f1.jpg"), label=0, video_id="vid_leak"),
            SampleRecord(path=Path("fake/v2/f1.jpg"), label=1, video_id="vid_ok"),
        ]
        val_rec = [
            SampleRecord(path=Path("real/v1/f2.jpg"), label=0, video_id="vid_leak"),
        ]
        with self.assertRaises(AssertionError) as ctx:
            verify_and_report_group_split(train_rec, val_rec)
        self.assertIn("vid_leak", str(ctx.exception))

    def test_singleton_split_rejected_without_explicit_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_root = root / "real"
            fake_root = root / "fake"
            real_root.mkdir()
            fake_root.mkdir()

            real_images = []
            fake_images = []
            for idx in range(1, 11):
                pr = real_root / f"real_{idx:05d}.jpg"
                pf = fake_root / f"fake_{idx:05d}.jpg"
                pr.touch()
                pf.touch()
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

            with self.assertRaises(AssertionError) as ctx:
                verify_and_report_group_split(train_rec, val_rec)
            self.assertIn("max_frames_per_video=1", str(ctx.exception))

            report = verify_and_report_group_split(
                train_rec, val_rec, allow_singleton_groups=True
            )
            self.assertEqual(report.max_frames_per_video, 1)
            self.assertEqual(report.multi_frame_videos, 0)
            self.assertEqual(report.shared_video_ids, ())

    def test_per_image_mode_avoids_cross_class_filename_collisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_root = root / "real"
            fake_root = root / "fake"
            real_root.mkdir()
            fake_root.mkdir()

            real_images = []
            fake_images = []
            for idx in range(10):
                pr = real_root / f"1000 ({idx}).jpg"
                pf = fake_root / f"1000 ({idx}).jpg"
                pr.touch()
                pf.touch()
                real_images.append(pr)
                fake_images.append(pf)

            train_rec, val_rec = grouped_train_val_split(
                real_images=real_images,
                fake_images=fake_images,
                real_root=real_root,
                fake_root=fake_root,
                val_split=0.20,
                seed=42,
                per_image=True,
            )
            report = verify_and_report_group_split(
                train_rec, val_rec, allow_singleton_groups=True
            )
            self.assertEqual(report.total_video_ids, 20)
            self.assertEqual(report.max_frames_per_video, 1)
            self.assertEqual(report.multi_frame_videos, 0)
            self.assertEqual(report.shared_video_ids, ())


if __name__ == "__main__":
    unittest.main()
