import json
import shutil
import tempfile
import unittest
from pathlib import Path

from unittest.mock import patch

from PIL import Image

from configs.config import GuardConfig, SpatialStreamConfig
from src.data.dataset import GUARDDataset, create_dataloader
from src.engine.evaluator import GUARDEvaluator
from src.models.guard_model import GUARDModel


class CrossGeneratorEvaluationTests(unittest.TestCase):
    """Tests mandatory pre-evaluation SHA-256 contamination detection across evaluation modes."""

    @staticmethod
    def _write_img(path: Path, color: tuple) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), color).save(path, format="PNG")

    def test_cross_generator_disjoint_and_unskippable_contamination(self):
        cfg = GuardConfig()
        cfg.spatial = SpatialStreamConfig(pretrained=False)
        model = GUARDModel(config=cfg, use_frequency=True)
        evaluator = GUARDEvaluator(model=model, config=cfg)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_dir = root / "train"
            in_dist_dir = root / "in_dist"
            disjoint_gen = root / "unseen_gen"
            leaked_gen = root / "leaked_gen"

            for idx in range(4):
                self._write_img(train_dir / "real" / f"tr_r_{idx}.png", (10 + idx, 20, 30))
                self._write_img(train_dir / "fake" / f"tr_f_{idx}.png", (200 + idx, 50, 50))
                self._write_img(in_dist_dir / "real" / f"id_r_{idx}.png", (30 + idx, 40, 50))
                self._write_img(in_dist_dir / "fake" / f"id_f_{idx}.png", (220 + idx, 60, 60))
                self._write_img(disjoint_gen / "real" / f"un_r_{idx}.png", (50 + idx, 60, 70))
                self._write_img(disjoint_gen / "fake" / f"un_f_{idx}.png", (240 + idx, 70, 70))

            report = evaluator.run_cross_generator_test(
                target_datasets={"Unseen_Diffusion": disjoint_gen},
                in_dist_dir=in_dist_dir,
                train_dir=train_dir,
                batch_size=4,
            )

            self.assertEqual(report["summary"]["ablation_mode"], "dual_stream")
            self.assertEqual(report["summary"]["hash_algorithm"], "sha256")
            self.assertEqual(report["summary"]["disjoint_targets_evaluated"], ["Unseen_Diffusion"])
            target_metrics = report["cross_generator_targets"]["Unseen_Diffusion"]
            self.assertTrue(target_metrics["is_disjoint_from_train"])
            self.assertEqual(target_metrics["train_overlap_total"], 0)
            self.assertIn("score_separation", target_metrics)
            self.assertIn("auc_gap_vs_in_dist", target_metrics)

            # Copy one training image into leaked_gen and confirm every evaluation path aborts before inference
            self._write_img(leaked_gen / "real" / "lk_r_0.png", (70, 80, 90))
            (leaked_gen / "fake").mkdir(parents=True, exist_ok=True)
            shutil.copy2(train_dir / "fake" / "tr_f_0.png", leaked_gen / "fake" / "lk_f_0.png")

            # Trying to bypass with strict_leakage=False must be rejected immediately
            with self.assertRaises(ValueError):
                evaluator.run_cross_generator_test(
                    target_datasets={"Unseen_Diffusion": disjoint_gen, "Leaked_Gen": leaked_gen},
                    in_dist_dir=in_dist_dir,
                    train_dir=train_dir,
                    batch_size=4,
                    strict_leakage=False,
                )

            # Contamination check must run BEFORE model.forward and abort even when 1st target is clean
            with patch.object(model, "forward", side_effect=AssertionError("Model inference must not run!")) as mock_fwd:
                with self.assertRaises(AssertionError) as ctx:
                    evaluator.run_cross_generator_test(
                        target_datasets={"Unseen_Diffusion": disjoint_gen, "Leaked_Gen": leaked_gen},
                        in_dist_dir=in_dist_dir,
                        train_dir=train_dir,
                        batch_size=4,
                    )
                self.assertIn("CONTAMINATION DETECTED", str(ctx.exception))
                mock_fwd.assert_not_called()

            # Direct evaluate_dataloader and run_cross_dataset_evaluation paths must also fail before inference
            scoped_eval = GUARDEvaluator(model=model, config=cfg, train_dir=train_dir)
            leaked_ds = GUARDDataset(data_dir=leaked_gen, mode="val", enable_face_align=False, target_size=(64, 64))
            leaked_loader = create_dataloader(leaked_ds, batch_size=4, shuffle=False, num_workers=0)
            with patch.object(model, "forward", side_effect=AssertionError("Model inference must not run!")):
                with self.assertRaises(AssertionError) as ctx_dl:
                    scoped_eval.evaluate_dataloader(leaked_loader, dataset_name="Leaked-Direct")
                self.assertIn("CONTAMINATION DETECTED", str(ctx_dl.exception))

                with self.assertRaises(AssertionError) as ctx_cd:
                    scoped_eval.run_cross_dataset_evaluation({"Leaked": leaked_gen}, batch_size=4)
                self.assertIn("CONTAMINATION DETECTED", str(ctx_cd.exception))

            # Missing/empty training reference must never silently pass
            empty_train = root / "empty_train"
            (empty_train / "real").mkdir(parents=True)
            (empty_train / "fake").mkdir(parents=True)
            no_ref_eval = GUARDEvaluator(model=model, config=cfg, train_dir=empty_train)
            with self.assertRaises(AssertionError) as ctx_empty:
                no_ref_eval.evaluate_dataloader(leaked_loader, dataset_name="Missing-Train-Ref")
            self.assertIn("0 training-set image hashes", str(ctx_empty.exception))

            # Verify split_manifest_path hash detection works equivalently
            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps({"train": [{"path": str(train_dir / "fake" / "tr_f_0.png"), "label": 1}]}),
                encoding="utf-8",
            )
            with self.assertRaises(AssertionError) as ctx_manifest:
                evaluator.run_cross_generator_test(
                    target_datasets={"Leaked_Gen": leaked_gen},
                    in_dist_dir=None,
                    split_manifest_path=manifest_path,
                    batch_size=4,
                )
            self.assertIn("CONTAMINATION DETECTED", str(ctx_manifest.exception))


if __name__ == "__main__":
    unittest.main()
