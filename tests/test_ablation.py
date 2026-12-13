import tempfile
import unittest
from pathlib import Path

import torch

from configs.config import GuardConfig, SpatialStreamConfig
from src.models.guard_model import GUARDModel, checkpoint_uses_frequency, load_guard_checkpoint
from src.utils.seed import set_seed


class SpatialOnlyAblationTests(unittest.TestCase):
    """Tests Spatial-Only ablation model parity, zero frequency params, and checkpoint loading."""

    @staticmethod
    def _offline_config() -> GuardConfig:
        cfg = GuardConfig()
        cfg.spatial = SpatialStreamConfig(pretrained=False)
        return cfg

    def test_spatial_only_disables_frequency_branch_and_shares_spatial_init(self):
        cfg = self._offline_config()

        set_seed(42)
        dual = GUARDModel(config=cfg, use_frequency=True)

        set_seed(42)
        spatial_only = GUARDModel(config=cfg, use_frequency=False)

        self.assertTrue(dual.use_frequency)
        self.assertIsNotNone(dual.frequency_stream)
        self.assertIsNotNone(dual.fusion)

        self.assertFalse(spatial_only.use_frequency)
        self.assertIsNone(spatial_only.frequency_stream)
        self.assertIsNone(spatial_only.fusion)
        self.assertIsNotNone(spatial_only.spatial_proj)

        # Verify parameter keys contain zero frequency/fusion weights
        state_keys = list(spatial_only.state_dict().keys())
        self.assertFalse(any(k.startswith("frequency_stream.") for k in state_keys))
        self.assertFalse(any(k.startswith("fusion.") for k in state_keys))

        # Verify SpatialStream starts from bit-identical weights under the same seed
        for name, param in dual.spatial_stream.state_dict().items():
            self.assertTrue(
                torch.equal(param, spatial_only.spatial_stream.state_dict()[name]),
                f"SpatialStream parameter mismatch at {name}",
            )

        dual_params = sum(p.numel() for p in dual.parameters())
        spatial_params = sum(p.numel() for p in spatial_only.parameters())
        self.assertLess(spatial_params, dual_params)

    def test_spatial_only_forward_predict_gradcam_and_explainability(self):
        cfg = self._offline_config()
        model = GUARDModel(config=cfg, use_frequency=False)
        model.eval()

        x = torch.rand(2, 3, 380, 380)
        out = model(x)
        self.assertEqual(out["logits"].shape, (2, 1))
        self.assertEqual(out["probabilities"].shape, (2, 1))
        self.assertEqual(out["spatial_features"].shape, (2, 1792))
        self.assertEqual(out["fused_features"].shape, (2, 1024))
        self.assertTrue(torch.equal(out["frequency_features"], torch.zeros(2, 512)))
        self.assertTrue(torch.equal(out["gate_weights"], torch.ones(2, 1024)))

        pred = model.predict(x[:1], threshold=0.5)
        self.assertEqual(pred["ablation_mode"], "spatial_only")
        self.assertEqual(pred["spatial_gating_ratio"], 1.0)
        self.assertEqual(pred["frequency_gating_ratio"], 0.0)
        self.assertFalse(pred["stream_breakdown"]["frequency_enabled"])

        cam = model.compute_gradcam(x[:1], target_class=1)
        self.assertEqual(cam.ndim, 4)
        self.assertEqual(cam.shape[:2], (1, 1))

        expl = model.extract_explainability_data(x[:1])
        self.assertEqual(expl["spectrum_tensor"].shape, (1, 3, 380, 380))
        self.assertEqual(expl["spatial_heatmap_tensor"].shape[:2], (1, 1))

    def test_load_guard_checkpoint_auto_detects_ablation_mode(self):
        cfg = self._offline_config()
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp)
            cfg.paths.checkpoints_dir = ckpt_dir

            spatial_model = GUARDModel(config=cfg, use_frequency=False)
            ckpt_path = ckpt_dir / "ablation_spatial.pth"
            torch.save(
                {
                    "model_state_dict": spatial_model.state_dict(),
                    "epoch": 1,
                    "loss": 0.5,
                    "accuracy": 75.0,
                    "use_frequency": False,
                    "spatial_only": True,
                },
                ckpt_path,
            )

            loaded, is_trained, status = load_guard_checkpoint(
                checkpoint_path=ckpt_path,
                device=torch.device("cpu"),
                config=cfg,
            )
            self.assertTrue(is_trained)
            self.assertFalse(loaded.use_frequency)
            self.assertFalse(status["use_frequency"])

            # Also verify fallback detection when metadata flags are omitted
            ckpt_no_meta = ckpt_dir / "ablation_spatial_raw.pth"
            torch.save({"model_state_dict": spatial_model.state_dict()}, ckpt_no_meta)
            self.assertFalse(checkpoint_uses_frequency(torch.load(ckpt_no_meta, map_location="cpu")))

            loaded_raw, is_trained_raw, _ = load_guard_checkpoint(
                checkpoint_path=ckpt_no_meta,
                device=torch.device("cpu"),
                config=cfg,
            )
            self.assertTrue(is_trained_raw)
            self.assertFalse(loaded_raw.use_frequency)


if __name__ == "__main__":
    unittest.main()
