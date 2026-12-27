"""Offline tests without demonstrations, simulator assets or pretrained weights."""

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
import yaml
from omegaconf import OmegaConf

from benchmarks.robotwin.prepare import EXCLUDED, prepare
from dataloader.libero_dataset import create_jepa_dataset
from models.losses import action_regression_loss
from models.policy import create_jepa_model
from utils.robotwin_inputs import POSE_KEYS

ROOT = Path(__file__).resolve().parent
CONFIG = "configs/robotwin_roll_jepa.yaml"


class TestRobotwin(unittest.TestCase):
    def test_manifest(self):
        entries = json.loads((ROOT / "archives.json").read_text())
        tasks = {Path(e["Path"]).stem for e in entries}
        self.assertEqual(len(tasks), 50)
        limits = yaml.safe_load((ROOT / "step_limits.yaml").read_text())
        self.assertEqual(set(limits), tasks)
        self.assertEqual(limits["open_microwave"], 500)
        self.assertEqual(len(EXCLUDED), 265)

    def test_weights_and_mask(self):
        a = torch.zeros(1, 2, 14)
        a[:, :, [6, 13]] = 1
        a[:, 1, :] = 100
        loss = action_regression_loss(
            a, torch.zeros_like(a), torch.tensor([[True, False]]), "l1", True, 0.2
        )
        self.assertAlmostEqual(loss.item(), 0.4 / 12.4)

    def test_adapter_and_future_gradient(self):
        cfg = OmegaConf.load(CONFIG)
        cfg.model.vision_encoder.pretrained = False
        model = create_jepa_model(cfg, list(range(50)), None)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 26393504)
        self.assertEqual(cfg.model.adapter.num_heads, 12)
        self.assertEqual(cfg.inference.action_execution_horizon, 16)
        features = torch.randn(2, 384, requires_grad=True)
        actions = torch.randn(2, 32, 14, requires_grad=True)
        model.predict_future_feature(features, actions).square().mean().backward()
        for block in actions.grad.chunk(4, dim=1):
            self.assertGreater(block.abs().sum(), 0)

    def test_source_indices_and_masks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = OmegaConf.load(CONFIG)
            cfg.dataset.update(
                dataset_dir=str(root),
                verify_reference=False,
                data_mode="clean",
                index_path=str(root / "index.json"),
                vectors_path=str(root / "cache.bin"),
                norm_stats_path=str(root / "stats.json"),
            )
            ep = root / "adjust_bottle/demo_clean/data/episode0.hdf5"
            ep.parent.mkdir(parents=True)
            n = 40
            actions = np.tile(np.arange(n, dtype=np.float64)[:, None], (1, 14))
            actions[1:4] = 0
            with h5py.File(ep, "w") as f:
                f["joint_action/vector"] = actions
                for name, width in zip(POSE_KEYS, (7, 1, 7, 1)):
                    f["endpose/" + name] = np.tile(np.arange(n)[:, None], (1, width))
                f["observation/head_camera/rgb"] = np.array(
                    [
                        cv2.imencode(".png", np.full((4, 6, 3), [t, 1, 2], np.uint8))[1].tobytes()
                        for t in range(n)
                    ]
                )
            prepare(cfg.dataset)
            ds = create_jepa_dataset(cfg)
            self.assertEqual(len(ds), 38)
            s = ds[1]
            self.assertEqual(s["pixel_values"][0, :, 0, 0].tolist(), [3, 1, 2])
            self.assertEqual(s["future_pixel_values"][0, 0, 0, 0].item(), 35)
            self.assertEqual(s["future_state"][0, 0].item(), 35)
            self.assertEqual(s["next_action_mask"].sum(), 5)
            self.assertFalse(ds[len(ds) - 1]["future_observation_mask"])
            self.assertEqual(ds[len(ds) - 1]["action_mask"].sum(), 1)
