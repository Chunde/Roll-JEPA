"""Offline regression checks for the MT50 configuration and shared policy."""

import unittest

import torch
from omegaconf import OmegaConf

from benchmarks.metaworld.preparation.common import CONFIG, ROOT, TASKS, episodes
from eval_metaworld_roll_jepa import summarize
from models.policy import create_jepa_model


class MT50Test(unittest.TestCase):
    def test_default_protocol_and_gradients(self):
        cfg = OmegaConf.load(CONFIG)
        self.assertEqual(cfg.common.action_chunk_size, 8)
        self.assertEqual(cfg.inference.action_execution_horizon, 4)
        self.assertEqual(list(cfg.training.eval_epochs), [40, 44, 48])
        self.assertEqual(list(cfg.dataset.camera_names), ["corner", "behind"])
        self.assertEqual(sum(episodes().values()), 225304)
        cfg.model.vision_encoder.pretrained = False
        model = create_jepa_model(cfg, TASKS, ROOT / "ada_stats.json")
        self.assertEqual((model.future_rollout_steps, model.future_action_chunk_size), (4, 2))
        features = torch.randn(2, model.latent_dim, requires_grad=True)
        actions = torch.randn(2, 8, 4, requires_grad=True)
        prediction = model.predict_future_feature(features, actions)
        prediction.square().mean().backward()
        # Detaching an intermediate step would cut gradients to the earlier inputs.
        self.assertGreater(features.grad.abs().sum().item(), 0)
        for block in actions.grad.chunk(4, dim=1):
            self.assertGreater(block.abs().sum().item(), 0)

    def test_weighting(self):
        records = [
            {"task": "button-press-v3", "success": True},
            {"task": "door-close-v3", "success": True},
            {"task": "pick-place-v3", "success": False},
        ]
        report = summarize(records, 1)
        self.assertAlmostEqual(report["by_task_pct"], 200 / 3)
        self.assertAlmostEqual(report["by_tier_pct"], 50)

    def test_shared_libero_policy(self):
        cfg = OmegaConf.load("configs/libero_unfreeze30_roll_jepa.yaml")
        cfg.model.vision_encoder.pretrained = False
        model = create_jepa_model(cfg, ["test"], "configs/libero_all_stats_proprio7.json")
        self.assertEqual(model.domain, "libero")
        action = model.predict_action(
            torch.zeros(1, model.latent_dim), torch.zeros(1, 1, 7), torch.tensor([0])
        )
        self.assertEqual(tuple(action.shape), (1, 16, 7))
