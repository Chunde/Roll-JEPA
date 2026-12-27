"""RoboTwin 2.0 joint-position inference using the checkpoint task vocabulary."""

from collections import deque

import numpy as np
import torch
from omegaconf import OmegaConf

from utils.robotwin_inputs import observation_pose, rgb_chw
from models.policy import create_jepa_model


class RobotWinInference:
    def __init__(self, checkpoint_path, task_name=None, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.config = OmegaConf.create(saved["config"])
        # Older MLP checkpoints predate the shared dataset.domain setting.
        if (
            self.config.dataset.get("domain", "robotwin2") != "robotwin2"
            or "action_mlp" not in self.config.model
        ):
            raise ValueError("Expected a RoboTwin task-ID MLP checkpoint")
        self.config.dataset.domain = "robotwin2"
        self.task_ids = {name: i for i, name in enumerate(saved["task_names"])}
        if len(self.task_ids) != len(saved["task_names"]):
            raise ValueError("Duplicate task names in checkpoint")
        # The saved backbone and normalization buffers are authoritative during deployment.
        self.config.model.vision_encoder.pretrained = False
        self.model = create_jepa_model(self.config, saved["task_names"], None)
        self.model.load_state_dict(saved["model_state_dict"], strict=True)
        if not all(torch.isfinite(getattr(self.model, k)).all() for k in self.model.norm_bounds):
            raise ValueError("Invalid normalization bounds")
        self.model.to(self.device).eval()
        self.horizon = self.config.inference.action_execution_horizon
        if not 1 <= self.horizon <= self.model.action_chunk_size:
            raise ValueError("Invalid action execution horizon")
        self.queue = deque()
        self.task_id = None
        if task_name is not None:
            self.set_task(task_name)

    def reset(self):
        self.queue.clear()

    def set_task(self, task_name):
        self.reset()
        self.task_id = None
        if task_name not in self.task_ids:
            raise KeyError(f"Task missing from checkpoint: {task_name}")
        self.task_id = self.task_ids[task_name]

    @torch.inference_mode()
    def predict_chunk(self, observation):
        if self.task_id is None:
            raise ValueError("Call set_task(task_name) before inference")
        cfg = self.config.dataset
        frames = np.stack(
            [rgb_chw(observation["observation"][k]["rgb"], cfg.image_size) for k in cfg.camera_names]
        )
        pixels = torch.from_numpy(frames).unsqueeze(0).to(self.device)
        state = None
        if self.model.use_proprio:
            pose = observation_pose(observation["endpose"])
            state = torch.from_numpy(pose).reshape(1, 1, -1).to(self.device)
        ids = torch.tensor([self.task_id], device=self.device, dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
            prediction = self.model(pixels, state, ids)["action"]
        actions = self.model.denormalize_action(prediction)[0].cpu().numpy()
        if not np.isfinite(actions).all():
            raise ValueError("Non-finite qpos prediction")
        return actions

    def step(self, observation, instruction=None):
        if not self.queue:
            self.queue.extend(self.predict_chunk(observation)[: self.horizon])
        return self.queue.popleft().copy()
