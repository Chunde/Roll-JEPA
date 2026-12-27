"""Pre-action observations from the verified MT50 PNG dataset."""

import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from dataloader.libero_dataset import LiberoJEPAProprioActionDataset
from utils.image_preprocess_roll_jepa import decode_rgb_png, resize_rgb


class MetaWorldDataset(LiberoJEPAProprioActionDataset):
    """Reuse the episode lookup and worker-local HDF5 cache of the LIBERO loader."""

    def __init__(self, config):
        root = Path(config.dataset.root)
        self.cameras = tuple(config.dataset.camera_names)
        self.image_size = tuple(config.dataset.image_size)
        self.action_chunk_size = config.common.action_chunk_size
        self.hdf5_cache_size = config.system.hdf5_cache_size
        self.file_cache = OrderedDict()
        self.use_proprio = config.model.use_proprio
        rows = json.loads((root / "ada_index.json").read_text())["episodes"]
        names = {r["task_index"]: r["env_name"] for r in rows}
        self.task_names = [names[i] for i in range(50)]
        self.episodes = [
            ((root / r["hdf5_path"], r["hdf5_group"]), r["task_index"], r["length"])
            for r in rows
            if r["success"] and r["length"] > 1
        ]
        lengths = np.array([e[2] for e in self.episodes])
        if len(self.episodes) != 2500 or lengths.sum() != 225304:
            raise ValueError("Incomplete MT50 index. Run the dataset verification step.")
        self.episode_ends = np.cumsum(lengths)
        self.episode_starts = self.episode_ends - lengths

    def _rgb(self, group, t):
        views = []
        for camera in self.cameras:
            rgb = decode_rgb_png(group[f"observation/{camera}/rgb"][t])
            views.append(resize_rgb(rgb, self.image_size).transpose(2, 0, 1))
        return torch.from_numpy(np.stack(views))

    def __getitem__(self, index):
        ((path, key), task, length), t = self._locate(index)
        h = self.action_chunk_size
        future = min(t + h, length - 1)
        file = self._get_file(path)
        try:
            group = file[key]
            if group.attrs.get("png_color_order") != "RGB":
                raise ValueError(f"Expected converted RGB PNGs in {path}")
            actions = torch.zeros(2 * h, 4)
            count = min(2 * h, length - t)
            actions[:count] = torch.from_numpy(group["joint_action/vector"][t : t + count])
            mask = torch.arange(2 * h) < count
            sample = dict(
                pixel_values=self._rgb(group, t),
                future_pixel_values=self._rgb(group, future),
                future_observation_mask=torch.tensor(t + h < length),
                action_sequence=actions[:h],
                action_mask=mask[:h],
                next_action_sequence=actions[h:],
                next_action_mask=mask[h:],
                task_id=torch.tensor(task),
            )
            if self.use_proprio:
                for name, frame in (("state", t), ("future_state", future)):
                    sample[name] = torch.from_numpy(group["proprio/state"][frame : frame + 1])
            return sample
        finally:
            if self.hdf5_cache_size <= 0:
                file.close()
