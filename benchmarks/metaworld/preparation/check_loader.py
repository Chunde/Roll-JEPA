"""Exercise the training dataset at both ends of one episode per task."""

import argparse
import io
from pathlib import Path

import h5py
import numpy as np
from omegaconf import OmegaConf
from PIL import Image

from dataloader.libero_dataset import create_jepa_dataset
from .common import CONFIG, TASKS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    cfg = OmegaConf.load(parser.parse_args().config)
    ds = create_jepa_dataset(cfg)
    h = cfg.common.action_chunk_size
    seen = set()
    try:
        if ds.task_names != TASKS or len(ds) != 225304 or len(ds.episodes) != 2500:
            raise ValueError("Unexpected task or episode index")
        for start, ((path, group), task, n) in zip(ds.episode_starts, ds.episodes):
            if task in seen:
                continue
            seen.add(task)
            with h5py.File(path) as f:
                g = f[group]
                for t in (0, n - 1):
                    sample = ds[int(start) + t]
                    if sample["task_id"].item() != task or sample["future_observation_mask"].item() != (
                        t + h < n
                    ):
                        raise ValueError(f"Bad task or future mask: {path} at {t}")
                    for prefix, offset in (("", t), ("future_", min(t + h, n - 1))):
                        np.testing.assert_array_equal(
                            sample[prefix + "state"], g["proprio/state"][offset : offset + 1]
                        )
                        images = []
                        for camera in cfg.dataset.camera_names:
                            buf = g[f"observation/{camera}/rgb"][offset]
                            with Image.open(io.BytesIO(buf.tobytes())) as image:
                                images.append(np.array(image.convert("RGB")).transpose(2, 0, 1))
                        np.testing.assert_array_equal(sample[prefix + "pixel_values"], np.stack(images))
                    for prefix, offset in (("", t), ("next_", t + h)):
                        actions = g["joint_action/vector"][offset : offset + h]
                        np.testing.assert_array_equal(
                            sample[prefix + "action_mask"], np.arange(h) < len(actions)
                        )
                        padded = np.pad(actions, ((0, h - len(actions)), (0, 0)))
                        np.testing.assert_array_equal(sample[prefix + "action_sequence"], padded)
        if len(seen) != len(TASKS):
            raise ValueError("Missing tasks")
        print(f"Loader passed for {len(seen)} tasks, {len(ds)} frames")
    finally:
        ds.close()


if __name__ == "__main__":
    main()
