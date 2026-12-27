"""Render each pre-action snapshot independently. Never step physics here."""

import argparse
import json
import multiprocessing as mp
import os
from importlib.metadata import version
from pathlib import Path

import cv2
import h5py
import metaworld
import mujoco
import numpy as np
from omegaconf import OmegaConf

from utils.image_preprocess_roll_jepa import encode_rgb_png
from utils.metaworld_camera import CAMERAS, ROTATE_180, render_rgb
from ..simulator import check_versions
from .common import CONFIG, STATES, check_episode, episodes
from .reconstruct import reset_episode


def restore(model, data, state, spec, sites, proprio):
    model.site_pos[:] = sites
    mujoco.mj_resetData(model, data)
    mujoco.mj_setState(model, data, state, spec)
    mujoco.mj_forward(model, data)
    distance = np.linalg.norm(data.body("rightclaw").xpos - data.body("leftclaw").xpos)
    pose = np.append(data.body("hand").xpos, np.clip(distance / 0.1, 0, 1))
    if not np.allclose(pose, proprio, atol=1e-6, rtol=0):
        raise ValueError(f"Restored pose mismatch: {pose} vs {proprio}")


def convert(cache, target, path, n, resolution, size):
    with h5py.File(cache, "r") as src:
        actions, proprio, rewards = check_episode(src, path, n)
        if src.attrs["mujoco"] != mujoco.__version__ or src.attrs["metaworld"] != version("metaworld"):
            raise ValueError(f"Simulator mismatch for {cache}")
        states = src["sim/state"][:]
        sites = src["sim/site_pos"][:]
        spec = int(src["sim/state"].attrs["spec"])
        body_pos = src["sim/body_pos"][:]
        attrs = dict(src.attrs)
    meta = dict(
        image_hw=size[::-1],
        img_format="png",
        png_color_order="RGB",
        render_resolution=resolution,
        first_frame="seeded_reset",
        cameras=np.array(list(CAMERAS), dtype="S"),
        camera_map=json.dumps(CAMERAS),
        render_backend=os.environ.get("MUJOCO_GL", "default"),
    )
    if target.exists():
        with h5py.File(target, "r") as f:
            if (
                all(np.array_equal(f.attrs[k], v) for k, v in {**meta, **attrs}.items())
                and all(
                    np.array_equal(a, b)
                    for a, b in zip(check_episode(f, path, n), (actions, proprio, rewards))
                )
                and all(len(f[f"observation/{k}/rgb"]) == n for k in CAMERAS)
            ):
                return
        raise ValueError(f"Incompatible output: {target}. Choose a new dataset.root")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    env = metaworld.ALL_V3_ENVIRONMENTS[attrs["task_name"]]()
    try:
        # Several V3 tasks move bodies after their last forward pass during reset.
        # Preserve the actual observation returned by reset for the initial frame.
        obs = reset_episode(env, attrs)
        initial = np.empty_like(states[0])
        mujoco.mj_getState(env.model, env.data, initial, spec)
        if not (
            np.allclose(obs[:4], proprio[0], rtol=0, atol=1e-6)
            and np.array_equal(initial, states[0])
            and np.array_equal(env.model.body_pos, body_pos)
        ):
            raise ValueError(f"Reset does not match {path}")
        with h5py.File(tmp, "w") as dst, mujoco.Renderer(env.model, resolution, resolution) as renderer:
            dst.attrs.update(attrs)
            dst.attrs.update(meta)
            dst["joint_action/vector"] = actions
            dst["proprio/state"] = proprio
            dst["reward"] = rewards
            views = {}
            for key, camera in CAMERAS.items():
                g = dst.create_group(f"observation/{key}")
                g.attrs.update(dict(mujoco_camera=camera, rotation_deg=180 if key in ROTATE_180 else 0))
                views[key] = g.create_dataset("rgb", shape=(n,), dtype=h5py.vlen_dtype(np.uint8))
            for t in range(n):
                if t > 0:
                    restore(env.model, env.data, states[t], spec, sites[t], proprio[t])
                for key, ds in views.items():
                    rgb = render_rgb(renderer, env.data, key, size)
                    ds[t] = encode_rgb_png(rgb)
        tmp.replace(target)
    finally:
        env.close()


def render_episode(job):
    states, output, path, n, resolution, size = job
    cv2.setNumThreads(1)
    convert(states / path, output / path, path, n, resolution, size)
    return path, n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--states", type=Path, default=STATES)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    check_versions()
    cfg = OmegaConf.load(args.config)
    if not set(cfg.dataset.camera_names).issubset(CAMERAS):
        parser.error(f"Select camera_names from {list(CAMERAS)}")
    output = Path(cfg.dataset.root)
    if output.resolve() == args.states.resolve():
        parser.error("Choose separate output and state directories")
    jobs = [
        (args.states, output, path, n, cfg.inference.render_resolution, tuple(cfg.dataset.image_size))
        for path, n in episodes().items()
    ]
    jobs.sort(key=lambda job: -job[3])
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for path, n in pool.imap_unordered(render_episode, jobs):
            print(path, n, flush=True)


if __name__ == "__main__":
    main()
