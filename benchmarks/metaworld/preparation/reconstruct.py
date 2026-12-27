"""Replay once to recover pre-action states. Reject drift before rendering."""

import argparse
import multiprocessing as mp
from importlib.metadata import version
from pathlib import Path

import h5py
import metaworld
import mujoco
import numpy as np

from ..simulator import check_versions, configure_env
from .common import RAW, STATES, check_episode, episodes, write_json

SPEC = mujoco.mjtState.mjSTATE_INTEGRATION


def reset_episode(env, attrs):
    configure_env(env)
    np.random.set_state(("MT19937", attrs["reset_rng_mt"], int(attrs["reset_rng_pos"]), 0, 0.0))
    return env.reset(seed=int(attrs["episode_seed"]))[0]


def reconstruct(job):
    raw, output, path, length = job
    target = output / path
    target.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(raw / path) as src:
        actions, proprio, rewards = check_episode(src, path, length)
        attrs = dict(src.attrs)
    if target.exists():
        with h5py.File(target) as f:
            saved = check_episode(f, path, length)
            if (
                all(np.array_equal(a, b) for a, b in zip(saved, (actions, proprio, rewards)))
                and all(
                    np.array_equal(attrs[k], f.attrs[k])
                    for k in ("episode_seed", "reset_rng_mt", "reset_rng_pos")
                )
                and len(f["sim/state"]) == length
                and f.attrs["mujoco"] == mujoco.__version__
                and f.attrs["metaworld"] == version("metaworld")
            ):
                return path, float(f.attrs["max_proprio_error"]), float(f.attrs["max_reward_error"])
            raise ValueError(f"Incompatible state cache: {target}")
    env = metaworld.ALL_V3_ENVIRONMENTS[attrs["task_name"]]()
    try:
        obs = reset_episode(env, attrs)
        model = env.model
        states = np.empty((length, mujoco.mj_stateSize(model, SPEC)))
        # MetaWorld also randomizes fixed bodies and target sites in MjModel.
        body_pos = model.body_pos.copy()
        site_pos = np.empty((length, *model.site_pos.shape))
        observed = np.empty((length, 4))
        returned = np.empty(length)
        success = False
        for t, action in enumerate(actions):
            if not np.array_equal(body_pos, model.body_pos):
                raise ValueError(f"Body positions changed at {path} step {t}")
            site_pos[t] = model.site_pos
            mujoco.mj_getState(model, env.data, states[t], SPEC)
            observed[t] = obs[:4]
            obs, returned[t], _, _, info = env.step(action.copy())
            success |= bool(info["success"])
        pose_error = float(np.abs(observed - proprio).max())
        reward_error = float(np.abs(returned - rewards).max())
        if not (success and pose_error <= 1e-6 and reward_error <= 1e-5 and np.isfinite(states).all()):
            raise ValueError(f"{path}: replay success={success}, {pose_error=}, {reward_error=}")
        tmp = target.with_suffix(".tmp")
        with h5py.File(tmp, "w") as f:
            for key in ("cameras", "img_format", "image_hw"):
                attrs.pop(key, None)
            f.attrs.update(attrs)
            f.attrs.update(
                dict(
                    mujoco=mujoco.__version__,
                    metaworld=version("metaworld"),
                    max_proprio_error=pose_error,
                    max_reward_error=reward_error,
                    state_source="reconstructed_pre_action",
                )
            )
            f["joint_action/vector"] = actions
            f["proprio/state"] = proprio
            f["reward"] = rewards
            f["sim/state"] = states
            f["sim/state"].attrs["spec"] = int(SPEC)
            f["sim/body_pos"] = body_pos
            f.create_dataset("sim/site_pos", data=site_pos, compression="lzf")
        tmp.replace(target)
        return path, pose_error, reward_error
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--states", type=Path, default=STATES)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    check_versions()
    jobs = [(args.raw, args.states, p, n) for p, n in episodes().items()]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        results = []
        for result in pool.imap_unordered(reconstruct, jobs):
            results.append(result)
            if len(results) % 50 == 0:
                print(f"Validated {len(results)}/{len(jobs)}", flush=True)
    report = dict(
        episodes=len(results),
        frames=sum(j[-1] for j in jobs),
        max_proprio_error=max(r[1] for r in results),
        max_reward_error=max(r[2] for r in results),
    )
    write_json(args.states / "replay.json", report)
    print(report)


if __name__ == "__main__":
    main()
