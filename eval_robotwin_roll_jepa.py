"""Evaluate task-ID policies against an external RoboTwin 2.0 checkout."""

import argparse
import hashlib
import importlib
import json
import logging
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import yaml

from benchmarks.robotwin.cameras import install_camera_speedup
from benchmarks.robotwin.policy import RobotWinInference

LIMITS = Path(__file__).resolve().parent / "benchmarks/robotwin/step_limits.yaml"


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text())


def task_options(name, scene):
    config = Path("task_config")
    args = read_yaml(config / (scene + ".yml"))
    if args["embodiment"] != ["aloha-agilex"] or args["camera"]["head_camera_type"] != "D435":
        raise ValueError("Expected the ALOHA-AgileX robot and D435 head camera")
    robot = read_yaml(config / "_embodiment_config.yml")["aloha-agilex"]["file_path"]
    camera = read_yaml(config / "_camera_config.yml")["D435"]
    args.update(
        task_name=name,
        task_config=scene,
        ckpt_setting="roll_jepa",
        policy_name="test_policy",
        eval_mode=True,
        eval_video_log=False,
        render_freq=0,
        head_camera_h=camera["h"],
        head_camera_w=camera["w"],
        dual_arm_embodied=True,
    )
    for side in ("left", "right"):
        args[side + "_robot_file"] = robot
        args[side + "_embodiment_config"] = read_yaml(Path(robot) / "config.yml")
    return args


def initialize(root, checkpoint, device):
    global model
    os.chdir(root)
    sys.path.insert(0, str(root))
    from script.test_render import Sapien_TEST

    try:
        Sapien_TEST()
    except SystemExit as error:
        raise RuntimeError("SAPIEN render check failed") from error
    logging.getLogger("curobo").setLevel(logging.WARNING)
    model = RobotWinInference(checkpoint, device=device)
    if list(model.config.dataset.camera_names) != ["head_camera"]:
        raise ValueError("The published policy expects only head_camera")
    install_camera_speedup(["head_camera"])


def evaluate_task(job):
    from envs.utils.create_actor import UnStableError
    from description.utils.generate_episode_instructions import generate_episode_descriptions

    name, scene, seed, trials, limit, out = job
    args = task_options(name, scene)
    env = getattr(importlib.import_module("envs." + name), name)()
    env.suc = env.test_num = 0
    model.set_task(name)
    candidate = 100000 * (1 + seed)
    episodes = []
    rejected = []
    # Filter candidate seeds using the simulator expert, then reset the same
    # scene for the policy. A policy failure always counts toward the denominator.
    while len(episodes) < trials:
        if candidate - (episodes[-1]["seed"] + 1 if episodes else 100000 * (1 + seed)) >= 1000:
            raise RuntimeError(
                f"Expert rejected 1000 consecutive scenes for {name}. Check the simulator."
            )
        current = candidate
        candidate += 1
        setup = dict(now_ep_num=len(episodes), seed=current, is_test=True, **args)
        try:
            env.setup_demo(**setup)
            env.step_lim = limit
            info = env.play_once()
        except Exception as error:
            # Only the expert may reject a scene. Propagate installation and
            # runtime errors instead of silently skipping broken simulators.
            if not isinstance(error, (UnStableError, np.linalg.LinAlgError)) and str(error) not in {
                "target_pose cannot be None for move action.",
                "'NoneType' object is not subscriptable",
                "list index out of range",
            }:
                raise
            rejected.append(dict(seed=current, reason=str(error)))
            continue
        finally:
            env.close_env()
        if not (env.plan_success and env.check_success()):
            rejected.append(dict(seed=current, reason="expert failed"))
            continue
        env.setup_demo(**setup)
        try:
            env.step_lim = limit
            descriptions = generate_episode_descriptions(name, [info["info"]], trials)
            env.set_instruction(instruction=np.random.choice(descriptions[0]["unseen"]))
            model.reset()
            while env.take_action_cnt < limit:
                # Random lighting depends on the per-step render calls.
                refresh = not model.queue or env.crazy_random_light or args["data_type"]["pointcloud"]
                obs = env.get_obs() if refresh else None
                env.take_action(model.step(obs), action_type="qpos")
                if env.eval_success:
                    break
            success = bool(env.eval_success)
            episodes.append(dict(seed=current, success=success, steps=int(env.take_action_cnt)))
            env.suc += int(success)
        finally:
            env.close_env(clear_cache=(len(episodes) + 1) % args["clear_cache_freq"] == 0)
        env.test_num += 1
        print(f"{scene} {name} {len(episodes)}/{trials} seed={current} success={success}", flush=True)
    write_json(out / (name + ".json"), dict(task=name, episodes=episodes, rejected=rejected))
    return name


def summarize(out, tasks, trials):
    wins = {}
    for name in tasks:
        result = json.loads((out / (name + ".json")).read_text())
        episodes = result["episodes"]
        if (
            result["task"] != name
            or len(episodes) != trials
            or len({e["seed"] for e in episodes}) != trials
        ):
            raise ValueError(f"Invalid cached evaluation for {name}")
        wins[name] = sum(e["success"] for e in episodes)
    count = len(tasks) * trials
    return dict(
        successes=sum(wins.values()),
        episodes=count,
        success_pct=100 * sum(wins.values()) / count,
        task_successes=wins,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--root", type=Path, default=os.environ.get("ROBOTWIN_ROOT"))
    parser.add_argument("--scene", choices=["demo_clean", "demo_randomized"], default="demo_clean")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limits", choices=["release", "simulator"], default="release")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.root or not (args.root / "envs/_base_task.py").is_file():
        parser.error("Set ROBOTWIN_ROOT or --root to the RoboTwin 2.0 checkout")
    if min(args.workers, args.trials) < 1 or args.seed < 0:
        parser.error("Use positive trials and workers and a nonnegative seed")
    root, checkpoint = args.root.resolve(), args.checkpoint.resolve()
    limits = read_yaml(LIMITS if args.limits == "release" else root / "task_config/_eval_step_limit.yml")
    tasks = args.tasks or sorted(read_yaml(LIMITS))
    if not tasks or len(tasks) != len(set(tasks)) or not set(tasks) <= set(read_yaml(LIMITS)):
        parser.error("Specify unique RoboTwin task names")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("RoboTwin requires a working CUDA environment")
    out = (args.output or checkpoint.parent / "eval" / checkpoint.stem / args.scene).resolve()
    out.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with checkpoint.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    protocol = dict(
        checkpoint_sha256=digest.hexdigest(),
        scene=args.scene,
        seed=args.seed,
        trials=args.trials,
        tasks=tasks,
        limits=limits,
        device=args.device,
        scene_config=read_yaml(root / "task_config" / (args.scene + ".yml")),
    )
    manifest = out / "protocol.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != protocol:
            parser.error("Evaluation settings changed. Use a new --output directory.")
    elif any(out.iterdir()):
        parser.error("Choose an empty directory")
    else:
        write_json(manifest, protocol)
    pending = [
        (t, args.scene, args.seed, args.trials, limits[t], out)
        for t in tasks
        if not (out / (t + ".json")).exists()
    ]
    if pending:
        with ProcessPoolExecutor(
            max_workers=min(args.workers, len(pending)),
            mp_context=mp.get_context("spawn"),
            initializer=initialize,
            initargs=(root, checkpoint, args.device),
        ) as pool:
            list(pool.map(evaluate_task, pending))
    report = summarize(out, tasks, args.trials)
    write_json(out / "summary.json", report)
    print(
        f"{args.scene} {report['successes']}/{report['episodes']} ({report['success_pct']:.2f}%) {out}"
    )


if __name__ == "__main__":
    main()
