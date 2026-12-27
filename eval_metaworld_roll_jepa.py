"""Evaluate one MT50 checkpoint in parallel, with deterministic per-episode seeds."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf

from benchmarks.metaworld.preparation.common import CONFIG, ROOT, TASKS, write_json
from benchmarks.metaworld.simulator import check_versions, configure_env
from models.policy import create_jepa_model
from utils.metaworld_camera import render_rgb
from utils.training import validate_proprio_mode

# Import after torchvision/Triton to avoid LLVM conflicts with OSMesa.
import metaworld
import mujoco


def init_worker(checkpoint, config, horizon, device):
    global cfg, model
    torch.set_num_threads(1)
    cv2.setNumThreads(0)
    cfg = OmegaConf.load(config)
    cfg.model.vision_encoder.pretrained = False
    cfg.inference.action_execution_horizon = horizon
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    validate_proprio_mode(cfg, ckpt)
    if list(ckpt["task_names"]) != TASKS:
        raise ValueError("Checkpoint task order differs from the MT50 manifest")
    # The verified dataset has identical bounds. Evaluation needs no training images.
    model = create_jepa_model(cfg, TASKS, ROOT / "ada_stats.json")
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()


@torch.inference_mode()
def rollout(job):
    task, trial, base_seed = job
    seed = base_seed + 50 * task + trial
    random.seed(seed)
    np.random.seed(seed)
    env = metaworld.ALL_V3_ENVIRONMENTS[TASKS[task]]()
    try:
        configure_env(env)
        device = model.action_min.device
        task_id = torch.tensor([task], device=device)
        size = cfg.inference.render_resolution
        horizon = cfg.inference.action_execution_horizon
        with mujoco.Renderer(env.model, size, size) as renderer:
            np.random.seed(seed)
            obs, _ = env.reset(seed=seed)
            initial = hashlib.sha256(obs.tobytes()).hexdigest()
            for t in range(env.max_path_length):
                if t % horizon == 0:
                    views = [
                        render_rgb(renderer, env.data, key, cfg.dataset.image_size)
                        for key in cfg.dataset.camera_names
                    ]
                    pixels = torch.from_numpy(np.stack(views)).permute(0, 3, 1, 2)[None].to(device)
                    state = torch.as_tensor(obs[:4], dtype=torch.float32, device=device)[None, None]
                    pred = model.predict_action(model.encode(pixels), state, task_id)
                    actions = model.denormalize_action(pred)[0].cpu().numpy()
                obs, _, done, truncated, info = env.step(actions[t % horizon].copy())
                success = bool(info["success"])
                if success or done or truncated:
                    break
        return dict(
            task=TASKS[task], trial=trial, seed=seed, initial=initial, success=success, steps=t + 1
        )
    finally:
        env.close()


def summarize(records, trials):
    tiers = json.loads((ROOT / "tiers.json").read_text())
    per_task = {}
    for name in sorted({r["task"] for r in records}):
        results = [r["success"] for r in records if r["task"] == name]
        if len(results) != trials:
            raise ValueError(f"Incomplete evaluation for {name}")
        per_task[name] = 100 * sum(results) / trials
    by_tier = {}
    for tier in dict.fromkeys(tiers.values()):
        scores = [v for k, v in per_task.items() if tiers[k] == tier]
        if scores:
            by_tier[tier] = sum(scores) / len(scores)
    return dict(
        episodes=len(records),
        successes=sum(r["success"] for r in records),
        by_task_pct=sum(per_task.values()) / len(per_task),
        by_tier_pct=sum(by_tier.values()) / len(by_tier),
        tiers_pct=by_tier,
        tasks_pct=per_task,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    check_versions()
    cfg = OmegaConf.load(args.config)
    horizon = args.horizon if args.horizon is not None else cfg.inference.action_execution_horizon
    if not 1 <= horizon <= cfg.common.action_chunk_size:
        parser.error("Horizon must be within the action chunk")
    if args.workers < 1 or not 1 <= args.trials <= 50:
        parser.error("Use positive workers and 1 to 50 trials per task")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("No CUDA device available. Use --device cpu for CPU evaluation.")
    tasks = [TASKS.index(args.task)] if args.task else list(range(len(TASKS)))
    out = args.output or args.checkpoint.parent / "eval" / f"{args.checkpoint.stem}_h{horizon}"
    out.mkdir(parents=True, exist_ok=True)
    with args.checkpoint.open("rb") as file:
        digest = hashlib.sha256()
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    protocol = dict(
        checkpoint_sha256=digest.hexdigest(),
        config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
        seed=args.seed,
        trials=args.trials,
        task=args.task,
        horizon=horizon,
        device=args.device,
        backend=os.getenv("MUJOCO_GL", "default"),
    )
    manifest = out / "protocol.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != protocol:
            parser.error("Evaluation settings changed. Choose a fresh --output directory.")
    elif any(out.iterdir()):
        parser.error("Expected an empty output directory or a matching protocol.json")
    else:
        write_json(manifest, protocol)
    records, pending = [], {}
    for trial in range(args.trials):
        for task in tasks:
            path = out / f"{task:02}_{trial:02}.json"
            if path.exists():
                row = json.loads(path.read_text())
                if (row["task"], row["trial"], row["seed"]) != (
                    TASKS[task],
                    trial,
                    args.seed + 50 * task + trial,
                ):
                    raise ValueError(f"Invalid cached result {path}")
                records.append(row)
            else:
                pending[(task, trial, args.seed)] = path
    if pending:
        with ProcessPoolExecutor(
            max_workers=min(len(pending), args.workers),
            mp_context=mp.get_context("spawn"),
            initializer=init_worker,
            initargs=(args.checkpoint, args.config, horizon, args.device),
        ) as pool:
            for job, row in zip(pending, pool.map(rollout, pending)):
                write_json(pending[job], row)
                records.append(row)
                if len(records) % 50 == 0:
                    print(f"H{horizon} completed {len(records)}/{len(tasks) * args.trials}", flush=True)
    report = summarize(records, args.trials)
    write_json(out / "summary.json", report)
    print(
        f"{out}  {report['successes']}/{report['episodes']}  "
        f"by task {report['by_task_pct']:.2f}%  by tier {report['by_tier_pct']:.2f}%"
    )


if __name__ == "__main__":
    main()
