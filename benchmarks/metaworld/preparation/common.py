"""Shared MT50 manifest and validation."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = sorted(json.loads((ROOT / "archives.json").read_text()), key=lambda x: x["Path"])
TASKS = [a["Path"].removesuffix(".tar.gz") for a in ARCHIVES]
RAW = Path("data/ada_raw")
STATES = Path("data/mt50_states")
CONFIG = Path("configs/mt50_roll_jepa_chunk8.yaml")


def episodes():
    lengths = {}
    for name, archive in zip(TASKS, ARCHIVES):
        if len(archive["lengths"]) != 50 or Path(name).name != name or not name.endswith("-v3"):
            raise ValueError(f"Invalid MT50 task: {name}")
        for i, length in enumerate(archive["lengths"]):
            lengths[f"{name}/demo_clean/data/{name}_ep_{i:04d}.hdf5"] = length
    if len(TASKS) != 50 or len(lengths) != 2500 or sum(lengths.values()) != 225304:
        raise ValueError("MT50 manifest mismatch")
    return lengths


def check_episode(f, path, length):
    if (
        f.attrs["task_name"] != path.split("/")[0]
        or not f.attrs["success"]
        or f.attrs["num_steps"] != length
    ):
        raise ValueError(f"Bad episode metadata: {path}")
    arrays = []
    for key, shape in (
        ("joint_action/vector", (length, 4)),
        ("proprio/state", (length, 4)),
        ("reward", (length,)),
    ):
        arr = f[key][:]
        if arr.shape != shape or arr.dtype != np.float32 or not np.isfinite(arr).all():
            raise ValueError(f"Invalid {key} in {path}")
        arrays.append(arr)
    return arrays


def write_json(path, value):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)
