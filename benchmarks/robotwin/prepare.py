"""Index the actual HDF5 episodes. Only metadata and low-dimensional data are cached."""

import argparse
import json
import hashlib
from pathlib import Path

import h5py
import numpy as np
from omegaconf import OmegaConf
from tqdm import tqdm

from utils.robotwin_inputs import POSE_KEYS


REFERENCE_VECTORS = "6cb1aca42c3ed69ce71d4b2f634b7ade4622de7f061f81ac53a6fc0ac0bdf47a"
EXCLUDED = frozenset(Path(__file__).with_name("excluded.txt").read_text().splitlines())


def retained_frames(actions):
    # Keep both endpoints of each stationary run (LiLa-WAM margin = 1).
    still = np.max(np.abs(np.diff(actions.astype(np.float64), axis=0)), axis=1) < 1e-6
    keep = np.ones(len(actions), dtype=bool)
    keep[1:-1] = ~(still[:-1] & still[1:])
    return np.flatnonzero(keep)


def inventory(cfg):
    root = Path(cfg.dataset_dir)
    modes = {"both": ("clean", "randomized"), "clean": ("clean",), "randomized": ("randomized",)}
    tasks = sorted(
        d.name
        for d in root.iterdir()
        if d.is_dir() and not d.name.startswith(".") and any(d.glob("demo_*/data"))
    )
    files = []
    for task in tasks:
        for mode in modes[cfg.data_mode]:
            folder = root / task / ("demo_" + mode) / "data"
            split = sorted(folder.glob("*.hdf5"))
            if not split:
                raise FileNotFoundError(folder)
            files.extend(p for p in split if p.relative_to(root).as_posix() not in EXCLUDED)
    if not files:
        raise ValueError(f"No data under {root}")
    return tasks, files


def read_episode(path, cameras, already_cleaned):
    with h5py.File(path, "r") as f:
        actions = f["joint_action/vector"][:]
        n = len(actions)
        if n < 2 or actions.shape != (n, 14):
            raise ValueError(f"Bad action shape: {path} {actions.shape}")
        state = np.concatenate(
            [np.asarray(f["endpose"][k], dtype=np.float32).reshape(n, -1) for k in POSE_KEYS], axis=1
        )
        values = np.concatenate([actions.astype(np.float32), state], axis=1)
        if values.shape != (n, 30) or not np.isfinite(values).all():
            raise ValueError(f"Bad vector data: {path}")
        offsets = []
        for key in cameras:
            rgb = f["observation"][key]["rgb"]
            if rgb.shape[0] != n:
                raise ValueError(f"Camera length mismatch: {path} {key}")
            # Contiguous fixed-length byte strings permit direct reads without HDF5 metadata I/O.
            offset = rgb.id.get_offset()
            if (
                offset is not None
                and rgb.shape == (n,)
                and rgb.dtype.kind == "S"
                and not rgb.external
                and rgb.chunks is None
                and rgb.file.filename == str(path)
            ):
                offsets.append([offset, rgb.dtype.itemsize])
            else:
                offsets.append(None)
    frames = np.arange(n) if already_cleaned else retained_frames(actions)
    return values[frames], offsets, frames.astype(np.int32)


def prepare(cfg, already_cleaned=False):
    tasks, files = inventory(cfg)
    root = Path(cfg.dataset_dir)
    cameras = list(cfg.camera_names)
    index, vectors, stats = map(Path, (cfg.index_path, cfg.vectors_path, cfg.norm_stats_path))
    frame_ids = index.with_name("frames.i32")
    if len({p.resolve() for p in (index, vectors, stats, frame_ids)}) != 4:
        raise ValueError("Index, vectors and statistics need separate paths")
    for p in (index, vectors, stats):
        p.parent.mkdir(parents=True, exist_ok=True)
    episodes = []
    lo, hi = np.full(30, np.inf), np.full(30, -np.inf)
    counts, frames = {}, 0
    digest = hashlib.sha256()
    tmp = vectors.with_name(vectors.name + ".tmp")
    frame_tmp = frame_ids.with_suffix(".tmp")
    with tmp.open("wb") as out, frame_tmp.open("wb") as frame_out:
        for path in tqdm(files, mininterval=3):
            values, offsets, selected = read_episode(path, cameras, already_cleaned)
            digest.update(values.tobytes())
            selected.tofile(frame_out)
            values.tofile(out)
            lo, hi = np.minimum(lo, values.min(0)), np.maximum(hi, values.max(0))
            rel = path.relative_to(root)
            task, split = rel.parts[:2]
            counts[split] = counts.get(split, 0) + 1
            info = path.stat()
            episodes.append(
                [str(rel), tasks.index(task), len(values), info.st_size, info.st_mtime_ns, offsets]
            )
            frames += len(values)
    meta = dict(
        dataset_dir=str(root.resolve()),
        data_mode=cfg.data_mode,
        camera_names=cameras,
        valid_files=len(files),
        splits=counts,
        total_frames=frames,
        task_names=tasks,
    )
    meta["vector_sha256"] = digest.hexdigest()
    if cfg.get("verify_reference", True) and (
        len(tasks) != 50
        or len(files) != 26806
        or frames != 5005508
        or digest.hexdigest() != REFERENCE_VECTORS
    ):
        raise ValueError(
            f"Unexpected RoboTwin data: {meta}. Check the archive versions and --already-cleaned."
        )
    result = {"meta": meta}
    for name, sl in [("action", slice(14)), ("state", slice(14, 30))]:
        result[name] = {"min": lo[sl].tolist(), "max": hi[sl].tolist()}
    frame_tmp.replace(frame_ids)
    tmp.replace(vectors)
    stats.write_text(json.dumps({"robotwin2": result}, indent=2) + "\n")
    index.write_text(json.dumps({"meta": meta, "episodes": episodes}) + "\n")
    print(len(tasks), "tasks", len(files), "episodes", counts, frames, "frames")
    print("Direct image reads available in", sum(all(e[-1]) for e in episodes), "episodes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/robotwin_roll_jepa.yaml")
    parser.add_argument(
        "--already-cleaned",
        action="store_true",
        help="Use the previously cleaned data-500 files without trimming again",
    )
    args = parser.parse_args()
    prepare(OmegaConf.load(args.config).dataset, args.already_cleaned)
