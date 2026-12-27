"""Check every PNG and source label before publishing the training index."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import cv2
import h5py
import numpy as np
from omegaconf import OmegaConf

from utils.image_preprocess_roll_jepa import decode_rgb_png, resize_rgb
from utils.metaworld_camera import CAMERAS, ROTATE_180
from .common import CONFIG, RAW, ROOT, TASKS, check_episode, episodes, write_json


def check_file(job):
    raw, root, path, n, resolution, size = job
    cv2.setNumThreads(1)
    with h5py.File(root / path) as f, h5py.File(raw / path) as src:
        labels = check_episode(f, path, n)
        if any(not np.array_equal(a, b) for a, b in zip(labels, check_episode(src, path, n))):
            raise ValueError(f"Labels differ from the source: {path}")
        a = f.attrs
        if (
            a["img_format"] != "png"
            or a["png_color_order"] != "RGB"
            or tuple(a["image_hw"]) != size[::-1]
            or a["render_resolution"] != resolution
            or json.loads(a["camera_map"]) != CAMERAS
            or a["first_frame"] != "seeded_reset"
        ):
            raise ValueError(f"Unexpected image metadata: {path}")
        errors = {}
        for key, camera in CAMERAS.items():
            group = f[f"observation/{key}"]
            ds = group["rgb"]
            if (
                ds.shape != (n,)
                or h5py.check_vlen_dtype(ds.dtype) != np.dtype("uint8")
                or group.attrs["mujoco_camera"] != camera
                or group.attrs["rotation_deg"] != (180 if key in ROTATE_180 else 0)
            ):
                raise ValueError(f"Bad camera metadata for {key}: {path}")
            reference = src[f"observation/{key}/rgb"][:] if key in ("corner", "behind") else None
            differences = []
            for t, buf in enumerate(ds[:]):
                if buf[:8].tobytes() != b"\x89PNG\r\n\x1a\n":
                    raise ValueError(f"Bad PNG header: {path} {key} frame {t}")
                rgb = decode_rgb_png(buf)
                if rgb.shape != (*size[::-1], 3) or rgb.max() == rgb.min():
                    raise ValueError(f"Invalid frame: {path} {key} frame {t}")
                if reference is not None:
                    original = resize_rgb(cv2.imdecode(reference[t], cv2.IMREAD_COLOR), size)
                    differences.append(float(cv2.absdiff(original, rgb).mean()))
            if differences:
                errors[key] = (sum(differences), max(differences))
        return path, labels[:2], errors, a["render_backend"]


def publish(root, results):
    lengths = episodes()
    if len(results) != len(lengths) or set(lengths) != {r[0] for r in results}:
        raise ValueError("Incomplete MT50 conversion")
    backends = {r[3] for r in results}
    if len(backends) != 1:
        raise ValueError(f"Mixed rendering backends: {backends}")
    stats = {}
    for i, key in enumerate(("action", "proprio")):
        values = np.vstack([r[1][i] for r in results])
        stats[key] = dict(min=values.min(0).tolist(), max=values.max(0).tolist())
    if stats != json.loads((ROOT / "ada_stats.json").read_text())["metaworld"]:
        raise ValueError("Statistics differ from the reference")
    rows = []
    for path, n in lengths.items():
        name = path.split("/")[0]
        rows.append(
            dict(
                env_name=name,
                task_index=TASKS.index(name),
                hdf5_path=path,
                hdf5_group="/",
                length=n,
                success=True,
            )
        )
    frames = sum(lengths.values())
    report = dict(
        tasks=len(TASKS),
        episodes=len(rows),
        frames=frames,
        images=frames * len(CAMERAS),
        camera_map=CAMERAS,
        render_backend=backends.pop(),
        source_pixel_errors={},
    )
    for key in ("corner", "behind"):
        errors = [r[2][key] for r in results]
        report["source_pixel_errors"][key] = dict(
            mae=sum(x[0] for x in errors) / frames, max_frame_mae=max(x[1] for x in errors)
        )
    write_json(root / "verification.json", report)
    write_json(root / "ada_stats.json", {"metaworld": stats})
    write_json(root / "ada_index.json", {"episodes": rows})
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    root = Path(cfg.dataset.root)
    jobs = [
        (args.raw, root, p, n, cfg.inference.render_resolution, tuple(cfg.dataset.image_size))
        for p, n in episodes().items()
    ]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        results = []
        for result in pool.imap_unordered(check_file, jobs):
            results.append(result)
            if len(results) % 100 == 0:
                print(f"Verified {len(results)}/{len(jobs)} episodes", flush=True)
    publish(root, results)


if __name__ == "__main__":
    main()
