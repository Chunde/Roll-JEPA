"""Fetch the pinned LiLa-WAM archives and extract only the HDF5 demonstrations."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from urllib.parse import urlencode

from omegaconf import OmegaConf

URL = "https://www.modelscope.cn/api/v1/datasets/yangfan97/LiLa-WAM_RoboTwin2.0_50_task/repo"


def verify(archive, entry):
    digest = hashlib.sha256()
    with archive.open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            digest.update(block)
    if archive.stat().st_size != entry["Size"] or digest.hexdigest() != entry["Sha256"]:
        raise ValueError(f"Archive size or SHA-256 mismatch for {archive}")


def fetch(directory, entry):
    name = entry["Path"]
    if not re.fullmatch(r"[a-z0-9_]+\.zip", name):
        raise ValueError(f"Invalid archive name {name}")
    archive = directory / name
    if archive.exists():
        verify(archive, entry)
        return archive
    temp = archive.with_suffix(".zip.part")
    query = urlencode(dict(Revision=entry["Revision"], FilePath=name))
    if not temp.exists() or temp.stat().st_size < entry["Size"]:
        subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--retry",
                "4",
                "--connect-timeout",
                "30",
                "--continue-at",
                "-",
                "--output",
                str(temp),
                f"{URL}?{query}",
            ],
            check=True,
        )
    verify(temp, entry)
    temp.replace(archive)
    return archive


def extract(archive, root):
    # Publish whole task folders atomically so a retry cannot mix local and
    # downloaded episodes. Existing folders require a matching completion marker.
    task = archive.stem
    tmp = root / ("." + task + ".partial")
    with zipfile.ZipFile(archive) as source:
        names = set()
        for item in source.infolist():
            if not item.filename.endswith(".hdf5"):
                continue
            if item.filename in names or not re.fullmatch(
                re.escape(task) + r"/demo_(clean|randomized)/data/episode[0-9]+\.hdf5", item.filename
            ):
                raise ValueError(f"Unexpected archive member {item.filename}")
            names.add(item.filename)
            path = tmp / item.filename.split("/", 1)[1]
            path.parent.mkdir(parents=True, exist_ok=True)
            with source.open(item) as src, path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    if not names:
        raise ValueError(f"Missing HDF5 episodes in {archive}")
    return tmp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/robotwin_roll_jepa.yaml")
    parser.add_argument("--archives", type=Path, default=Path("data/robotwin_archives"))
    parser.add_argument("--tasks", nargs="+", help="Download a subset for inspection")
    args = parser.parse_args()
    root = Path(OmegaConf.load(args.config).dataset.dataset_dir)
    root.mkdir(parents=True, exist_ok=True)
    args.archives.mkdir(parents=True, exist_ok=True)
    entries = json.loads(Path(__file__).with_name("archives.json").read_text())
    if args.tasks and not set(args.tasks) <= {Path(e["Path"]).stem for e in entries}:
        parser.error("Unknown task name")
    for entry in entries:
        task = Path(entry["Path"]).stem
        if args.tasks and task not in args.tasks:
            continue
        target = root / task
        if target.exists():
            marker = target / ".archive_sha256"
            if marker.is_file() and marker.read_text() == entry["Sha256"]:
                continue
            raise FileExistsError(
                f"{target} already exists. Use a fresh root or run preparation directly."
            )
        archive = fetch(args.archives, entry)
        tmp = extract(archive, root)
        (tmp / ".archive_sha256").write_text(entry["Sha256"])
        tmp.rename(target)
        print(f"Verified and extracted {task}", flush=True)


if __name__ == "__main__":
    main()
