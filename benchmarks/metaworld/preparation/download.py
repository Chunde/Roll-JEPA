"""Fetch the 50 pinned AdaPolicy archives and extract only expected HDF5 files."""

import argparse
import filecmp
import hashlib
import shutil
import subprocess
import tarfile
from pathlib import Path
from urllib.parse import urlencode

from .common import ARCHIVES, RAW, episodes

URL = "https://www.modelscope.cn/api/v1/datasets/yangfan97/AdaPolicy-MetaWorld-Data-HDF5/repo"


def verify(path, entry):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if path.stat().st_size != entry["Size"] or digest.hexdigest() != entry["Sha256"].lower():
        raise ValueError(f"Size or SHA-256 mismatch: {path}")


def fetch(directory, entry):
    name = entry["Path"]
    if Path(name).name != name or not name.endswith("-v3.tar.gz"):
        raise ValueError(f"Invalid archive name: {name}")
    path = directory / name
    if path.exists():
        verify(path, entry)
        return path
    partial = directory / (name + ".part")
    query = urlencode(dict(Revision=entry["Revision"], FilePath=name))
    if not partial.exists() or partial.stat().st_size < entry["Size"]:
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
                str(partial),
                f"{URL}?{query}",
            ],
            check=True,
        )
    verify(partial, entry)
    partial.replace(path)
    return path


def extract(archive, raw, expected):
    pending = set(expected)
    with tarfile.open(archive, "r|gz") as tar:
        for item in tar:
            if not item.name.endswith(".hdf5"):
                continue
            if not item.isfile() or item.name not in pending:
                raise ValueError(f"Unexpected or duplicate entry: {item.name}")
            pending.remove(item.name)
            dest = raw / item.name
            dest.parent.mkdir(exist_ok=True, parents=True)
            temp = dest.with_suffix(".tmp")
            with tar.extractfile(item) as src, temp.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            if dest.exists():
                if not filecmp.cmp(temp, dest, shallow=False):
                    temp.unlink()
                    raise ValueError(f"Conflicting local file: {dest}. Use a fresh --raw directory.")
                temp.unlink()
            else:
                temp.replace(dest)
    if pending:
        raise ValueError(f"Missing {len(pending)} episodes in {archive}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=Path("data/ada_archives"))
    parser.add_argument("--raw", type=Path, default=RAW)
    args = parser.parse_args()
    args.archives.mkdir(exist_ok=True, parents=True)
    paths = episodes()
    for i, entry in enumerate(ARCHIVES, 1):
        archive = fetch(args.archives, entry)
        prefix = archive.name.removesuffix(".tar.gz") + "/"
        extract(archive, args.raw, [p for p in paths if p.startswith(prefix)])
        print(f"{i}/50 verified and extracted {archive.name}", flush=True)


if __name__ == "__main__":
    main()
