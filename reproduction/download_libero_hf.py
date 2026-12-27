"""Fetch the official LIBERO raw demonstrations from the authors' linked mirror.

The LIBERO README (bundled by Roll-JEPA) links yifengzhu-hf/LIBERO-datasets
on Hugging Face. hf_hub_download verifies each LFS file and resumes partials.
"""

from pathlib import Path

from huggingface_hub import snapshot_download


REPO = "yifengzhu-hf/LIBERO-datasets"
SUITES = ("libero_10", "libero_goal", "libero_object", "libero_spatial")


def main():
    raw_dir = Path("/home/chunde/datasets/roll-jepa/libero_dataset_original")
    raw_dir.mkdir(parents=True, exist_ok=True)
    for suite in SUITES:
        directory = raw_dir / suite
        directory.mkdir(parents=True, exist_ok=True)

    result = snapshot_download(
        REPO,
        repo_type="dataset",
        revision="main",
        local_dir=str(raw_dir),
        allow_patterns=[f"{suite}/*.hdf5" for suite in SUITES],
        max_workers=8,
    )
    found = {}
    for suite in SUITES:
        paths = sorted((raw_dir / suite).glob("*_demo.hdf5"))
        found[suite] = len(paths)
        if len(paths) != 10:
            raise SystemExit(f"Expected 10 files in {suite}, found {len(paths)}")
    print("Downloaded", result, found)


if __name__ == "__main__":
    main()
