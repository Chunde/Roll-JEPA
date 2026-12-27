"""Check a RoboTwin evaluation environment before starting a long run."""

import argparse
import importlib.metadata as metadata
import os
import subprocess
import sys
from pathlib import Path

import torch
import yaml

SIMULATOR = "5fafb0efb7bab9678796642b05a8939ca1068a47"
CUROBO = "ebb71702f3f70e767f40fd8e050674af0288abe8"


def revision(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.environ.get("ROBOTWIN_ROOT"))
    args = parser.parse_args()
    if not args.root:
        parser.error("Set ROBOTWIN_ROOT or pass --root")
    root = args.root.resolve()
    if revision(root) != SIMULATOR or revision(root / "envs/curobo") != CUROBO:
        raise RuntimeError("Simulator or cuRobo checkout differs from ENVIRONMENT.md")
    for package, want in {
        "sapien": "3.0.0b1",
        "gymnasium": "0.29.1",
        "numpy": "1.26.4",
        "torch": "2.4.1",
        "torchvision": "0.19.1",
        "mplib": "0.2.1",
        "pytorch3d": "0.7.8",
    }.items():
        actual = metadata.version(package)
        if actual.split("+")[0] != want:
            raise RuntimeError(f"Expected {package} {want}, found {actual}")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required for the reference simulator")
    os.chdir(root)
    sys.path.insert(0, str(root))
    from curobo.wrap.reacher.motion_gen import MotionGen
    from pytorch3d import _C
    from envs.robot.planner import CuroboPlanner
    from script.test_render import Sapien_TEST

    print(
        "Loaded", MotionGen.__name__, CuroboPlanner.__name__, _C.__name__, torch.cuda.get_device_name()
    )
    for asset in ["objects", "background_texture", "embodiments/aloha-agilex"]:
        if not Path("assets", asset).is_dir():
            raise FileNotFoundError(asset)
    for side in ("left", "right"):
        cfg = Path(f"assets/embodiments/aloha-agilex/curobo_{side}.yml")
        urdf = yaml.safe_load(cfg.read_text())["robot_cfg"]["kinematics"]["urdf_path"]
        if not Path(urdf).is_file():
            raise FileNotFoundError(
                f"Run script/update_embodiment_config_path.py in RoboTwin for {urdf}"
            )
    try:
        Sapien_TEST()
    except SystemExit as error:
        raise RuntimeError("SAPIEN render check failed. Check Vulkan and NVIDIA drivers.") from error
    print("RoboTwin environment check passed")


if __name__ == "__main__":
    main()
