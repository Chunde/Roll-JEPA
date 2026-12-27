"""Use the shared trainer with MT50 defaults and synchronous checkpoint evaluation."""

import os
import subprocess
import sys

import torch

from train_roll_jepa import main
from .preparation.common import CONFIG
from .simulator import check_versions


def evaluate(checkpoint, config):
    torch.cuda.empty_cache()
    workers = os.environ.get("EVAL_WORKERS", "6")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    subprocess.run(
        [
            sys.executable,
            "-u",
            "eval_metaworld_roll_jepa.py",
            str(checkpoint),
            "--config",
            str(config),
            "--workers",
            workers,
            "--device",
            device,
        ],
        check=True,
    )


if __name__ == "__main__":
    check_versions()
    main(default_config=str(CONFIG), on_checkpoint=evaluate)
