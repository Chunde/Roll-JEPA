"""Write machine-local LIBERO and Roll-JEPA configs for this WSL reproduction."""

import argparse
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default="/mnt/d/GitHub/Roll-JEPA")
    parser.add_argument("--data-root", default="/home/chunde/datasets/roll-jepa")
    args = parser.parse_args()
    repo = Path(args.repo_root)
    data = Path(args.data_root)
    libero = data / "LIBERO-master"
    data224 = data / "libero_dataset_hdf5_224"
    raw = data / "libero_dataset_original"

    libero_config_dir = data224 / "libero_config"
    libero_config_dir.mkdir(parents=True, exist_ok=True)
    root = libero / "libero" / "libero"
    libero_config = {
        "benchmark_root": str(root),
        "bddl_files": str(root / "bddl_files"),
        "init_states": str(root / "init_files"),
        "datasets": str(raw),
        "assets": str(root / "assets"),
    }
    (libero_config_dir / "config.yaml").write_text(
        yaml.safe_dump(libero_config, sort_keys=False), encoding="utf-8"
    )

    config = yaml.safe_load(
        (repo / "configs" / "libero_unfreeze30_roll_jepa.yaml").read_text(encoding="utf-8")
    )
    for suite in config["dataset"]["task_suites"]:
        config["dataset"]["dataset_dirs"][suite] = str(
            data224 / (suite + "_hdf5_224")
        )
    config["dataset"]["norm_stats_path"] = str(
        repo / "configs" / "libero_all_stats_proprio7.json"
    )
    destination = repo / "configs" / "roll_jepa_local.yaml"
    destination.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print("Wrote", libero_config_dir / "config.yaml")
    print("Wrote", destination)


if __name__ == "__main__":
    main()
