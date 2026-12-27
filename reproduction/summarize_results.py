"""Aggregate four complete LIBERO suite evaluations into the paper's 2,000-trial score."""

import argparse
import json
from pathlib import Path


SUITES = ("libero_goal", "libero_spatial", "libero_object", "libero_10")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="roll_jepa_40tasks")
    parser.add_argument("--epoch", type=int, default=44)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()

    log_root = args.repo / "log" / "rollout_roll_jepa" / args.run_name
    rows = {}
    wins = 0
    episodes = 0
    for suite in SUITES:
        path = log_root / suite / f"checkpoint_epoch_{args.epoch}" / "success_rates.json"
        result = json.loads(path.read_text(encoding="utf-8"))
        if not (
            result["complete"]
            and result["total_episodes"] == 500
            and result["total_skipped_episodes"] == 0
        ):
            raise SystemExit(f"Incomplete evaluation: {path}")
        wins += result["total_successes"]
        episodes += result["total_episodes"]
        rows[suite] = {
            "successes": result["total_successes"],
            "episodes": result["total_episodes"],
            "success_rate": result["success_rate"],
            "tasks": result["tasks"],
        }
        print(f"{suite}: {result['total_successes']}/500 ({result['success_rate']:.2%})")
    summary = {
        "run_name": args.run_name,
        "epoch": args.epoch,
        "successes": wins,
        "episodes": episodes,
        "success_rate": wins / episodes,
        "suites": rows,
    }
    output_dir = args.repo / "reproduction" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{args.run_name}_epoch{args.epoch}.json"
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Overall {wins}/{episodes} ({wins / episodes:.2%})")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
