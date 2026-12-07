"""Reproduce the frozen final controller's score without training or tuning."""

import argparse
import json
from pathlib import Path

from team_hvac.rl.score_candidates import score

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev_fast", "val_fast", "val_full", "holdout"))
    parser.add_argument("--scenario", default="building_train_7/denver_5")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    splits = json.loads((ROOT / "day3/input/splits.json").read_text(encoding="utf-8"))
    config = json.loads((ROOT / "team_hvac/final/config.json").read_text(encoding="utf-8"))
    scenarios = splits[args.split] if args.split else [args.scenario]
    steps = args.steps or (8640 if args.split in ("val_full", "holdout") else 384)
    if steps < 1 or args.workers < 1:
        parser.error("steps and workers must be positive")
    result = score(scenarios, steps, seed=config["seed"], workers=args.workers, kind="e2a",
                   actor_path=ROOT / "team_hvac/final/actor_numpy.json", vav_scale=config["scale"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
