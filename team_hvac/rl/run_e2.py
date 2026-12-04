"""Train VAV residual PPO and score PID or exported checkpoints on the team splits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .numpy_actor import NumpyInferenceActor, export_numpy_actor
from .ppo_trainer import PPOConfig, open_scenarios, train
from .run_day5 import write_json

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "day3/input/splits.json"


def build_pid(metadata, action_spec, *, params, policy="heating_cap"):
    from team_hvac.controllers.day4_pid import ShutdownWithHeatingCapPID
    from team_hvac.controllers.rule_pid import Precondition60PID

    if policy == "precondition60":
        controller = Precondition60PID(metadata, action_spec)
    elif policy == "heating_cap":
        controller = ShutdownWithHeatingCapPID(
            metadata, action_spec, metadata["occupancy_normalization_constant"]
        )
    else:
        raise ValueError(f"Unknown PID policy: {policy}")
    for key, value in params.items():
        if not hasattr(controller, key) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Invalid PID parameter {key}: {value}")
        setattr(controller, key, value)
    return controller


def score_one(scenario, steps, seed, policy, params, actor_paths, scale, *, include_baseline=True):
    scores = {}
    factory = partial(build_pid, policy=policy, params=params)
    paths = [("pid_only", None), *actor_paths] if include_baseline else actor_paths
    for update, path in paths:
        actor = NumpyInferenceActor.load(path) if path else None
        with open_scenarios((scenario,), scale if actor else 0.0, factory) as envs:
            env = envs[scenario]
            obs, _ = env.reset(seed=seed)
            zero = np.zeros(env.action_space.shape, dtype=np.float32)
            total = 0.0
            for step in range(1, steps + 1):
                obs, reward, terminated, truncated, _ = env.step(actor(obs) if actor else zero)
                if not math.isfinite(reward) or ((terminated or truncated) and step < steps):
                    raise ValueError(f"{scenario}/{update}: invalid rollout at step {step}")
                total += float(reward)
        scores[update] = abs(total / steps)
    print(f"{scenario}: {scores}", flush=True)
    return scenario, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid-policy", choices=("heating_cap", "precondition60"))
    parser.add_argument("--pid-params", type=Path, help="PID parameter JSON, optionally under best_params")
    parser.add_argument("--output", type=Path, required=True, help="New directory for checkpoints and results")
    parser.add_argument("--seed", type=int, default=42)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--updates", type=int, default=120)
    training.add_argument("--rollout-steps", type=int, default=64)
    training.add_argument("--checkpoint-every", type=int, default=25)
    training.add_argument("--reduction", choices=("sum", "mean"), default="sum")
    training.add_argument("--delta-scale", type=float, choices=(0.2, 0.4), default=0.2)
    scoring = commands.add_parser("score")
    scoring.add_argument("--split", choices=("dev_fast", "val_fast", "val_full"), default="val_fast")
    scoring.add_argument("--steps", type=int)
    scoring.add_argument("--workers", type=int, default=4)
    scoring.add_argument("--only", nargs="+", help="Score selected scenarios from the split")
    scoring.add_argument("--checkpoints", type=Path, help="Training output directory; omit to score PID alone")
    args = parser.parse_args()

    splits = json.loads(SPLITS.read_text(encoding="utf-8"))
    output = args.output.resolve()
    params = json.loads(args.pid_params.read_text(encoding="utf-8")) if args.pid_params else {}
    params = params.get("best_params", params)
    policy = args.pid_policy or "heating_cap"
    torch.set_num_threads(1)

    if args.command == "train":
        if min(args.updates, args.rollout_steps, args.checkpoint_every) < 1:
            parser.error("training counts must be positive")
        config = PPOConfig(
            updates=args.updates, rollout_steps=args.rollout_steps, seed=args.seed,
            delta_scale=args.delta_scale, log_ratio_reduction=args.reduction,
        )
        output.mkdir(parents=True)
        write_json(output / "run.json", {
            "pid_policy": policy, "pid_params": params, "seed": args.seed, "delta_scale": config.delta_scale,
            "config": asdict(config),
            "scenarios": splits["dev_fast"],
        })

        def checkpoint(update, model):
            if update % args.checkpoint_every == 0 or update == config.updates:
                torch.save({"update": update, "model_state_dict": model.state_dict(), "config": asdict(config)},
                           output / f"checkpoint_{update:04d}.pt")
                path = output / f"actor_{update:04d}.json"
                temporary = path.with_suffix(".tmp")
                export_numpy_actor(model, temporary)
                temporary.replace(path)

        factory = partial(build_pid, policy=policy, params=params)
        with open_scenarios(splits["dev_fast"], config.delta_scale, factory) as envs:
            _, history = train(envs, config, on_update=checkpoint)
        write_json(output / "training.json", history)
        return

    steps = args.steps if args.steps is not None else splits["steps"][args.split]
    if min(steps, args.workers) < 1:
        parser.error("steps and workers must be positive")
    actors, scale = [], 0.0
    if args.checkpoints:
        directory = args.checkpoints.resolve()
        run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        if args.pid_params and params != run["pid_params"]:
            parser.error("PID parameters differ from the training run")
        policy = run.get("pid_policy", "heating_cap")
        if args.pid_policy and args.pid_policy != policy:
            parser.error("PID policy differs from the training run")
        params, scale = run["pid_params"], run["delta_scale"]
        actors = [(str(int(path.stem.split("_")[1])), path) for path in sorted(directory.glob("actor_*.json"))]
        if not actors:
            parser.error("no exported actors found")
    scenarios = args.only or splits[args.split]
    if set(scenarios) - set(splits[args.split]) or len(set(scenarios)) != len(scenarios):
        parser.error("scenarios must be distinct members of the split")
    output.mkdir(parents=True)
    worker = partial(score_one, steps=steps, seed=args.seed, policy=policy, params=params, actor_paths=actors, scale=scale)
    if args.workers == 1:
        rows = dict(map(worker, scenarios))
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(scenarios))) as pool:
            rows = dict(pool.map(worker, scenarios))
    report = {
        "pid_policy": policy, "pid_params": params, "seed": args.seed, "delta_scale": scale,
        "split": args.split, "steps_per_scenario": steps, "scores_by_scenario": rows,
        "mean_scores": {key: mean(row[key] for row in rows.values()) for key in next(iter(rows.values()))},
    }
    if args.split == "val_full" and scenarios == splits["val_full"] and steps == splits["steps"]["val_full"]:
        baseline = json.loads((ROOT / "starter-kit/baseline_returns.json").read_text(encoding="utf-8"))
        official = {scenario: abs(baseline[scenario]["pid_water"]) / steps for scenario in rows}
        changes = {scenario: 100 * (row["pid_only"] / official[scenario] - 1) for scenario, row in rows.items()}
        report["pid_vs_official_pid_water"] = {
            "official_mean_score": mean(official.values()),
            "mean_change_pct": 100 * (report["mean_scores"]["pid_only"] / mean(official.values()) - 1),
            "worst_change_pct": max(changes.values()), "change_pct_by_scenario": changes,
        }
    write_json(output / "scores.json", report)


if __name__ == "__main__":
    main()
