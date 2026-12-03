"""Compare joint and per-channel PPO ratios on the same Dev scenarios."""

import argparse
import importlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .numpy_actor import NumpyInferenceActor, export_numpy_actor
from .ppo_trainer import DEV_SCENARIOS, PPOConfig, open_scenarios, train

PARITY_TOLERANCE = 1e-6


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def train_arm(root, reduction, args, controller_factory, controller_name):
    config = PPOConfig(
        updates=args.updates, rollout_steps=args.rollout_steps, seed=args.seed,
        log_ratio_reduction=reduction,
    )
    directory = root / reduction
    directory.mkdir()
    started = perf_counter()
    print(f"Training {reduction} on {controller_name}", flush=True)
    with open_scenarios(DEV_SCENARIOS, config.delta_scale, controller_factory) as envs:
        model, history = train(envs, config)
        zones = {name: env.observation_space.shape[0] for name, env in envs.items()}

    actor_path = directory / "actor_numpy.json"
    export_numpy_actor(model, actor_path)
    torch.save({"model_state_dict": model.state_dict(), "config": asdict(config)},
               directory / "checkpoint.pt")
    write_json(directory / "training.json", {
        "controller": controller_name,
        "config": asdict(config),
        "scenarios": zones,
        "elapsed_seconds": round(perf_counter() - started, 2),
        "updates": history,
    })
    return model.eval(), NumpyInferenceActor.load(actor_path), history[0]


@torch.inference_mode()
def evaluate(envs, steps, seed, actor=None, model=None):
    """Run the same fixed horizon and check each exported residual against PyTorch."""
    results = {}
    for name, env in envs.items():
        obs, _ = env.reset(seed=seed)
        rewards = []
        max_error = 0.0
        for step in range(steps):
            if actor is None:
                residual = np.zeros(env.action_space.shape, dtype=np.float32)
            else:
                residual = actor(obs)
                distribution, _ = model(torch.from_numpy(obs).unsqueeze(0))
                expected = distribution.loc[0].tanh().numpy()
                max_error = max(max_error, float(np.max(np.abs(residual - expected))))
                if max_error >= PARITY_TOLERANCE:
                    raise ValueError(f"NumPy parity check failed on {name} at step {step}: {max_error}")
            obs, reward, terminated, truncated, _ = env.step(residual)
            if not np.isfinite(reward):
                raise ValueError(f"Non-finite reward on {name} at step {step}")
            if (terminated or truncated) and step + 1 != steps:
                raise ValueError(f"{name} finished before the requested evaluation horizon")
            rewards.append(reward)
        results[name] = {
            "steps": len(rewards),
            "total_reward": float(np.sum(rewards)),
            "mean_step_reward": float(np.mean(rewards)),
            "lb_score": abs(float(np.mean(rewards))),
            "max_numpy_pytorch_abs_error": max_error if actor is not None else None,
        }
        print(f"{name}: {json.dumps(results[name], allow_nan=False)}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=20)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--eval-steps", type=int, default=432)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--controller", help="Optional PID factory as module:Class")
    parser.add_argument("--output-dir", type=Path, default=Path("team_hvac/results/day5_ppo"))
    args = parser.parse_args()
    if min(args.updates, args.rollout_steps, args.eval_steps) < 1:
        parser.error("updates, rollout steps and evaluation steps must be positive")

    factory = None
    controller_name = "starter-kit pid_water"
    if args.controller:
        module, separator, symbol = args.controller.partition(":")
        if not separator or not module or not symbol:
            parser.error("--controller must be specified as module:Class")
        kit = Path(__file__).resolve().parents[2] / "starter-kit"
        sys.path.insert(0, str(kit))
        factory = getattr(importlib.import_module(module), symbol)
        controller_name = args.controller

    torch.set_num_threads(1)
    output = args.output_dir.resolve()
    output.mkdir(parents=True)
    started = perf_counter()
    arms = {
        mode: train_arm(output, mode, args, factory, controller_name)
        for mode in ("sum", "mean")
    }
    score_results = {}
    for mode in ("pid_only", "sum", "mean"):
        print(f"Evaluating {mode} on the first {args.eval_steps} steps per building", flush=True)
        if mode == "pid_only":
            scale, model, actor = 0.0, None, None
        else:
            scale = PPOConfig.delta_scale
            model, actor, _ = arms[mode]
        with open_scenarios(DEV_SCENARIOS, scale, factory) as envs:
            score_results[mode] = evaluate(envs, args.eval_steps, args.seed, actor, model)

    first_rollout = {}
    for name in ("official_step_reward", "saturation_masked_frac", "effective_action_diff"):
        first_rollout[name] = {mode: arm[2][name] for mode, arm in arms.items()}
    write_json(output / "evaluation.json", {
        "controller": controller_name,
        "device": "cpu",
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "seed": args.seed,
        "steps_per_scenario": args.eval_steps,
        "split": "Dev (training scenarios)",
        "first_rollout_diagnostics": first_rollout,
        "score_is_lower_better": True,
        "mean_scores": {
            mode: float(np.mean([row["lb_score"] for row in scenarios.values()]))
            for mode, scenarios in score_results.items()
        },
        "numpy_parity_tolerance": PARITY_TOLERANCE,
        "results": score_results,
        "elapsed_seconds": round(perf_counter() - started, 2),
    })
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
