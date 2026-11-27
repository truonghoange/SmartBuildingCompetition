"""Tune the base controller and evaluate policies on the real simulator."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from functools import partial
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
STARTER = ROOT / "starter-kit"
SCENARIOS = STARTER / "smart_buildings" / "training_scenarios"
FULL_STEPS = 8640
TRAIN = ("building_train_1/fairbanks_1", "building_train_2/phoenix_6")
UNSEEN = ("building_train_7/denver_5", "building_train_8/atlanta_1")

os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".numba-cache"))
sys.path.insert(0, str(STARTER))

from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
from residual_hvac.policy import BASE_DEFAULTS, BaseOptunaController, NumpyActor, ResidualPolicy
from residual_hvac.pure import PurePolicy


@contextmanager
def open_scenario(scenario):
    directory = SCENARIOS / scenario
    previous_dir = Path.cwd()
    os.chdir(STARTER)
    try:
        env = load_hybrid_environment(directory / "config.gin")
        try:
            env.metrics_path = None
            env._occupancy_normalization_constant = 125.0
            yield env, create_building_meta_data(env, directory)
        finally:
            env.close()
    finally:
        os.chdir(previous_dir)


def rollout(scenario, steps, seed, factory, components=False):
    started = perf_counter()
    rewards = []
    totals = np.zeros(3, dtype=np.float64)
    with open_scenario(scenario) as (env, meta):
        obs, _ = env.reset(seed=seed)
        policy = factory(meta, env.action_spec())
        if components:
            compute_reward = env.reward_function.compute_reward

            def record_reward(info):
                response = compute_reward(info)
                totals[:] += (
                    response.electricity_energy_cost + response.natural_gas_energy_cost,
                    response.carbon_emitted,
                    -response.productivity_regret,
                )
                return response

            env.reward_function.compute_reward = record_reward
        for _ in range(steps):
            obs, reward, terminated, truncated, _ = env.step(policy.get_action(obs))
            if not np.isfinite(reward):
                raise ValueError(f"Nonfinite reward in {scenario}, step {len(rewards) + 1}.")
            rewards.append(reward)
            if terminated or truncated:
                break
    if len(rewards) != steps:
        raise ValueError(f"{scenario} ended after {len(rewards)} of {steps} requested steps.")
    result = dict(
        scenario=scenario, steps=steps, total_reward=float(np.sum(rewards)),
        score=abs(float(np.mean(rewards))), seconds=round(perf_counter() - started, 2),
    )
    if components:
        result.update(zip(("energy_cost_usd", "carbon_kg", "comfort_loss_usd"), totals.tolist()))
    return result


def tune_trial(task):
    params, scenarios, steps, seed = task
    factory = partial(BaseOptunaController, params=params)
    scores = [rollout(scenario, steps, seed, factory)["score"] for scenario in scenarios]
    return float(np.mean(scores))


def tune(args):
    import optuna

    rng = optuna.samplers.TPESampler(seed=args.seed, n_startup_trials=4)
    study = optuna.create_study(direction="minimize", sampler=rng)
    study.enqueue_trial(BASE_DEFAULTS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0, args.trials, args.workers):
            trials = [study.ask() for _ in range(min(args.workers, args.trials - start))]
            tasks = []
            for trial in trials:
                params = dict(
                    kp=trial.suggest_float("kp", 0.2, 1.0),
                    ki=trial.suggest_float("ki", 0.005, 0.08, log=True),
                    kd=trial.suggest_float("kd", 0.0, 0.2),
                    zone_damper_full_k=trial.suggest_float("zone_damper_full_k", 0.8, 4.0),
                    reheat_full_k=trial.suggest_float("reheat_full_k", 0.8, 4.0),
                    reset_full_k=trial.suggest_float("reset_full_k", 1.5, 7.0),
                )
                tasks.append((params, args.scenarios, args.steps, args.seed))
            for trial, score in zip(trials, pool.map(tune_trial, tasks), strict=True):
                study.tell(trial, score)
                print(f"Trial {trial.number}: {score:.7f}", flush=True)
            save_json(args.output, dict(
                params=study.best_params, score=study.best_value, scenarios=args.scenarios,
                trial_scores=[trial.value for trial in study.trials], steps=args.steps, seed=args.seed,
            ))


def save_json(path, payload):
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def evaluation_task(task):
    scenario, steps, seed, name, params, artifact, components = task
    if name == "official":
        factory = PIDWaterResetPolicy
    elif name == "optuna":
        factory = partial(BaseOptunaController, params=params)
    elif artifact.get("mode") == "pure":
        factory = partial(PurePolicy, actor=NumpyActor(artifact["layers"]))
    else:
        factory = partial(
            ResidualPolicy, params=artifact["params"], delta_scale=artifact["delta_scale"],
            actor=NumpyActor(artifact["layers"]),
        )
    return dict(policy=name, **rollout(scenario, steps, seed, factory, components))


def evaluate(args):
    if "optuna" in args.policies and args.params is None:
        raise ValueError("Pass --params when evaluating the Optuna controller.")
    params = json.loads(args.params.read_text(encoding="utf-8"))["params"] if args.params else None
    policy_names = [*args.policies, *(path.stem for path in args.actors)]
    if len(policy_names) != len(set(policy_names)):
        raise ValueError("Policy names and actor filenames must be unique.")
    tasks = [
        (s, args.steps, args.seed, name, params, None, args.components)
        for s in args.scenarios for name in ("official", "optuna") if name in args.policies
    ]
    for path in args.actors:
        artifact = json.loads(path.read_text(encoding="utf-8"))
        tasks.extend(
            (s, args.steps, args.seed, path.stem, params, artifact, args.components)
            for s in args.scenarios
        )
    if not tasks:
        raise ValueError("Select at least one policy or actor artifact.")
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(evaluation_task, task) for task in tasks]):
            result = future.result()
            results.append(result)
            print(f"{result['policy']} {result['scenario']}: {result['score']:.7f}"
                  f" ({result['seconds']:.1f}s)", flush=True)
            save_json(args.output, sorted(results, key=lambda row: (row["policy"], row["scenario"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    tuning = commands.add_parser("tune")
    tuning.set_defaults(run=tune)
    tuning.add_argument("--trials", type=int, default=12)
    evaluation = commands.add_parser("evaluate")
    evaluation.set_defaults(run=evaluate)
    evaluation.add_argument("--params", type=Path)
    evaluation.add_argument("--actors", type=Path, nargs="*", default=[])
    evaluation.add_argument("--policies", choices=("official", "optuna"), nargs="*",
                            default=("official", "optuna"))
    evaluation.add_argument("--components", action="store_true")
    for command, steps, scenarios in ((tuning, 864, TRAIN), (evaluation, FULL_STEPS, UNSEEN)):
        command.add_argument("--steps", type=int, default=steps)
        command.add_argument("--scenarios", nargs="+", default=scenarios)
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--workers", type=int, default=2)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.steps <= FULL_STEPS or args.workers < 1:
        parser.error("Set steps between 1 and 8640 and use at least one worker.")
    if args.command == "tune" and args.trials < 1:
        parser.error("Use at least one Optuna trial.")
    args.run(args)


if __name__ == "__main__":
    main()
