"""Evaluate locked PID and exported residual controllers on fixed scenarios."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
import math
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from .ahu_inference import NumpyAHUActor
from .ahu_ppo import AHUResidualEnvWrapper
from .numpy_actor import NumpyInferenceActor
from .ppo_trainer import open_scenarios
from .run_e2 import build_pid
from .wrapper import ResidualEnvWrapper


def measure(scenario, *, steps, seed, kind, actor_path=None, vav_scale=0.2, ahu_scale=0.15):
    factory = None if kind == "pid_water" else partial(build_pid, policy="precondition60", params={})
    wrapper = ResidualEnvWrapper
    actor = None
    if kind == "e2a":
        actor = NumpyInferenceActor.load(Path(actor_path))
    elif kind == "e2c":
        actor = NumpyAHUActor.load(Path(actor_path))
        wrapper = partial(AHUResidualEnvWrapper, ahu_scale=ahu_scale)
    elif kind not in ("pid_water", "pid_best"):
        raise ValueError(f"Unknown candidate {kind}")

    with open_scenarios((scenario,), vav_scale if actor else 0.0, factory, wrapper_factory=wrapper) as envs:
        env = envs[scenario]
        features, _ = env.reset(seed=seed)
        zero = np.zeros(env.action_space.shape, dtype=np.float32)
        total, inference_seconds = 0.0, 0.0
        for step in range(1, steps + 1):
            started = perf_counter()
            residual = actor(features) if actor else zero
            inference_seconds += perf_counter() - started
            features, reward, terminated, truncated, _ = env.step(residual)
            if not math.isfinite(reward) or ((terminated or truncated) and step != steps):
                raise ValueError(f"{scenario}/{kind}: invalid rollout at step {step}")
            total += float(reward)
    row = {"score": abs(total / steps), "steps": steps, "mean_actor_ms": 1000 * inference_seconds / steps}
    print(f"{kind:8} {scenario:32} {row['score']:.8f}", flush=True)
    return scenario, row


def score(scenarios, steps, *, seed=42, workers=5, pool=None, **candidate):
    evaluate = partial(measure, steps=steps, seed=seed, **candidate)
    if pool is not None:
        rows = dict(pool.map(evaluate, scenarios))
    elif workers == 1:
        rows = dict(map(evaluate, scenarios))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(scenarios))) as executor:
            rows = dict(executor.map(evaluate, scenarios))
    candidate = {key: str(value) if isinstance(value, Path) else value for key, value in candidate.items()}
    return {"candidate": candidate, "seed": seed, "steps_per_scenario": steps, "scenarios": rows,
            "mean_score": mean(row["score"] for row in rows.values()),
            "max_scenario_mean_actor_ms": max(row["mean_actor_ms"] for row in rows.values())}
