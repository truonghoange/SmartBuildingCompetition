"""Day 10 safety, boundary, and 8,640-step memory audit for Submission #3."""

import gc
import hashlib
import json
import tracemalloc
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from team_hvac.rl.numpy_actor import NumpyInferenceActor
from team_hvac.rl.ppo_trainer import open_scenarios
from team_hvac.rl.run_e2 import ROOT, build_pid
from team_hvac.rl.wrapper import ResidualEnvWrapper

NOTEBOOK = ROOT / "team_hvac/results/day10/kaggle_upload/Submission_3_Val_Full_Winner.ipynb"
ACTOR = ROOT / "team_hvac/results/day6/e2a_precondition60_provisional/actor_0075.json"
OUTPUT = ROOT / "team_hvac/results/day10/chien_safety_audit.json"

SIX_BUILDINGS = (
    "building_train_1/fairbanks_1",
    "building_train_2/phoenix_6",
    "building_train_4/singapore_3",
    "building_train_5/singapore_4",
    "building_train_7/denver_5",
    "building_train_8/phoenix_4",
)


def load_notebook_policy_class(notebook_path: Path):
    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    namespace = {"__name__": "day10_safety_audit"}
    for cell in nb["cells"][:-2]:
        if cell.get("cell_type") == "code":
            source = cell.get("source", "")
            code = "".join(source) if isinstance(source, list) else source
            exec(compile(code, str(notebook_path), "exec"), namespace)
    return namespace["NotebookResidualPolicy"]


def verify_simulator_parity(policy_cls, actor_path: Path, scenarios, *, steps=128, vav_scale=0.2):
    actor = NumpyInferenceActor.load(actor_path)
    result = {}
    for scenario in scenarios:
        packaged = None

        def factory(metadata, spec):
            nonlocal packaged
            packaged = policy_cls(metadata, spec)
            return build_pid(metadata, spec, policy="precondition60", params={})

        with open_scenarios((scenario,), vav_scale, factory, wrapper_factory=ResidualEnvWrapper) as envs:
            env = envs[scenario]
            features, _ = env.reset(seed=42)
            original_step = env.env.step
            timings, largest = [], 0.0

            def check_step(expected):
                nonlocal largest
                started = perf_counter()
                actual = packaged.get_action(env._raw_obs)
                timings.append(1000.0 * (perf_counter() - started))
                cont = actual["continuous_action"]
                if not np.isfinite(cont).all():
                    raise ValueError("Notebook generated a non-finite command")
                largest = max(largest, float(np.max(np.abs(cont - expected["continuous_action"]))))
                np.testing.assert_allclose(cont, expected["continuous_action"], atol=1e-6, rtol=0)
                np.testing.assert_array_equal(actual["discrete_action"], expected["discrete_action"])
                if np.any((cont < -1.0) | (cont > 1.0)):
                    raise ValueError("Notebook generated an out-of-range command")
                return original_step(expected)

            with patch.object(env.env, "step", check_step):
                for _ in range(steps):
                    features, reward, terminated, truncated, _ = env.step(actor(features))
                    if not np.isfinite(reward) or terminated or truncated:
                        raise ValueError(f"{scenario}: invalid verification rollout")
            result[scenario] = {
                "steps": steps,
                "max_action_error": largest,
                "mean_policy_ms": float(np.mean(timings)),
                "p95_policy_ms": float(np.percentile(timings, 95)),
            }
    return result


def audit_building_8640(policy_cls, scenario: str, steps: int = 8640):
    captured = {}

    def capture_factory(metadata, action_spec):
        captured["metadata"] = metadata
        captured["action_spec"] = action_spec
        policy = policy_cls(metadata, action_spec)
        captured["policy"] = policy
        return policy.pid

    with open_scenarios((scenario,), 0.2, capture_factory) as envs:
        env = envs[scenario]
        env.reset(seed=42)
        base_obs = env._raw_obs.copy()

    policy = captured["policy"]
    zone_idx = policy.layout.extractor.zone_indices
    now_idx = policy.pid.now_idx
    soon_idx = policy.pid.soon_idx
    initial_eco = policy.pid.eco_temp_window

    rng = np.random.default_rng(42)
    min_c, max_c = 1.0, -1.0
    non_finite_count = 0
    out_of_bounds_count = 0
    invalid_discrete_count = 0
    eco_window_leaks = 0

    gc.collect()
    tracemalloc.start()
    mem_at_100 = 0

    for step in range(steps):
        obs = base_obs.copy()
        # Quet dao dong nhiet do rong (-6 sigma den +6 sigma) va chuyen pha lich van hanh
        wave = 6.0 * np.sin(2.0 * np.pi * step / 288.0)
        obs[zone_idx] = wave + rng.normal(0.0, 0.5, size=len(zone_idx))
        phase = step % 288
        obs[now_idx] = 1.0 if 72 <= phase < 228 else 0.0
        obs[soon_idx] = 1.0 if 60 <= phase < 216 else 0.0

        act = policy.get_action(obs)
        cont = act["continuous_action"]
        disc = act["discrete_action"]

        if not np.isfinite(cont).all() or not np.isfinite(disc).all():
            non_finite_count += 1
        c_min, c_max = float(np.min(cont)), float(np.max(cont))
        min_c = min(min_c, c_min)
        max_c = max(max_c, c_max)
        if c_min < -1.0 or c_max > 1.0:
            out_of_bounds_count += 1
        if not np.isin(disc, (0, 1)).all():
            invalid_discrete_count += 1
        if policy.pid.eco_temp_window != initial_eco:
            eco_window_leaks += 1

        if step == 99:
            gc.collect()
            mem_at_100, _ = tracemalloc.get_traced_memory()

    gc.collect()
    mem_at_end, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Thu chich 1 cam bien NaN de kiem chung pham vi anh huong
    nan_obs = base_obs.copy()
    nan_obs[zone_idx[0]] = np.nan
    nan_cont = policy.get_action(nan_obs)["continuous_action"]
    nan_output_channels = int(np.isnan(nan_cont).sum())

    return {
        "zones": int(len(zone_idx)),
        "ahus": int(len(policy.pid.ahu_controllers)),
        "steps_tested": steps,
        "non_finite_steps": non_finite_count,
        "out_of_bounds_steps": out_of_bounds_count,
        "invalid_discrete_steps": invalid_discrete_count,
        "eco_window_leaks": eco_window_leaks,
        "continuous_min": min_c,
        "continuous_max": max_c,
        "memory_bytes_step_100": int(mem_at_100),
        "memory_bytes_step_8640": int(mem_at_end),
        "memory_growth_bytes_100_to_8640": int(mem_at_end - mem_at_100),
        "peak_traced_memory_bytes": int(peak_mem),
        "single_sensor_nan_propagated_channels": nan_output_channels,
    }


def main():
    policy_cls = load_notebook_policy_class(NOTEBOOK)
    buildings_report = {}
    for scenario in SIX_BUILDINGS:
        print(f"Auditing 8,640 steps on {scenario}...", flush=True)
        buildings_report[scenario] = audit_building_8640(policy_cls, scenario, steps=8640)

    print("Running real simulator action-parity & latency check (128 steps)...", flush=True)
    sim_parity = verify_simulator_parity(
        policy_cls,
        ACTOR,
        ("building_train_7/denver_5", "building_train_2/phoenix_6"),
        steps=128,
        vav_scale=0.2,
    )

    report = {
        "notebook_path": NOTEBOOK.relative_to(ROOT).as_posix(),
        "notebook_sha256": hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest(),
        "actor_path": ACTOR.relative_to(ROOT).as_posix(),
        "actor_sha256": hashlib.sha256(ACTOR.read_bytes()).hexdigest(),
        "stress_8640_all_6_buildings": buildings_report,
        "simulator_parity_check": sim_parity,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved audit report to {OUTPUT.relative_to(ROOT).as_posix()}", flush=True)


if __name__ == "__main__":
    main()