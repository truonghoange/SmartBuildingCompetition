import os
import sys
from pathlib import Path
from time import perf_counter

STARTER_KIT = Path(__file__).resolve().parents[2] / "starter-kit"
sys.path.insert(0, str(STARTER_KIT))

from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
from concurrent.futures import ProcessPoolExecutor
from smart_buildings.evaluate import (
    create_building_meta_data,
    initialize_policy,
    load_hybrid_environment,
    validate_action,
)

SCENARIO_ROOT = STARTER_KIT / "smart_buildings" / "training_scenarios"

# run_one() dùng hai đồng hồ. Đồng hồ đầu đo từ lúc tải config.gin đến khi có observation đầu tiên.
# Đồng hồ sau đo vòng lặp lấy action → chạy simulator.
def run_one(scenario, num_steps=120):
    scenario_dir = SCENARIO_ROOT / scenario

    started = perf_counter()
    env = load_hybrid_environment(scenario_dir / "config.gin")
    try:
        env.metrics_path = None
        action_spec = env.action_spec()
        metadata = create_building_meta_data(env, scenario_dir)
        policy = initialize_policy(PIDWaterResetPolicy, metadata, action_spec)
        obs, _ = env.reset()
        init_seconds = perf_counter() - started

        steps = 0
        started = perf_counter()
        for _ in range(num_steps):
            action = validate_action(policy.get_action(obs), action_spec)
            obs, _, terminated, truncated, _ = env.step(action)
            steps += 1
            if terminated or truncated:
                break

        return {
            "scenario": scenario,
            "steps": steps,
            "init_seconds": round(init_seconds, 3),
            "ms_per_step": round(1_000 * (perf_counter() - started) / steps, 2),
        }
    finally:
        env.close()


if __name__ == "__main__":
    # Scenario configs resolve data paths relative to the starter kit.
    os.chdir(STARTER_KIT)

    scenarios = [
        "building_train_8/phoenix_4",
        "building_train_1/fairbanks_1",
        "building_train_2/phoenix_6",
    ]

    jobs = scenarios * 3

    for workers in (1, 4, 8):
        print(f"Đang đo {workers} worker...", flush=True)
        started = perf_counter()

        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(run_one, jobs))

        elapsed = perf_counter() - started
        total_steps = sum(result["steps"] for result in results)
        print(
            f"{workers} worker | {total_steps} bước | "
            f"{elapsed:.1f} giây | {total_steps / elapsed:.2f} bước/giây",
            flush=True,
        )