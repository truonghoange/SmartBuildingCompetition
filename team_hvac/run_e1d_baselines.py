import json
from pathlib import Path

from controllers.day4_pid import ShutdownWithHeatingCapPID
from controllers.rule_pid import InnerMarginPID
from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
from smart_buildings.evaluate import (
    SimulationTracker,
    create_building_meta_data,
    load_hybrid_environment,
    run_policy,
)

CASES = (
    "building_train_1/fairbanks_1",
    "building_train_2/phoenix_6",
    "building_train_1/singapore_8",
    "building_train_2/denver_8",
    "building_train_1/atlanta_2",
)
STEPS = 2016
OUTPUT = Path("../results/e1d_dev/dev_baselines_2016.json")


def evaluate_case(case, policy_class, params=None):
    folder = Path("smart_buildings/training_scenarios") / case
    env = load_hybrid_environment(folder / "config.gin")

    try:
        env.metrics_path = None
        metadata = create_building_meta_data(env, folder)
        action_spec = env.action_spec()

        if policy_class is ShutdownWithHeatingCapPID:
            policy = policy_class(
                metadata,
                action_spec,
                occupancy_constant=env.occupancy_normalization_constant,
            )
        else:
            policy = policy_class(metadata, action_spec)

        if params is not None:
            for name, value in params.items():
                setattr(policy, name, value)
        tracker = SimulationTracker(
            env, vmin=280, vmax=310, capture_snapshots=False
        )
        result = run_policy(env, tracker, policy, STEPS)
        if result["num_steps"] != STEPS:
            raise RuntimeError(f"{case}: chỉ chạy được {result['num_steps']} bước")

        return abs(float(result["mean_reward"]))
    finally:
        env.close()

if __name__ == "__main__":
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    results = {"steps_per_scenario": STEPS, "policies": {}}

    for key, policy_class in (
        ("pid_water", PIDWaterResetPolicy),
        ("pid_no_setback_margin_03", InnerMarginPID),
        ("pid_shutdown_heating_cap", ShutdownWithHeatingCapPID),
    ):
        scores = {}
        results["policies"][key] = {"scores_by_scenario": scores}

        for case in CASES:
            print(f"Đang chạy {key} | {case}...", flush=True)
            scores[case] = evaluate_case(case, policy_class)
            print(f"Điểm: {scores[case]:.6f}", flush=True)
            OUTPUT.write_text(json.dumps(results, indent=2), encoding="utf-8")

        mean_score = sum(scores.values()) / len(scores)
        results["policies"][key]["mean_score"] = mean_score
        OUTPUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"{key} | điểm trung bình: {mean_score:.6f}", flush=True)

    print("Đã lưu:", OUTPUT.resolve())